"""PPO self-play trainer for A2 (7-D joint-target increments every 20 ms).

Team rules this follows (AGENTS.md / docs/a2_system_design_zh.md):
  * rewards are the referee's terminal outcomes only (+1/-1, double foul
    -1/-1, double touch / timeout 0); numerical or evidence faults void the
    whole episode, which is dropped and counted, never scored;
  * discount in physical time, gamma(dt) = exp(-dt / 120 s);
  * the opponent is fixed for an episode, the learner's slot alternates, and
    opponents come from frozen snapshots ('latest' = the current weights
    frozen for the rollout, 'pool' = historical snapshots, 'static' = holds
    the common guard); no A1 skill or trajectory is used anywhere;
  * the optional distance term (stage 'strike', annealed to zero in 'duel')
    is labelled pretraining shaping and logged separately. It is the
    progress k*(c_prev - c_next) of the own blade's clearance c to the active
    opponent region, with NO refund at termination, so an episode's shaping
    total is k*(c_start - c_end). This is deliberately not potential-
    invariant: it rewards ending closer. k = 0.8/m (c_start ~ 0.86 m) keeps
    hit (~+1.7) > approach without hit (< +0.7) > stand still (0) > foul
    near the target (~ -0.3) > foul far away (-1).
Rollouts are fixed-length segments; an episode cut by a segment boundary is
bootstrapped with the critic (see ``Worker``). Steps before a numerical fault
were already used with bootstrapped values (no outcome reward); the faulting
segment of a void episode is dropped.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import glob
from collections import OrderedDict

from .a2_env import (FLAG_OBS_DIM, MATCH_RULE_VERSION, OBS_DIM, OPPONENT_OBS, OTHER, SLOTS, A2Config, A2Duel,
                     contact_label, contact_solref)
from .triangle_task import REGIONS

DECISION_S = .02
GAMMA = math.exp(-DECISION_S/120.)
ACT_DIM = 7

STAGES = {
    # Pretraining: hit a static guard, public target region (or any region).
    'strike': dict(episode_s=10., opponents={'static': 1.}, free_goal_prob=.25,
                   shaping=.8, shaping_anneal=(0, 0)),
    # Self-play on the common rules; shaping fades out over the first updates.
    'duel': dict(episode_s=30., opponents={'latest': .5, 'pool': .4, 'static': .1},
                 free_goal_prob=1., shaping=.8, shaping_anneal=(0, 150)),
    # Duel plus defence drills: 'drill' = a frozen attacker (``--attackers``) attacks a
    # public region and only its entries count; 'drill_latest' = the current weights
    # attack (both sides recorded). No attack shaping (starts from duel policies).
    'defend': dict(episode_s=30., opponents={'drill': .35, 'drill_latest': .15, 'latest': .15, 'pool': .1,
                                             'league': .15, 'static': .1},
                   free_goal_prob=.5, shaping=0., shaping_anneal=(0, 0)),
    # The 30 s match (a2_env.MATCH_RULE_VERSION): every game keeps score until the time is
    # up, and the reward of a step is own new points minus the opponent's new points, with
    # no shaping and no end-of-bout bonus. 'static' is attack practice on the standing
    # guard under the same scoring; frozen attackers go in through --league. A safety stop
    # or a numerical/evidence fault is no result: the data up to the last completed decision
    # is kept and the cut is bootstrapped with the critic (never scored as a foul or a draw).
    # The policy reads all OBS_DIM entries (score, can-score and re-arm state included).
    'match': dict(episode_s=30., opponents={'latest': .5, 'pool': .2, 'league': .15, 'static': .15},
                  free_goal_prob=1., shaping=0., shaping_anneal=(0, 0), match=True, obs_dim=OBS_DIM),
}
# 'practice' (any stage, off unless in --opponents): a targeted strike game against the
# static guard, i.e. the 'strike' stage task inside a later stage, so targeted striking is
# not forgotten. Goal from --practice-bag, length --practice-s, and its own training-only
# distance shaping --practice-shaping (same term as stage 'strike', logged apart).
# --practice-teacher: a frozen earlier A2 snapshot of the same lineage (its stage-1 strike
# policy). On practice-game steps only, an auxiliary loss --practice-bc * |mu - mu_teacher|^2
# pulls the action mean toward the teacher's at the states the learner itself visits
# (self-distillation of a skill the lineage already had; no A1 data). Training-only, fades
# to 0 over --practice-bc-anneal, logged as 'bc' / 'practice_bc'.
OPPONENT_KINDS = {'latest', 'pool', 'league', 'static', 'drill', 'drill_latest', 'practice'}


def mlp(out, hidden=256, inputs=OBS_DIM):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


def input_dim(state):
    return state['mu.0.weight'].shape[1] if 'mu.0.weight' in state else state['0.weight'].shape[1]


def widen_state(state, prefix='', dim=OBS_DIM):
    """Pad a narrower input layer with zero columns for the later entries (same function)."""
    key = prefix+'0.weight'
    w = state[key]
    if w.shape[1] < dim:
        state = dict(state)
        state[key] = torch.cat([w, torch.zeros(w.shape[0], dim-w.shape[1], dtype=w.dtype)], 1)
    return state


def widen_norm(norm, dim=OBS_DIM):
    n = len(norm['mean'])
    if n >= dim:
        return norm
    pad = dim-n
    return {'mean': np.concatenate([norm['mean'], np.zeros(pad)]), 'var': np.concatenate([norm['var'], np.ones(pad)]),
            'std': np.concatenate([norm['std'], np.ones(pad)]), 'count': norm['count']}


class Actor(nn.Module):
    def __init__(self, inputs=OBS_DIM):
        super().__init__()
        self.mu = mlp(ACT_DIM, inputs=inputs)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -.5))
        nn.init.orthogonal_(self.mu[-1].weight, .01)
        nn.init.zeros_(self.mu[-1].bias)

    def dist(self, obs):
        std = self.log_std.clamp(-3., .5).exp()
        return torch.distributions.Normal(self.mu(obs), std)


class ObsNorm:
    def __init__(self, dim=OBS_DIM):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        m, v, n = x.mean(0), x.var(0), len(x)
        delta, total = m-self.mean, self.count+n
        self.mean = self.mean+delta*n/total
        self.var = (self.var*self.count+v*n+delta**2*self.count*n/total)/total
        self.count = total

    def state(self):
        return {'mean': self.mean.copy(), 'std': np.sqrt(self.var)+1e-6, 'var': self.var.copy(), 'count': self.count}

    def load(self, s):
        self.mean, self.var, self.count = s['mean'], s['var'], s['count']


def normalize(obs, norm):
    return np.clip((obs-norm['mean'])/norm['std'], -10., 10.).astype(np.float32)


# ------------------------------------------------------------------ workers
class Policy:
    """Frozen actor + its own normalization; sampling uses the slot's RNG."""
    def __init__(self, actor_state, norm):
        self.dim = input_dim(actor_state)          # 83 for v1-v3 snapshots: they never see the flags
        self.actor = Actor(self.dim)
        self.actor.load_state_dict(actor_state)
        self.actor.eval()
        self.norm = norm

    @torch.no_grad()
    def act(self, obs, rng, deterministic=False):
        dist = self.actor.dist(torch.from_numpy(normalize(obs[:self.dim], self.norm))[None])
        mu, std = dist.loc[0].numpy(), dist.scale[0].numpy()
        u = mu if deterministic else mu+std*rng.standard_normal(ACT_DIM)
        logp = float(dist.log_prob(torch.as_tensor(u, dtype=torch.float32)[None]).sum())
        return u.astype(np.float32), logp


class Blind:
    """A frozen attacker that always sees its opponent holding the common guard.

    Snapshots trained against a static guard react to a moving defender with
    off-distribution motion and often foul by themselves, which is not a defence.
    A blind attacker commits to its own attack (perturbed by action sampling); only
    physical interception stops it. Training/evaluation opponent only.
    """
    def __init__(self, policy, guard_opponent_obs):
        self.policy, self.guard = policy, guard_opponent_obs

    def act(self, obs, rng, deterministic=False):
        obs = obs.copy()
        obs[OPPONENT_OBS] = self.guard
        return self.policy.act(obs, rng, deterministic)


class Scaled:
    """Training curriculum only: a frozen drill attacker whose joint-target increments
    are scaled by ``speed`` <= 1 (a slower attack; same governor, torque and leash, so
    the same pushing force once in contact). Never used in evaluation."""
    def __init__(self, policy, speed):
        self.policy, self.speed = policy, speed

    def act(self, obs, rng, deterministic=False):
        a, logp = self.policy.act(obs, rng, deterministic)
        return a*self.speed, logp


def contact_blame(contact):
    """Whose stop a too-deep contact is, from the A1 release's own record of the deepest contact:
    the only robot in it, when its blade or arm is on the floor or on its own body. A contact
    between the two robots names no robot: the record does not say who moved into whom, and
    charging only one of them would let the other end a losing bout for free."""
    if (not contact or contact.get('category') not in ('illegal_floor_contact', 'illegal_self_contact')
            or 'illegal_contact_exceeded_unchanged_legacy_limit' not in (contact.get('reasons') or [])):
        return set()
    robots = {p[0] for p in contact.get('parts') or [] if p[0] in SLOTS}
    return robots if len(robots) == 1 else set()


class Redirect:
    """Fixed training/test opponent only: a frozen strike policy that is told a new target
    region every ``period_s`` seconds (never the same one twice in a row), by setting the
    public-goal entries of the observation it reads. The bout itself stays the free match
    (every region scores); only this opponent believes it has a named target. This is the
    'attacker that changes direction' of the fixed-opponent set (--league-redirect)."""
    def __init__(self, policy, period_s, rng):
        self.policy, self.every, self.rng, self.k, self.goal = policy, max(1, round(period_s/.02)), rng, 0, None

    def act(self, obs, rng, deterministic=False):
        if self.k % self.every == 0:
            self.goal = int(self.rng.integers(3)) if self.goal is None else int((self.goal+1+self.rng.integers(2)) % 3)
        self.k += 1
        obs = obs.copy()
        obs[73:76] = 0.
        obs[73+self.goal] = 1.
        return self.policy.act(obs, rng, deterministic)


def attacker_label(path):
    parts = Path(path).parts
    return parts[parts.index('a2_runs')+1] if 'a2_runs' in parts else Path(path).stem


def run_episode(env, policies, record, rngs, goal, shaping, deterministic=False):
    """One complete episode. ``policies[s]`` None = static guard (zero action)."""
    obs = env.reset(goal)
    buf = {s: defaultdict(list) for s in record}
    phi = {s: -shaping*env.attack_clearance(s) for s in record}
    done = False
    while not done:
        actions, logps = {}, {}
        for s in SLOTS:
            if policies[s] is None:
                actions[s] = np.zeros(ACT_DIM, np.float32)
            else:
                actions[s], logps[s] = policies[s].act(obs[s], rngs[s], deterministic)
        nxt, rewards, done, info = env.step(actions)
        if info['status'] == 'invalid':
            return None, info
        for s in record:
            phi_next = -shaping*env.attack_clearance(s)
            b = buf[s]
            b['obs'].append(obs[s])
            b['act'].append(actions[s])
            b['logp'].append(logps[s])
            b['rew'].append(rewards[s]+GAMMA*phi_next-phi[s])
            b['game'].append(rewards[s])
            phi[s] = phi_next
        obs = nxt
    trajs = {s: {k: np.asarray(v, np.float32) for k, v in b.items()} for s, b in buf.items()}
    return trajs, info


def outcome(info, slot):
    status = info['status']
    if info.get('match') and status == 'timeout':        # a match played to the end: decided by the score
        return 'match_draw' if info['winner'] is None else 'match_win' if info['winner'] == slot else 'match_loss'
    if status == 'target_win':
        return 'hit_win' if info['winner'] == slot else 'hit_loss'
    if status == 'foul_win':
        return 'foul_win' if info['winner'] == slot else 'foul_loss'
    return status


class Fragment:
    """One slot's on-policy steps inside one rollout segment."""
    def __init__(self):
        self.b = defaultdict(list)

    def add(self, obs, act, logp, rew, game, bc=0.):
        for k, v in (('obs', obs), ('act', act), ('logp', logp), ('rew', rew), ('game', game), ('bc', bc)):
            self.b[k].append(v)

    def close(self, done, last_obs):
        out = {k: np.asarray(v, np.float32) for k, v in self.b.items()}
        out.update(done=bool(done), last_obs=np.asarray(last_obs, np.float32))
        return out


class Worker:
    """Fixed-length rollout segments over continuing episodes.

    Every segment has exactly ``min_steps`` learner-slot steps, so workers stay
    in step. An unfinished episode carries over: the learner continues with
    the new weights (ordinary PPO, bootstrapped at the cut) while the opponent
    keeps the weights frozen at its episode start. The opponent's own steps
    are recorded (self-play data) only while they are on-policy, i.e. in the
    segment where its frozen weights equal the learner's.
    """
    def __init__(self, rank, cfg):
        torch.set_num_threads(1)
        self.release_env = cfg.get('env') == 'a1release'
        self.episode_s = cfg['episode_s']
        if self.release_env:                    # the A1 release's own environment, in its own process
            from .a2_a1env import A1ReleaseDuel
            self.env = A1ReleaseDuel(cfg['release'], governor=cfg.get('governor'))
        else:
            self.env = A2Duel(cfg['scene'], A2Config(episode_s=cfg['episode_s'], blade_contact_solref=cfg.get('contact')))
        self.rngs = {s: np.random.default_rng([cfg['seed'], rank, i]) for i, s in enumerate(SLOTS)}
        self.choice = np.random.default_rng([cfg['seed'], rank, 99])
        self.goals, self.cache, self.index, self.ep = [], OrderedDict(), rank, None
        self.practice_goals = []
        if cfg.get('env') != 'a1release':
            self.env.reset()                # sets env.guard_opponent_obs (constant) for Blind attackers

    def start(self, msg, learner):
        slot = SLOTS[self.index % 2]
        self.index += 1
        kinds, probs = zip(*msg['opponents'].items())
        kind = kinds[self.choice.choice(len(kinds), p=np.asarray(probs)/sum(probs))]
        if kind == 'pool' and not msg['pool']:
            kind = 'latest'
        if kind == 'league' and not any(msg.get('league', [])):
            kind = 'pool' if msg['pool'] else 'latest'
        if kind == 'drill' and not any(msg.get('attackers', [])):
            kind = 'drill_latest'
        speed, att, label = 1., None, None
        if kind in ('pool', 'league', 'drill'):
            if kind == 'pool':
                path = msg['pool'][self.choice.integers(len(msg['pool']))]
            else:      # pick a group (one other run/stage) uniformly, then a snapshot in it
                groups = [g for g in msg['league' if kind == 'league' else 'attackers'] if g]
                group = groups[self.choice.integers(len(groups))]
                path = group[self.choice.integers(len(group))]
            try:
                opponent = self._snapshot(path)
            except Exception:                       # unreadable snapshot: use the frozen latest
                kind = 'drill_latest' if kind == 'drill' else 'latest'
                opponent = Policy(msg['actor'], msg['norm'])
            if kind == 'drill' and msg.get('blind_attackers', True):
                opponent = Blind(opponent, self.env.guard_opponent_obs)
            if kind == 'league':
                if msg.get('redirect') and msg['redirect'][0] in Path(path).name:
                    opponent = Redirect(opponent, float(msg['redirect'][1]), self.choice)
                if msg.get('league_names'):             # one line per fixed opponent in the log
                    label = 'league:'+Path(path).stem
            if kind == 'drill':
                att = attacker_label(path)
                lo = msg.get('drill_speed_lo', 1.)
                if lo < 1. and self.choice.random() >= .25:      # >= 25 % of drills stay at full speed
                    speed = float(self.choice.uniform(lo, 1.))
                    opponent = Scaled(opponent, speed)
        elif kind in ('latest', 'drill_latest'):
            opponent = Policy(msg['actor'], msg['norm'])     # frozen copy for this episode
        else:
            opponent = None
        drill, practice = kind in ('drill', 'drill_latest'), kind == 'practice'
        if practice:
            if not self.practice_goals:
                self.practice_goals = list(self.choice.permutation(msg['practice_bag']))
            goal = self.practice_goals.pop()
        elif not drill and self.choice.random() < msg['free_goal_prob']:
            goal = None
        else:
            if not self.goals:
                self.goals = list(self.choice.permutation(msg['goal_bag']))
            goal = self.goals.pop()
        obs = self.env.reset(goal, defender=slot if drill else None, match=msg.get('match', False),
                             episode_s=msg.get('drill_s') if drill else msg.get('practice_s') if practice else None)
        record = [slot, OTHER[slot]] if kind in ('latest', 'drill_latest') else [slot]
        self.ep = {'slot': slot, 'opp': opponent, 'label': label or kind, 'goal': goal, 'obs': obs, 'record': record,
                   'drill': drill, 'practice': practice, 'frag': {s: Fragment() for s in record}, 'shaped': 0.,
                   'attacker': att, 'att_speed': speed,
                   'min_clear': self.env.attack_clearance(slot), 'min_threat': self.env.threat_clearance(slot),
                   'min_gap': self.env.intercept_gap(slot) if drill else None}
        self.ep['phi'] = {s: self._potential(s, msg) for s in SLOTS}

    def _potential(self, s, msg):
        """Training-only shaping potential. Attack: -k * own clearance to the active
        target. Defender in a drill: +k_def * the attacker's clearance to the goal,
        and with --intercept-shaping also -k_int * own blade gap to the interception
        point between the goal and the attacker blade (A2Duel.intercept_gap)."""
        if self.ep['drill'] and s == self.ep['slot']:
            phi = msg.get('defend_shaping', 0.)*self.env.threat_clearance(s)
            if msg.get('intercept_shaping'):
                phi -= msg['intercept_shaping']*self.env.intercept_gap(s)
            return phi
        k = msg.get('practice_shaping', 0.) if self.ep['practice'] else msg['shaping']
        return -k*self.env.attack_clearance(s)

    def _snapshot(self, path, keep=64):
        if path in self.cache:
            self.cache.move_to_end(path)
        else:
            snap = torch.load(path, weights_only=False)
            self.cache[path] = Policy(snap['actor'], snap['norm'])
            while len(self.cache) > keep:
                self.cache.popitem(last=False)
        return self.cache[path]

    def segment(self, msg):
        learner = Policy(msg['actor'], msg['norm'])
        out, stats, steps = [], [], 0
        if self.ep is not None:
            self.ep['frag'] = {s: Fragment() for s in self.ep['record']}
        while steps < msg['min_steps']:
            if self.ep is None:
                self.start(msg, learner)
            ep, k = self.ep, msg['shaping']
            slot, opp = ep['slot'], OTHER[ep['slot']]
            actions, logps = {}, {}
            actions[slot], logps[slot] = learner.act(ep['obs'][slot], self.rngs[slot])
            if ep['opp'] is None:
                actions[opp], logps[opp] = np.zeros(ACT_DIM, np.float32), 0.
            else:
                actions[opp], logps[opp] = ep['opp'].act(ep['obs'][opp], self.rngs[opp])
            nxt, rewards, done, info = self.env.step(actions)
            if info['status'] in ('invalid', 'safety_stop'):
                # Void episode: no game outcome (the referee result stays "invalid").
                # Default: its current fragments are dropped. With ``void_reward``
                # set, training scores the void like a double foul for every
                # recorded side, so exploration learns to stay inside the
                # simulator's valid envelope instead of never seeing these games.
                contact, fault = info.get('stop_contact'), list(info['fault'] or [])
                if contact and contact.get('reasons'):  # one more line in the log: the contact that stopped the bout
                    who = {slot: 'own', opp: 'opponent'}
                    fault.append('deepest_contact:'+'/'.join(sorted(f'{who.get(p[0], p[0])}_{p[1]}' for p in contact['parts'])))
                # the robot a joint-limit stop names ('a2_J5'; inside the A1 release also '...:a2')
                named = {s for s in SLOTS if any(f'{s}_J' in f or (self.release_env and f.endswith(f':{s}'))
                                                 for f in info['fault'] or [])}
                if named and self.release_env:
                    fault.append('joint_limit_stop_names:'+('both' if len(named) > 1 else 'own' if slot in named else 'opponent'))
                stats.append({'status': info['status'], 'fault': fault, 'opponent': ep['label'],
                              'goal': ep['goal'], 'tick': info['tick'], 'drill': ep['drill'],
                              'attacker': ep['attacker'], 'att_speed': ep['att_speed'],
                              'weapon_contact': self.env.weapon_contact_ticks > 0,
                              **({'match': self.env.tally(slot)} if msg.get('match') else {})})
                if msg.get('match') and (msg.get('void_reward') is None or
                                         (self.release_env and info['status'] == 'invalid')):
                    # Match: a stop is no result. A safety stop keeps the steps up to the last
                    # completed decision and bootstraps the cut with the critic; the interrupted
                    # decision (<= 20 ms) is dropped. A numerical or evidence fault discards the
                    # whole bout. Both follow A1's release (previous-observation prefix; round
                    # discard). Either counts toward the segment length so a run of early stops
                    # cannot stall the worker.
                    if info['status'] == 'safety_stop':
                        out += [f.close(False, ep['obs'][s]) for s, f in ep['frag'].items() if f.b]
                    steps += 1
                elif msg.get('void_reward') is not None:
                    r = float(msg['void_reward'])
                    # --void-reward-per-s: plus a cost for every second of the bout that the stop removed, so
                    # that stopping early is never cheaper than playing on (with a flat -1, a robot that loses
                    # more than a point in the rest of the bout is paid for stopping)
                    r -= float(msg.get('void_reward_per_s') or 0.)*max(0., self.episode_s-info['tick']/1000.)
                    # --void-blame: a joint-limit fault names its robot; only that side gets
                    # the void score, the other side's data is dropped (a void is no result).
                    # Inside the A1 release (--env a1release) the cost is for a safety stop only (a discarded
                    # bout stays discarded, above); the release names the robot whose joint is on its limit
                    # ('...:a2', '...:a2_J5'), and a recorded side that is not named is cut and bootstrapped
                    # as without the cost.
                    blamed = set(named)
                    if msg.get('void_blame_contact') and not blamed:
                        # --void-blame-contact: a stop for a too-deep contact names no robot; the release's
                        # record of the deepest contact does when only one robot is in it (floor, own body)
                        blamed = contact_blame(contact)
                    if not (msg.get('void_blame') and blamed):
                        blamed = set(SLOTS)
                    for s, f in ep['frag'].items():
                        if s not in blamed:
                            if self.release_env and f.b:
                                out.append(f.close(False, ep['obs'][s]))
                            continue
                        f.add(ep['obs'][s], actions[s], logps[s], r, r, float(ep['practice']))
                        out.append(f.close(True, ep['obs'][s]))
                    steps += 1
                self.ep = None
                continue
            for s in SLOTS:
                phi_next = self._potential(s, msg)
                shaped = GAMMA*phi_next-ep['phi'][s]
                ep['phi'][s] = phi_next
                if s == slot:
                    ep['shaped'] += shaped
                    ep['min_clear'] = min(ep['min_clear'], self.env.attack_clearance(s))
                    ep['min_threat'] = min(ep['min_threat'], self.env.threat_clearance(s))
                    if ep['drill']:
                        ep['min_gap'] = min(ep['min_gap'], self.env.intercept_gap(s))
                if s in ep['frag']:
                    ep['frag'][s].add(ep['obs'][s], actions[s], logps[s], rewards[s]+shaped, rewards[s],
                                      float(ep['practice']))
            steps += 1
            ep['obs'] = nxt
            if done:
                out += [f.close(True, nxt[s]) for s, f in ep['frag'].items()]
                stats.append({'status': outcome(info, slot), 'opponent': ep['label'], 'goal': ep['goal'],
                              'slot': slot, 'tick': info['tick'], 'shaped_return': ep['shaped'],
                              'min_clear': ep['min_clear'], 'min_threat': ep['min_threat'], 'drill': ep['drill'],
                              'min_gap': ep['min_gap'],
                              'attacker': ep['attacker'], 'att_speed': ep['att_speed'],
                              'weapon_contact': self.env.weapon_contact_ticks > 0,
                              'fouls': info.get('fouls'),
                              **({'match': self.env.tally(slot)} if msg.get('match') else {})})
                self.ep = None
        if self.ep is not None:
            ep = self.ep
            out += [f.close(False, ep['obs'][s]) for s, f in ep['frag'].items() if f.b]
            # The opponent's frozen weights are stale from the next segment on.
            ep['record'] = [ep['slot']]
        return out, stats


def worker_main(rank, cfg, conn):
    os.environ['OMP_NUM_THREADS'] = '1'
    worker = Worker(rank, cfg)
    while True:
        msg = conn.recv()
        if msg is None:
            return
        start = time.time()
        out, stats = worker.segment(msg)
        conn.send({'trajs': out, 'stats': stats, 'wall': time.time()-start})


# ------------------------------------------------------------------ learner
def gae(rew, values, last_value, lam):
    """GAE over one fragment; ``last_value`` is 0 after a terminal state."""
    adv = np.zeros_like(rew)
    last = 0.
    for t in reversed(range(len(rew))):
        nxt = values[t+1] if t+1 < len(rew) else last_value
        delta = rew[t]+GAMMA*nxt-values[t]
        last = delta+GAMMA*lam*last
        adv[t] = last
    return adv


class Learner:
    """``dim``: how many observation entries the policy reads (obs[:dim]): 85 for the
    first-touch stages (as v4-v6), all 91 for stage 'match'. A resumed run keeps its own."""
    def __init__(self, args, dim=FLAG_OBS_DIM):
        self.args = args
        self._build(dim)
        self.update_index, self.pool, self.env_steps = 0, [], 0
        self.teacher = None                 # frozen Policy for --practice-teacher

    def _build(self, dim):
        self.dim = dim
        self.actor, self.critic = Actor(dim), mlp(1, inputs=dim)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=self.args.lr, eps=1e-5)
        self.norm = ObsNorm(dim)

    def finite(self):
        return all(torch.isfinite(q).all() for q in (*self.actor.parameters(), *self.critic.parameters()))

    def save(self, path):
        if not self.finite():
            raise RuntimeError('refusing to save non-finite weights')
        torch.save({'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                    'opt': self.opt.state_dict(), 'norm': self.norm.state(), 'update': self.update_index,
                    'pool': self.pool, 'env_steps': self.env_steps, 'args': vars(self.args)}, path)

    def load(self, path, weights_only=False):
        ck = torch.load(path, weights_only=False)
        if not weights_only:                            # resume: the run's own input width
            self._build(input_dim(ck['actor']))
        elif input_dim(ck['actor']) > self.dim:
            raise ValueError(f'{path}: {input_dim(ck["actor"])}-input checkpoint cannot initialise a {self.dim}-input run')
        # narrower checkpoint initialising a new run: zero columns for the entries it never read
        self.actor.load_state_dict(widen_state(ck['actor'], 'mu.', self.dim))
        self.critic.load_state_dict(widen_state(ck['critic'], dim=self.dim))
        self.norm.load(widen_norm(ck['norm'], self.dim))
        if not weights_only:
            self.opt.load_state_dict(ck['opt'])
            self.update_index, self.pool, self.env_steps = ck['update'], ck['pool'], ck['env_steps']

    def update(self, trajs, bc_beta=0.):
        a = self.args
        norm = self.norm.state()
        obs = np.concatenate([t['obs'] for t in trajs])[:, :self.dim]
        BC = TEACH = None
        if self.teacher is not None and bc_beta > 0.:
            flag = np.concatenate([t['bc'] for t in trajs]) > 0
            if flag.any():
                idx = np.flatnonzero(flag)
                TEACH = torch.zeros(len(obs), ACT_DIM)
                with torch.no_grad():
                    TEACH[idx] = self.teacher.actor.mu(torch.from_numpy(
                        normalize(obs[idx][:, :self.teacher.dim], self.teacher.norm)))
                BC = torch.from_numpy(flag.astype(np.float32))
        last = np.stack([t['last_obs'] for t in trajs])[:, :self.dim]
        with torch.no_grad():
            values = self.critic(torch.from_numpy(normalize(obs, norm))).squeeze(-1).numpy()
            last_v = self.critic(torch.from_numpy(normalize(last, norm))).squeeze(-1).numpy()
        advs, i = [], 0
        for j, t in enumerate(trajs):
            n = len(t['rew'])
            advs.append(gae(t['rew'], values[i:i+n], 0. if t['done'] else float(last_v[j]), a.lam))
            i += n
        adv = np.concatenate(advs).astype(np.float32)
        ret = adv+values
        O = torch.from_numpy(normalize(obs, norm))
        A = torch.from_numpy(np.concatenate([t['act'] for t in trajs]))
        L = torch.from_numpy(np.concatenate([t['logp'] for t in trajs]))
        ADV, RET = torch.from_numpy(adv), torch.from_numpy(ret.astype(np.float32))
        n, logs = len(O), defaultdict(list)
        for epoch in range(a.epochs):
            perm = torch.randperm(n)
            kls = []
            # Even split: a 1-sample tail minibatch made ADV.std() NaN, and the
            # NaN went through clip_grad_norm_ into the weights (v2 s0/s1 crash).
            for idx in torch.tensor_split(perm, max(1, round(n/a.minibatch))):
                dist = self.actor.dist(O[idx])
                logp = dist.log_prob(A[idx]).sum(-1)
                ratio = (logp-L[idx]).exp()
                adv_mb = (ADV[idx]-ADV[idx].mean())/(ADV[idx].std()+1e-8)
                pg = -torch.min(ratio*adv_mb, ratio.clamp(1-a.clip, 1+a.clip)*adv_mb).mean()
                v = self.critic(O[idx]).squeeze(-1)
                vloss = .5*((v-RET[idx])**2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg+a.vf_coef*vloss-a.ent_coef*ent
                if BC is not None:      # mean over the whole minibatch: scales with the practice share
                    bc = (((dist.loc-TEACH[idx])**2).sum(-1)*BC[idx]).mean()
                    loss = loss+bc_beta*bc
                    logs['bc'].append(bc.item())
                self.opt.zero_grad()
                if not torch.isfinite(loss):
                    logs['nonfinite_skips'].append(1.)
                    continue
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], .5)
                if not torch.isfinite(gnorm):
                    self.opt.zero_grad()
                    logs['nonfinite_skips'].append(1.)
                    continue
                self.opt.step()
                if a.min_log_std is not None:
                    with torch.no_grad():
                        self.actor.log_std.clamp_(min=a.min_log_std)
                with torch.no_grad():
                    kl = ((ratio-1)-(logp-L[idx])).mean().item()
                kls.append(kl)
                logs['pg'].append(pg.item()); logs['v'].append(vloss.item()); logs['ent'].append(ent.item())
                logs['clipfrac'].append(((ratio-1).abs() > a.clip).float().mean().item())
            logs['kl'].append(float(np.mean(kls)))
            if np.mean(kls) > a.target_kl:
                break
        self.norm.update(obs)
        var_ret = ret.var()
        ev = float(1-np.var(ret-values)/var_ret) if var_ret > 0 else float('nan')
        out = {k: float(np.mean(v)) for k, v in logs.items()}
        out['nonfinite_skips'] = len(logs['nonfinite_skips'])
        out.update(epochs=epoch+1, explained_var=ev, samples=n,
                   std=float(self.actor.log_std.detach().clamp(-3, .5).exp().mean()))
        return out


def _defence(rows, key):
    return {g: {'n': len(sub), 'defended': sum(r['status'] in ('timeout', 'foul_win') for r in sub),
                'hit_loss': sum(r['status'] == 'hit_loss' for r in sub),
                'invalid': sum(r['status'] == 'invalid' for r in sub),
                'weapon_contact': sum(bool(r.get('weapon_contact')) for r in sub)}
            for g in sorted({str(key(s)) for s in rows})
            for sub in [[s for s in rows if str(key(s)) == g]]}


def summarize(stats):
    # 'defence': frozen-attacker drills only ('drill'); the current weights attacking
    # itself ('drill_latest') is reported apart: a weak self-attack is no defence test.
    drills = [s for s in stats if s.get('opponent') == 'drill']
    full = [s for s in drills if s.get('att_speed', 1.) >= 1.]
    defence = _defence(drills, lambda s: s['goal'])
    extra = {'defence_full_speed': _defence(full, lambda s: s['goal']),
             'defence_by_attacker': _defence(full, lambda s: s.get('attacker')),
             'defence_self': _defence([s for s in stats if s.get('opponent') == 'drill_latest'], lambda s: s['goal']),
             # how close the defender's blade got to the interception point (frozen drills, valid games)
             'drill_mean_min_gap_m': float(np.mean(g)) if (g := [s['min_gap'] for s in drills
                                                                  if s.get('min_gap') is not None]) else None}
    by_opp = defaultdict(Counter)
    for s in stats:
        by_opp[s['opponent']][s['status']] += 1
    stopped = ('invalid', 'safety_stop')
    faults = Counter(f for s in stats if s['status'] in stopped for f in s['fault'])
    void_goal = Counter(str(s.get('goal')) for s in stats if s['status'] in stopped)
    # match games by opponent kind: points per 30 s of play for / against the learner
    extra['match'] = {kind: {'n': len(sub), **{k: sum(r['status'] == k for r in sub) for k in
                                              ('match_win', 'match_draw', 'match_loss', 'safety_stop', 'invalid')},
                             'play_s': secs, **{k: sum(r['match'][k] for r in sub) for k in sub[0]['match']},
                             'points_for_per_30s': 30*sum(r['match']['score_for'] for r in sub)/max(secs, 1e-9),
                             'points_against_per_30s': 30*sum(r['match']['score_against'] for r in sub)/max(secs, 1e-9)}
                      for kind in sorted({s['opponent'] for s in stats if s.get('match')})
                      for sub in [[s for s in stats if s.get('match') and s['opponent'] == kind]]
                      for secs in [sum(r['tick'] for r in sub)/1000]}
    n_all = len(stats)
    practice = {g: {'n': len(sub), **{k: sum(r['status'] == k for r in sub)
                                      for k in ('hit_win', 'timeout', 'foul_loss', 'invalid')},
                    'min_clear_sum_m': float(sum(r.get('min_clear', 0.) for r in sub if r['status'] != 'invalid'))}
                for g in sorted({str(s['goal']) for s in stats if s.get('opponent') == 'practice'})
                for sub in [[s for s in stats if s.get('opponent') == 'practice' and str(s['goal']) == g]]}
    extra['practice'] = practice
    # attack statistics below: duel games only (no drills, no static-guard practice)
    stats = [s for s in stats if not s.get('drill') and s.get('opponent') != 'practice']
    valid = [s for s in stats if s['status'] not in stopped]
    return {'defence': defence, **extra, 'episodes': n_all, 'invalid': sum(c['invalid'] for c in by_opp.values()),
            'safety_stop': sum(c['safety_stop'] for c in by_opp.values()),
            'faults': dict(faults),
            'invalid_by_goal': dict(void_goal),
            'outcomes': {k: dict(v) for k, v in by_opp.items()},
            'mean_episode_s': float(np.mean([s['tick'] for s in valid]))/1000 if valid else None,
            'mean_shaped_return': float(np.mean([s['shaped_return'] for s in valid])) if valid else None,
            'mean_min_clearance_m': float(np.mean([s['min_clear'] for s in valid])) if valid else None,
            'hit_rate': float(np.mean([s['status'] == 'hit_win' for s in valid])) if valid else None,
            'by_goal': {str(g): {'n': len(rows), 'hit_rate': float(np.mean([r['status'] == 'hit_win' for r in rows])),
                                 'foul_loss': float(np.mean([r['status'] == 'foul_loss' for r in rows])),
                                 'min_clear_m': float(np.mean([r['min_clear'] for r in rows]))}
                        for g in sorted({str(s.get('goal')) for s in valid})
                        for rows in [[s for s in valid if str(s.get('goal')) == g]]}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--run', required=True, help='run directory (resumed if it has latest.pt)')
    p.add_argument('--init', help='checkpoint to initialise weights from (new run only)')
    p.add_argument('--scene', default=str(Path(__file__).resolve().parents[1]/'outputs/a2_scene'))
    p.add_argument('--workers', type=int, default=max(1, len(os.sched_getaffinity(0))-3))
    p.add_argument('--updates', type=int, default=100000)
    p.add_argument('--hours', type=float, default=1e9, help='stop cleanly after this wall time')
    p.add_argument('--min-steps', type=int, default=600, help='learner steps per worker per update')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--lam', type=float, default=.98)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatch', type=int, default=4096)
    p.add_argument('--vf-coef', type=float, default=.5)
    p.add_argument('--ent-coef', type=float, default=0.)
    p.add_argument('--target-kl', type=float, default=.03)
    p.add_argument('--snapshot-every', type=int, default=10)
    p.add_argument('--pool-size', type=int, default=30, help='most recent snapshots used as pool opponents')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--void-reward', type=float, default=None,
                   help='training-only score for a voided game (default: drop its data)')
    p.add_argument('--void-reward-per-s', type=float, default=0.,
                   help="with --void-reward, --env a1release: a stopped bout costs this many more points per second "
                        "of the bout that was not played (training only)")
    p.add_argument('--init-log-std', type=float, default=None,
                   help='with --init: reset the policy log_std (re-open exploration)')
    p.add_argument('--free-goal-prob', type=float, default=None, help='override the stage free-goal probability')
    p.add_argument('--opponents', default=None,
                   help='override opponent mix, e.g. latest=.3,pool=.2,league=.4,static=.1')
    p.add_argument('--league', nargs='*', default=[],
                   help='snapshot globs (one group each, re-globbed every update), e.g. other runs\' pools')
    p.add_argument('--league-names', action='store_true',
                   help="log every league opponent on its own line ('league:<file stem>'): for a fixed opponent set")
    p.add_argument('--league-redirect', nargs=2, default=None, metavar=('NAME_PART', 'SECONDS'),
                   help='league snapshots whose file name contains NAME_PART play as class Redirect: a strike '
                        'policy told a new target region every SECONDS')
    p.add_argument('--min-log-std', type=float, default=None, help='floor on the policy log_std (exploration)')
    p.add_argument('--goal-bag', default=','.join(REGIONS),
                   help='targeted-goal sampling bag, e.g. left,right,upper,upper')
    p.add_argument('--practice-bag', default=','.join(REGIONS),
                   help="goal sampling bag of 'practice' games, e.g. right,right,right,upper,upper,left")
    p.add_argument('--practice-s', type=float, default=10., help="'practice' game length (s), as stage 'strike'")
    p.add_argument('--practice-shaping', type=float, default=0.,
                   help="training-only distance shaping k per metre in 'practice' games (stage 'strike' uses .8)")
    p.add_argument('--practice-shaping-anneal', default='0,0', help='updates a0,a1 over which it fades to 0')
    p.add_argument('--practice-teacher', help="frozen earlier A2 snapshot imitated on 'practice' steps (see OPPONENT_KINDS)")
    p.add_argument('--practice-bc', type=float, default=0., help='weight of the practice-teacher loss')
    p.add_argument('--practice-bc-anneal', default='0,0', help='updates a0,a1 over which it fades to 0')
    p.add_argument('--attackers', nargs='*', default=[],
                   help="frozen attacker snapshot globs for 'drill' games (one group each, re-globbed every update)")
    p.add_argument('--drill-s', type=float, default=8., help='defence drill length (s)')
    p.add_argument('--reactive-attackers', action='store_true',
                   help="drill attackers see the defender (default: Blind, they see the common guard)")
    p.add_argument('--defend-shaping', type=float, default=0.,
                   help='training-only defence shaping k_def per metre of the attacker clearance to the goal')
    p.add_argument('--defend-shaping-anneal', default='0,0', help='updates a0,a1 over which k_def (and k_int) fade to 0')
    p.add_argument('--intercept-shaping', type=float, default=0.,
                   help='training-only drill shaping k_int per metre of the defender blade gap to the interception '
                        'point between the goal and the attacker blade (exploration aid; fades with k_def)')
    p.add_argument('--drill-speed', default='1,1,0,0',
                   help='training curriculum lo0,lo1,u0,u1: a drill attacker runs at speed U(lo,1) '
                        '(25%% of drills at 1); lo goes linearly from lo0 to lo1 over updates u0..u1')
    p.add_argument('--void-blame', action='store_true',
                   help='with --void-reward: a joint-limit fault scores only the robot it names')
    p.add_argument('--void-blame-contact', action='store_true',
                   help="with --void-blame and --env a1release: a stop for a too-deep contact (the release names no robot) "
                        "scores only the robot whose blade or arm went into the floor or into its own body; a contact "
                        "between the two robots still scores both")
    p.add_argument('--a2-governor', action='store_true',
                   help="--env a1release: the A2 player is the policy plus A2's own reference limiter (sim/a2_a1env.py)")
    p.add_argument('--a2-margins-deg', nargs='*', default=[], metavar='J=DEG',
                   help="with --a2-governor: joint J's reference stays DEG degrees inside its limit instead of A2's "
                        "own margin (1 deg on J1 and J5, 5 deg elsewhere), e.g. 5=5")
    p.add_argument('--contact', default='shared',
                   help="blade/guard contact: shared (scene default), c2 = solref (0.003, 1), a1c = (0.01, 1), or "
                        "'timeconst,dampratio'. Everything but shared is a candidate, NOT the shared rules")
    p.add_argument('--env', choices=['a2', 'a1release'], default='a2',
                   help="a2 = A2's own environment. a1release = every step is played inside the A1 side's released "
                        "environment with two continuous players (sim/a2_a1env.py): its command path, referee and "
                        "stop rules; stage 'match' only; --contact and --scene are not used")
    p.add_argument('--a1-release', default=str(Path(__file__).resolve().parents[1]/'outputs/a1_check/tree/releases/a1-entry-25869641'),
                   help='the A1 release folder for --env a1release (scene restored with its prepare-scene)')
    args = p.parse_args()
    contact = contact_solref(args.contact)
    d0, d1 = (int(x) for x in args.defend_shaping_anneal.split(','))
    sp = [float(x) for x in args.drill_speed.split(',')]
    if len(sp) != 4 or not 0. < min(sp[:2]) <= max(sp[:2]) <= 1.:
        raise SystemExit('--drill-speed lo0,lo1,u0,u1 with 0 < lo <= 1')
    stage = dict(STAGES[args.stage])
    if args.free_goal_prob is not None:
        stage['free_goal_prob'] = args.free_goal_prob
    if args.opponents:
        stage['opponents'] = {k: float(v) for k, v in (kv.split('=') for kv in args.opponents.split(','))}
        if set(stage['opponents'])-OPPONENT_KINDS:
            raise SystemExit(f'--opponents kinds: {sorted(OPPONENT_KINDS)}')
    goal_bag = args.goal_bag.split(',')
    practice_bag = args.practice_bag.split(',')
    if not goal_bag or not practice_bag or (set(goal_bag) | set(practice_bag))-set(REGIONS):
        raise SystemExit(f'--goal-bag / --practice-bag entries must be in {REGIONS}')
    p0, p1 = (int(x) for x in args.practice_shaping_anneal.split(','))
    b0, b1 = (int(x) for x in args.practice_bc_anneal.split(','))
    run = Path(args.run)
    (run/'pool').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    if stage.get('match') and args.void_blame and args.env != 'a1release':
        raise SystemExit("stage 'match': --void-blame would blame the robot whose joint limit is named in a stop")
    if (args.a2_governor or args.a2_margins_deg) and (args.env != 'a1release' or not args.a2_governor):
        raise SystemExit('--a2-governor belongs to --env a1release, --a2-margins-deg to --a2-governor')
    governor = {'margins_deg': {int(j): float(deg) for j, deg in (x.split('=') for x in args.a2_margins_deg)}} \
        if args.a2_governor else None
    if args.void_reward_per_s and (args.void_reward is None or args.env != 'a1release' or args.void_reward_per_s < 0):
        raise SystemExit('--void-reward-per-s (>= 0) belongs to --void-reward with --env a1release')
    if args.void_blame_contact and not (args.void_blame and args.env == 'a1release'):
        raise SystemExit('--void-blame-contact belongs to --void-blame with --env a1release')
    if stage.get('match') and args.void_reward is not None:
        print("NOTE: --void-reward in stage 'match' is a training-only cost for a stopped bout"
              + (' on the robot the stop names (both if it names none).' if args.void_blame else ' on both sides.')
              + ' The A1 list of 2026-12-07 cuts and bootstraps a stop instead; this run departs from it.', flush=True)
    environment = None
    if args.env == 'a1release':
        if not stage.get('match') or stage['shaping'] or args.contact != 'shared' or \
                set(stage['opponents'])-{'latest', 'pool', 'league', 'static'}:
            raise SystemExit("--env a1release: stage 'match' with latest/pool/league/static opponents, no shaping, and "
                             "no --contact (the release has its own contact setting)")
        from .a2_a1env import identify
        environment = identify(args.a1_release)     # verifies the release's bytes and builds one environment
        environment['release_copied_from'] = os.environ.get('A2_A1_RELEASE_LOCAL')    # set by tools/a2_chain.sbatch
        print(f"A1 release environment: {environment['release_receipt'].get('release_id')}, MuJoCo "
              f"{environment['mujoco_version']}, live model {environment['live_model_digest'][:16]}, labels "
              f"{environment['release_labels']}", flush=True)
    learner = Learner(args, stage.get('obs_dim', FLAG_OBS_DIM))
    if (run/'latest.pt').exists():
        learner.load(run/'latest.pt')
        print(f'resumed {run} at update {learner.update_index}', flush=True)
    elif args.init:
        learner.load(args.init, weights_only=True)
        if args.init_log_std is not None:
            with torch.no_grad():
                learner.actor.log_std.fill_(args.init_log_std)
        print(f'initialised from {args.init} (log_std reset: {args.init_log_std})', flush=True)
    if args.practice_teacher:
        snap = torch.load(args.practice_teacher, weights_only=False)
        learner.teacher = Policy(snap['actor'], snap['norm'])
    physics = contact_label(contact) if environment is None else 'A1 release environment (its own contact setting)'
    (run/'config.json').write_text(json.dumps({
        'args': vars(args), 'stage': stage, 'gamma_per_decision': GAMMA, 'obs_dim': learner.dim, 'physics': physics,
        **({'environment': environment,
            'environment_note': "every step is played inside the A1 release's kind=\"a2\" environment (two continuous "
                                "players, the release's command path, referee and stop rules). The release labels this "
                                "environment a candidate that is not admitted to training or to formal comparison; "
                                "this run is an A2-side experiment."} if environment else {}),
        **({'match_rule_version': MATCH_RULE_VERSION if environment is None else
            environment['release_labels'].get('timed_scoring_version'),
            'reward': 'own new points - opponent new points per 20 ms step',
            'stopped_bout': 'safety stop: cut at the last completed decision and bootstrapped with the critic; numerical or evidence fault: bout discarded' if args.void_reward is None
            else f'TRAINING-ONLY score {args.void_reward} for both sides (departs from the A1 list)' if not args.void_blame
            else f'TRAINING-ONLY score {args.void_reward}'
                 + (f' and {-args.void_reward_per_s} per second of the bout not played' if args.void_reward_per_s else '')
                 + ' at a safety stop for the robot the stop names (both if it names '
                 'none); a recorded robot that is not named is cut and bootstrapped; a discarded bout stays discarded '
                 '(departs from the A1 list)',
            **({'a2_player': 'policy + A2 reference limiter (sim.a2_env.govern: tracking leash, interior joint margins '
                             f"of A2Config with {governor['margins_deg']} deg replaced), applied before the action is sent"
                             if governor else 'policy, actions sent as they are'} if environment else {})}
           if stage.get('match') else {})}, indent=1))
    ctx = mp.get_context('spawn')   # no fork after torch/OpenMP init
    pipes, procs = [], []
    wcfg = {'scene': args.scene, 'episode_s': stage['episode_s'], 'seed': args.seed+1000*learner.update_index,
            'contact': contact, 'env': args.env, 'release': args.a1_release, 'governor': governor}
    for rank in range(args.workers):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(rank, wcfg, child), daemon=True)
        proc.start()
        pipes.append(parent)
        procs.append(proc)
    start, log = time.time(), open(run/'log.jsonl', 'a')
    try:
        while learner.update_index < args.updates and (time.time()-start)/3600 < args.hours:
            t0 = time.time()
            u = learner.update_index
            a0, a1 = stage['shaping_anneal']
            shaping = stage['shaping']*(1. if a1 <= a0 else float(np.clip(1-(u-a0)/(a1-a0), 0, 1)))
            msg = {'actor': {k: v.clone() for k, v in learner.actor.state_dict().items()},
                   'norm': learner.norm.state(), 'opponents': stage['opponents'],
                   'pool': learner.pool[-args.pool_size:],
                   'free_goal_prob': stage['free_goal_prob'], 'shaping': shaping, 'min_steps': args.min_steps,
                   'match': stage.get('match', False),
                   'void_reward': args.void_reward, 'void_reward_per_s': args.void_reward_per_s, 'goal_bag': goal_bag,
                   'league': [sorted(glob.glob(g)) for g in args.league],
                   'league_names': args.league_names, 'redirect': args.league_redirect,
                   'attackers': [sorted(glob.glob(g)) for g in args.attackers], 'drill_s': args.drill_s,
                   'blind_attackers': not args.reactive_attackers, 'void_blame': args.void_blame,
                   'void_blame_contact': args.void_blame_contact,
                   'drill_speed_lo': sp[0]+(sp[1]-sp[0])*(1. if sp[3] <= sp[2] else
                                                         float(np.clip((u-sp[2])/(sp[3]-sp[2]), 0, 1))),
                   'defend_shaping': args.defend_shaping*(fade := 1. if d1 <= d0 else
                                                          float(np.clip(1-(u-d0)/(d1-d0), 0, 1))),
                   'intercept_shaping': args.intercept_shaping*fade,
                   'practice_bag': practice_bag, 'practice_s': args.practice_s,
                   'practice_shaping': args.practice_shaping*(1. if p1 <= p0 else
                                                              float(np.clip(1-(u-p0)/(p1-p0), 0, 1)))}
            for pipe in pipes:
                pipe.send(msg)
            results = [pipe.recv() for pipe in pipes]
            trajs = [t for r in results for t in r['trajs']]
            stats = [s for r in results for s in r['stats']]
            t1 = time.time()
            bc_beta = args.practice_bc*(1. if b1 <= b0 else float(np.clip(1-(u-b0)/(b1-b0), 0, 1)))
            info = learner.update(trajs, bc_beta)
            learner.update_index += 1
            learner.env_steps += sum(len(t['rew']) for t in trajs)
            if learner.update_index % args.snapshot_every == 0:
                path = run/'pool'/f'u{learner.update_index:05d}.pt'
                # atomic: other runs may read this pool as league opponents
                torch.save({'actor': learner.actor.state_dict(), 'norm': learner.norm.state(),
                            'update': learner.update_index}, path.with_suffix('.tmp'))
                os.replace(path.with_suffix('.tmp'), path)
                learner.pool.append(str(path))
                learner.save(run/'latest.tmp')
                os.replace(run/'latest.tmp', run/'latest.pt')
            row = {'update': learner.update_index, 'env_steps': learner.env_steps, 'shaping': shaping,
                   'defend_shaping': msg['defend_shaping'], 'intercept_shaping': msg['intercept_shaping'],
                   'drill_speed_lo': msg['drill_speed_lo'], 'practice_shaping': msg['practice_shaping'],
                   'practice_bc': bc_beta,
                   'collect_s': t1-t0, 'learn_s': time.time()-t1,
                   'sps': info['samples']/(t1-t0), 'wall_h': (time.time()-start)/3600, **info, **summarize(stats)}
            log.write(json.dumps(row)+'\n')
            log.flush()
            print(json.dumps({k: row[k] for k in ('update', 'env_steps', 'sps', 'std', 'kl', 'explained_var',
                                                   'invalid', 'safety_stop', 'outcomes', 'mean_episode_s', 'hit_rate',
                                                   'mean_min_clearance_m', 'defence', 'practice', 'match')}),
                  flush=True)
    finally:
        if learner.finite():          # never overwrite the last good state with NaN weights
            learner.save(run/'latest.tmp')
            os.replace(run/'latest.tmp', run/'latest.pt')
        if learner.update_index >= args.updates:
            (run/'finished').write_text(str(learner.update_index))
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in procs:
            proc.join(timeout=5)


if __name__ == '__main__':
    main()
