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

from .a2_env import A2Config, A2Duel, OBS_DIM, OTHER, SLOTS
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
}


def mlp(out, hidden=256):
    return nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = mlp(ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -.5))
        nn.init.orthogonal_(self.mu[-1].weight, .01)
        nn.init.zeros_(self.mu[-1].bias)

    def dist(self, obs):
        std = self.log_std.clamp(-3., .5).exp()
        return torch.distributions.Normal(self.mu(obs), std)


class ObsNorm:
    def __init__(self):
        self.mean, self.var, self.count = np.zeros(OBS_DIM), np.ones(OBS_DIM), 1e-4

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
        self.actor = Actor()
        self.actor.load_state_dict(actor_state)
        self.actor.eval()
        self.norm = norm

    @torch.no_grad()
    def act(self, obs, rng, deterministic=False):
        dist = self.actor.dist(torch.from_numpy(normalize(obs, self.norm))[None])
        mu, std = dist.loc[0].numpy(), dist.scale[0].numpy()
        u = mu if deterministic else mu+std*rng.standard_normal(ACT_DIM)
        logp = float(dist.log_prob(torch.as_tensor(u, dtype=torch.float32)[None]).sum())
        return u.astype(np.float32), logp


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
    if status == 'target_win':
        return 'hit_win' if info['winner'] == slot else 'hit_loss'
    if status == 'foul_win':
        return 'foul_win' if info['winner'] == slot else 'foul_loss'
    return status


class Fragment:
    """One slot's on-policy steps inside one rollout segment."""
    def __init__(self):
        self.b = defaultdict(list)

    def add(self, obs, act, logp, rew, game):
        for k, v in (('obs', obs), ('act', act), ('logp', logp), ('rew', rew), ('game', game)):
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
        self.env = A2Duel(cfg['scene'], A2Config(episode_s=cfg['episode_s']))
        self.rngs = {s: np.random.default_rng([cfg['seed'], rank, i]) for i, s in enumerate(SLOTS)}
        self.choice = np.random.default_rng([cfg['seed'], rank, 99])
        self.goals, self.cache, self.index, self.ep = [], OrderedDict(), rank, None

    def start(self, msg, learner):
        slot = SLOTS[self.index % 2]
        self.index += 1
        kinds, probs = zip(*msg['opponents'].items())
        kind = kinds[self.choice.choice(len(kinds), p=np.asarray(probs)/sum(probs))]
        if kind == 'pool' and not msg['pool']:
            kind = 'latest'
        if kind == 'league' and not any(msg.get('league', [])):
            kind = 'pool' if msg['pool'] else 'latest'
        if kind in ('pool', 'league'):
            if kind == 'pool':
                path = msg['pool'][self.choice.integers(len(msg['pool']))]
            else:      # pick a league group (one other run/stage) uniformly, then a snapshot in it
                groups = [g for g in msg['league'] if g]
                group = groups[self.choice.integers(len(groups))]
                path = group[self.choice.integers(len(group))]
            try:
                opponent = self._snapshot(path)
            except Exception:                       # unreadable snapshot: use the frozen latest
                kind, opponent = 'latest', Policy(msg['actor'], msg['norm'])
        elif kind == 'latest':
            opponent = Policy(msg['actor'], msg['norm'])     # frozen copy for this episode
        else:
            opponent = None
        if self.choice.random() < msg['free_goal_prob']:
            goal = None
        else:
            if not self.goals:
                self.goals = list(self.choice.permutation(msg['goal_bag']))
            goal = self.goals.pop()
        obs = self.env.reset(goal)
        record = [slot, OTHER[slot]] if kind == 'latest' else [slot]
        self.ep = {'slot': slot, 'opp': opponent, 'label': kind, 'goal': goal, 'obs': obs, 'record': record,
                   'frag': {s: Fragment() for s in record}, 'shaped': 0., 'min_clear': self.env.attack_clearance(slot),
                   'phi': {s: -msg['shaping']*self.env.attack_clearance(s) for s in SLOTS}}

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
            if info['status'] == 'invalid':
                # Void episode: no game outcome (the referee result stays "invalid").
                # Default: its current fragments are dropped. With ``void_reward``
                # set, training scores the void like a double foul for every
                # recorded side, so exploration learns to stay inside the
                # simulator's valid envelope instead of never seeing these games.
                stats.append({'status': 'invalid', 'fault': info['fault'], 'opponent': ep['label'],
                              'goal': ep['goal'], 'tick': info['tick']})
                if msg.get('void_reward') is not None:
                    r = float(msg['void_reward'])
                    for s, f in ep['frag'].items():
                        f.add(ep['obs'][s], actions[s], logps[s], r, r)
                        out.append(f.close(True, ep['obs'][s]))
                    steps += 1
                self.ep = None
                continue
            for s in SLOTS:
                phi_next = -k*self.env.attack_clearance(s)
                shaped = GAMMA*phi_next-ep['phi'][s]
                ep['phi'][s] = phi_next
                if s == slot:
                    ep['shaped'] += shaped
                    ep['min_clear'] = min(ep['min_clear'], self.env.attack_clearance(s))
                if s in ep['frag']:
                    ep['frag'][s].add(ep['obs'][s], actions[s], logps[s], rewards[s]+shaped, rewards[s])
            steps += 1
            ep['obs'] = nxt
            if done:
                out += [f.close(True, nxt[s]) for s, f in ep['frag'].items()]
                stats.append({'status': outcome(info, slot), 'opponent': ep['label'], 'goal': ep['goal'],
                              'slot': slot, 'tick': info['tick'], 'shaped_return': ep['shaped'],
                              'min_clear': ep['min_clear'],
                              'fouls': info.get('fouls')})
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
    def __init__(self, args):
        self.args = args
        self.actor, self.critic = Actor(), mlp(1)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=args.lr, eps=1e-5)
        self.norm, self.update_index, self.pool, self.env_steps = ObsNorm(), 0, [], 0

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
        self.actor.load_state_dict(ck['actor'])
        self.critic.load_state_dict(ck['critic'])
        self.norm.load(ck['norm'])
        if not weights_only:
            self.opt.load_state_dict(ck['opt'])
            self.update_index, self.pool, self.env_steps = ck['update'], ck['pool'], ck['env_steps']

    def update(self, trajs):
        a = self.args
        norm = self.norm.state()
        obs = np.concatenate([t['obs'] for t in trajs])
        last = np.stack([t['last_obs'] for t in trajs])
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


def summarize(stats):
    valid = [s for s in stats if s['status'] != 'invalid']
    by_opp = defaultdict(Counter)
    for s in stats:
        by_opp[s['opponent']][s['status']] += 1
    faults = Counter(f for s in stats if s['status'] == 'invalid' for f in s['fault'])
    void_goal = Counter(str(s.get('goal')) for s in stats if s['status'] == 'invalid')
    return {'episodes': len(stats), 'invalid': len(stats)-len(valid), 'faults': dict(faults),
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
    p.add_argument('--init-log-std', type=float, default=None,
                   help='with --init: reset the policy log_std (re-open exploration)')
    p.add_argument('--free-goal-prob', type=float, default=None, help='override the stage free-goal probability')
    p.add_argument('--opponents', default=None,
                   help='override opponent mix, e.g. latest=.3,pool=.2,league=.4,static=.1')
    p.add_argument('--league', nargs='*', default=[],
                   help='snapshot globs (one group each, re-globbed every update), e.g. other runs\' pools')
    p.add_argument('--min-log-std', type=float, default=None, help='floor on the policy log_std (exploration)')
    p.add_argument('--goal-bag', default=','.join(REGIONS),
                   help='targeted-goal sampling bag, e.g. left,right,upper,upper')
    args = p.parse_args()
    stage = dict(STAGES[args.stage])
    if args.free_goal_prob is not None:
        stage['free_goal_prob'] = args.free_goal_prob
    if args.opponents:
        stage['opponents'] = {k: float(v) for k, v in (kv.split('=') for kv in args.opponents.split(','))}
        if set(stage['opponents'])-{'latest', 'pool', 'league', 'static'}:
            raise SystemExit('--opponents kinds: latest, pool, league, static')
    goal_bag = args.goal_bag.split(',')
    if not goal_bag or set(goal_bag)-set(REGIONS):
        raise SystemExit(f'--goal-bag entries must be in {REGIONS}')
    run = Path(args.run)
    (run/'pool').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    learner = Learner(args)
    if (run/'latest.pt').exists():
        learner.load(run/'latest.pt')
        print(f'resumed {run} at update {learner.update_index}', flush=True)
    elif args.init:
        learner.load(args.init, weights_only=True)
        if args.init_log_std is not None:
            with torch.no_grad():
                learner.actor.log_std.fill_(args.init_log_std)
        print(f'initialised from {args.init} (log_std reset: {args.init_log_std})', flush=True)
    (run/'config.json').write_text(json.dumps({'args': vars(args), 'stage': stage, 'gamma_per_decision': GAMMA,
                                               'obs_dim': OBS_DIM}, indent=1))
    ctx = mp.get_context('spawn')   # no fork after torch/OpenMP init
    pipes, procs = [], []
    wcfg = {'scene': args.scene, 'episode_s': stage['episode_s'], 'seed': args.seed+1000*learner.update_index}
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
                   'void_reward': args.void_reward, 'goal_bag': goal_bag,
                   'league': [sorted(glob.glob(g)) for g in args.league]}
            for pipe in pipes:
                pipe.send(msg)
            results = [pipe.recv() for pipe in pipes]
            trajs = [t for r in results for t in r['trajs']]
            stats = [s for r in results for s in r['stats']]
            t1 = time.time()
            info = learner.update(trajs)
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
                   'collect_s': t1-t0, 'learn_s': time.time()-t1,
                   'sps': info['samples']/(t1-t0), 'wall_h': (time.time()-start)/3600, **info, **summarize(stats)}
            log.write(json.dumps(row)+'\n')
            log.flush()
            print(json.dumps({k: row[k] for k in ('update', 'env_steps', 'sps', 'std', 'kl', 'explained_var',
                                                   'invalid', 'outcomes', 'mean_episode_s', 'hit_rate',
                                                   'mean_min_clearance_m')}),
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
