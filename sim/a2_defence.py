"""A2 defence test: can a defender stop a real, targeted attack?

Defence drill (``A2Duel.reset(goal, defender=slot)``): a frozen attacker policy
attacks the public ``goal`` region; only its entries count, the defender
cannot score. Fouls, faults and timeout are the normal referee. Per game, from
the defender's view:
  defended  valid game, no attacker entry for the whole window (timeout), or the
            attacker fouled (foul_win, reported separately);
  hit_loss  the attack entered the goal region;
  invalid   voided (fault named), never counted as defended.
Weapon contact (blade/guard vs blade/guard) is recorded so a block can be told
apart from an attacker that simply missed.

Defenders: ``static`` (the common guard, zero action: the negative control that
shows each attack is a real threat), ``scripted`` (feasibility probe below, not
a policy) or checkpoint paths. Attackers sample actions as in training
(perturbed attacks); defenders use the mean action unless --stochastic.
Gate (plan2 G3 proposal): >= 16/20 defended per region and slot, faults listed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from .a2_env import CONTACT_C2, A2Config, A2Duel, OTHER, SLOTS
from .a2_train import Blind, Policy, outcome
from .triangle_task import REGIONS

_ENV = {}
A1_REGION = {'cut_down_left_to_right': 'left', 'cut_up_right_to_left': 'left', 'cut_down_right_to_left': 'right',
             'cut_up_left_to_right': 'right', 'cut_down_center': 'upper', 'thrust_center': 'right'}


def _closest_on_segments(p, starts, ends):
    d = ends-starts
    t = np.clip(np.sum((p-starts)*d, 1)/np.maximum(np.sum(d*d, 1), 1e-12), 0., 1.)
    q = starts+t[:, None]*d
    i = int(np.argmin(np.linalg.norm(q-p, axis=1)))
    return q[i]


class ScriptedBlock:
    """Feasibility probe, not a policy: put the own blade across the attack line.

    Each 20 ms: the threatened own region C (the public goal), the attacker blade
    point Q closest to C, and an interception point P = C + s*(Q-C)/|Q-C|. The own
    blade point at ``frac`` of grip->tip is driven to P and the blade axis toward
    the direction perpendicular to both the attack line and the attacker blade
    (damped least squares through the same governor). No A1 data is used.
    """
    def __init__(self, env, slot, standoff=.25, frac=.55, w_rot=.3):
        self.env, self.slot, self.standoff, self.frac, self.w_rot = env, slot, standoff, frac, w_rot
        self.jp, self.jr = np.zeros((3, env.scene.model.nv)), np.zeros((3, env.scene.model.nv))

    def act(self, obs, rng, deterministic=False):
        env, s = self.env, self.slot
        o = OTHER[s]
        m, d, ag = env.scene.model, env.scene.data, env.scene.agents[s]
        r = REGIONS.index(env.goal) if env.goal is not None else int(np.argmin(env.scorer.clearance[o]))
        C = env.region_centers[o][r]                       # my region, attacked by o
        S, E = env._blades()[o]
        Q = _closest_on_segments(C, S, E)
        u = Q-C
        dist = np.linalg.norm(u)
        u = u/max(dist, 1e-9)
        P = C+min(self.standoff, .8*dist)*u
        grip, tip = d.site_xpos[ag['sites']['shinai_grip']], d.site_xpos[ag['sites']['shinai_tip']]
        X = grip+self.frac*(tip-grip)
        body = int(m.site_bodyid[ag['sites']['shinai_tip']])
        mujoco.mj_jac(m, d, self.jp, self.jr, X, body)
        dof = ag['dof_ids']
        b = (tip-grip)/np.linalg.norm(tip-grip)
        a_dir = (E[-1]-S[0])/np.linalg.norm(E[-1]-S[0])
        want = np.cross(u, a_dir)
        if np.linalg.norm(want) < 1e-6:
            want = np.cross(u, [0., 0., 1.])
        want /= np.linalg.norm(want)
        if want@b < 0:
            want = -want
        J = np.vstack([self.jp[:, dof], self.w_rot*self.jr[:, dof]])
        err = np.concatenate([P-X, self.w_rot*np.cross(b, want)])
        pinv = J.T@np.linalg.inv(J@J.T+1e-3*np.eye(6))
        q = d.qpos[ag['qpos_ids']]
        # secondary task in the null space: stay near the common guard posture
        dq = pinv@err+(np.eye(7)-pinv@J)@(.5*(env.guard-q))
        # joint-limit avoidance: slow any joint that runs within 10 deg of the governor interior
        room = np.where(dq > 0, env.interior[1]-q, q-env.interior[0])
        dq *= np.clip(room/np.deg2rad(10.), 0., 1.)
        step = env.cfg.max_reference_speed_rad_s*.02
        return np.clip(3.*dq/step, -1, 1).astype(np.float32), 0.


def _env(cfg):
    key = (cfg['scene'], cfg['episode_s'], cfg['contact'])
    if key not in _ENV:
        _ENV[key] = A2Duel(cfg['scene'], A2Config(episode_s=cfg['episode_s'],
                                                  blade_contact_solref=CONTACT_C2 if cfg['contact'] == 'c2' else None))
    return _ENV[key]


def _load(path, cache={}):
    if path not in cache:
        snap = torch.load(path, weights_only=False)
        cache[path] = Policy(snap['actor'], snap['norm'])
    return cache[path]


def a1_attack(env, name):
    """Held-out scripted threat: an A1 library attack (from the common guard) replayed
    through the A2 command governor by ``a2_eval.ReplayTracker``. Open loop."""
    from .a2_eval import ReplayTracker
    from .motion_spline import C2JointSpline
    catalog = json.loads((Path(__file__).resolve().parents[1]/'assets/a1_pose_bank_v1/catalog.json').read_text())
    acts = catalog['actions']
    act = acts[name]
    chain = [] if act['start_guard'] == catalog['initial_guard'] else \
        [acts[f"{catalog['initial_guard']}_to_{act['start_guard']}"]]
    chain.append(act)
    return ReplayTracker(env, [C2JointSpline(np.asarray(c['knot_time_s']), np.asarray(c['knot_qpos'])) for c in chain])


class Delayed:
    def __init__(self, policy, steps):
        self.policy, self.steps = policy, steps

    def act(self, obs, rng, deterministic=False):
        if self.steps > 0:
            self.steps -= 1
            return np.zeros(7, np.float32), 0.
        return self.policy.act(obs, rng, deterministic)


def game(task):
    defender, attacker, slot, goal, seed, cfg = task
    torch.set_num_threads(1)
    env = _env(cfg)
    o = OTHER[slot]
    if not hasattr(env, 'guard_opponent_obs'):
        env.reset()
    if attacker.startswith('a1:'):
        env.replay_slot = o
        # timing perturbation: hold the guard for a seeded 0-0.5 s before the replay starts
        pol = {o: Delayed(a1_attack(env, attacker[3:]), int(np.random.default_rng(seed).integers(0, 26)))}
    else:
        pol = {o: Blind(_load(attacker), env.guard_opponent_obs) if cfg['blind'] else _load(attacker)}
    if defender == 'scripted':
        pol[slot] = ScriptedBlock(env, slot)
    elif defender != 'static':
        pol[slot] = _load(defender)
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    obs, done = env.reset(goal, defender=slot), False
    min_threat = env.threat_clearance(slot)
    while not done:
        acts = {o: pol[o].act(obs[o], rngs[o], False)[0]}
        acts[slot] = (np.zeros(7, np.float32) if slot not in pol else
                      pol[slot].act(obs[slot], rngs[slot], not cfg['stochastic'])[0])
        obs, _, done, info = env.step(acts)
        if info['status'] != 'invalid':
            min_threat = min(min_threat, env.threat_clearance(slot))
    status = info['status']
    result = 'invalid' if status == 'invalid' else outcome(info, slot)
    return {'defender': defender, 'attacker': attacker, 'slot': slot, 'goal': goal, 'seed': seed,
            'physics': env.physics_version, 'attacker_mode': 'blind' if cfg['blind'] else 'reactive', 'outcome': result, 'time_s': info['tick']/1000,
            'defended': result in ('timeout', 'foul_win'), 'weapon_contact_ticks': env.weapon_contact_ticks,
            'first_weapon_contact_s': (env.first_weapon_contact_tick or 0)/1000 or None,
            'min_threat_clearance_m': float(min_threat), 'fault': info.get('fault'), 'fouls': info.get('fouls'),
            'entries': info.get('entries', [])[:2]}


def table(rows, episodes):
    cells = defaultdict(Counter)
    for r in rows:
        key = (r['physics'], r['attacker_mode'], Path(r['defender']).stem, r['goal'], r['slot'])
        c = cells[key]
        c['n'] += 1
        c[r['outcome']] += 1
        c['defended'] += r['defended']
        c['contact'] += r['weapon_contact_ticks'] > 0
        c['defended_with_contact'] += r['defended'] and r['weapon_contact_ticks'] > 0
        if r['fault']:
            c['fault:'+r['fault'][0]] += 1
    out = {'|'.join(k): dict(v) for k, v in sorted(cells.items())}
    gate = {k: v['defended'] >= .8*v['n'] for k, v in out.items()}
    return out, gate


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--defenders', nargs='+', default=['static', 'scripted'], help="'static', 'scripted' or ckpt paths")
    p.add_argument('--attackers', nargs='+', required=True,
                   help="frozen attacker checkpoints, or 'a1:<attack>' (A1 library replay on its own region)")
    p.add_argument('--contact', nargs='+', choices=('shared', 'c2'), default=['shared', 'c2'])
    p.add_argument('--attacker-mode', nargs='+', choices=('blind', 'reactive'), default=['blind'],
                   help='blind = the attacker sees the common guard, not the defender (see a2_train.Blind)')
    p.add_argument('--scene', default=str(Path(__file__).resolve().parents[1]/'outputs/a2_scene'))
    p.add_argument('--episodes', type=int, default=20, help='per attacker, region and slot')
    p.add_argument('--episode-s', type=float, default=8.)
    p.add_argument('--goals', default=','.join(REGIONS))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--stochastic', action='store_true', help='defender samples actions too')
    p.add_argument('--seed', type=int, default=777)
    p.add_argument('--out')
    a = p.parse_args()
    tasks = []
    for contact, mode in [(c, m) for c in a.contact for m in a.attacker_mode]:
        cfg = {'scene': a.scene, 'episode_s': a.episode_s, 'contact': contact, 'stochastic': a.stochastic,
               'blind': mode == 'blind'}
        for defender in a.defenders:
            for attacker in a.attackers:
                if attacker.startswith('a1:') and mode == 'reactive':
                    continue                     # A1 replays are open loop: one mode only
                for slot in SLOTS:
                    for goal in a.goals.split(','):
                        if attacker.startswith('a1:') and goal != A1_REGION[attacker[3:]]:
                            continue
                        # identical attacker seeds for every defender: paired comparison
                        tasks += [(defender, attacker, slot, goal, a.seed+i, cfg) for i in range(a.episodes)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(game, tasks, chunksize=1)
    cells, gate = table(rows, a.episodes)
    summary = {'attackers': a.attackers, 'episodes_per_cell_per_attacker': a.episodes, 'episode_s': a.episode_s,
               'cells (physics|attacker_mode|defender|goal|defender_slot)': cells, 'gate_16_of_20': gate,
               'faults': dict(Counter(f for r in rows if r['fault'] for f in r['fault']))}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({'summary': summary, 'games': rows}, indent=1, default=str))


if __name__ == '__main__':
    main()
