"""Feasibility probe for A2 defence: can a HELD blade posture stop a blind attack?

In a defence drill the attacked region is public from t=0, so a defender may
move its blade across that region and hold it there. This probe asks whether
any such posture exists under the given physics: candidate postures are solved
offline by IK (own blade material at ``along`` metres from the grip placed
``d`` metres in front of the region centre, toward the attacker, blade axis at
angle ``theta`` in the plane facing the attacker). The defender then moves to
its posture through the normal A2 governor (2 rad/s, leash) and holds it. The
attacker is a frozen strike snapshot wrapped in ``Blind`` (it does not see the
defender). Unchanged referee: hits, fouls, faults and timeout as in a drill.

A pass here only shows that a block of this kind is physically possible; it is
not a policy, and no probe data is used in training.
Usage: python tools/a2_block_posture_probe.py --attackers ckpt... [--goals left,right,upper] [--out f.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.a2_env import CONTACT_C2, A2Config, A2Duel, OTHER, SLOTS  # noqa: E402
from sim.a2_train import Blind, Policy, outcome  # noqa: E402
from sim.triangle_task import REGIONS  # noqa: E402

SCENE = str(Path(__file__).resolve().parents[1]/'outputs/a2_scene')
_ENV, _POL = {}, {}


def env_for(contact, episode_s):
    key = (contact, episode_s)
    if key not in _ENV:
        _ENV[key] = A2Duel(SCENE, A2Config(episode_s=episode_s,
                                           blade_contact_solref=CONTACT_C2 if contact == 'c2' else None))
        _ENV[key].reset()
    return _ENV[key]


def solve_posture(env, slot, point, axis, along, margin=.08):
    """IK: own blade material at ``along`` m from the grip on ``point``, blade axis ~ +-``axis``."""
    m = env.scene.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.scene.data.qpos
    ag = env.scene.agents[slot]
    ids, gs, ts = ag['qpos_ids'], ag['sites']['shinai_grip'], ag['sites']['shinai_tip']
    lo, hi = env.interior[0]+margin, env.interior[1]-margin

    def fk(q):
        d.qpos[ids] = q
        mujoco.mj_kinematics(m, d)
        g, t = d.site_xpos[gs].copy(), d.site_xpos[ts].copy()
        b = (t-g)/np.linalg.norm(t-g)
        return g+along*b, b

    def res(q):
        x, b = fk(q)
        c = np.cross(b, axis)
        return np.concatenate([x-point, .3*c, .05*(q-env.guard)])

    best = None
    for start in (env.guard, np.clip(env.guard+np.r_[.5, 0, 0, 0, 0, 0, 0], lo, hi),
                  np.clip(env.guard-np.r_[.5, 0, 0, 0, 0, 0, 0], lo, hi)):
        sol = least_squares(res, np.clip(start, lo+1e-6, hi-1e-6), bounds=(lo, hi), max_nfev=400)
        x, b = fk(sol.x)
        err = (float(np.linalg.norm(x-point)), float(np.degrees(np.arcsin(min(1., np.linalg.norm(np.cross(b, axis)))))))
        if best is None or err[0]+.01*err[1] < best[1][0]+.01*best[1][1]:
            best = (sol.x, err)
    return best


class Hold:
    """Move the governor reference straight to ``q`` at full speed, then hold it."""
    def __init__(self, env, slot, q):
        self.env, self.slot, self.q = env, slot, np.asarray(q)

    def act(self, obs, rng, deterministic=False):
        step = self.env.cfg.max_reference_speed_rad_s*.02      # one 20 ms env step
        return np.clip((self.q-self.env.q_ref[self.slot])/step, -1., 1.).astype(np.float32), 0.


def game(task):
    cand, attacker, slot, goal, seed, contact, episode_s = task
    torch.set_num_threads(1)
    env = env_for(contact, episode_s)
    if attacker not in _POL:
        snap = torch.load(attacker, weights_only=False)
        _POL[attacker] = Policy(snap['actor'], snap['norm'])
    o = OTHER[slot]
    pol = {o: Blind(_POL[attacker], env.guard_opponent_obs),
           slot: Hold(env, slot, cand['q']) if cand['q'] is not None else None}
    rng = np.random.default_rng([seed, 1])
    obs, done = env.reset(goal, defender=slot), False
    while not done:
        acts = {o: pol[o].act(obs[o], rng, False)[0],
                slot: np.zeros(7, np.float32) if pol[slot] is None else pol[slot].act(None, None)[0]}
        obs, _, done, info = env.step(acts)
    result = 'invalid' if info['status'] == 'invalid' else outcome(info, slot)
    return {'cand': cand['name'], 'goal': goal, 'slot': slot, 'attacker': attacker, 'seed': seed,
            'outcome': result, 'time_s': info['tick']/1000 if 'tick' in info else None,
            'weapon_contact_ticks': env.weapon_contact_ticks, 'fault': info.get('fault'),
            'fouls': info.get('fouls')}


def candidates(env, slot, goal, ds, alongs, thetas, dzs=(0.,)):
    o = OTHER[slot]
    C = env.region_centers[o][REGIONS.index(goal)]
    n = env.base[o]-env.base[slot]
    n[2] = 0.
    n /= np.linalg.norm(n)
    up = np.array([0., 0., 1.])
    lat = np.cross(up, n)
    out = [{'name': f'{slot}_{goal}_static', 'q': None}]
    for dist, along, th, dz in itertools.product(ds, alongs, thetas, dzs):
        axis = np.cos(np.radians(th))*lat+np.sin(np.radians(th))*up
        q, (perr, aerr) = solve_posture(env, slot, C+dist*n+dz*up, axis, along)
        if perr < .02 and aerr < 10.:
            tag = '' if dz == 0 else f'_z{dz:+.2f}'
            out.append({'name': f'{slot}_{goal}_d{dist:.2f}_a{along:.2f}_t{th:03d}{tag}', 'q': q.tolist(),
                        'fit_m': perr, 'fit_deg': aerr})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--attackers', nargs='+', required=True)
    p.add_argument('--goals', default=','.join(REGIONS))
    p.add_argument('--slots', default='a1')
    p.add_argument('--contact', choices=('shared', 'c2'), default='c2')
    p.add_argument('--episode-s', type=float, default=8.)
    p.add_argument('--episodes', type=int, default=2)
    p.add_argument('--d', default='.12,.2,.28')
    p.add_argument('--along', default='.2,.35,.5')
    p.add_argument('--theta', default='0,45,90,135')
    p.add_argument('--dz', default='0', help='vertical offsets of the interception point (m)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out')
    a = p.parse_args()
    f = lambda s: [float(x) for x in s.split(',')]
    env = env_for(a.contact, a.episode_s)
    cands = {}
    for slot in a.slots.split(','):
        for goal in a.goals.split(','):
            cands[(slot, goal)] = candidates(env, slot, goal, f(a.d), f(a.along), [int(x) for x in a.theta.split(',')], f(a.dz))
            print(slot, goal, len(cands[(slot, goal)])-1, 'IK-feasible postures', flush=True)
    tasks = [(c, att, slot, goal, 777+i, a.contact, a.episode_s)
             for (slot, goal), cs in cands.items() for c in cs for att in a.attackers for i in range(a.episodes)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(game, tasks, chunksize=1)
    cells = defaultdict(Counter)
    for r in rows:
        c = cells[r['cand']]
        c['n'] += 1
        c[r['outcome']] += 1
        c['defended'] += r['outcome'] in ('timeout', 'foul_win')
        c['contact'] += r['weapon_contact_ticks'] > 0
    best = {}
    for (slot, goal), cs in cands.items():
        ranked = sorted((cells[c['name']]['defended'], c['name']) for c in cs)
        best[f'{slot}|{goal}'] = [{'cand': nme, **cells[nme]} for _, nme in ranked[::-1][:5]]
        print(slot, goal, json.dumps(best[f'{slot}|{goal}'][:3]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({'args': vars(a), 'physics': env.physics_version, 'best': best,
                                           'cells': {k: dict(v) for k, v in cells.items()},
                                           'candidates': {f'{s}|{g}': cs for (s, g), cs in cands.items()},
                                           'games': rows}, indent=1, default=str))


if __name__ == '__main__':
    main()
