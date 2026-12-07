"""Diagnostic: which contact voids A2 defence drills?

Plays defence drills as in training (sampled defender actions, Blind frozen
attacker, chosen physics) and, on a void, records the deepest contact (geom and
body names of both sides, depth) and the fault list. The penetration fault in
a2_env checks every contact pair, so the training logs cannot say whether a
void came from blade-blade, blade-arm or arm-arm contact; this does.
Usage: python tools/a2_drill_voids.py --defenders CKPT... --attackers CKPT... [--goals left,right,upper]
       [--episodes 8] [--contact c2] [--deterministic] [--out f.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.a2_env import CONTACT_C2, A2Config, A2Duel, OTHER, SLOTS  # noqa: E402
from sim.a2_train import Blind, Policy, outcome  # noqa: E402

SCENE = str(Path(__file__).resolve().parents[1]/'outputs/a2_scene')
_ENV, _POL = {}, {}


def env_for(contact):
    if contact not in _ENV:
        _ENV[contact] = A2Duel(SCENE, A2Config(episode_s=8., blade_contact_solref=CONTACT_C2 if contact == 'c2' else None))
        _ENV[contact].reset()
    return _ENV[contact]


def pol(path):
    if path not in _POL:
        snap = torch.load(path, weights_only=False)
        _POL[path] = Policy(snap['actor'], snap['norm'])
    return _POL[path]


def deepest(env):
    m, d = env.scene.model, env.scene.data
    if not d.ncon:
        return None
    i = int(np.argmin(d.contact.dist[:d.ncon]))
    c = d.contact[i]
    name = lambda g: f'{m.body(int(m.geom_bodyid[g])).name}/{m.geom(int(g)).name}'
    return {'pair': sorted([name(c.geom1), name(c.geom2)]), 'depth_mm': round(-1000*float(c.dist), 2)}


def game(task):
    defender, attacker, slot, goal, seed, contact, det = task
    torch.set_num_threads(1)
    env = env_for(contact)
    o = OTHER[slot]
    pols = {o: Blind(pol(attacker), env.guard_opponent_obs), slot: pol(defender)}
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    obs, done, last = env.reset(goal, defender=slot), False, None
    while not done:
        acts = {o: pols[o].act(obs[o], rngs[o], False)[0], slot: pols[slot].act(obs[slot], rngs[slot], det)[0]}
        obs, _, done, info = env.step(acts)
        last = deepest(env)
    res = 'invalid' if info['status'] == 'invalid' else outcome(info, slot)
    return {'defender': defender, 'attacker': attacker, 'slot': slot, 'goal': goal, 'seed': seed, 'outcome': res,
            'time_s': info['tick']/1000, 'fault': info.get('fault'), 'deepest_at_end': last,
            'weapon_contact_ticks': env.weapon_contact_ticks, 'fouls': info.get('fouls')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--defenders', nargs='+', required=True)
    p.add_argument('--attackers', nargs='+', required=True)
    p.add_argument('--goals', default='left,right,upper')
    p.add_argument('--slots', default='a1,a2')
    p.add_argument('--episodes', type=int, default=8)
    p.add_argument('--contact', choices=('shared', 'c2'), default='c2')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out')
    a = p.parse_args()
    tasks = [(dfn, att, s, g, 900+i, a.contact, a.deterministic) for dfn in a.defenders for att in a.attackers
             for s in a.slots.split(',') for g in a.goals.split(',') for i in range(a.episodes)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(game, tasks, chunksize=1)
    out, pairs = Counter(), Counter()
    for r in rows:
        run = Path(r['defender']).parts
        name = '/'.join(run[run.index('a2_runs')+1:]) if 'a2_runs' in run else Path(r['defender']).stem
        out[(name, r['goal'], r['outcome'], 'contact' if r['weapon_contact_ticks'] else 'no-contact')] += 1
        if r['outcome'] == 'invalid':
            f = ','.join(r['fault'])
            pairs[(r['goal'], f, ' | '.join(r['deepest_at_end']['pair']) if r['deepest_at_end'] else '-')] += 1
    for k, v in sorted(out.items()):
        print(*k, v)
    print('-- voids: goal, fault, deepest contact pair at the void tick')
    for k, v in pairs.most_common():
        print(v, *k)
    if a.out:
        Path(a.out).write_text(json.dumps({'args': vars(a), 'games': rows}, indent=1, default=str))


if __name__ == '__main__':
    main()
