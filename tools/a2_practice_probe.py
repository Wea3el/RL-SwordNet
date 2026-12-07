"""Diagnostic: how close does a snapshot's blade get to a public target against the static guard?

Plays sampled-action targeted games (as in 'practice' training games) and reports the
outcome counts and the mean minimum blade clearance to the target, so progress on a
target that still scores 0 hits is visible. Not an evaluation gate.
Usage: python -m tools.a2_practice_probe OUT.json GOAL GAMES WORKERS [shared|c2] TAG=SNAPSHOT ...
"""
import json
import multiprocessing as mp
import sys
from collections import Counter

import numpy as np
import torch

from sim.a2_env import CONTACT_C2, A2Config, A2Duel, OTHER, SLOTS
from sim.a2_train import ACT_DIM, Policy, outcome

SCENE = 'outputs/a2_scene'
_ENV = {}


def game(task):
    tag, snap, goal, contact, slot, seed = task
    torch.set_num_threads(1)
    if contact not in _ENV:
        _ENV[contact] = A2Duel(SCENE, A2Config(episode_s=10., blade_contact_solref=CONTACT_C2 if contact == 'c2' else None))
    env = _ENV[contact]
    s = torch.load(snap, weights_only=False)
    pol, rng = Policy(s['actor'], s['norm']), np.random.default_rng([seed, SLOTS.index(slot)])
    obs, done = env.reset(goal), False
    clear, t_min = env.attack_clearance(slot), 0.
    gov, steps = np.zeros(7), 0
    extra = lambda: {'weapon_contact_ticks': int(env.weapon_contact_ticks), 'governed_frac': (gov/max(steps, 1)).round(2).tolist()}
    while not done:
        act = {slot: pol.act(obs[slot], rng)[0], OTHER[slot]: np.zeros(ACT_DIM, np.float32)}
        obs, _, done, info = env.step(act)
        gov += env.governed[slot]
        steps += 1
        if info['status'] == 'invalid':
            return {'tag': tag, 'slot': slot, 'outcome': 'invalid', 'min_clear_m': clear, 't_min_s': t_min, **extra()}
        c = env.attack_clearance(slot)
        if c < clear:
            clear, t_min = c, env.tick/1000
    return {'tag': tag, 'slot': slot, 'outcome': outcome(info, slot), 'min_clear_m': clear, 't_min_s': t_min,
            'time_s': env.tick/1000, **extra()}


def main():
    out, goal, games, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rest = sys.argv[5:]
    contact = rest.pop(0) if rest[0] in ('shared', 'c2') else 'c2'
    tasks = [(tag, snap, goal, contact, SLOTS[i % 2], 100+i)
             for tag, snap in (r.split('=', 1) for r in rest) for i in range(games)]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = pool.map(game, tasks, chunksize=1)
    for tag in dict.fromkeys(r['tag'] for r in rows):
        sub = [r for r in rows if r['tag'] == tag]
        print(f"{tag:14s} {goal} {contact}: {dict(Counter(r['outcome'] for r in sub))} "
              f"min clearance mean {np.mean([r['min_clear_m'] for r in sub]):.3f} m "
              f"(best {min(r['min_clear_m'] for r in sub):.3f}), reached at {np.mean([r['t_min_s'] for r in sub]):.1f} s | "
              f"blade-contact ticks {np.mean([r['weapon_contact_ticks'] for r in sub]):.0f}, governed/joint "
              f"{np.mean([r['governed_frac'] for r in sub], 0).round(2).tolist()}")
    json.dump({'goal': goal, 'contact': contact, 'games': rows}, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
