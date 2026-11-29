"""Diagnostic: why do self-play games void on proxy penetration?

Plays snapshot vs snapshot (training-style sampling) and, on every tick, logs the
deepest contact: geom pair, depth, normal closing speed and normal force. On a
void it prints the last 40 ticks so impact (depth jumps in 1-3 ticks) can be told
apart from slow pressing (depth creeps over tens of ticks).
Usage: python -m tools.a2_probe_voids CKPT_A CKPT_B [games] [seed]
"""
import json
import sys
from collections import deque

import mujoco
import numpy as np
import torch

from sim.a2_env import A2Config, A2Duel, SLOTS
from sim.a2_train import Policy

torch.set_num_threads(1)
ckpt_a, ckpt_b = sys.argv[1], sys.argv[2]
games = int(sys.argv[3]) if len(sys.argv) > 3 else 5
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
load = lambda p: Policy(*(lambda s: (s['actor'], s['norm']))(torch.load(p, weights_only=False)))
pol = {'a1': load(ckpt_a), 'a2': load(ckpt_b)}
env = A2Duel('outputs/a2_scene', A2Config(episode_s=30.))
m, d = env.scene.model, env.scene.data
hist = deque(maxlen=40)
vel = np.zeros(6)
f6 = np.zeros(6)


def contact_row():
    if not d.ncon:
        return None
    i = int(np.argmin(d.contact.dist[:d.ncon]))
    c = d.contact[i]
    rel = np.zeros(3)
    for sign, g in ((1, c.geom1), (-1, c.geom2)):
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
        rel += sign*(vel[3:]+np.cross(vel[:3], c.pos-d.geom_xpos[g]))
    mujoco.mj_contactForce(m, d, i, f6)
    return {'depth_mm': round(-1e3*c.dist, 2), 'pair': f'{m.geom(c.geom1).name}|{m.geom(c.geom2).name}',
            'closing_m_s': round(float(-rel@c.frame[:3]), 3), 'speed_m_s': round(float(np.linalg.norm(rel)), 3),
            'fn_N': round(float(f6[0]), 1)}


orig = env._faults


def patched():
    row = contact_row()
    hist.append((env.tick, row))
    return orig()


env._faults = patched
rng = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
for g in range(games):
    obs = env.reset(None)
    hist.clear()
    done = False
    while not done:
        acts = {s: pol[s].act(obs[s], rng[s])[0] for s in SLOTS}
        obs, _, done, info = env.step(acts)
    lead = [(t, r) for t, r in hist if r]
    first = lead[0][0] if lead else None
    peak = max((r['depth_mm'] for _, r in lead), default=0)
    print(json.dumps({'game': g, 'status': info['status'], 'tick': info['tick'], 'fault': info.get('fault'),
                      'winner': info.get('winner'), 'first_contact_tick_in_window': first, 'peak_mm': peak,
                      'last_ticks': [(t, r) for t, r in hist][-25:]}), flush=True)
