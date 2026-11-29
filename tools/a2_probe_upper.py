"""Diagnostic: where does a strike policy stall on the upper target?

Runs the policy (deterministic) against the static guard with goal=upper and
reports, at the closest approach: clearance, own tip position relative to the
upper centre, which joints the governor clamps (and whether at the joint-margin
interior), and any contacts.
Usage: python -m tools.a2_probe_upper CKPT
"""
import json
import sys

import numpy as np
import torch

from sim.a2_env import A2Config, A2Duel, OTHER, SLOTS
from sim.a2_train import Policy
from sim.triangle_task import REGIONS

torch.set_num_threads(1)
s = torch.load(sys.argv[1], weights_only=False)
pol = Policy(s['actor'], s['norm'])
env = A2Duel('outputs/a2_scene', A2Config(episode_s=10.))
m, d = env.scene.model, env.scene.data
for slot in SLOTS:
    obs = env.reset('upper')
    best, done = None, False
    rng = np.random.default_rng(0)
    while not done:
        acts = {slot: pol.act(obs[slot], rng, True)[0], OTHER[slot]: np.zeros(7, np.float32)}
        obs, _, done, info = env.step(acts)
        if info['status'] == 'invalid':
            break
        c = env.attack_clearance(slot)
        if best is None or c < best['clear_m'] - 1e-4:
            ag = env.scene.agents[slot]
            q = d.qpos[ag['qpos_ids']]
            tip = d.site_xpos[ag['sites']['shinai_tip']]
            centre = env.region_centers[slot][REGIONS.index('upper')]
            best = {'tick': env.tick, 'clear_m': round(c, 4),
                    'tip_minus_upper_centre': np.round(tip - centre, 3).tolist(),
                    'q_to_interior_lo_deg': np.round(np.rad2deg(q - env.interior[0]), 1).tolist(),
                    'q_to_interior_hi_deg': np.round(np.rad2deg(env.interior[1] - q), 1).tolist(),
                    'governed': env.governed[slot].astype(int).tolist(),
                    'contacts': sorted({f'{m.geom(int(x.geom1)).name}|{m.geom(int(x.geom2)).name}'
                                        for x in d.contact[:d.ncon]})}
    print(json.dumps({'slot': slot, 'status': info['status'], 'end_tick': info['tick'], 'fault': info.get('fault'),
                      'closest': best}))
