"""Run an exported A2 policy bundle with numpy only (no torch, no A2 training code).

A bundle (tools/a2_export_policy.py) is policy.npz + manifest.json. The host environment
builds the observation described in manifest['observation'] every 20 ms, and applies the
returned joint targets through the shared position controller every 10 ms:

    policy, governor = A2Policy(bundle_dir), Governor(bundle_dir)
    governor.reset()                              # q_ref = common guard
    every 20 ms:  a = policy.action(obs)          # obs: the first policy.inputs entries
        every 10 ms (twice):  q_ref = governor.step(q_actual, a)   # 7 joint targets

``Governor.governed`` (which axes were clipped in the last step), ``q_ref`` and the
last action are part of the policy's own observation (entries 28:49).
"""
import json
from pathlib import Path

import numpy as np


class A2Policy:
    def __init__(self, bundle_dir):
        z = np.load(Path(bundle_dir)/'policy.npz')
        self.layers = [(z[f'w{i}'], z[f'b{i}']) for i in range(3)]
        self.mean, self.std, self.log_std = z['norm_mean'], z['norm_std'], z['log_std']
        self.inputs = self.layers[0][0].shape[1]

    def action(self, obs, rng=None):
        """Mean action, or a sampled one when ``rng`` (numpy Generator) is given. In [-1, 1]
        only after the host clips it; the clipped value is what the governor uses."""
        x = np.clip((np.asarray(obs, np.float64)[:self.inputs]-self.mean)/self.std, -10., 10.).astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w@x+b
            if i < 2:
                x = np.tanh(x)
        if rng is not None:
            x = x+np.exp(np.clip(self.log_std, -3., .5))*rng.standard_normal(len(x))
        return x.astype(np.float32)


class Governor:
    """The bounded joint-target command of sim.a2_env.govern, one robot."""
    def __init__(self, bundle_dir):
        c = json.loads((Path(bundle_dir)/'manifest.json').read_text())['action']
        self.lo, self.hi = np.array(c['reference_interval_rad']['low']), np.array(c['reference_interval_rad']['high'])
        self.step_rad, self.leash = c['max_reference_step_rad_per_control_period'], c['tracking_leash_rad']
        self.guard = np.array(c['initial_reference_rad'])
        self.reset()

    def reset(self):
        self.q_ref, self.governed = self.guard.copy(), np.zeros(7, bool)

    def step(self, q, action):
        a = np.clip(np.asarray(action, float), -1., 1.)
        desired = self.q_ref+a*self.step_rad
        low = np.maximum.reduce((self.lo, self.q_ref-self.step_rad, np.minimum(self.q_ref, q-self.leash)))
        high = np.minimum.reduce((self.hi, self.q_ref+self.step_rad, np.maximum(self.q_ref, q+self.leash)))
        self.q_ref, self.governed = np.clip(desired, low, high), (desired < low) | (desired > high)
        return self.q_ref
