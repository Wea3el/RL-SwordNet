"""A2 adapter checks. Scene tests need ``python -m sim.a2_env compile``
output in outputs/a2_scene (build needs ~4.5 GB RAM, so run on a compute node).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))

from sim.a2_env import A2Config, A2Duel, SLOTS, _point_distances, govern  # noqa: E402
from sim.fencing_rules import BladeSection, _point_cylinder_distances  # noqa: E402
from audit_a2_command_contract import bounded_command_step  # noqa: E402

SCENE = Path(os.environ.get('A2_SCENE_DIR', ROOT/'outputs/a2_scene'))


class GovernorTest(unittest.TestCase):
    def test_matches_audit_contract(self):
        rng = np.random.default_rng(0)
        bounds = np.array([[0, 2*np.pi], [0, np.pi], [0, 2*np.pi], [-.5671, 1.8764],
                           [0, 2*np.pi], [.2618, 2.5307], [-np.pi/2, np.pi/2]])
        margin, step, leash = np.deg2rad([5., 1., 5., 5., 5., 5., 5.]), .02, .1
        interior = (bounds[:, 0]+margin, bounds[:, 1]-margin)
        for _ in range(2000):
            r = rng.uniform(interior[0], interior[1])
            q = np.clip(r+rng.normal(0, .15, 7), bounds[:, 0], bounds[:, 1])
            a = rng.uniform(-1, 1, 7)*(rng.random(7) > .1)
            ref = bounded_command_step(q, r, a, bounds, control_period_s=.01, max_reference_speed_rad_s=2.,
                                       tracking_leash_rad=leash, joint_margin_rad=margin)
            got, flags = govern(q, r, a, interior, step, leash)
            np.testing.assert_array_equal(got, ref['accepted_q_ref_rad'])
            np.testing.assert_array_equal(flags, ref['governed_axes'])


class DistanceTest(unittest.TestCase):
    def test_batched_rows_are_bit_identical(self):
        rng = np.random.default_rng(1)
        starts = rng.normal(0, .5, (110, 3))
        ends = starts+rng.normal(0, .02, (110, 3))
        radii = rng.uniform(.005, .02, 110)
        points = rng.normal(0, .5, (3, 3))
        batched = _point_distances(points, starts, ends, radii)
        for i, p in enumerate(points):
            np.testing.assert_array_equal(batched[i], _point_cylinder_distances(p, starts, ends, radii)[0])


class SweptScorerTest(unittest.TestCase):
    """Synthetic blades sweeping in and out of all three regions, both owners."""
    def test_entries_match_first_touch_scorer(self):
        from sim.a2_env import SweptRegionScorer
        from sim.fencing_rules import FirstTouchScorer
        from sim.triangle_task import REGIONS
        rng = np.random.default_rng(5)
        n = 40
        centers = {'a1': rng.normal([1.4, 0, 1.], .05, (3, 3)), 'a2': rng.normal([.3, 0, 1.], .05, (3, 3))}
        radii = {s: np.full(n, .012) for s in SLOTS}
        total = 0
        for trial in range(40):
            # A straight blade whose far end oscillates through the targets.
            phase = rng.uniform(0, 2*np.pi, 2)
            def blades(t):
                out = {}
                for i, s in enumerate(SLOTS):
                    c = centers[s][int(t*3/400) % 3]
                    base = c+np.array([0., .5, -.3])
                    tip = c+.15*np.array([np.sin(.05*t+phase[i]), np.cos(.07*t), np.sin(.03*t)])
                    pts = base+np.linspace(0, 1, n+1)[:, None]*(tip-base)
                    out[s] = (pts[:-1], pts[1:])
                return out
            fast = SweptRegionScorer(centers, .1, radii)
            exact = {r: FirstTouchScorer({s: centers[s][k] for s in SLOTS}, .1) for k, r in enumerate(REGIONS)}
            sections = lambda b: {s: tuple(BladeSection(a, e, .012, str(j)) for j, (a, e) in enumerate(zip(*b[s])))
                                  for s in SLOTS}
            prev = blades(0)
            fast.start(prev)
            for sc in exact.values():
                sc.update(sections(prev), sections(prev), 0., 0.)
            for t in range(1, 400):
                cur = blades(t)
                got = sorted(fast.update(cur))
                ref = sorted((h['agent'], r) for r, sc in exact.items()
                             for h in sc.update(sections(prev), sections(cur), (t-1)*.001, t*.001))
                self.assertEqual(got, ref, (trial, t))
                total += len(got)
                prev = cur
        self.assertGreater(total, 50)


@unittest.skipUnless((SCENE/'scene.mjb').exists(), 'compiled A2 scene not present')
class SceneTest(unittest.TestCase):
    def test_zero_action_holds_guard(self):
        env = A2Duel(SCENE, A2Config(episode_s=2.))
        obs = env.reset()
        q0 = env.scene.data.qpos.copy()
        done = False
        while not done:
            obs, rew, done, info = env.step({s: np.zeros(7) for s in SLOTS})
        self.assertEqual(info['status'], 'timeout')
        self.assertLess(np.abs(env.scene.data.qpos-q0).max(), 1e-6)

    def test_mirror_symmetry(self):
        env = A2Duel(SCENE, A2Config(episode_s=1.))
        env.reset()
        rng = np.random.default_rng(2)
        ids = {s: env.scene.agents[s]['qpos_ids'] for s in SLOTS}
        for _ in range(20):
            a = rng.uniform(-1, 1, 7)*.3
            obs, _, done, info = env.step({'a1': a, 'a2': a})
            d = env.scene.data.qpos
            self.assertLess(np.abs(d[ids['a1']]-d[ids['a2']]).max(), 1e-9, info)
            np.testing.assert_allclose(obs['a1'], obs['a2'], atol=1e-5)
            if done:
                break

    def test_fast_referee_matches_original(self):
        env = A2Duel(SCENE, A2Config(episode_s=float(os.environ.get('A2_EXACT_S', 4.)), exact_check=True))
        rng = np.random.default_rng(int(os.environ.get('A2_EXACT_SEED', 3)))
        statuses = []
        for episode in range(int(os.environ.get('A2_EXACT_EPISODES', 2))):
            env.reset(goal=None if episode % 2 == 0 else 'upper')
            # Smooth random target velocities: reach far enough to touch.
            a, done = rng.uniform(-1, 1, (2, 7)), False
            while not done:
                a = np.clip(.9*a+.45*rng.normal(size=(2, 7)), -1, 1)
                _, _, done, info = env.step({'a1': a[0], 'a2': a[1]})
            statuses.append(info['status'])
        print('exact-check statuses', statuses)


if __name__ == '__main__':
    unittest.main()
