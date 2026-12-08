"""The 30 s match mode of the A2 environment (a2_env.MATCH_RULE_VERSION).

Scene tests need the compiled scene in outputs/a2_scene (see tests/test_a2_env.py).
"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.a2_env import (FLAG_OBS_DIM, OBS_DIM, PUBLIC_OBS, REARM_TICKS, SAFETY_FAULTS, SCORE_OBS_SCALE,  # noqa: E402
                        A2Config, A2Duel, OTHER, SLOTS, contact_solref, observation_layout)
from sim.foul_attribution import ContactEvidence, attribute_contact  # noqa: E402
from sim.training_contacts import TrainingEnvironmentError  # noqa: E402
from sim.triangle_task import REGIONS  # noqa: E402

SCENE = Path(os.environ.get('A2_SCENE_DIR', ROOT/'outputs/a2_scene'))
CKPT = ROOT/'checkpoints/a2_v6b/a2_v6b_s0_u01800.pt'


def verdict(tick, category, owner_a, owner_b, va=(0., 0., 1.), vb=(0., 0., 0.), influence=False, cid='c'):
    return attribute_contact(ContactEvidence(tick, cid, category, owner_a, owner_b, va, vb, (0., 0., 1.), True, influence))


class LayoutTest(unittest.TestCase):
    def test_layout_covers_every_entry_once(self):
        rows = observation_layout()
        self.assertEqual([r['start'] for r in rows][1:], [r['stop'] for r in rows][:-1])
        self.assertEqual((rows[0]['start'], rows[-1]['stop']), (0, OBS_DIM))
        self.assertEqual(len(PUBLIC_OBS), 89)
        # the public observation is everything but A2's two task-mode flags, in order
        self.assertEqual([r['public_start'] for r in rows if r['name'] == 'task_flags'], [None])
        self.assertEqual([r['public_start'] for r in rows if r['name'] == 'score'], [83])

    def test_contact_names(self):
        self.assertIsNone(contact_solref('shared'))
        self.assertEqual(contact_solref('c2'), (.003, 1.))
        self.assertEqual(contact_solref('a1c'), (.01, 1.))
        self.assertEqual(contact_solref('0.005,1'), (.005, 1.))
        with self.assertRaises(ValueError):
            contact_solref('stiff')


@unittest.skipUnless((SCENE/'scene.mjb').exists(), 'compiled A2 scene not present')
class MatchRuleTest(unittest.TestCase):
    """The referee bookkeeping of one tick, driven directly (no physics)."""
    @classmethod
    def setUpClass(cls):
        cls.env = A2Duel(SCENE, A2Config(episode_s=30., match=True))

    def setUp(self):
        self.env.reset()
        self.far = {s: np.full(3, .5) for s in SLOTS}

    def tick(self, entries=(), verdicts=(), faults=(), clearance=None):
        env = self.env
        env.tick += 1
        env.scorer.clearance = clearance or self.far
        for v in verdicts:
            v['physics_tick'] = env.tick
        return env._match_tick(list(entries), REGIONS, list(verdicts), list(faults))

    def test_hit_scores_once_until_rearmed(self):
        env = self.env
        inside = {'a1': np.array([-.01, .2, .3]), 'a2': np.full(3, .5)}
        self.assertEqual(self.tick([('a1', 'left')], clearance=inside), {'a1': 1, 'a2': 0})
        self.assertFalse(env.can_score('a1'))
        # still inside, sliding into the next region: an entry, but no second point
        for _ in range(50):
            self.assertEqual(self.tick([('a1', 'right')], clearance=inside), {'a1': 0, 'a2': 0})
        # 1.5 mm outside is not enough, however long
        near = {'a1': np.array([.0015, .2, .3]), 'a2': np.full(3, .5)}
        for _ in range(3*REARM_TICKS):
            self.tick(clearance=near)
        self.assertFalse(env.can_score('a1'))
        # 2.5 mm outside: armed 20 ms after the first clear sample (A1's timed_scoring: the 21st sample)
        out = {'a1': np.array([.0025, .2, .3]), 'a2': np.full(3, .5)}
        for k in range(REARM_TICKS):
            self.tick(clearance=out)
            self.assertFalse(env.can_score('a1'))
            self.assertAlmostEqual(env.rearm_progress('a1'), k/REARM_TICKS)
        self.tick(clearance=near)                       # one tick back within 2 mm restarts the count
        self.assertEqual(env.rearm_progress('a1'), 0.)
        for _ in range(REARM_TICKS):
            self.tick(clearance=out)
        self.assertFalse(env.can_score('a1'))
        self.tick(clearance=out)
        self.assertTrue(env.can_score('a1'))
        self.assertEqual(self.tick([('a1', 'upper')], clearance=inside), {'a1': 1, 'a2': 0})
        self.assertEqual(env.score, {'a1': 2, 'a2': 0})
        self.assertEqual([e['kind'] for e in env.events], ['hit', 'hit'])

    def test_same_tick_hits_score_one_each(self):
        self.assertEqual(self.tick([('a1', 'left'), ('a2', 'upper'), ('a2', 'right')]), {'a1': 1, 'a2': 1})
        self.assertEqual(self.env.score, {'a1': 1, 'a2': 1})

    def test_attributed_foul_gives_the_other_side_one_point_once(self):
        env = self.env
        self_foul = lambda: verdict(0, 'illegal_self_contact', 'a1', 'a1')
        self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 1})
        for _ in range(200):                            # the same sustained contact: settled once
            self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 0})
        for _ in range(REARM_TICKS-1):                  # absent, but not yet for 20 ms
            self.tick()
        self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 0})
        for _ in range(REARM_TICKS):
            self.tick()
        self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 1})
        # a different kind of contact (floor) is its own foul while the first is latched
        self.assertEqual(self.tick(verdicts=[self_foul(), verdict(0, 'illegal_floor_contact', 'a1', None, cid='f')]),
                         {'a1': 0, 'a2': 1})
        self.assertEqual(env.score, {'a1': 0, 'a2': 3})
        self.assertEqual(env.tally('a1')['own_fouls'], 3)
        for _ in range(2*REARM_TICKS):
            self.tick()
        # still touching with too little force for a verdict: the foul stays latched
        self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 1})
        pair = tuple(g for g, o in enumerate(env.geom_owner) if o == 'a1' and not env.weapon_kind[g])[:2]
        for _ in range(5*REARM_TICKS):
            env.monitor._episodes = {pair: {'evidence': [], 'initial_overlap': False, 'manifold_identity_lost': False}}
            self.tick()
        self.assertEqual(self.tick(verdicts=[self_foul()]), {'a1': 0, 'a2': 0})
        env.monitor._episodes = {}
        for _ in range(2*REARM_TICKS):
            self.tick()
        # two robots each fouling on their own in the same tick: one point each way
        self.assertEqual(self.tick(verdicts=[self_foul(), verdict(0, 'illegal_floor_contact', None, 'a2', cid='g')]),
                         {'a1': 1, 'a2': 1})
        for _ in range(2*REARM_TICKS):
            self.tick()
        # one robot with two new fouls in the same tick gives one point, not two (as A1's referee)
        self.assertEqual(self.tick(verdicts=[self_foul(), verdict(0, 'illegal_floor_contact', 'a1', None, cid='h')]),
                         {'a1': 0, 'a2': 1})
        self.assertEqual(env.events[-1]['parties'], [('a1',), ('a1', 'fl')])

    def test_unattributed_foul_gives_no_point_and_does_not_void_a_same_tick_hit(self):
        env = self.env
        cross = verdict(0, 'illegal_cross_robot_nonblade_contact', 'a1', 'a2', influence=True)
        self.assertEqual(cross['status'], 'ambiguous_foul')
        self.assertEqual(self.tick([('a1', 'left')], verdicts=[cross]), {'a1': 1, 'a2': 0})
        self.assertEqual([e.get('status', e['kind']) for e in env.events], ['ambiguous_foul', 'hit'])
        self.assertEqual(env.tally('a1')['unattributed_fouls'], 1)

    def test_attributed_new_foul_voids_a_same_tick_hit_and_uses_up_the_entry(self):
        env = self.env
        foul = verdict(0, 'illegal_self_contact', 'a1', 'a1')
        self.assertEqual(self.tick([('a1', 'left'), ('a2', 'upper')], verdicts=[foul]), {'a1': 0, 'a2': 1})
        self.assertEqual([e['kind'] for e in env.events], ['foul'])
        self.assertFalse(env.can_score('a1') or env.can_score('a2'))

    def test_double_foul_gives_one_point_each_way(self):
        env = self.env
        both = verdict(0, 'illegal_cross_robot_nonblade_contact', 'a1', 'a2')
        if both['status'] != 'double_foul':             # build the status the shared rule calls a double foul
            both.update(status='double_foul', responsible_owners=['a1', 'a2'])
        self.assertEqual(self.tick(verdicts=[both]), {'a1': 1, 'a2': 1})
        self.assertEqual(env.score, {'a1': 1, 'a2': 1})
        self.assertEqual([(e['by'], e['point_to'], e['status']) for e in env.events],
                         [(['a1'], 'a2', 'double_foul'), (['a2'], 'a1', 'double_foul')])

    def test_fault_raises_and_scores_nothing(self):
        with self.assertRaises(TrainingEnvironmentError):
            self.tick([('a1', 'left')], faults=['excessive_proxy_penetration'])
        self.assertEqual(self.env.score, {'a1': 0, 'a2': 0})


@unittest.skipUnless((SCENE/'scene.mjb').exists(), 'compiled A2 scene not present')
class MatchSceneTest(unittest.TestCase):
    def test_observation_entries(self):
        env = A2Duel(SCENE, A2Config(episode_s=1.))
        obs = env.reset()                               # first-touch game: the match entries are constants
        self.assertEqual(obs['a1'].shape, (OBS_DIM,))
        np.testing.assert_array_equal(obs['a1'][FLAG_OBS_DIM:], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(obs['a1'][83:85], [1, 1])
        obs = env.reset('upper', defender='a2')         # drill: the defender cannot score
        np.testing.assert_array_equal(obs['a2'][83:], [0, 1, 0, 0, 0, 1, 1, 1])
        obs = env.reset(match=True)
        env.score, env.armed['a2'], env.clear_since['a2'] = {'a1': 3, 'a2': 1}, False, env.tick-5
        self.assertEqual(SCORE_OBS_SCALE, 1.)           # raw points, as A1's timed_scoring.public_fields
        np.testing.assert_allclose(env.observe('a1')[FLAG_OBS_DIM:], [3, 1, 1, 0, 1, 5/REARM_TICKS])
        np.testing.assert_allclose(env.observe('a2')[FLAG_OBS_DIM:], [1, 3, 0, 1, 5/REARM_TICKS, 1])
        self.assertEqual(env.observe('a1')[PUBLIC_OBS].shape, (89,))

    @unittest.skipUnless(CKPT.exists(), 'v6b checkpoint not present')
    def test_bout_continues_after_a_hit_and_scores_again_only_after_withdrawing(self):
        from sim.a2_train import Policy
        snap = torch.load(CKPT, weights_only=False)
        policy, rng = Policy(snap['actor'], snap['norm']), np.random.default_rng(0)
        env = A2Duel(SCENE, A2Config(episode_s=30., match=True))
        obs = env.reset()
        zero = np.zeros(7, np.float32)

        def run(act, until, limit_s):
            nonlocal obs
            total = {s: 0. for s in SLOTS}
            for _ in range(int(limit_s/.02)):
                obs, rew, done, info = env.step({'a1': act(), 'a2': zero})
                self.assertFalse(done, info)
                for s in SLOTS:
                    total[s] += rew[s]
                if until(info):
                    return total, info
            self.fail(f'not reached in {limit_s} s: {info}')
        attack = lambda: policy.act(obs['a1'], rng, True)[0]
        step = env.cfg.max_reference_speed_rad_s*.02
        retreat = lambda: np.clip((env.guard-env.q_ref['a1'])/step, -1, 1)
        total, info = run(attack, lambda i: i['score']['a1'] == 1, 10.)
        self.assertEqual(total, {'a1': 1., 'a2': -1.})          # reward = own new points - opponent's
        self.assertEqual(info['status'], 'ongoing')
        self.assertEqual(obs['a1'][87], 0.)                     # cannot score again yet
        self.assertEqual(obs['a2'][88], 0.)                     # and the opponent sees that too
        # holding the blade where it is: no further point
        hit_tick = info['tick']
        run(lambda: zero, lambda i: i['tick'] >= hit_tick+1000, 2.)
        self.assertEqual(env.score['a1'], 1)
        run(retreat, lambda i: env.can_score('a1'), 6.)
        self.assertEqual(obs['a1'][87], 1.)
        total, info = run(attack, lambda i: i['score']['a1'] == 2, 12.)
        self.assertEqual([e['kind'] for e in env.events if e['point_to'] == 'a1'], ['hit', 'hit'])
        self.assertEqual(env.tally('a2')['hits_against'], 2)

    def test_random_bouts_end_by_time_or_a_classified_stop(self):
        env = A2Duel(SCENE, A2Config(episode_s=float(os.environ.get('A2_MATCH_S', 6.)), match=True,
                                     exact_check=bool(int(os.environ.get('A2_MATCH_EXACT', 1)))))
        rng = np.random.default_rng(7)
        seen = []
        for episode in range(int(os.environ.get('A2_MATCH_EPISODES', 6))):
            env.reset()
            a, done, total = rng.uniform(-1, 1, (2, 7)), False, 0.
            while not done:
                a = np.clip(.9*a+.45*rng.normal(size=(2, 7)), -1, 1)
                obs, rew, done, info = env.step({'a1': a[0], 'a2': a[1]})
                self.assertEqual(rew['a1'], -rew['a2'])
                total += rew['a1']
            self.assertIn(info['status'], ('timeout', 'safety_stop', 'invalid'))
            self.assertEqual(info['score'], env.score)
            if info['status'] == 'timeout':
                self.assertEqual(total, env.score['a1']-env.score['a2'])
                self.assertEqual(info['tick'], env.episode_ticks)
            else:
                self.assertIsNone(obs)
                safety = all(f.split(':')[0] in SAFETY_FAULTS for f in info['fault'])
                self.assertEqual(info['status'], 'safety_stop' if safety else 'invalid')
            # a sustained foul between the same parties is settled once per 20 ms-separated contact
            last, fouls = {}, [e for e in env.events if e['kind'] == 'foul']
            for tick in sorted({e['tick'] for e in fouls}):
                for party in {tuple(p) for e in fouls if e['tick'] == tick for p in e['parties']}:
                    self.assertGreater(tick-last.get(party, -10**9), REARM_TICKS, (tick, party))
                    last[party] = tick
            seen.append((info['status'], (info.get('fault') or [''])[0], dict(env.score), len(env.events)))
        print('random match bouts', seen)


@unittest.skipUnless(CKPT.exists(), 'v6b checkpoint not present')
class LearnerWidthTest(unittest.TestCase):
    def test_wider_run_starts_as_the_same_policy_and_resumes_at_its_own_width(self):
        import tempfile
        from sim.a2_train import Learner, Policy, normalize
        snap = torch.load(CKPT, weights_only=False)
        self.assertEqual(Policy(snap['actor'], snap['norm']).dim, FLAG_OBS_DIM)
        args = SimpleNamespace(lr=3e-4)
        run_ckpt = ROOT/'outputs/a2_runs/main_v6b_s0/defend/latest.pt'
        if not run_ckpt.exists():
            self.skipTest('no full training checkpoint (actor + critic + optimiser) on this machine')
        with tempfile.TemporaryDirectory() as tmp:
            learner = Learner(args, OBS_DIM)
            learner.load(run_ckpt, weights_only=True)
            self.assertEqual(learner.dim, OBS_DIM)
            rng = np.random.default_rng(0)
            obs = rng.normal(size=(64, OBS_DIM)).astype(np.float32)
            ck = torch.load(run_ckpt, weights_only=False)
            ref = Policy(ck['actor'], ck['norm'])
            with torch.no_grad():
                a_old = ref.actor.mu(torch.from_numpy(normalize(obs[:, :ref.dim], ref.norm)))
                a_new = learner.actor.mu(torch.from_numpy(normalize(obs, learner.norm.state())))
            np.testing.assert_allclose(a_new.numpy(), a_old.numpy(), atol=1e-5)
            learner.save(Path(tmp)/'latest.pt')
            again = Learner(args)                       # default width 85; resume must keep 91
            again.load(Path(tmp)/'latest.pt')
            self.assertEqual(again.dim, OBS_DIM)
            narrow = Learner(args)                      # and an 85-input run still resumes at 85
            narrow.load(run_ckpt)
            self.assertEqual(narrow.dim, FLAG_OBS_DIM)


if __name__ == '__main__':
    unittest.main()
