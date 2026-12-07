"""Frozen A2 checkpoint evaluation (no optimizer, no normalization updates).

Cases are run per physical slot so both sides are reported separately:
  * strike/<region>: public target region vs the static common guard;
  * strike/free:     any region vs the static guard;
  * vs/<snapshot>:   unrestricted duel against a frozen snapshot (cross-play).
``--exact`` runs the original swept scorer and contact monitor beside the
fast ones and fails loudly on any disagreement.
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
from .a2_train import Policy, outcome, run_episode
from .triangle_task import REGIONS

_ENV = {}


class ScriptedReach:
    """Feasibility probe, not a policy: damped least-squares blade-tip reach.

    Drives the own tip toward the public target centre (or a via point 0.3 m
    above it first) through the same governor. Uses no A1 data or trajectory.
    """
    def __init__(self, env, slot, via):
        self.env, self.slot, self.via, self.reached_via = env, slot, via, not via
        self.jac = np.zeros((3, env.scene.model.nv))

    def act(self, obs, rng, deterministic=False):
        env, s = self.env, self.slot
        m, d, ag = env.scene.model, env.scene.data, env.scene.agents[s]
        sid = ag['sites']['shinai_tip']
        region = env.goal if env.goal is not None else REGIONS[int(np.argmin(env.scorer.clearance[s]))]
        target = env.region_centers[s][REGIONS.index(region)].copy()
        tip = d.site_xpos[sid]
        if not self.reached_via:
            target[2] += .3
            if np.linalg.norm(target-tip) < .1:
                self.reached_via = True
        mujoco.mj_jacSite(m, d, self.jac, None, sid)
        J = self.jac[:, ag['dof_ids']]
        dq = J.T@np.linalg.solve(J@J.T+1e-2*np.eye(3), target-tip)
        step = env.cfg.max_reference_speed_rad_s*.02
        return np.clip(dq/step, -1, 1).astype(np.float32), 0.


class ReplayTracker:
    """DIAGNOSTIC ONLY: can A2's command layer express an A1 attack?

    Converts a fixed joint reference into A2 actions every 20 ms; never used
    for training. Answers the AGENTS.md pre-training feasibility question.
    """
    def __init__(self, env, splines):
        self.env, self.splines, self.t = env, splines, 0.
        self.ends = np.cumsum([sp.duration_s for sp in splines])

    def q_des(self, t):
        i = int(np.searchsorted(self.ends, t, side='right'))
        if i >= len(self.splines):
            return np.asarray(self.splines[-1].sample(self.splines[-1].duration_s))
        t0 = self.ends[i-1] if i else 0.
        return np.asarray(self.splines[i].sample(min(t-t0, self.splines[i].duration_s)))

    def act(self, obs, rng, deterministic=False):
        env = self.env
        slot = env.replay_slot
        self.t += .02
        step = env.cfg.max_reference_speed_rad_s*.02
        return np.clip((self.q_des(self.t)-env.q_ref[slot])/step, -1, 1).astype(np.float32), 0.


def replay_a1(scene, episode_s, leash):
    from .motion_spline import C2JointSpline
    catalog = json.loads((Path(__file__).resolve().parents[1]/'assets/a1_pose_bank_v1/catalog.json').read_text())
    acts = catalog['actions']
    env = A2Duel(scene, A2Config(episode_s=episode_s, tracking_leash_rad=leash))
    rows = []
    for name, act in acts.items():
        if act['kind'] != 'attack':
            continue
        chain = []
        if act['start_guard'] != catalog['initial_guard']:
            chain.append(acts[f"{catalog['initial_guard']}_to_{act['start_guard']}"])
        chain.append(act)
        splines = [C2JointSpline(np.asarray(c['knot_time_s']), np.asarray(c['knot_qpos'])) for c in chain]
        for slot in SLOTS:
            env.replay_slot = slot
            rngs = {x: np.random.default_rng(0) for x in SLOTS}
            _, info = run_episode(env, {slot: ReplayTracker(env, splines), OTHER[slot]: None}, (), rngs,
                                  None, 0., True)
            rows.append({'attack': name, 'nominal_region': act.get('target_region'), 'leash': leash, 'slot': slot,
                         'outcome': outcome(info, slot) if info['status'] != 'invalid' else 'invalid',
                         'time_s': info['tick']/1000, 'chain_s': float(sum(sp.duration_s for sp in splines)),
                         'fouls': info.get('fouls'), 'fault': info.get('fault'), 'entries': info['entries'][:3]})
    return rows


def scripted(scene, episode_s):
    env = A2Duel(scene, A2Config(episode_s=episode_s))
    rows = []
    for via in (False, True):
        for slot in SLOTS:
            for goal in REGIONS:
                rngs = {x: np.random.default_rng(0) for x in SLOTS}
                _, info = run_episode(env, {slot: ScriptedReach(env, slot, via), OTHER[slot]: None},
                                      (), rngs, goal, 0., True)
                rows.append({'via_above': via, 'slot': slot, 'goal': goal,
                             'outcome': outcome(info, slot) if info['status'] != 'invalid' else 'invalid',
                             'time_s': info['tick']/1000, 'fouls': info.get('fouls'), 'fault': info.get('fault'),
                             'entries': info['entries'][:4]})
    return rows


def _episode(task):
    ckpt, opponent, slot, goal, seed, cfg = task
    torch.set_num_threads(1)
    key = (cfg['scene'], cfg['episode_s'], cfg['exact'], cfg.get('contact'))
    if key not in _ENV:
        _ENV[key] = A2Duel(cfg['scene'], A2Config(episode_s=cfg['episode_s'], exact_check=cfg['exact'],
                                                  blade_contact_solref=CONTACT_C2 if cfg.get('contact') == 'c2' else None))
    env = _ENV[key]
    load = lambda p: Policy(*(lambda s: (s['actor'], s['norm']))(torch.load(p, weights_only=False)))
    policies = {slot: load(ckpt), OTHER[slot]: load(opponent) if opponent else None}
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    trajs, info = run_episode(env, policies, (slot,), rngs, goal, 0., cfg['deterministic'])
    result = outcome(info, slot) if trajs is not None else 'invalid'
    return {'slot': slot, 'goal': goal, 'opponent': opponent, 'outcome': result,
            'time_s': info['tick']/1000, 'fault': info.get('fault'), 'fouls': info.get('fouls'),
            'entries': info.get('entries', [])[:2]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt')
    p.add_argument('--scene', default=str(Path(__file__).resolve().parents[1]/'outputs/a2_scene'))
    p.add_argument('--episodes', type=int, default=20, help='per case and slot')
    p.add_argument('--episode-s', type=float, default=10.)
    p.add_argument('--opponents', nargs='*', default=[], help='snapshot paths for cross-play')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--exact', action='store_true')
    p.add_argument('--contact', choices=('shared', 'c2'), default='shared',
                   help='c2 = blade/guard contact candidate (NOT the shared rules)')
    p.add_argument('--stochastic', action='store_true', help='sample actions instead of the mean')
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--out')
    p.add_argument('--scripted', action='store_true', help='run only the scripted reach feasibility probe')
    p.add_argument('--replay-a1', type=float, metavar='LEASH', help='diagnostic: A1 attacks through the A2 governor')
    a = p.parse_args()
    if a.scripted:
        for row in scripted(a.scene, a.episode_s):
            print(json.dumps(row, default=str))
        return
    if a.replay_a1 is not None:
        for row in replay_a1(a.scene, a.episode_s, a.replay_a1):
            print(json.dumps(row, default=str))
        return
    cfg = {'scene': a.scene, 'episode_s': a.episode_s, 'exact': a.exact, 'deterministic': not a.stochastic,
           'contact': a.contact}
    tasks = []
    for slot in SLOTS:
        for goal in (*REGIONS, None):
            tasks += [(a.ckpt, None, slot, goal, a.seed+i, cfg) for i in range(a.episodes)]
        for opp in a.opponents:
            tasks += [(a.ckpt, opp, slot, None, a.seed+i, cfg) for i in range(a.episodes)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(_episode, tasks, chunksize=1)
    table = defaultdict(Counter)
    for r in rows:
        case = f"vs/{Path(r['opponent']).stem}" if r['opponent'] else f"strike/{r['goal'] or 'free'}"
        table[(case, r['slot'])][r['outcome']] += 1
    report = {f'{case}|{slot}': dict(c) for (case, slot), c in sorted(table.items())}
    gate = {k: v.get('hit_win', 0) for k, v in report.items() if k.split('|')[0].startswith('strike/')
            and not k.startswith('strike/free')}
    summary = {'ckpt': a.ckpt, 'deterministic': not a.stochastic, 'exact_referee_checked': a.exact,
               'physics': a.contact,
               'episodes_per_case': a.episodes, 'cases': report,
               'strike_gate_16_of_20': {k: v >= .8*a.episodes for k, v in gate.items()},
               'faults': dict(Counter(f for r in rows if r['fault'] for f in r['fault']))}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({'summary': summary, 'episodes': rows}, indent=1, default=str))


if __name__ == '__main__':
    main()
