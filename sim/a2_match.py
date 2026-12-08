"""Frozen policies in the 30 s match (``a2_env.MATCH_RULE_VERSION``), sides swapped.

The cross-play test format: weights are loaded once and never updated (no optimiser,
no normalisation update), every pairing is played with each policy on the left (slot
a1) and on the right (slot a2), and every bout records the score, the hits and fouls
behind it, any stop (safety stop or numerical/evidence fault, neither of which is a
result) and the time actually played.

A side is ``NAME=CHECKPOINT`` (an A2 snapshot, any input width) or ``static`` (holds
the common guard). ``play_bout`` takes any object with ``act(obs, rng, deterministic)
-> (7-D action in [-1, 1], _)``, so another controller can be put on a side.

Usage: python -m sim.a2_match --policies s0=CKPT s2=CKPT [static] [--self-play]
           [--bouts 4] [--contact shared|c2|a1c|TC,DR] [--stochastic] [--seconds 30]
           [--seed 12345] [--workers 2] [--states DIR] [--out match.json]
Bout k of a pairing uses seed ``--seed + k`` on both side assignments. ``--states DIR``
also saves each bout's trace after every 20 ms decision: joint positions and velocities,
both actions, both governed joint references and the score (for video and for stop diagnosis).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .a2_env import MATCH_RULE_VERSION, OBS_DIM, OTHER, SLOTS, A2Config, A2Duel, contact_label, contact_solref
from .a2_train import ACT_DIM, Policy
from .triangle_task import REGIONS

SIDE = {'a1': 'left', 'a2': 'right'}
SCENE = str(Path(__file__).resolve().parents[1]/'outputs/a2_scene')
_ENV, _POL = {}, {}


def load_policy(path):
    """Frozen actor + its normalisation, in eval mode; nothing here can update it."""
    if path not in _POL:
        snap = torch.load(path, weights_only=False)
        _POL[path] = Policy(snap['actor'], snap['norm'])
    return _POL[path]


def play_bout(env, agents, rngs, deterministic=True, tape=None):
    """One bout. ``agents[slot]`` None = static guard. Returns the bout record.
    ``tape``: a list that receives, after every decision, the joint positions and velocities,
    both actions (as given, before clipping), both governed joint references and the score."""
    obs, done = env.reset(None, match=True), False
    while not done:
        actions = {s: np.zeros(ACT_DIM, np.float32) if agents[s] is None
                   else agents[s].act(obs[s], rngs[s], deterministic)[0] for s in SLOTS}
        obs, _, done, info = env.step(actions)
        if tape is not None:
            tape.append((env.scene.data.qpos.copy(), env.scene.data.qvel.copy(),
                         np.stack([actions[s] for s in SLOTS]), np.stack([env.q_ref[s] for s in SLOTS]),
                         (env.score['a1'], env.score['a2'])))
    stopped = info['status'] != 'timeout'
    return {'status': 'completed' if not stopped else info['status'], 'fault': info.get('fault'),
            'played_s': info['tick']/1000, 'bout_s': env.episode_ticks/1000,
            'score': {SIDE[s]: env.score[s] for s in SLOTS},
            # a stopped bout has a score so far but no winner
            'winner': None if stopped or info['winner'] is None else SIDE[info['winner']],
            'hits': {SIDE[s]: env.tally(s)['hits_for'] for s in SLOTS},
            'attributed_fouls': {SIDE[s]: env.tally(s)['own_fouls'] for s in SLOTS},
            'unattributed_fouls': env.tally('a1')['unattributed_fouls'],
            'blade_contact_ms': env.weapon_contact_ticks,
            'events': [{**e, 'time_s': e['tick']/1000, 'by': [SIDE[x] for x in (e['by'] if isinstance(e['by'], list) else [e['by']])],
                        'point_to': SIDE.get(e['point_to'])} for e in env.events]}


def _bout(task):
    left, right, seed, cfg = task
    torch.set_num_threads(1)
    key = (cfg['contact'], cfg['seconds'])
    if key not in _ENV:
        _ENV[key] = A2Duel(cfg['scene'], A2Config(episode_s=cfg['seconds'], match=True,
                                                  blade_contact_solref=contact_solref(cfg['contact'])))
    env = _ENV[key]
    agents = {'a1': load_policy(left[1]) if left[1] else None, 'a2': load_policy(right[1]) if right[1] else None}
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    tape = [] if cfg['states'] else None
    row = {'left': left[0], 'right': right[0], 'seed': seed, **play_bout(env, agents, rngs, not cfg['stochastic'], tape)}
    if tape:
        name = f"{left[0]}_vs_{right[0]}_seed{seed}"
        Path(cfg['states']).mkdir(parents=True, exist_ok=True)
        # the full trace of the bout, so a stopped bout keeps what led to the stop (rows: decisions;
        # action and q_ref: [left robot, right robot] x 7 joints)
        np.savez_compressed(Path(cfg['states'])/f'{name}.states.npz', qpos=np.array([t[0] for t in tape]),
                            qvel=np.array([t[1] for t in tape]), action=np.array([t[2] for t in tape]),
                            q_ref=np.array([t[3] for t in tape]), score=np.array([t[4] for t in tape]), decision_s=.02)
        row['states'] = f'{name}.states.npz'
    return row


def summarize(rows, names):
    """Per unordered pair A, B: totals over both side assignments, and each assignment."""
    out = {}
    for i, a in enumerate(names):
        for b in names[i:]:
            sub = [r for r in rows if {r['left'], r['right']} == {a, b}]
            if not sub:
                continue

            def block(games):
                def side(r, name):          # the side `name` played in bout r (a self-play pair: A = left)
                    return 'left' if r['left'] == name and (a != b or name == a) else 'right'
                A = [(r, side(r, a)) for r in games]
                done = [(r, s) for r, s in A if r['status'] == 'completed']
                secs = sum(r['played_s'] for r in games)
                tot = lambda f: sum(f(r, s) for r, s in A)
                other = {'left': 'right', 'right': 'left'}
                return {'bouts': len(games), 'completed': len(done),
                        f'{a}_wins': sum(r['winner'] == s for r, s in done), 'draws': sum(r['winner'] is None for r, s in done),
                        f'{b}_wins' if a != b else 'right_wins': sum(r['winner'] == other[s] for r, s in done),
                        'safety_stops': sum(r['status'] == 'safety_stop' for r in games),
                        'numerical_or_evidence_faults': sum(r['status'] == 'invalid' for r in games),
                        'stop_reasons': dict(Counter(f.split(':')[0] for r in games if r['fault'] for f in r['fault'])),
                        'played_s_mean': secs/len(games),
                        'points': [tot(lambda r, s: r['score'][s]), tot(lambda r, s: r['score'][other[s]])],
                        'points_per_30s': [30*tot(lambda r, s: r['score'][s])/secs, 30*tot(lambda r, s: r['score'][other[s]])/secs],
                        'hits': [tot(lambda r, s: r['hits'][s]), tot(lambda r, s: r['hits'][other[s]])],
                        'attributed_fouls': [tot(lambda r, s: r['attributed_fouls'][s]),
                                             tot(lambda r, s: r['attributed_fouls'][other[s]])],
                        'unattributed_fouls': sum(r['unattributed_fouls'] for r in games)}
            entry = {'order': [a, b], 'both_sides': block(sub)}
            if a != b:
                entry[f'{a}_left'] = block([r for r in sub if r['left'] == a])
                entry[f'{a}_right'] = block([r for r in sub if r['right'] == a])
            out[f'{a} vs {b}'] = entry
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policies', nargs='+', required=True, help="NAME=CHECKPOINT ... and/or 'static'")
    p.add_argument('--self-play', action='store_true', help='also play each policy against itself')
    p.add_argument('--bouts', type=int, default=4, help='per side assignment of a pairing')
    p.add_argument('--contact', default='shared', help="shared | c2 | a1c | 'timeconst,dampratio'")
    p.add_argument('--stochastic', action='store_true', help='sample actions instead of the mean')
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--scene', default=SCENE)
    p.add_argument('--states', help='directory for per-decision joint positions and scores')
    p.add_argument('--out')
    a = p.parse_args()
    sides = [('static', None) if x == 'static' else tuple(x.split('=', 1)) for x in a.policies]
    if any(len(s) != 2 for s in sides) or len({s[0] for s in sides}) != len(sides):
        raise SystemExit('--policies: distinct NAME=CHECKPOINT entries (or static)')
    cfg = {'scene': a.scene, 'contact': a.contact, 'seconds': a.seconds, 'stochastic': a.stochastic, 'states': a.states}
    tasks = [(x, y, a.seed+k, cfg) for i, x in enumerate(sides) for j, y in enumerate(sides)
             if (i != j or (a.self_play and x[1])) and (x[1] or y[1]) for k in range(a.bouts)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(_bout, tasks, chunksize=1)
    names = [s[0] for s in sides]
    frozen = {n: {'checkpoint': c, 'sha256': hashlib.sha256(Path(c).read_bytes()).hexdigest(),
                  'policy_inputs': load_policy(c).dim, 'reads_match_state': load_policy(c).dim >= OBS_DIM,
                  'update': torch.load(c, weights_only=False).get('update')} for n, c in sides if c}
    summary = summarize(rows, names)
    env = A2Duel(a.scene)
    geometry = {'regions': list(REGIONS), 'region_radius': float(env.region_radius), 'base_distance_m': float(env.base['a2'][0]),
                'region_centers': {s: env.region_centers[s].tolist() for s in SLOTS}}
    report = {'match_rule_version': MATCH_RULE_VERSION, 'physics': contact_label(contact_solref(a.contact)),
              'contact': a.contact, 'geometry': geometry,
              'bout_s': a.seconds, 'actions': 'sampled' if a.stochastic else 'mean', 'first_seed': a.seed,
              'weights': 'frozen: loaded once, no optimiser and no normalisation update', 'policies': frozen,
              'summary': summary, 'bouts': rows}
    for pair, e in summary.items():
        x, y = e['order']
        for label, b in e.items():
            if label == 'order':
                continue
            win_y = b.get(f'{y}_wins', b.get('right_wins'))
            print(f"{pair:28s} {label:14s} bouts {b['bouts']:2d}  {x} wins {b[f'{x}_wins']} / draws {b['draws']} / "
                  f"{y} wins {win_y}  points per 30 s {b['points_per_30s'][0]:.1f} : {b['points_per_30s'][1]:.1f}  "
                  f"hits {b['hits'][0]}:{b['hits'][1]}  fouls {b['attributed_fouls'][0]}:{b['attributed_fouls'][1]} "
                  f"(+{b['unattributed_fouls']} unattributed)  safety stops {b['safety_stops']}  faults "
                  f"{b['numerical_or_evidence_faults']}  played {b['played_s_mean']:.1f} s  {b['stop_reasons'] or ''}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
