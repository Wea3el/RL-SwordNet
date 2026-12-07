"""A2 against A2 in the 30 s match: what happens inside a bout?

The shared match (docs/scoring_spec_v3_proposal_zh.md): free target (the whole
three-sphere union), 30 s clock, the first valid touch or foul ends the bout,
timeout 0/0. A bout can only last long if every attack before the end is
stopped, so the length of a bout and the number of attacks in it show whether
the policies actually fence (attack, defend, attack again) or settle the bout
with the first attack.

Games are set up exactly as ``sim.a2_eval._episode`` (unrestricted duel,
``rng[slot] = default_rng([seed, i])``, game k of a pairing uses seed
``--seed + k``), so any game can be filmed with tools/a2_record.sbatch:
``NAME,game=duel,policy=P,opponent=O,slot=SLOT,seed=SEED,stochastic=1[,contact=c2]``.

Per game, every 20 ms decision: each robot's blade clearance to the other
robot's target union (metres, 0 = inside) and whether the blades touched.
  attack   a robot's clearance falls below --attack-m (0.15 m) after having been
           above --rearm-m (0.35 m); the guard posture sits ~0.8 m away.
  stopped  an attack whose blade withdrew again (back above --rearm-m) before
           the bout ended: the other robot survived it
  clash    a run of 20 ms steps with blade/guard contact (gaps < 0.1 s merged)
Usage: python tools/a2_match30.py --policies CKPT... [--episodes 8] [--contact shared c2]
       [--stochastic] [--workers 2] [--out match.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.a2_env import CONTACT_C2, A2Config, A2Duel, OTHER, SLOTS  # noqa: E402
from sim.a2_train import Policy, outcome  # noqa: E402

SCENE = str(Path(__file__).resolve().parents[1]/'outputs/a2_scene')
_ENV, _POL = {}, {}


def env_for(contact, seconds):
    if (contact, seconds) not in _ENV:
        _ENV[(contact, seconds)] = A2Duel(SCENE, A2Config(
            episode_s=seconds, blade_contact_solref=CONTACT_C2 if contact == 'c2' else None))
    return _ENV[(contact, seconds)]


def load(path):
    if path not in _POL:
        s = torch.load(path, weights_only=False)
        _POL[path] = Policy(s['actor'], s['norm'])
    return _POL[path]


def name(path):
    p = Path(path)
    return p.stem.replace('_inprogress', '*')


def game(task):
    policy, opponent, slot, seed, contact, seconds, stochastic, attack_m, rearm_m = task
    torch.set_num_threads(1)
    env = env_for(contact, seconds)
    pols = {slot: load(policy), OTHER[slot]: load(opponent)}
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    obs, done = env.reset(None), False
    clear = {s: [] for s in SLOTS}
    touch = []
    while not done:
        acts = {s: pols[s].act(obs[s], rngs[s], not stochastic)[0] for s in SLOTS}
        before = env.weapon_contact_ticks
        obs, _, done, info = env.step(acts)
        touch.append(env.weapon_contact_ticks > before)
        for s in SLOTS:
            clear[s].append(env.attack_clearance(s))
    result = 'invalid' if info['status'] == 'invalid' else outcome(info, slot)
    end_s = info['tick']/1000
    attacks = []
    for s in SLOTS:
        armed, cur = True, None
        for k, c in enumerate(clear[s]):
            if armed and c < attack_m:
                armed, cur = False, {'by': s, 'start_s': round((k+1)*.02, 2), 'min_m': c, 'clash': False,
                                     'withdrawn': False}
                attacks.append(cur)
            if cur is not None:
                cur['min_m'] = min(cur['min_m'], c)
                cur['clash'] |= touch[k]
                if c > rearm_m:
                    cur['withdrawn'] = True
                    armed, cur = True, None
    attacks.sort(key=lambda a: a['start_s'])
    for a in attacks:
        a['min_m'] = round(float(a['min_m']), 3)
    clashes, run_gap = 0, 99
    for t in touch:
        if t:
            clashes += run_gap >= 5
            run_gap = 0
        else:
            run_gap += 1
    tl = {s: [round(float(c), 3) for c in clear[s][4::5]] for s in SLOTS}
    return {'policy': policy, 'opponent': opponent, 'slot': slot, 'seed': seed, 'physics': contact,
            'stochastic': stochastic, 'outcome': result, 'status': info['status'], 'winner': info.get('winner'),
            'end_s': end_s, 'fault': info.get('fault'), 'fouls': info.get('fouls'),
            'attacks': attacks, 'n_attacks': len(attacks), 'stopped': sum(a['withdrawn'] for a in attacks),
            'attackers': sorted({a['by'] for a in attacks}), 'clashes': clashes,
            'first_clash_s': round((touch.index(True)+1)*.02, 2) if any(touch) else None,
            'timeline_100ms': tl, 'touch_100ms': [any(touch[k:k+5]) for k in range(0, len(touch), 5)]}


def summary(rows):
    out = {}
    for key in sorted({(r['physics'], name(r['policy']), name(r['opponent'])) for r in rows}):
        g = [r for r in rows if (r['physics'], name(r['policy']), name(r['opponent'])) == key]
        ends = np.array([r['end_s'] for r in g])
        out['|'.join(key)] = {
            'n': len(g), 'outcomes': dict(Counter(r['outcome'] for r in g)),
            'end_s_median': float(np.median(ends)), 'end_s_q25_q75': [float(np.percentile(ends, 25)), float(np.percentile(ends, 75))],
            'over_5s': int((ends > 5).sum()), 'timeout_30s': sum(r['outcome'] == 'timeout' for r in g),
            'attacks_per_bout': dict(sorted(Counter(min(r['n_attacks'], 4) for r in g).items())),
            'bouts_with_a_stopped_attack': sum(r['stopped'] > 0 for r in g),
            'bouts_both_attacked': sum(len(r['attackers']) == 2 for r in g),
            'bouts_with_clash': sum(r['clashes'] > 0 for r in g), 'clashes_total': sum(r['clashes'] for r in g)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policies', nargs='+', required=True, help='every ordered pair is played, self-play included')
    p.add_argument('--episodes', type=int, default=8, help='games per ordered pair (seeds --seed ...)')
    p.add_argument('--contact', nargs='+', choices=('shared', 'c2'), default=['shared', 'c2'])
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--stochastic', action='store_true', help='both sides sample actions (as in training)')
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--attack-m', type=float, default=.15)
    p.add_argument('--rearm-m', type=float, default=.35)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out')
    a = p.parse_args()
    # policy plays slot a1 against opponent in a2; the reversed pair covers the other slot
    tasks = [(pa, pb, 'a1', a.seed+k, c, a.seconds, a.stochastic, a.attack_m, a.rearm_m)
             for c in a.contact for pa in a.policies for pb in a.policies for k in range(a.episodes)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(game, tasks, chunksize=1)
    s = summary(rows)
    print(f'{"physics":7s} {"a1 robot":24s} {"a2 robot":24s} {"n":>3s} {"end s (median, IQR)":>21s} '
          f'{">5s":>4s} {"30s":>4s} {"attacks/bout 0,1,2,3,4+":>24s} {"stopped":>7s} {"both":>5s} {"clash":>5s}  outcomes')
    for k, v in s.items():
        ph, pa, pb = k.split('|')
        apb = ','.join(str(v['attacks_per_bout'].get(i, 0)) for i in range(5))
        print(f'{ph:7s} {pa[:24]:24s} {pb[:24]:24s} {v["n"]:3d} {v["end_s_median"]:6.2f} '
              f'({v["end_s_q25_q75"][0]:5.2f}-{v["end_s_q25_q75"][1]:5.2f}) {v["over_5s"]:4d} {v["timeout_30s"]:4d} '
              f'{apb:>24s} {v["bouts_with_a_stopped_attack"]:7d} {v["bouts_both_attacked"]:5d} {v["bouts_with_clash"]:5d}  '
              + ' '.join(f'{o}:{n}' for o, n in sorted(v['outcomes'].items())))
    if a.out:
        Path(a.out).write_text(json.dumps({'args': vars(a), 'summary': s, 'games': rows}, indent=1, default=str))


if __name__ == '__main__':
    main()
