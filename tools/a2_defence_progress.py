"""Rolling defence-drill and attack statistics from A2 defend-stage training logs.
Usage: python tools/a2_defence_progress.py [window_updates=50] [runs...]

v5/v5i logs: 'defence' = frozen-attacker drills (any speed), 'defence_full_speed',
'defence_by_attacker' (full speed) and 'defence_self' (current weights attacking).
v6 logs add 'practice' (strike practice vs the static guard: hits/games, t=timeout,
f=own foul, v=void).
v4 logs only have 'defence', which mixes frozen and self-attack drills.
"""
import json
import sys
from collections import Counter
from pathlib import Path

window = int(sys.argv[1]) if len(sys.argv) > 1 else 50
runs = sys.argv[2:] or sorted(str(p.parent) for p in Path('outputs/a2_runs').glob('main_v5*_s*/defend/log.jsonl'))


def acc(chunk, key):
    d = Counter()
    for r in chunk:
        for g, c in r.get(key, {}).items():
            for k, v in c.items():
                d[(g, k)] += v
    return d


def fmt(d, groups):
    return ' '.join(f'{g}:{d[(g, "defended")]}/{d[(g, "n")]}(c{d[(g, "weapon_contact")]},v{d[(g, "invalid")]})'
                    for g in groups if d[(g, 'n')])


for run in runs:
    log = Path(run)/'log.jsonl'
    rows = [json.loads(l) for l in open(log)] if log.exists() else []
    if not rows:
        print(f'== {run}: no updates yet')
        continue
    last = rows[-1]
    print(f'== {run}: update {last["update"]}, {last["env_steps"]/1e6:.1f} M steps, {last["wall_h"]:.1f} h, '
          f'std {last["std"]:.3f}, k_def {last.get("defend_shaping", 0):.2f}, k_int {last.get("intercept_shaping", 0):.2f}, '
          f'speed_lo {last.get("drill_speed_lo", 1):.2f}')
    for lo in range(max(0, len(rows)-4*window), len(rows), window):
        chunk = rows[lo:lo+window]
        out = Counter()
        for r in chunk:
            for opp, c in r['outcomes'].items():
                if opp in ('latest', 'league', 'pool', 'static'):
                    for k, v in c.items():
                        out[k] += v
        n = sum(out.values()) or 1
        regions = ('left', 'right', 'upper')
        print(f'  u{chunk[0]["update"]:5d}-{chunk[-1]["update"]:5d}  frozen drills {fmt(acc(chunk, "defence"), regions)}')
        if 'defence_full_speed' in last:
            atts = sorted({g for r in chunk for g in r.get('defence_by_attacker', {})})
            print(f'      full speed {fmt(acc(chunk, "defence_full_speed"), regions)} | by attacker '
                  f'{fmt(acc(chunk, "defence_by_attacker"), atts)}')
            gaps = [r['drill_mean_min_gap_m'] for r in chunk if r.get('drill_mean_min_gap_m') is not None]
            print(f'      self-attack {fmt(acc(chunk, "defence_self"), regions)}'
                  + (f' | mean min intercept gap {sum(gaps)/len(gaps):.3f} m' if gaps else ''))
        print(f'      other games: hit_win {out["hit_win"]/n:.2f} hit_loss {out["hit_loss"]/n:.2f} '
              f'invalid {out["invalid"]/n:.2f} fouls '
              f'{(out["double_foul"]+out["ambiguous_foul"]+out["foul_win"]+out["foul_loss"])/n:.2f}')
        if 'practice' in last:      # v6: targeted strike practice vs the static guard, hits/games per goal
            pr = acc(chunk, 'practice')
            print(f'      strike practice (k {chunk[-1].get("practice_shaping", 0):.2f}) '
                  + ' '.join(f'{g}:{pr[(g, "hit_win")]}/{pr[(g, "n")]}(t{pr[(g, "timeout")]},f{pr[(g, "foul_loss")]},'
                             f'v{pr[(g, "invalid")]}'
                             + (f',clr{pr[(g, "min_clear_sum_m")]/max(1, pr[(g, "n")]-pr[(g, "invalid")]):.2f}'
                                if (g, 'min_clear_sum_m') in pr else '') + ')' for g in regions if pr[(g, 'n')]))
