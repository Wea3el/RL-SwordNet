"""Progress of stage 'match' training runs, from their log.jsonl (login-node safe: json only).

Per run and per kind of opponent, over the last N updates: bouts, how many were played to
30 s, mean time played, points, hits and fouls of the learner and of its opponent per 30 s of
play, and how the others ended. `latest` is self-play, `pool` the run's own snapshots,
`league` frozen policies of other runs, `static` the opponent that holds the guard.

  python tools/a2_match_progress.py [N=50] RUN_DIR [RUN_DIR ...]      # RUN_DIR holds log.jsonl
"""
import json
import sys
from pathlib import Path

SUMS = ('n', 'match_win', 'match_draw', 'match_loss', 'safety_stop', 'invalid', 'play_s', 'score_for', 'score_against',
        'hits_for', 'hits_against', 'own_fouls', 'opponent_fouls', 'unattributed_fouls')


def main():
    args = sys.argv[1:]
    last = int(args.pop(0)) if args and args[0].isdigit() else 50
    for run in args:
        rows = [json.loads(line) for line in (Path(run)/'log.jsonl').read_text().splitlines() if line.strip()]
        if not rows:
            print(f'{run}: no update yet'); continue
        sub = rows[-last:]
        print(f"{run}: update {rows[-1]['update']}, {rows[-1]['env_steps']/1e6:.2f} M decisions, {rows[-1]['wall_h']:.2f} h, "
              f"std {rows[-1]['std']:.3f}; updates {sub[0]['update']}-{sub[-1]['update']}:")
        kinds = sorted({k for r in sub for k in (r.get('match') or {})})
        for kind in kinds:
            t = {k: sum((r.get('match') or {}).get(kind, {}).get(k, 0) for r in sub) for k in SUMS}
            if not t['n']:
                continue
            full = t['match_win']+t['match_draw']+t['match_loss']
            per30 = lambda k: 30*t[k]/max(t['play_s'], 1e-9)
            print(f"  {kind:7s} bouts {t['n']:5d}  played to 30 s {full:4d} ({100*full/t['n']:3.0f}%: win {t['match_win']}, draw {t['match_draw']}, "
                  f"loss {t['match_loss']})  mean {t['play_s']/t['n']:5.2f} s  per 30 s of play: points {per30('score_for'):5.1f} : {per30('score_against'):5.1f}, "
                  f"hits {per30('hits_for'):5.1f} : {per30('hits_against'):5.1f}, fouls {per30('own_fouls'):5.1f} : {per30('opponent_fouls'):5.1f}  "
                  f"safety stops {t['safety_stop']}, discarded {t['invalid']}")


if __name__ == '__main__':
    main()
