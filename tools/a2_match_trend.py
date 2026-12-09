"""Trend of a stage 'match' training run over its updates, from log.jsonl (login-node safe: json only).

One line per block of updates: bouts, share played to 30 s, mean time played, and per 30 s of play the
learner's and the opponent's hits, fouls and points. All opponents together, or one kind (--kind).
Two runs side by side over the same updates: give both run folders.

  python tools/a2_match_trend.py [--block 100] [--from U] [--to U] [--kind league:presser] RUN_DIR [RUN_DIR ...]
"""
import argparse
import json
from pathlib import Path

SUMS = ('n', 'match_win', 'match_draw', 'match_loss', 'safety_stop', 'invalid', 'play_s', 'score_for', 'score_against',
        'hits_for', 'hits_against', 'own_fouls', 'opponent_fouls')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--block', type=int, default=100)
    p.add_argument('--from', dest='lo', type=int, default=0)
    p.add_argument('--to', dest='hi', type=int, default=10**9)
    p.add_argument('--kind', default=None, help='only opponent kinds that start with this (e.g. league:presser, pool)')
    a = p.parse_args()
    for run in a.runs:
        rows = [json.loads(line) for line in (Path(run)/'log.jsonl').read_text().splitlines() if line.strip()]
        rows = [r for r in rows if a.lo < r['update'] <= a.hi]
        print(f"{run}{' ['+a.kind+']' if a.kind else ''}: updates, bouts, to 30 s, mean played, per 30 s of play: "
              f"hits learner : opponent, fouls learner : opponent, points learner : opponent")
        blocks = {}
        for r in rows:
            blocks.setdefault((r['update']-1-a.lo)//a.block, []).append(r)
        for b in sorted(blocks):
            sub = blocks[b]
            t = dict.fromkeys(SUMS, 0)
            for r in sub:
                for kind, v in (r.get('match') or {}).items():
                    if a.kind is None or kind.startswith(a.kind):
                        for k in SUMS:
                            t[k] += v.get(k, 0)
            if not t['n']:
                continue
            full = t['match_win']+t['match_draw']+t['match_loss']
            per30 = lambda k: 30*t[k]/max(t['play_s'], 1e-9)
            print(f"  {sub[0]['update']:5d}-{sub[-1]['update']:5d}  {t['n']:5d}  {100*full/t['n']:3.0f}%  {t['play_s']/t['n']:5.1f} s   "
                  f"{per30('hits_for'):4.2f} : {per30('hits_against'):4.2f}   {per30('own_fouls'):4.1f} : {per30('opponent_fouls'):4.1f}   "
                  f"{per30('score_for'):4.1f} : {per30('score_against'):4.1f}   (stops {t['safety_stop']}, no result {t['invalid']})")


if __name__ == '__main__':
    main()
