"""Totals over several A2-against-A1 check folders (tools/a2_vs_a1.sbatch), and the full bouts A2 won.
json only (login-node safe).  python tools/a2_vs_a1_total.py [--wins] LABEL=DIR[,DIR...] [LABEL=DIR ...]
DIR holds mixed/bouts.jsonl."""
import json
import sys

args = sys.argv[1:]
wins = '--wins' in args
args = [a for a in args if a != '--wins']
print('label | bouts | to 30 s | played s | hits A2 : A1 | points A2 : A1 | fouls by A2 : A1 | full bouts won A2 / A1 / drawn | per 30 s of play: A2 hits, A1 hits, A2 fouls')
for a in args:
    label, dirs = a.split('=', 1)
    rows = []
    for d in dirs.split(','):
        for line in open(f'{d}/mixed/bouts.jsonl'):
            r = json.loads(line); r['_dir'] = d; rows.append(r)
    me = lambda r: 'left' if r['left'].startswith('A2') else 'right'
    ot = lambda r: 'right' if me(r) == 'left' else 'left'
    s = lambda f: sum(f(r) for r in rows)
    full = [r for r in rows if r['completed_30s']]
    t = s(lambda r: r['played_s'])
    w2 = sum(r['winner'] == me(r) for r in full); w1 = sum(r['winner'] == ot(r) for r in full)
    h2, h1 = s(lambda r: r['hits'][me(r)]), s(lambda r: r['hits'][ot(r)])
    f2, f1 = s(lambda r: r['fouls_by'][me(r)]), s(lambda r: r['fouls_by'][ot(r)])
    print(f"{label} | {len(rows)} | {len(full)} ({100*len(full)/len(rows):.0f}%) | {t:.0f} | {h2} : {h1} | "
          f"{s(lambda r: r['score'][me(r)])} : {s(lambda r: r['score'][ot(r)])} | {f2} : {f1} | {w2} / {w1} / {len(full)-w2-w1} | "
          f"{30*h2/t:.2f}, {30*h1/t:.2f}, {30*f2/t:.2f}")
    if wins:
        for r in sorted(full, key=lambda r: (r['winner'] != me(r), -r['hits'][me(r)], r['fouls_by'][me(r)])):
            if r['winner'] == me(r) or r['winner'] is None:
                print(f"    {'A2 wins' if r['winner'] == me(r) else 'draw   '} {r['score'][me(r)]}:{r['score'][ot(r)]}  hits {r['hits'][me(r)]}:{r['hits'][ot(r)]}  "
                      f"fouls {r['fouls_by'][me(r)]}:{r['fouls_by'][ot(r)]}  A2 {me(r)}  {r['_dir']}  {r['tag']}")
