"""Tables from sim/a2_defence.py outputs.
Usage: python tools/a2_defence_report.py OUT.json [--by-attacker]

Per defender x region (both slots pooled, and the worse slot) the defended share,
split by how the game ended:
  block  = timeout with blade/guard contact (attack held off for the whole window)
  foulB  = attacker foul after blade contact
  foulA  = attacker foul with NO blade contact (body/arm block: scored as an attacker
           foul by the shared referee; reported apart from blade blocks)
  miss   = timeout without any contact (the attack missed by itself)
and the losses: hit, ambig (ambiguous/double foul, -1 each), void (fault), own (defender foul).
Gate (plan2 G3 proposal): defended >= 80 % in every region for each slot.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def label(path):
    parts = Path(path).parts
    if 'a2_runs' in parts:                   # outputs/a2_runs/<run>/<stage>/[pool/]<file>.pt
        return parts[parts.index('a2_runs')+1]+'/'+Path(path).stem
    return Path(path).stem if path.endswith('.pt') else path


def kind(r):
    c = r['weapon_contact_ticks'] > 0
    o = r['outcome']
    if o == 'timeout':
        return 'block' if c else 'miss'
    if o == 'foul_win':
        return 'foulB' if c else 'foulA'
    return {'hit_loss': 'hit', 'ambiguous_foul': 'ambig', 'double_foul': 'ambig', 'invalid': 'void',
            'foul_loss': 'own'}.get(o, o)


def main():
    path = sys.argv[1]
    by_att = '--by-attacker' in sys.argv
    games = json.loads(Path(path).read_text())['games']
    cells = defaultdict(Counter)
    for r in games:
        dfn, att = label(r['defender']), label(r['attacker'])
        key = (r['physics'][:7], dfn, r['goal'], att if by_att else '*')
        for k in (key+(r['slot'],), key+('both',)):
            cells[k]['n'] += 1
            cells[k][kind(r)] += 1
    cols = ('block', 'foulB', 'foulA', 'miss', 'hit', 'ambig', 'void', 'own')
    print(f'{"physics":8s} {"defender":28s} {"region":6s} {"attacker":18s} {"defended":>10s} {"worse slot":>10s}  '
          + ' '.join(f'{c:>5s}' for c in cols))
    for key in sorted({k[:4] for k in cells}):
        both = cells[key+('both',)]
        d = lambda c: c['block']+c['foulB']+c['foulA']+c['miss']
        worse = min((d(cells[key+(s,)])/max(cells[key+(s,)]['n'], 1), s) for s in ('a1', 'a2') if cells[key+(s,)]['n'])
        print(f'{key[0]:8s} {key[1][:28]:28s} {key[2]:6s} {key[3][:18]:18s} {d(both):4d}/{both["n"]:<4d}  '
              f'{worse[0]:8.0%}{"*" if worse[0] >= .8 else " "}  ' + ' '.join(f'{both[c]:5d}' for c in cols))
    print('* = worse slot >= 80 % (gate cell). "miss" with the static guard row shows attacks that miss by themselves.')


if __name__ == '__main__':
    main()
