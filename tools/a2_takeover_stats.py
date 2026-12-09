"""How often the release's own reference control overrides the A2 player, and what happens meanwhile.

In the release's environment the reference of a continuous player normally moves exactly as the action sent
says (sent * 2 rad/s). When the release's shared limit control is active it moves the reference itself.
This tool finds those decisions in recorded bouts (tools/a2_in_a1_env.py traces: q_ref after each decision
against the action sent) and counts the fouls charged to the A2 player and the stops that fall inside them.
numpy and json only (login-node safe).   python -I tools/a2_takeover_stats.py DIR [DIR ...]   (DIR holds bouts.jsonl, traces/)
"""
import json
import sys
import numpy as np

STEP = .04          # rad per 20 ms decision at the full reference rate of 2 rad/s
tot = dict(bouts=0, decisions=0, over=0, spells=0, bouts_with=0, fouls=0, fouls_in=0, fouls_after=0,
           stops=0, stops_in=0, a1_fouls=0, hits=0, hits_in=0)
kinds = {}
for run in sys.argv[1:]:
    for line in open(f'{run}/bouts.jsonl'):
        b = json.loads(line)
        if 'tag' not in b or b.get('status') == 'adapter_or_environment_error':
            continue
        z = np.load(f"{run}/traces/{b['tag']}.npz", allow_pickle=True)
        i = 0 if b['left'].startswith('A2') else 1          # the A2 player's robot
        me, opp = ('left', 'right')[i], ('right', 'left')[i]
        ref, sent = z['q_ref'][:, i], z['sent'][:, i]
        n = len(ref)
        over = np.zeros(n, bool)
        over[1:] = np.abs(np.diff(ref, axis=0)/STEP-sent[1:]).max(axis=1) > .03      # decision k: reference did not follow the action
        edges = np.diff(np.r_[0, over.astype(int), 0])
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        tot['bouts'] += 1; tot['decisions'] += n; tot['over'] += int(over.sum()); tot['spells'] += len(starts)
        tot['bouts_with'] += bool(len(starts))
        k_of = lambda tick: int(np.clip(round((tick-100)/20)-1, 0, n-1))
        for e in b.get('events') or []:
            k = k_of(e['tick'])
            if e['kind'] == 'foul' and e['point_to'] == [opp]:
                tot['fouls'] += 1
                tot['fouls_in'] += bool(over[max(0, k-1):k+2].any())
                tot['fouls_after'] += bool(not over[max(0, k-1):k+2].any() and over[max(0, k-25):k+2].any())
            elif e['kind'] == 'foul':
                tot['a1_fouls'] += 1
            elif e['kind'] == 'target_hit' and e['point_to'] == [me]:
                tot['hits'] += 1; tot['hits_in'] += bool(over[max(0, k-1):k+2].any())
        if not b['completed_30s']:
            tot['stops'] += 1
            inside = bool(over[-3:].any())
            tot['stops_in'] += inside
            c = ((b.get('stop') or {}).get('round_isolation') or {}).get('classification') or {}
            why = '+'.join(c.get('original_faults') or (b.get('stop') or {}).get('fault') or ['?'])
            if 'penetration' in why:
                why += ': '+'; '.join(c.get('contact_categories') or [])
            kinds.setdefault(why[:90], [0, 0]); kinds[why[:90]][0] += 1; kinds[why[:90]][1] += inside
t = tot
print(f"bouts {t['bouts']}, decisions {t['decisions']} ({t['decisions']*.02:.0f} s)")
print(f"release control moved the A2 player's reference in {t['over']} decisions ({100*t['over']/t['decisions']:.1f}% of the time), "
      f"{t['spells']} spells (mean {.02*t['over']/max(t['spells'], 1):.2f} s), in {t['bouts_with']} of {t['bouts']} bouts")
print(f"fouls charged to A2: {t['fouls']}; during such a spell {t['fouls_in']} ({100*t['fouls_in']/max(t['fouls'], 1):.0f}%), "
      f"within 0.5 s after one {t['fouls_after']} ({100*t['fouls_after']/max(t['fouls'], 1):.0f}%)")
print(f"hits by A2: {t['hits']}; during such a spell {t['hits_in']}")
print(f"stopped bouts: {t['stops']}; release control active at the stop in {t['stops_in']}")
for k, (a, b) in sorted(kinds.items(), key=lambda x: -x[1][0]):
    print(f"   {a:4d} stops, {b:4d} with release control active: {k}")
