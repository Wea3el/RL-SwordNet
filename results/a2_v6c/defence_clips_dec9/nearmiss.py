"""Defence evaluation of Dec 7 (C2): of the games that ended with no hit in 8 s, how close did the attacker's blade come to the ball?
Reads the evaluator's own rows (min_threat_clearance_m is the referee's measure). Run: python results/a2_v6c/defence_clips_dec9/nearmiss.py"""
import json, collections
g = json.load(open('outputs/a2_eval/v6c_final/gate_c2_v2attackers.json'))['games']
for d in sorted({r['defender'] for r in g}):
    for goal in ('left', 'right', 'upper'):
        rows = [r for r in g if r['defender'] == d and r['goal'] == goal]
        t = [r for r in rows if r['outcome'] == 'timeout']
        c = sorted(1000*r['min_threat_clearance_m'] for r in t)
        print(f"{d.replace('outputs/a2_runs/', '')[:34]:34s} {goal:5s} games {len(rows):2d} | outcomes {dict(collections.Counter(r['outcome'] for r in rows))} | no hit in 8 s: {len(t):2d}, of these closest approach under 10 mm: {sum(x < 10 for x in c):2d}, under 50 mm: {sum(x < 50 for x in c):2d}, median {c[len(c)//2] if c else float('nan'):.0f} mm, with blade contact {sum(r['weapon_contact_ticks'] > 0 for r in t)}")
