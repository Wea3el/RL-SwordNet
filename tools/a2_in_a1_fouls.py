"""Which contacts are present at the fouls charged to A2, or to A1 with FOULS_OF=A1 (kinematic replay of recorded joint positions; penetrating contacts only)."""
import json, os, re, sys, collections
ME = os.environ.get('FOULS_OF', 'A2'); OPP = 'A1' if ME == 'A2' else 'A2'   # in the loop, a2/mine are ME's side
import numpy as np, mujoco
m = mujoco.MjModel.from_binary_path('outputs/a2_scene/scene.mjb'); d = mujoco.MjData(m)
name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or '?'
def part(n):
    n = re.sub(r'^a[12]_', '', n)
    if 'shinai_blade' in n: return 'blade'
    if 'shinai_guard' in n: return 'sword guard'
    if 'shinai' in n: return 'sword handle'
    return re.sub(r'_collision.*', '', n)
def contacts(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); out = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= 0: continue
        a, b = name(c.geom1), name(c.geom2)
        if 'floor' in (a, b):
            o = b if a == 'floor' else a; out.append(('floor', o[:2], 'floor', part(o))); continue
        if a[:2] != b[:2]:
            pa, pb = part(a), part(b)
            if pa == 'blade' and pb == 'blade' or {pa, pb} == {'blade', 'sword guard'}: continue
            out.append(('cross', None, a, b))
        else: out.append(('self', a[:2], part(a), part(b)))
    return out
print('arm proxies:', sorted({re.sub(r'^a[12]_','',name(g)) for g in range(m.ngeom) if 'arm_proxy' in name(g)}))
for run in sys.argv[1:]:
    rows = [json.loads(l) for l in open(run+'/bouts.jsonl')]
    cls, pairs, n = collections.Counter(), collections.Counter(), 0
    for b in rows:
        q = np.load(f"{run}/traces/{b['tag']}.npz", allow_pickle=True)['qpos']
        a2 = 'left' if b['left'].startswith(ME) else 'right'; a1 = 'right' if a2 == 'left' else 'left'
        mine = {'left': 'a1', 'right': 'a2'}[a2]                # model prefix of the robot A2 plays
        for e in b['events']:
            if e['kind'] != 'foul' or a1 not in e['point_to']: continue
            double = len(e['point_to']) == 2
            n += 1; k0 = int(round(e['tick']/20))-1; seen = set()
            for k in range(max(0, k0-6), min(len(q), k0+3)):
                for kind, owner, a, b2 in contacts(q[k]):
                    if kind == 'cross':
                        x, y = (a, b2) if a.startswith(mine) else (b2, a)
                        seen.add(('cross', f'{ME} {part(x)} on {OPP} {part(y)}'))
                    else:
                        who = ME if owner == mine else OPP
                        seen.add((f'{who} {kind}', f"{who} {kind}: {' / '.join(sorted((a, b2)))}"))
            kinds = {k for k, _ in seen}
            key = ('double foul: ' if double else '') + (' + '.join(sorted(kinds)) if kinds else 'nothing found in the replay')
            cls[key] += 1
            for _, p in seen: pairs[p] += 1
    print(f"\n{run}: fouls charged to {ME}: {n}")
    for k, v in cls.most_common(): print(f"  {v:4d}  {k}")
    print('  contact pairs seen at those fouls:')
    for k, v in pairs.most_common(8): print(f"     {v:4d}  {k}")
