"""Rendered bouts: (1) how the blade moves before each hit (poke or swing), (2) how deep each sword overlaps its own arm."""
import json, glob, re, collections, numpy as np, mujoco
m = mujoco.MjModel.from_binary_path('outputs/a2_scene/scene.mjb'); d = mujoco.MjData(m)
gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(m.ngeom)]
R = {}
for pre in ('a1', 'a2'):
    blade = [g for g, n in enumerate(gname) if n.startswith(pre) and 'shinai_blade_collision' in n]
    guard = [g for g, n in enumerate(gname) if n.startswith(pre) and 'shinai_guard_collision' in n][0]
    prox = [g for g, n in enumerate(gname) if n.startswith(pre) and 'arm_proxy' in n]
    R[pre] = (blade, guard, prox)
print('blade geoms per robot', len(R['a1'][0]), '| arm proxies', [gname[g][3:] for g in R['a1'][2]])
for pre in ('a1', 'a2'):
    b0 = R[pre][0][0]
    print(pre, 'blade collides with own', [gname[p][3:] for p in R[pre][2] if (m.geom_contype[b0] & m.geom_conaffinity[p]) or (m.geom_contype[p] & m.geom_conaffinity[b0])],
          '| guard with own', [gname[p][3:] for p in R[pre][2] if (m.geom_contype[R[pre][1]] & m.geom_conaffinity[p]) or (m.geom_contype[p] & m.geom_conaffinity[R[pre][1]])])
def pose(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
def blade_line(pre):
    blade, guard, _ = R[pre]; g = d.geom_xpos[guard].copy(); P = d.geom_xpos[blade]
    tip = P[np.argmax(np.linalg.norm(P-g, axis=1))].copy(); ax = tip-g
    return tip, ax/np.linalg.norm(ax)
hits = collections.defaultdict(list); deep = []
ft = np.zeros(6)
for mf in sorted(glob.glob('media/a2_in_a1/*/manifest.json')):
    for tag, b in json.load(open(mf)).items():
        b = b.get('bout', b) if 'left' not in b else b
        if 'left' not in b: b = next(v for v in b.values() if isinstance(v, dict) and 'left' in v)
        f = glob.glob(f'outputs/a2_in_a1/**/traces/{tag}.npz', recursive=True) or glob.glob(f'results/a2_in_a1/**/traces/{tag}.npz', recursive=True)
        if not f: continue
        q = np.load(f[0], allow_pickle=True)['qpos']; who = {'left': ('a1', b['left']), 'right': ('a2', b['right'])}
        for e in b['events']:                                   # (1) blade motion in the 0.2 s before a hit
            if e['kind'] != 'target_hit': continue
            k = min(len(q)-1, int(round(e['tick']/20))-1)
            for side in e['point_to']:
                pre, name = who[side]
                pose(q[max(0, k-10)]); t0, a0 = blade_line(pre); pose(q[k]); t1, a1 = blade_line(pre)
                mv = t1-t0; along = abs(mv @ a1); perp = np.linalg.norm(mv-(mv @ a1)*a1)
                hits['A1' if name.startswith('A1') else 'A2'].append((np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1))), along, perp, np.linalg.norm(mv)/.2))
        worst = {'a1': (0., 0, ''), 'a2': (0., 0, '')}; con = collections.Counter(); over = {'a1': 0, 'a2': 0}
        for k in range(0, len(q), 5):                           # (2) blade against its own arm proxies
            pose(q[k])
            for i in range(d.ncon):
                c = d.contact[i]; a, b2 = gname[c.geom1], gname[c.geom2]
                if a[:2] == b2[:2] and c.dist < 0: con[a[:2]] += 1
            for pre in ('a1', 'a2'):
                blade, _, prox = R[pre]; dmin, pg = 1., ''
                for p in prox:
                    for g in blade[::5]:
                        x = mujoco.mj_geomDistance(m, d, g, p, .05, ft)
                        if x < dmin: dmin, pg = x, gname[p][3:]
                if dmin < -.005: over[pre] += 1
                if dmin < worst[pre][0]: worst[pre] = (dmin, k, pg)
        n = len(range(0, len(q), 5))
        for side in ('left', 'right'):
            pre, name = who[side]
            deep.append((mf.split('/')[2], tag[-28:], side, name[:24], f"deepest blade/own-arm overlap {-1000*worst[pre][0]:5.1f} mm at {(worst[pre][1]+1)*.02:5.2f} s ({worst[pre][2]})",
                         f">5 mm overlap {100*over[pre]/n:4.1f}% of the bout", f"self-contact steps {con[pre]}"))
for r in deep: print(*r, sep=' | ')
for k, v in hits.items():
    v = np.array(v)
    print(f"{k}: {len(v)} hits | blade turns in the 0.2 s before the hit: median {np.median(v[:,0]):.1f} deg (25-75%: {np.percentile(v[:,0],25):.1f}-{np.percentile(v[:,0],75):.1f}) | tip travel along the blade {100*np.median(v[:,1]):.1f} cm, across {100*np.median(v[:,2]):.1f} cm | tip speed {np.median(v[:,3]):.2f} m/s")
