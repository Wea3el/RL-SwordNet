"""Defence drill clips: does the attacker's blade enter a target ball, and does it pass through the defender's blade?
Kinematic replay of the recorded 20 ms states (media/*/NAME.states.npz); the bout itself was refereed every 1 ms."""
import json, sys, numpy as np, mujoco
m = mujoco.MjModel.from_binary_path('outputs/a2_scene/scene.mjb'); d = mujoco.MjData(m)
gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(m.ngeom)]
blade = {p: np.array([g for g, n in enumerate(gname) if n.startswith(p) and 'shinai_blade_collision' in n]) for p in ('a1', 'a2')}
def segs(p):
    ids = blade[p]; z = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]; c = d.geom_xpos[ids]; h = m.geom_size[ids, 1][:, None]
    return c-h*z, c+h*z, m.geom_size[ids, 0]
def axis(p):                                   # the blade as one line: its two extreme points
    s, e, _ = segs(p); pts = np.vstack([s, e]); u = pts-pts.mean(0); w = np.linalg.svd(u, full_matrices=False)[2][0]; t = u@w
    return pts[t.argmin()], pts[t.argmax()]
def line_params(p1, q1, p2, q2):               # closest points of the two infinite lines, as fractions along each blade
    a, b, r = q1-p1, q2-p2, p1-p2; A, B, C, D, E = a@a, a@b, b@b, a@r, b@r; den = A*C-B*B
    return (B*E-C*D)/den, (A*E-B*D)/den, float(r@np.cross(a, b))/np.sqrt(max(den, 1e-18))
for f in sys.argv[1:]:
    g = json.load(open(f.replace('.states.npz', '.game.json'))); z = np.load(f); q, t = z['qpos'], z['time_s']
    C = np.array(g['region_centers']['a2']); R = g['region_radius']       # the balls the right robot (attacker) aims at
    gap = np.full((len(q), 3), 9.); deep = (0., 0.); side = []; cross = []
    for k in range(len(q)):
        d.qpos[:] = q[k]; mujoco.mj_forward(m, d)
        s, e, r = segs('a2'); L = np.linalg.norm(e-s, axis=1); u = (e-s)/L[:, None]
        for j in range(3):                     # the referee's measure: exact distance to flat-ended cylinders (sim/a2_env.py _batched_distances)
            o = C[j]-s; ax = (o*u).sum(1); rad = np.linalg.norm(o-ax[:, None]*u, axis=1)
            gap[k, j] = np.hypot(np.maximum(0., rad-r), np.maximum(np.maximum(0., -ax), ax-L)).min()-R
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} & set(blade['a1']) and {c.geom1, c.geom2} & set(blade['a2']) and c.dist < deep[0]: deep = (c.dist, t[k])
        side.append(line_params(*axis('a1'), *axis('a2')))
    for k in range(1, len(q)):
        (s0, u0, v0), (s1, u1, v1) = side[k-1], side[k]
        if v0*v1 < 0 and all(0 < x < 1 for x in (s0, u0, s1, u1)): cross.append((t[k], s1, u1))
    print(f"{f.split('/')[-1][:-11]:22s} outcome {g['outcome']:8s} recorded entries {len(g['entries'])} | attacker blade to its balls, closest (mm, minus = inside): "
          + ', '.join(f"{n} {1000*gap[:, j].min():+.0f} at {t[gap[:, j].argmin()]:.2f} s" for j, n in enumerate(g['regions']))
          + f" | goal {g['public_goal']}: within 20 mm for {.02*(gap[:, g['regions'].index(g['public_goal'])] < .02).sum():.2f} s, referee's own closest {1000*g['evaluator_row']['min_threat_clearance_m']:+.1f} mm | blade in blade, deepest {-1000*deep[0]:.1f} mm at {deep[1]:.2f} s | blade lines swap sides inside both blades: {len(cross)}"
          + (' at ' + ', '.join(f'{a:.2f} s' for a, _, _ in cross[:8]) if cross else ''))
