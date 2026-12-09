"""Rendered bouts: deepest blade-through-blade overlap, and deepest overlap of a blade with its own robot's drawn link meshes."""
import json, glob, numpy as np, mujoco
m = mujoco.MjModel.from_binary_path('outputs/a2_scene/scene.mjb'); d = mujoco.MjData(m)
gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(m.ngeom)]
bname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or '' for b in range(m.nbody)]
owner = [bname[m.geom_bodyid[g]][:2] for g in range(m.ngeom)]
blade = {p: [g for g, n in enumerate(gname) if n.startswith(p) and 'shinai_blade_collision' in n] for p in ('a1', 'a2')}
drawn = {p: [g for g in range(m.ngeom) if owner[g] == p and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and 'shinai' not in gname[g]
             and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH] for p in ('a1', 'a2')}
print('drawn link meshes per robot', len(drawn['a1']), '| blade size (m)', m.geom_size[blade['a1'][0]].round(4), 'type', int(m.geom_type[blade['a1'][0]]))
ft = np.zeros(6)
for mf in sorted(glob.glob('media/a2_in_a1/*/manifest.json')):
    for tag, e in json.load(open(mf)).items():
        b = e['bout']; f = glob.glob(f'outputs/a2_in_a1/**/traces/{tag}.npz', recursive=True) or glob.glob(f'results/a2_in_a1/**/traces/{tag}.npz', recursive=True)
        if not f: continue
        q = np.load(f[0], allow_pickle=True)['qpos']; bb = (0., 0); own = {'a1': (1., 0, -1), 'a2': (1., 0, -1)}
        for k in range(0, len(q), 2):
            d.qpos[:] = q[k]; mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if 'blade' in gname[c.geom1] and 'blade' in gname[c.geom2] and owner[c.geom1] != owner[c.geom2] and c.dist < bb[0]: bb = (c.dist, k)
            if k % 10 == 0:
                for p in ('a1', 'a2'):
                    for g in blade[p][::7]:
                        for v in drawn[p]:
                            x = mujoco.mj_geomDistance(m, d, g, v, .02, ft)
                            if x < own[p][0]: own[p] = (x, k, v)
        who = {'a1': b['left'][:22], 'a2': b['right'][:22]}
        print(f"{mf.split('/')[2]:13s} {tag[-13:]} | blade through blade: deepest {-1000*bb[0]:5.1f} mm at {(bb[1]+1)*.02:5.2f} s | "
              + ' | '.join(f"{who[p]}: blade vs own drawn link {1000*own[p][0]:6.1f} mm at {(own[p][1]+1)*.02:5.2f} s (body {bname[m.geom_bodyid[own[p][2]]]})" for p in ('a1', 'a2')))
