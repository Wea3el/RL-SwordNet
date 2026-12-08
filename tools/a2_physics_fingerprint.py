"""Which physics does an environment actually run? A fingerprint of the live MuJoCo model.

Both the A2 environment and the A1 release environment start from one compiled scene
file (scene.mjb) and may edit the model at run time (contact stiffness, options). This
records, for a live model: the MuJoCo version, every solver option, every model array
that differs from the scene file as loaded from disk (with the geoms concerned), and a
digest over all options and arrays. Two environments with the same digest and the same
MuJoCo version integrate the same equations.

No project imports at module level, so the A1 release runtime can load this file by path
(tools/a2_in_a1_env.py does). As a command it fingerprints the A2 environment:

  python -m tools.a2_physics_fingerprint --contacts shared c2 a1c --out physics_a2_env.json
"""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def _arrays(model):
    for name in sorted(dir(model)):
        if name.startswith('_'):
            continue
        try:
            value = getattr(model, name)
        except Exception:
            continue
        if isinstance(value, np.ndarray):
            yield name, value


def _options(model):
    out = {}
    for name in sorted(dir(model.opt)):
        if name.startswith('_'):
            continue
        value = getattr(model.opt, name)
        if callable(value):
            continue
        out[name] = value.tolist() if isinstance(value, np.ndarray) else value.item() if isinstance(value, np.generic) else value
    return out


def fingerprint(model, scene_mjb):
    """``model``: the environment's live MjModel. ``scene_mjb``: the file it was loaded from."""
    scene_mjb = Path(scene_mjb)
    pristine = mujoco.MjModel.from_binary_path(str(scene_mjb))
    opt, base_opt = _options(model), _options(pristine)
    digest = hashlib.sha256(json.dumps(opt, sort_keys=True, default=str).encode())
    changed, base = {}, dict(_arrays(pristine))
    for name, a in _arrays(model):
        digest.update(name.encode()); digest.update(str(a.shape).encode()); digest.update(np.ascontiguousarray(a).tobytes())
        b = base.get(name)
        if b is None or a.shape != b.shape or np.ascontiguousarray(a).tobytes() != np.ascontiguousarray(b).tobytes():
            entry = {'shape': list(a.shape)}
            if b is not None and a.shape == b.shape and a.ndim >= 1 and a.shape[0] == model.ngeom and name.startswith('geom_'):
                rows = np.flatnonzero((a.reshape(model.ngeom, -1) != b.reshape(model.ngeom, -1)).any(1))
                groups = {}
                for g in rows:
                    key = json.dumps([np.asarray(b[g]).tolist(), np.asarray(a[g]).tolist()])
                    groups.setdefault(key, []).append(model.geom(int(g)).name)
                entry['geoms'] = [{'scene_file_value': json.loads(k)[0], 'live_value': json.loads(k)[1],
                                   'count': len(v), 'geoms': sorted(v)} for k, v in sorted(groups.items())]
            elif b is not None and a.shape == b.shape and a.size <= 64:
                entry.update(scene_file_value=b.tolist(), live_value=a.tolist())
            changed[name] = entry
    integrator = mujoco.mjtIntegrator(int(model.opt.integrator)).name
    return {'mujoco_version': mujoco.__version__,
            'scene_mjb': str(scene_mjb), 'scene_mjb_sha256': hashlib.sha256(scene_mjb.read_bytes()).hexdigest(),
            'timestep_s': float(model.opt.timestep), 'integrator': integrator,
            'solver': mujoco.mjtSolver(int(model.opt.solver)).name, 'cone': mujoco.mjtCone(int(model.opt.cone)).name,
            'options': opt, 'options_changed_from_scene_file': {k: {'scene_file_value': base_opt.get(k), 'live_value': v}
                                                                for k, v in opt.items() if base_opt.get(k) != v},
            'arrays_changed_from_scene_file': changed,
            'sizes': {'nq': int(model.nq), 'nv': int(model.nv), 'nu': int(model.nu), 'ngeom': int(model.ngeom), 'nbody': int(model.nbody)},
            'joint_range_rad': model.jnt_range.tolist(), 'actuator_force_range': model.actuator_forcerange.tolist(),
            'live_model_digest': digest.hexdigest()}


def controller(physics):
    """Clocks and command limits of an A2Duel-like environment object (either code base)."""
    cfg = getattr(physics, 'cfg', None)
    out = {'physics_ticks_per_control': 10, 'controls_per_decision': 2}
    for name in ('episode_s', 'max_reference_speed_rad_s', 'tracking_leash_rad', 'joint_margin_rad'):
        if cfg is not None and hasattr(cfg, name):
            value = getattr(cfg, name)
            out[name] = list(value) if isinstance(value, (tuple, list)) else value
    for name in ('reference_mode', 'episode_ticks'):
        if hasattr(physics, name):
            out[name] = getattr(physics, name)
    if hasattr(physics, 'caps'):
        out['actuator_caps_nm'] = np.asarray(physics.caps).tolist()
    rt = getattr(physics, 'rt', None)
    if isinstance(rt, dict):
        out['runtime_limits'] = {k: v for k, v in rt.items() if isinstance(v, (int, float, str, bool))}
    return out


def main():
    import argparse
    from sim.a2_env import A2Config, A2Duel, contact_label, contact_solref
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--contacts', nargs='+', default=['shared', 'c2', 'a1c'])
    p.add_argument('--scene', default=str(Path(__file__).resolve().parents[1]/'outputs/a2_scene'))
    p.add_argument('--out', required=True)
    a = p.parse_args()
    report = {}
    for c in a.contacts:
        env = A2Duel(a.scene, A2Config(match=True, blade_contact_solref=contact_solref(c)))
        obs = env.reset()
        from sim.a2_env import PUBLIC_OBS
        report[c] = {'label': contact_label(contact_solref(c)), **fingerprint(env.scene.model, Path(a.scene)/'scene.mjb'),
                     'controller': controller(env),
                     # the 89 public values at the start of a match, per robot (to check an adapter against)
                     'reset_public_observation': {s: obs[s][PUBLIC_OBS].tolist() for s in ('a1', 'a2')}}
        f = report[c]
        print(c, f['mujoco_version'], f['integrator'], f['timestep_s'], f['live_model_digest'][:16],
              {k: [(g['live_value'], g['count']) for g in v.get('geoms', [])] for k, v in f['arrays_changed_from_scene_file'].items()},
              f['options_changed_from_scene_file'])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
