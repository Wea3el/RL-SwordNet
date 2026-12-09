"""The A1 release's environment for two continuous players, served to A2's trainer over a pipe.

A2's trainer (sim.a2_train --env a1release) cannot import the release: both code bases need
the package name ``sim``. This script runs in its own process with only the release's code
(run it by path with ``python -I -B``), builds the release's unmodified environment with
kind="a2" (both robots are continuous players, the release's own command path, referee and
stop rules) and answers reset / step requests. Nothing of the release is edited or patched;
the bytes are verified with the release's own ``verify_release`` before the environment is built.

Protocol: length-prefixed pickles of plain Python and numpy values, requests on stdin and
answers on the original stdout (anything the release prints goes to stderr).
  ('reset',)            -> {'obs': 2 x 89 public values, 'q', 'q_ref'}
  ('step', 2 x 7 array) -> {'obs', 'done', 'status', 'invalid', 'disposition', 'time_s', 'score',
                            'reward', 'events', 'unresolved', 'faults', 'q', 'q_ref'}
  'q' and 'q_ref' are each robot's own measured joint positions and own accepted reference (2 x 7, rad),
  read from the environment as tools/a2_in_a1_env.py does; A2's own reference limiter needs them
  (sim/a2_a1env.py, governor). The first answer ('ready') carries the joint limits of the scene.
  ('close',)            -> process exits
An exception inside the environment is answered with {'error': ...} and the environment is rebuilt.

  python -I -B tools/a2_a1env_server.py RELEASE_DIR             # serve
  python -I -B tools/a2_a1env_server.py RELEASE_DIR --identify  # print the release receipt and the physics as JSON
  python -I -B tools/a2_a1env_server.py RELEASE_DIR --time N [SCALE]   # N random-action decisions: time per reset, step and bout end
"""
import importlib.util
import json
import os
import pickle
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np

SLOTS = ('a1', 'a2')


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def public(obs):
    out = np.stack([np.asarray(obs[s], np.float64) for s in SLOTS])
    if out.shape != (2, 89) or not np.isfinite(out).all():
        raise ValueError(f'expected 89 finite public values per robot, got {out.shape}')
    return out


def own_state(env):
    """Each robot's own measured joint positions and own accepted reference (2 x 7, rad)."""
    physics = env.physics
    return {'q': np.stack([np.asarray(physics.scene.data.qpos[physics.scene.agents[s]['qpos_ids']], np.float64) for s in SLOTS]),
            'q_ref': np.stack([np.asarray(physics.q_ref[s], np.float64) for s in SLOTS])}


def stop_contact(info, parts):
    """For a stop over a contact that went too deep: the release's own record of why and of the
    deepest contact (its category and whose parts touched), or None. Read from the stop's evidence."""
    try:
        v = info.get('interaction_validity')
        if not isinstance(v, dict):
            v = info['round_isolation']['evidence']['original_result']['interaction_validity']
        d = v['deepest_contact']
        depth = d.get('distance_m')
        return {'reasons': [str(r) for r in v['reasons']], 'category': str(d['category']),
                'parts': [list(parts.get(str(g), ('?', '?'))) for g in d['geoms']],
                'depth_m': -float(depth) if isinstance(depth, (int, float)) else None}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def discard_reason(info, contact):
    """Short reason of a round the release returned no observation for: its own round discard
    (status isolated_round_discard) or an invalid stop it could not classify (status invalid)."""
    try:
        iso = info.get('round_isolation')
        c = iso.get('classification', {}) if isinstance(iso, dict) else {}
        why = (contact or {}).get('reasons') or c.get('original_faults') or info.get('original_faults') or info.get('fault') \
            or [c.get('reason')]
        why = why if isinstance(why, (list, tuple)) else [why]
        return f"{info.get('status')}:"+'+'.join(sorted(str(x) for x in why))
    except (KeyError, TypeError, AttributeError):
        return 'unknown'


def answer(obs, done, info, parts=None):
    """What A2's trainer needs from one step, in plain values."""
    score = info.get('score') or info.get('score_at_invalid_stop') or {}
    isolation = info.get('round_isolation') if isinstance(info.get('round_isolation'), dict) else {}
    reward = info.get('rl_reward') or {}
    return {'obs': public(obs), 'done': bool(done), 'status': str(info.get('status')), 'invalid': bool(info.get('invalid')),
            'disposition': isolation.get('disposition'), 'time_s': float(info.get('match_time_s', np.nan)),
            'score': [int(score.get(s, 0)) for s in SLOTS], 'reward': [float(reward.get(s, np.nan)) for s in SLOTS],
            # (kind, robots credited with the point): 'target_hit' credits the hitter, 'foul' the opponent of the fouler
            'events': [(str(e.get('kind')), [str(s) for s in e.get('credited_slots', [])]) for e in info.get('timed_events', [])],
            'unresolved': len(info.get('unresolved_contact_events', [])),
            'faults': [str(f) for f in (info.get('original_faults') or info.get('fault') or [])] if done else [],
            'stop_contact': stop_contact(info, parts or {}) if done else None,
            'rebuild': bool(info.get('requires_environment_rebuild'))}


def main():
    root = Path(sys.argv[1]).resolve()
    mode = sys.argv[2] if len(sys.argv) > 2 else 'serve'
    chan_out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)                                   # the release's own prints must not reach the pipe
    sys.stdout = sys.stderr
    peer = load_module(root/'peer.py', 'a1_release_peer')
    receipt = peer.verify_release(root)
    peer._activate_runtime(root)
    from sim.a1_isolation_candidate import make_graph_env as factory

    def build():
        return factory(root/'scene', kind='a2', graph_slot='a1')
    env = build()

    if mode == '--identify':
        fp = load_module(Path(__file__).resolve().parent/'a2_physics_fingerprint.py', 'a2_physics_fingerprint')
        env.reset()
        f = fp.fingerprint(env.physics.scene.model, root/'scene'/'scene.mjb')
        _, _, _, info = env.step({s: np.zeros(7) for s in SLOTS})
        keys = ('timed_scoring_version', 'reward_contract', 'research_training_authorized', 'deployment',
                'interaction_candidate_version', 'interaction_candidate_only', 'prefix_boundary')
        profile = info.get('timed_scoring_profile') or {}
        out = {'release': str(root), 'release_receipt': plain(receipt), 'environment': 'sim.a1_isolation_candidate.make_graph_env(kind="a2")',
               'mujoco_version': f['mujoco_version'], 'integrator': f['integrator'], 'timestep_s': f['timestep_s'],
               'scene_mjb_sha256': f['scene_mjb_sha256'], 'live_model_digest': f['live_model_digest'],
               'release_labels': {**{k: plain(info.get(k)) for k in keys if k in info},
                                  **{f'profile_{k}': plain(profile.get(k)) for k in
                                     ('admitted_to_training', 'admitted_to_formal_comparison', 'profile_version',
                                      'public_observation_version', 'continuous_public_observation_size')}}}
        chan_out.write(json.dumps(out, indent=1).encode()); chan_out.flush()
        env.close()
        return
    if mode == '--time':
        # N decisions with small random actions: where the time goes (reset, ordinary step, the step that ends a bout)
        import resource
        n, rng, steps = int(sys.argv[3]), np.random.default_rng(0), 0
        scale = float(sys.argv[4]) if len(sys.argv) > 4 else .5
        t = {'reset': [], 'step': [], 'last_step': []}
        t0 = time.time(); env.reset(); t['reset'].append(time.time()-t0)
        start = time.time()
        while steps < n:
            t0 = time.time()
            _, _, done, _ = env.step({s: np.clip(scale*rng.standard_normal(7), -1., 1.) for s in SLOTS})
            t['last_step' if done else 'step'].append(time.time()-t0)
            steps += 1
            if done:
                t0 = time.time(); env.reset(); t['reset'].append(time.time()-t0)
        out = {'decisions': steps, 'bouts_ended': len(t['last_step']), 'decisions_per_s_overall': steps/(time.time()-start),
               **{f'{k}_mean_s': float(np.mean(v)) if v else None for k, v in t.items()},
               **{f'{k}_max_s': float(np.max(v)) if v else None for k, v in t.items()},
               'max_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6}
        chan_out.write(json.dumps(out, indent=1).encode()); chan_out.flush()
        env.close()
        return

    def send(obj):
        data = pickle.dumps(obj, 4)
        chan_out.write(struct.pack('<I', len(data))+data)
        chan_out.flush()

    def recv():
        head = sys.stdin.buffer.read(4)
        if len(head) < 4:
            return None
        return pickle.loads(sys.stdin.buffer.read(struct.unpack('<I', head)[0]))

    try:                                            # whose part a contact geometry is, from the release's own catalogue
        from sim.settled_contact_ledger import component_catalog
        model = env.physics.scene.model
        parts = {str(model.geom(g).name): (str(v[0]), str(v[1])) for g, v in component_catalog(model).items()}
    except Exception:
        parts = {}

    send({'ready': True, 'release_id': plain(receipt).get('release_id') if isinstance(receipt, dict) else str(receipt),
          'joint_low': np.asarray(env.physics.lo, np.float64).copy(), 'joint_high': np.asarray(env.physics.hi, np.float64).copy()})
    while True:
        msg = recv()
        if msg is None or msg[0] == 'close':
            break
        try:
            if msg[0] == 'reset':
                obs = env.reset()
                send({'obs': public(obs), **own_state(env)})
            elif msg[0] == 'step':
                a = np.clip(np.asarray(msg[1], np.float64), -1., 1.)
                obs, _, done, info = env.step({s: a[i].copy() for i, s in enumerate(SLOTS)})
                if obs is None and done and isinstance(info, dict):
                    # The release's own verdict (status isolated_round_discard): the contact or numerical evidence
                    # of this round cannot be trusted, so the whole round is discarded and the environment rebuilt.
                    contact = stop_contact(info, parts)
                    err = {'error': discard_reason(info, contact), 'discard': True, 'stop_contact': contact,
                           'release_status': str(info.get('status'))}
                    env.close()
                    env = build()
                    send(err)
                    continue
                out = {**answer(obs, done, info, parts), **own_state(env)}
                if out['rebuild']:
                    env.close()
                    env = build()
                send(out)
            else:
                raise ValueError(f'unknown request {msg[0]!r}')
        except Exception as exc:                    # keep the failure, start from a fresh environment
            err = {'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()[-2000:]}
            try:
                env.close()
            except Exception:
                pass
            env = build()
            send(err)
    env.close()


if __name__ == '__main__':
    main()
