"""Package a frozen A2 policy for the other side of the A1-vs-A2 test.

Writes OUT_DIR/
  policy.npz                 plain arrays: the actor (three linear layers, tanh between),
                             log_std and the observation normalisation (mean, std)
  manifest.json              what the numbers mean: every observation entry, the
                             normalisation, action scaling and command governor, clocks,
                             the physics and rules the policy was trained under, training
                             arguments, code version and SHA-256 of every file
  a2_policy_standalone.py    numpy-only reference: observation -> action -> joint targets
and checks that the numpy forward pass and governor reproduce sim.a2_train.Policy and
sim.a2_env.govern.

Usage: python -m tools.a2_export_policy CHECKPOINT OUT_DIR [--name NAME] [--run RUN_DIR]
RUN_DIR: the training run (its config.json is copied in); default: found from the path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.a2_env import (MATCH_RULE_VERSION, OBS_DIM, PUBLIC_OBS, REARM_CLEAR_M, REARM_TICKS, SAFETY_FAULTS,  # noqa: E402
                        A2Config, A2Duel, govern, observation_layout)
from sim.a2_train import Policy  # noqa: E402
from tools.a2_policy_standalone import A2Policy, Governor  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
git = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.rstrip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint')
    p.add_argument('out')
    p.add_argument('--name')
    p.add_argument('--run', help='training run directory holding config.json')
    p.add_argument('--scene', default=str(ROOT/'outputs/a2_scene'))
    a = p.parse_args()
    ckpt, out = Path(a.checkpoint), Path(a.out)
    snap = torch.load(ckpt, weights_only=False)
    policy = Policy(snap['actor'], snap['norm'])
    out.mkdir(parents=True, exist_ok=True)
    st = {k: v.numpy() for k, v in snap['actor'].items()}
    np.savez(out/'policy.npz', w0=st['mu.0.weight'], b0=st['mu.0.bias'], w1=st['mu.2.weight'], b1=st['mu.2.bias'],
             w2=st['mu.4.weight'], b2=st['mu.4.bias'], log_std=st['log_std'],
             norm_mean=np.asarray(snap['norm']['mean'], np.float64), norm_std=np.asarray(snap['norm']['std'], np.float64))
    shutil.copy(ROOT/'tools/a2_policy_standalone.py', out/'a2_policy_standalone.py')
    env, cfg = A2Duel(a.scene), A2Config()
    step = cfg.max_reference_speed_rad_s*.01
    run = Path(a.run) if a.run else next((d for d in (ckpt.parent, ckpt.parent.parent) if (d/'config.json').exists()), None)
    training = json.loads((run/'config.json').read_text()) if run else None
    manifest = {
        'name': a.name or ckpt.stem,
        'source_checkpoint': {'path': str(ckpt), 'sha256': sha(ckpt), 'update': snap.get('update')},
        'policy': {'inputs': policy.dim, 'reads': f'observation entries [0, {policy.dim})',
                   'reads_match_state': policy.dim >= OBS_DIM,
                   'network': 'inputs -> 256 tanh -> 256 tanh -> 7 (w0,b0,w1,b1,w2,b2 in policy.npz, y = W x + b)',
                   'frozen_test_action': 'the network output (mean); sampled = mean + exp(clip(log_std, -3, 0.5)) * N(0, 1)'},
        'observation': {
            'entries': observation_layout(), 'total_entries': OBS_DIM,
            'public_89': {'policy_input_index_of_each_public_entry': [int(i) for i in PUBLIC_OBS],
                          'note': 'public entry k is policy input PUBLIC_OBS[k]: the first 83 are identical, public 83..88 '
                                  '(score, can-score, re-arm progress) are policy inputs 85..90; policy inputs 83,84 '
                                  '(A2 task-mode flags) are not public and are 1,1 in every match'},
            'private_to_a2': 'entries 28:49 are A2\'s own control state (reference error, last action, governed axes)',
            'frame': 'positions/velocities in the observer frame: (world - own base) * (1,1,1) for the robot at x = 0 '
                     'and * (-1,-1,1) for the robot at x = base distance; both see themselves at the origin facing +x',
            'joint_mid_rad': env.mid.tolist(), 'joint_half_range_rad': env.half.tolist(),
            'bases_world_m': {s: env.base[s].tolist() for s in env.base},
            'region_centres_attacked_by_world_m': {s: env.region_centers[s].tolist() for s in env.region_centers},
            'region_radius_m': env.region_radius,
            'normalisation': 'x = clip((obs - norm_mean) / norm_std, -10, 10); arrays in policy.npz'},
        'action': {
            'meaning': '7 values, J0..J6, clipped to [-1, 1]: a joint-target increment request',
            'decision_period_s': .02, 'control_period_s': .01, 'physics_timestep_s': .001, 'integrator': 'RK4',
            'scaling': 'each 10 ms control period: desired = q_ref + action * max_reference_step; one action is used '
                       'for the two control periods of its 20 ms decision',
            'max_reference_speed_rad_s': cfg.max_reference_speed_rad_s, 'max_reference_step_rad_per_control_period': step,
            'tracking_leash_rad': cfg.tracking_leash_rad, 'joint_margin_rad': list(cfg.joint_margin_rad),
            'reference_interval_rad': {'low': env.interior[0].tolist(), 'high': env.interior[1].tolist()},
            'governor': 'q_ref = clip(desired, max(low, q_ref - step, min(q_ref, q - leash)), '
                        'min(high, q_ref + step, max(q_ref, q + leash))); q = measured joint position',
            'initial_reference_rad': env.guard.tolist(),
            'low_level': 'q_ref goes to the shared position controller (sim.manual_duel.position_control)'},
        'trained_under': {'physics': (training or {}).get('physics', 'unknown'),
                          'rules': (training or {}).get('match_rule_version', 'first touch ends the bout (v1-v6 stages)'),
                          'training_config': training},
        'match_rules_implemented_in_this_code': {
            'version': MATCH_RULE_VERSION, 'rearm_clear_m': REARM_CLEAR_M, 'rearm_hold_ms': REARM_TICKS,
            'safety_stop_faults': list(SAFETY_FAULTS)},
        'code': {'git_commit': git('rev-parse', 'HEAD'), 'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
                 'uncommitted_changes': git('status', '--short', '--', 'sim', 'tools').splitlines(),
                 'sha256': {f: sha(ROOT/f) for f in ('sim/a2_env.py', 'sim/a2_train.py', 'tools/a2_policy_standalone.py')}},
    }
    manifest['files_sha256'] = {f: sha(out/f) for f in ('policy.npz', 'a2_policy_standalone.py')}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    # self-check: the bundle alone reproduces the policy and the governor
    rng = np.random.default_rng(0)
    plain, worst = A2Policy(out), 0.
    for _ in range(200):
        obs = rng.normal(size=OBS_DIM).astype(np.float32)
        worst = max(worst, float(np.abs(plain.action(obs)-policy.act(obs, rng, True)[0]).max()))
    gov = Governor(out)
    for _ in range(2000):
        r = rng.uniform(env.interior[0], env.interior[1])
        q, act = np.clip(r+rng.normal(0, .15, 7), env.lo, env.hi), rng.uniform(-1.5, 1.5, 7)
        gov.q_ref = r.copy()
        ref, flags = govern(q, r, np.clip(act, -1, 1), env.interior, step, cfg.tracking_leash_rad)
        assert np.array_equal(gov.step(q, act), ref) and np.array_equal(gov.governed, flags)
    assert worst < 1e-5, worst
    print(f'{out}: {manifest["name"]}, {policy.dim} inputs, reads match state: {policy.dim >= OBS_DIM}; '
          f'numpy forward within {worst:.1e} of the torch policy, governor identical')


if __name__ == '__main__':
    main()
