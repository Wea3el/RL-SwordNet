"""Strict, opt-in local motion repairs with explicit schema scope.

Schema 1 admits only attacks 3/4/6 with exact original knot clocks. Schema 2
additionally permits 3..9-knot interior shaping of preparations 15/27, keeping
their exact endpoint poses and total clocks. Neither schema changes controls.

Frozen package assets, graph topology, node coordinates, timing, physics,
observation, reward and referee remain unchanged. A valid patch is numerical
input validation, NOT a certificate of attack effectiveness or training
admission. Old case/motion evidence does not certify the patched trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .a1_graph_env import A1GraphEnv, SELECTED_RELEASE_SHA256
from .a1_release import (DEFAULT_PACKAGE, MAX_FILE_BYTES, REFERENCE_SPEED_CEILING_RAD_S,
                         _json, _numeric, load_release)
from .feedback_policy import GraphAction, SkillGraphExecutor
from .joint_constraints import load_joint_constraints, model_joint_ranges_rad
from .motion_spline import C2JointSpline

STATUS = 'candidate_not_final_adopted'
PATCH_VERSION = 'a1_local_attack_repair_v1'
MOTION_PATCH_VERSION = 'a1_local_motion_repair_v2'
ALLOWED_ACTIONS = {'cut_down_right_to_left': 3, 'cut_up_left_to_right': 4, 'thrust_center': 6}
PREPARATION_ACTIONS = {'upright_side_ready_to_parry_left_ready': 15,
                       'upright_side_ready_to_withdrawn_right_low_v2f': 27}
TOP_FIELDS = {'schema_version', 'status', 'baseline_manifest_sha256', 'actions'}
ACTION_FIELDS = {'knot_time_s', 'knot_qpos', 'coefficients'}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _parse(raw, release):
    if not isinstance(raw, bytes) or len(raw) > MAX_FILE_BYTES:
        raise ValueError('Patch must contain bounded exact JSON bytes')
    value = _json(raw, 'attack patch')
    if set(value) != TOP_FIELDS or type(value['schema_version']) is not int or value['schema_version'] not in (1, 2) \
            or value['status'] != STATUS:
        raise ValueError('Exact candidate motion-patch schema 1 or 2 required; unknown fields are forbidden')
    schema = value['schema_version']
    allowed = ALLOWED_ACTIONS if schema == 1 else dict(ALLOWED_ACTIONS, **PREPARATION_ACTIONS)
    manifest_sha = _sha(release.manifest_bytes)
    if manifest_sha != SELECTED_RELEASE_SHA256 or value['baseline_manifest_sha256'] != manifest_sha:
        raise ValueError('Attack patch must bind the exact selected baseline manifest')
    entries = value['actions']
    if not isinstance(entries, dict) or not entries or not set(entries).issubset(allowed):
        if schema == 1:
            raise ValueError('Only nonempty repairs of attack IDs 3, 4 and 6 are permitted')
        raise ValueError('Schema 2 permits only attacks 3/4/6 and preparations 15/27')
    base = release.new_executor()
    manifest = release.manifest
    constraints = load_joint_constraints(release.package_dir / manifest['joint_constraints_file'])
    bounds = model_joint_ranges_rad(constraints)
    actions, details = {}, {}
    for name, row in entries.items():
        if not isinstance(row, dict) or set(row) != ACTION_FIELDS:
            raise ValueError('Exact knot_time_s, knot_qpos and coefficients fields required')
        if release.action_names[allowed[name]] != name:
            raise ValueError('Baseline action ID mapping changed')
        old = base.actions[name]
        if schema == 2 and name in PREPARATION_ACTIONS:
            if not isinstance(row['knot_time_s'], list) or not 3 <= len(row['knot_time_s']) <= 9:
                raise ValueError('Schema 2 preparation repair requires 3..9 knots')
            count = len(row['knot_time_s'])
            times = _numeric(row['knot_time_s'], (count,), name + ' times')
            q = _numeric(row['knot_qpos'], (count, 7), name + ' qpos')
            if times[0] != old.curve.knot_time_s[0] or times[-1] != old.curve.knot_time_s[-1]:
                raise ValueError('Exact baseline preparation start/end times and duration must be preserved')
        else:
            times = _numeric(row['knot_time_s'], old.curve.knot_time_s.shape, name + ' times')
            q = _numeric(row['knot_qpos'], old.curve.knot_qpos.shape, name + ' qpos')
            if not np.array_equal(times, old.curve.knot_time_s):
                raise ValueError('Exact baseline knot times and duration must be preserved')
        if not np.array_equal(q[0], old.curve.knot_qpos[0]) \
                or not np.array_equal(q[-1], old.curve.knot_qpos[-1]):
            raise ValueError('Exact baseline start and end node coordinates must be preserved')
        curve = C2JointSpline(times, q)
        coefficients = _numeric(row['coefficients'], curve.coefficients.shape, name + ' coefficients')
        if not np.array_equal(coefficients, curve.coefficients):
            raise ValueError('Stored coefficients do not match the exact repaired C2 curve')
        if np.any(curve.bezier_controls < bounds[:, 0]) or np.any(curve.bezier_controls > bounds[:, 1]):
            raise ValueError('Entire repaired C2 envelope must satisfy confirmed joint bounds')
        peak = float(max(curve.analytic_extrema()['peak_speed_rad_s']))
        if peak > REFERENCE_SPEED_CEILING_RAD_S + 1e-9:
            raise ValueError('Repaired reference exceeds the unchanged 2 rad/s ceiling')
        if np.array_equal(q, old.curve.knot_qpos):
            raise ValueError('A named repair must actually change interior knot coordinates')
        actions[name] = GraphAction(name, old.start_node, old.end_node, curve)
        details[name] = dict(action_id=allowed[name], start_node=old.start_node,
                             end_node=old.end_node, duration_s=curve.duration_s,
                             peak_reference_speed_rad_s=peak, action_sha256=_sha(_canonical(row)),
                             baseline_action_sha256=_sha(_canonical(dict(
                                 knot_time_s=old.curve.knot_time_s.tolist(),
                                 knot_qpos=old.curve.knot_qpos.tolist(),
                                 coefficients=old.curve.coefficients.tolist()))))
    return actions, details


@dataclass(frozen=True)
class AttackPatch:
    source_bytes: bytes
    package_dir: Path
    source_path: Path | None = None

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    @property
    def curves(self):
        release = self._release()
        self.validate(release)
        actions, _ = _parse(self.source_bytes, release)
        return {name: action.curve for name, action in actions.items()}

    def _release(self, release=None):
        return load_release(self.package_dir) if release is None else release

    def validate(self, release=None):
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError('Attack patch source changed after loading')
        release = self._release(release)
        _parse(self.source_bytes, release)
        return self

    def identity(self, release=None):
        self.validate(release)
        release = self._release(release)
        _, details = _parse(self.source_bytes, release)
        schema = _json(self.source_bytes, 'attack patch')['schema_version']
        preserved = ('all graph nodes/IDs/topology, all nonpatched curves, exact knot clocks/endpoints, physics/referee/reward'
                     if schema == 1 else
                     'all graph nodes/IDs/topology, all nonpatched curves, exact endpoints/durations, attack knot clocks; '
                     'only preparations 15/27 may insert interior knots; physics/referee/reward unchanged')
        return dict(version=PATCH_VERSION if schema == 1 else MOTION_PATCH_VERSION,
                    status=STATUS, admitted_to_training=False,
                    baseline_manifest_sha256=_sha(release.manifest_bytes),
                    patch_sha256=_sha(self.source_bytes), changed_actions=details,
                    implementation_sha256=_sha(Path(__file__).read_bytes()),
                    preserved=preserved,
                    certification='baseline release binds inputs only; old motion proofs do not certify patched actions')

    def new_executor(self, initial_node=None, release=None):
        release = self._release(release)
        self.validate(release)
        original = release.new_executor(initial_node)
        changed, _ = _parse(self.source_bytes, release)
        actions = dict(original.actions)
        actions.update(changed)
        return SkillGraphExecutor(original.nodes, actions, original.node)


def load_attack_patch(path, package=DEFAULT_PACKAGE):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('Expected a bounded attack-patch JSON file')
    result = AttackPatch(path.read_bytes(), Path(package).resolve(), path)
    return result.validate()


def attack_patch_from_bytes(raw, package=DEFAULT_PACKAGE):
    """In-memory candidate input; validated as strictly as file input."""
    return AttackPatch(raw, Path(package).resolve()).validate()


class PatchedA1GraphEnv(A1GraphEnv):
    """Candidate-only exact graph adapter; patch is installed before t=0 motion."""
    def __init__(self, scene_dir, *, attack_patch, package=DEFAULT_PACKAGE,
                 episode_s=30., exact_check=False, contact_profile=None, mechanical_stop_policy=None,
                 recovery_profile=None):
        patch = (attack_patch if isinstance(attack_patch, AttackPatch)
                 else load_attack_patch(attack_patch, package))
        patch.validate()
        super().__init__(scene_dir, package=package, episode_s=episode_s,
                         exact_check=exact_check, contact_profile=contact_profile,
                         mechanical_stop_policy=mechanical_stop_policy,
                         recovery_profile=recovery_profile)
        patch.validate(self.release)
        self.attack_patch = patch
        self._patch_identity = patch.identity(self.release)
        # Keep introspection honest without mutating the frozen package.
        self.catalog = copy.deepcopy(self.catalog)
        for name, row in _json(patch.source_bytes, 'attack patch')['actions'].items():
            self.catalog['actions'][name].update(copy.deepcopy(row))
            # Row-level consumers must not inherit the old curve's successful
            # material evidence merely because topology and endpoints match.
            self.catalog['actions'][name].update(
                candidate_pass=False, physical_material_validated=False,
                admitted_to_training=False, evidence_level='candidate_pending_revalidation',
                prior_evidence_inherited=False, attack_patch_sha256=patch.source_sha256)
        self._identity.update(attack_patch=copy.deepcopy(self._patch_identity),
                              baseline_action_release_certifies_patch=False)

    def reset(self, goal=None, initial_nodes=None):
        if self.attack_patch.identity(self.release) != self._patch_identity:
            raise ValueError('Attack patch identity changed during candidate use')
        super().reset(goal=goal, initial_nodes=initial_nodes)
        d = self.scene.data
        if float(d.time) != 0. or any(e.active is not None for e in self.executors.values()):
            raise ValueError('A patch can only be installed before references begin at t=0')
        before_q, before_v = d.qpos.copy(), d.qvel.copy()
        executors = {s: self.attack_patch.new_executor(e.node, self.release)
                     for s, e in self.executors.items()}
        self.executors = executors
        self.physics.executors = executors
        self._install_recovery_executors()
        self._observe_executors()
        if not np.array_equal(d.qpos, before_q) or not np.array_equal(d.qvel, before_v):
            raise AssertionError('Installing an attack patch must not mutate native state')
        return {s: self.observe(s) for s in self.executors}
