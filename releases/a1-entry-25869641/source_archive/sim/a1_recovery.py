"""Explicit A1 reverse-reference recovery candidate, not an automatic escape.

Only the declared original edge is eligible. Mathematical certification below
proves reference continuity and speed, not collision safety or learned ability.
The unchanged physical loop and referee remain authoritative during recovery.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from .motion_spline import C2JointSpline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / 'config/a1_explicit_recovery_candidate_v1.json'
RECOVER_ACTION_NAME = 'recover_reverse_original_C2_v1'
GRAPH_OBSERVATION_VERSION = 'own_graph_explicit_recovery_v2'
LEGACY_GRAPH_OBSERVATION_VERSION = 'public_plus_own_graph_state_v1'
_IMPLEMENTATIONS = ('sim/a1_recovery.py', 'sim/feedback_policy.py', 'sim/a1_graph_env.py')
_CONTRACT = dict(
    schema_version=1,
    name='a1_explicit_reverse_recovery_candidate_v1',
    status='candidate_not_final_adopted',
    baseline_manifest_sha256='1dc6b4f2d68d998523d668bf999877a0e9a1798505e8a4f2667439b975b57e9a',
    action_id=35,
    action_name=RECOVER_ACTION_NAME,
    eligible_original_action_ids=[11],
    eligible_original_action_names=['upright_side_ready_to_right_high_inward_v1'],
    trigger='policy_choice_only_after_reference_finished_and_actual_not_stable',
    reference='reverse_same_original_C2_curve_same_duration',
    maximum_reference_speed_rad_s=2.,
    completion='actual_original_start_position_speed_and_0.1s_dwell',
    physical_limits_torques_referee_rewards='unchanged',
    observation_version=GRAPH_OBSERVATION_VERSION,
    scope='both_graph_robot_slots_whitelisted_edge_only_not_whole_graph_repair',
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate recovery configuration field: ' + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError('Nonfinite recovery configuration: ' + value)
    if not isinstance(raw, bytes) or len(raw) > 16384:
        raise ValueError('Bounded immutable recovery JSON bytes required')
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    if (not isinstance(value, dict) or value != _CONTRACT or set(value) != set(_CONTRACT)
            or type(value.get('schema_version')) is not int
            or type(value.get('action_id')) is not int
            or any(type(i) is not int for i in value.get('eligible_original_action_ids', []))
            or type(value.get('maximum_reference_speed_rad_s')) not in (int, float)):
        raise ValueError('Exact explicit reverse-recovery candidate schema required')
    return value


@dataclass(frozen=True)
class RecoveryProfile:
    source_bytes: bytes
    source_path: Path | None = None
    _implementation_sources: tuple = field(init=False, repr=False)
    _eligible_names: tuple = field(init=False, repr=False)

    def __post_init__(self):
        cfg = _parse(self.source_bytes)
        object.__setattr__(self, '_eligible_names', tuple(cfg['eligible_original_action_names']))
        if self.source_path is not None:
            object.__setattr__(self, 'source_path', Path(self.source_path).resolve())
        object.__setattr__(self, '_implementation_sources', tuple(
            (name, _sha((ROOT/name).read_bytes())) for name in _IMPLEMENTATIONS))

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    @property
    def eligible_action_names(self):
        return self._eligible_names

    def identity(self):
        return dict(version='a1_explicit_reverse_recovery_candidate_v1',
            configuration=copy.deepcopy(_parse(self.source_bytes)),
            config_sha256=self.source_sha256,
            implementation_sha256=dict(self._implementation_sources),
            automatic_recovery=False, physical_state_reset=False,
            action_name_reward=False, admitted_to_final_comparison=False,
            learned_recovery_demonstrated=False,
            certificate_scope='reference continuity and speed only; physical interaction remains candidate')

    def validate_source(self):
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError('Recovery configuration changed after loading')
        _parse(self.source_bytes)
        for name, digest in self._implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError('Recovery implementation changed after loading: ' + name)
        return self

    def certify(self, actions, nodes):
        """Inspect actual polynomial endpoints, never the clamped sample API."""
        result = {}
        for name in self.eligible_action_names:
            if name not in actions:
                raise ValueError('Recovery whitelist edge is absent: ' + name)
            action = actions[name]
            curve = action.curve
            if not isinstance(curve, C2JointSpline) or curve.knot_time_s[0] != 0.:
                raise ValueError('Recovery requires the exact zero-based C2 spline')
            if not np.array_equal(curve.knot_qpos[0], nodes[action.start_node]) \
                    or not np.array_equal(curve.knot_qpos[-1], nodes[action.end_node]):
                raise ValueError('Recovery reference must retain original exact nodes')
            controls, h = curve.bezier_controls, np.diff(curve.knot_time_s)
            endpoint_v = np.stack((5.*(controls[0, 1]-controls[0, 0])/h[0],
                                   5.*(controls[-1, -1]-controls[-1, -2])/h[-1]))
            endpoint_a = np.stack((20.*((controls[0, 2]-controls[0, 1])
                                      -(controls[0, 1]-controls[0, 0]))/h[0]**2,
                                   20.*((controls[-1, -1]-controls[-1, -2])
                                      -(controls[-1, -2]-controls[-1, -3]))/h[-1]**2))
            peak = float(max(curve.analytic_extrema()['peak_speed_rad_s']))
            if (not np.isfinite([endpoint_v, endpoint_a]).all()
                    or np.any(endpoint_v != 0.) or np.any(endpoint_a != 0.)
                    or not np.isfinite(peak) or peak > 2.):
                raise ValueError('Recovery needs zero analytic endpoint derivatives and speed <= 2 rad/s')
            result[name] = dict(start_node=action.start_node, end_node=action.end_node,
                duration_s=curve.duration_s, peak_reference_speed_rad_s=peak,
                endpoint_velocity_zero=True, endpoint_acceleration_zero=True,
                original_coefficients_sha256=_sha(curve.coefficients.tobytes()),
                reference_only_not_collision_certificate=True)
        return result


def load_recovery_profile(path=DEFAULT_PATH):
    path = Path(path).resolve()
    return RecoveryProfile(path.read_bytes(), path).validate_source()
