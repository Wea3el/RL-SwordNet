"""Explicit shared radial-reference candidate; never installed by importing.

The algebra and parameters are the bounded-tested radial candidate. The new
pieces are source binding, explicit reset, atomic state updates, and rejection
of malformed inputs. It changes only the supplied reference; callers retain
the native model, torque limits, referee, actual state, and hard checks.

Integration contract: construct one identical controller per physical slot,
reset it after each native environment reset, then call once per10ms control
period BEFORE the shared position servo. The caller supplies only own-state
kinematics, and must record nominal/accepted references. It must not install
this for A1 alone or implicitly fall back after a failure. Validate sources at
reset, identity, and before/after rollout boundaries; update() does no file I/O.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import numbers
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = "shared_limit_retreat_candidate_v1"
DEFAULT_PATH = ROOT / "config/shared_limit_retreat_candidate_v1.json"
_PARAMETERS = dict(reserve_rad=.35, prediction_s=.20,
    minimum_outward_speed_rad_s=.05, reference_speed_rad_s=2.,
    inward_reference_speed_rad_s=.5, radial_retreat_m_s=.10,
    lift_m_s=0., jacobian_damping_m=.02)
_CONFIG = dict(schema_version=1, name=VERSION, status="candidate_not_adopted",
    enabled_by_default=False, physical_slots=["a1", "a2"],
    inputs=["own_q", "own_qdot", "own_current_reference", "own_grip_jacobian", "own_horizontal_radial_direction"],
    excluded_inputs=["contact_force", "opponent_action", "future_state", "score", "skill_name"],
    control_period_s=.01, parameters=_PARAMETERS,
    physical_limits_torques_scoring="unchanged",
    scope="explicit_shared_reference_filter_candidate_not_training_or_competition_admission")


@dataclass(frozen=True)
class RetreatParameters:
    reserve_rad: float = .35
    prediction_s: float = .20
    minimum_outward_speed_rad_s: float = .05
    reference_speed_rad_s: float = 2.
    inward_reference_speed_rad_s: float = .5
    radial_retreat_m_s: float = .10
    lift_m_s: float = 0.
    jacobian_damping_m: float = .02


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate limit-retreat configuration field: " + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError("Nonfinite limit-retreat configuration: " + value)
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(value, dict) or value != _CONFIG or set(value) != set(_CONFIG):
        raise ValueError("Only the fixed, tested radial candidate is supported")
    if type(value["schema_version"]) is not int or type(value["enabled_by_default"]) is not bool:
        raise ValueError("Exact limit-retreat configuration types required")
    if type(value["control_period_s"]) not in (int, float):
        raise ValueError("Numeric control period required")
    if not isinstance(value["parameters"], dict) or set(value["parameters"]) != set(_PARAMETERS):
        raise ValueError("Exact radial parameters required")
    if any(type(x) not in (int, float) or not np.isfinite(x) for x in value["parameters"].values()):
        raise ValueError("Finite numeric radial parameters required")
    return value


@dataclass(frozen=True)
class LimitRetreatProfile:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sha256: str

    @property
    def parameters(self):
        return RetreatParameters(**_parse(self.source_bytes)["parameters"])

    def validate_source(self):
        _parse(self.source_bytes)
        if _sha(self.source_bytes) != self.source_sha256 or self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Limit-retreat configuration changed after loading")
        if _sha(Path(__file__).read_bytes()) != self.implementation_sha256:
            raise ValueError("Limit-retreat implementation changed after loading")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, config_sha256=self.source_sha256,
            implementation_sha256=self.implementation_sha256,
            configuration=copy.deepcopy(_parse(self.source_bytes)),
            default_installed=False, admitted_to_training=False,
            admitted_to_formal_comparison=False, actual_state_modified=False,
            torque_or_limit_or_scoring_modified=False)


def load_limit_retreat_profile(path=DEFAULT_PATH):
    if isinstance(path, LimitRetreatProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return LimitRetreatProfile(path, raw, _sha(raw), _sha(Path(__file__).read_bytes())).validate_source()


load_shared_limit_profile = load_limit_retreat_profile


class LimitRetreatError(ValueError):
    """A failed controller must not silently resume without explicit reset."""


def _array(value, shape, label):
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise LimitRetreatError("Finite numeric " + label + " with shape " + str(shape) + " required")
    result = np.asarray(value, dtype=float).copy()
    if not np.isfinite(result).all():
        raise LimitRetreatError("Nonfinite " + label)
    return result


class SharedLimitRetreat:
    """Per-slot filter state. No source or model mutation occurs here."""
    def __init__(self, bounds, caps, gains, initial_reference=None, *, profile):
        if not isinstance(profile, LimitRetreatProfile):
            raise LimitRetreatError("An explicitly loaded LimitRetreatProfile is required")
        self.profile = profile.validate_source()
        self._bounds = _array(bounds, (7, 2), "physical bounds")
        self._caps = _array(caps, (7,), "torque caps")
        self._gains = _array(gains, (7,), "position gains")
        if np.any(self._bounds[:, 0] >= self._bounds[:, 1]) or np.any(self._caps <= 0) or np.any(self._gains <= 0):
            raise LimitRetreatError("Ordered physical bounds and positive caps/gains required")
        for value in (self._bounds, self._caps, self._gains):
            value.flags.writeable = False
        self._parameters = copy.deepcopy(_parse(profile.source_bytes)["parameters"])
        self._initialized, self._failure, self._generation = False, None, 0
        self._active, self._activations, self._steps = False, 0, 0
        self._last, self._risk_direction = np.zeros(7), np.zeros(7)
        if initial_reference is not None:
            self.reset(initial_reference)

    @property
    def last(self):
        return self._last.copy()

    @property
    def active(self):
        return self._active

    @property
    def activations(self):
        return self._activations

    @property
    def risk_direction(self):
        return self._risk_direction.copy()

    @property
    def parameters(self):
        return self.profile.parameters

    def validate_source(self):
        self.profile.validate_source()
        return self

    def identity(self):
        result = self.profile.identity()
        result.update(physical_binding=dict(bounds_rad=self._bounds.tolist(),
            torque_caps_nm=self._caps.tolist(), position_gains=self._gains.tolist()),
            update_period_s=.01, max_reference_speed_rad_s=2.,
            reset_required=True, error_requires_reset=True,
            inputs="own current q/qdot/reference plus known own grip kinematics only")
        return result

    def state(self):
        return dict(version=VERSION, config_sha256=self.profile.source_sha256,
            initialized=self._initialized, failure=self._failure, generation=self._generation,
            steps=self._steps, active=self._active, activations=self._activations,
            last_reference=self._last.tolist(), risk_direction=self._risk_direction.tolist())

    def reset(self, initial_reference):
        """Clear filter history only, never any native state or clock."""
        self._initialized = False
        try:
            self.validate_source()
            reference = _array(initial_reference, (7,), "initial reference")
            if np.any(reference < self._bounds[:, 0]) or np.any(reference > self._bounds[:, 1]):
                raise LimitRetreatError("Initial reference outside physical range")
        except Exception as exc:
            self._failure = type(exc).__name__ + ": " + str(exc)
            raise
        self._last, self._risk_direction = reference, np.zeros(7)
        self._active, self._activations, self._steps = False, 0, 0
        self._failure, self._initialized = None, True
        self._generation += 1

    def update(self, q, qdot, nominal, grip_jacobian, radial_outward, dt=.01):
        if not self._initialized or self._failure is not None:
            raise LimitRetreatError("Explicit successful reset required before update")
        try:
            result, statistics, active, risk, activations = self._calculate(
                q, qdot, nominal, grip_jacobian, radial_outward, dt)
        except Exception as exc:
            self._failure = type(exc).__name__ + ": " + str(exc)
            raise
        # Only a fully validated result commits state. A failure cannot leave
        # a half-entered active retreat or return any usable control command.
        self._last, self._active = result.copy(), active
        self._risk_direction, self._activations = risk, activations
        self._steps += 1
        return result.copy(), statistics

    def _calculate(self, q, qdot, nominal, grip_jacobian, radial_outward, dt):
        q = _array(q, (7,), "own q")
        qdot = _array(qdot, (7,), "own qdot")
        nominal = _array(nominal, (7,), "own nominal reference")
        jac = _array(grip_jacobian, (3, 7), "own grip Jacobian")
        radial = _array(radial_outward, (3,), "own horizontal radial direction")
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, numbers.Real) or not np.isfinite(dt) or dt != .01:
            raise LimitRetreatError("This fixed candidate requires the existing10ms control period")
        if np.any(nominal < self._bounds[:, 0] - 1e-10) or np.any(nominal > self._bounds[:, 1] + 1e-10):
            raise LimitRetreatError("Nominal reference outside physical bounds")
        p = self._parameters
        active, risk, activations = self._active, self._risk_direction.copy(), self._activations
        lower, upper = q - self._bounds[:, 0], self._bounds[:, 1] - q
        inward = np.where(lower <= upper, 1., -1.)
        distance = np.minimum(lower, upper)
        outward_speed = np.maximum(0., -inward * qdot)
        inward_tracking_error = inward * (nominal - q)
        hazard = (distance < p["reserve_rad"] + p["prediction_s"] * outward_speed) & \
            (outward_speed > p["minimum_outward_speed_rad_s"]) & \
            (inward_tracking_error > self._caps / self._gains)
        if hazard.any():
            if not active:
                activations += 1
            active = True
            risk[hazard] = inward[hazard]
        elif active:
            protected = risk != 0
            if np.all(distance[protected] > p["reserve_rad"] * 1.1) and np.all(outward_speed[protected] < .02):
                active, risk = False, np.zeros(7)
        desired, rate = nominal.copy(), np.zeros(7)
        if active:
            length = np.linalg.norm(radial)
            if length < 1e-9:
                raise LimitRetreatError("Own horizontal grip direction is undefined")
            desired_hand = -p["radial_retreat_m_s"] * radial / length + np.array([0., 0., p["lift_m_s"]])
            protected = risk != 0
            rate[protected] = risk[protected] * p["inward_reference_speed_rad_s"]
            free = ~protected
            weights = np.sqrt(self._caps[free] / self._caps.max())
            jw = jac[:, free] * weights
            residual = desired_hand - jac[:, protected] @ rate[protected]
            rate[free] = weights * (jw.T @ np.linalg.solve(
                jw @ jw.T + p["jacobian_damping_m"] ** 2 * np.eye(3), residual))
            peak = np.max(np.abs(rate))
            if peak > p["reference_speed_rad_s"]:
                rate *= p["reference_speed_rad_s"] / peak
            desired = self._last + dt * rate
        step = p["reference_speed_rad_s"] * dt
        result = self._last + np.clip(desired - self._last, -step, step)
        result = np.clip(result, self._bounds[:, 0], self._bounds[:, 1])
        if not np.isfinite(result).all():
            raise LimitRetreatError("Nonfinite filtered reference")
        statistics = dict(active=bool(active), hazard_joints=np.flatnonzero(hazard).tolist(),
            protected_joints=np.flatnonzero(risk).tolist(), activations=int(activations),
            minimum_distance_rad=float(distance.min()),
            max_reference_rate_rad_s=float(np.max(np.abs(result-self._last))/dt),
            reference_changed=bool(np.max(np.abs(result-nominal)) > 1e-10))
        return result, statistics, bool(active), risk, int(activations)


class ProprioceptiveRetreat(SharedLimitRetreat):
    """Original probe constructor with a source-bound explicit candidate.

    Calling this class is an opt-in; importing the module installs no hook.
    The optional parameters may only repeat the exact approved radial values.
    """
    def __init__(self, bounds, caps, gains, initial_reference, parameters=None, *, profile=None):
        selected = load_shared_limit_profile() if profile is None else profile
        if parameters is not None and (not isinstance(parameters, RetreatParameters)
                or asdict(parameters) != asdict(selected.parameters)):
            raise LimitRetreatError("Only the source-bound fixed radial parameters may be used")
        super().__init__(bounds, caps, gains, initial_reference, profile=selected)
