"""Isolated anti-accumulation and settled-handoff reference candidate.

All decisions use current own-state and the existing servo's gravity model.
It never writes physical state, enlarges limits, or changes scoring. A goal
corridor is not an instantaneous hard projection: reference speed/acceleration
and physical bounds retain priority, with transient excess explicitly audited.
The old v1 controller is untouched and remains the default optional profile.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import numbers
from pathlib import Path

import numpy as np

from .shared_limit_retreat import LimitRetreatError, _array

ROOT = Path(__file__).resolve().parents[1]
VERSION = "shared_limit_handoff_candidate_v3"
DEFAULT_PATH = ROOT / "config/shared_limit_handoff_candidate_v3.json"
_PARAMETERS = dict(reserve_rad=.35, prediction_s=.2,
    minimum_outward_speed_rad_s=.05, reference_speed_rad_s=2.,
    inward_reference_speed_rad_s=.5, radial_retreat_m_s=.1,
    lift_m_s=0., jacobian_damping_m=.02,
    managed_reference_acceleration_rad_s2=2., settle_actual_speed_rad_s=.1,
    settle_reference_error_rad=.05, settle_reference_speed_rad_s=.05,
    settle_dwell_s=.1, rejoin_position_error_rad=.0001,
    rejoin_rate_error_rad_s=.02, rejoin_dwell_s=.1)
_CONFIG = dict(schema_version=3, name=VERSION, status="isolated_candidate_not_adopted",
    physical_slots=["a1", "a2"], control_period_s=.01, enabled_by_default=False,
    inputs=["own_q", "own_qdot", "own_nominal_reference", "own_grip_jacobian",
            "own_horizontal_radial_direction", "same_servo_gravity_compensation",
            "own_requested_reference_rate"],
    excluded_inputs=["opponent_action", "future_state", "score", "skill_name", "contact_force"],
    parameters=_PARAMETERS,
    anti_accumulation="managed_goal_in_same_servo_torque_corridor; speed_and_acceleration_prevent_instant_projection; any_transient_corridor_excess_is_reported_not_hidden",
    rejoin_reference_semantics="explicit_own_intended_rate; phase_error_excludes_one_nominal_step; same_equation_for_absolute_and_incremental_inputs",
    physical_limits_torques_scoring="unchanged",
    scope="shared_reference_control_and_rejoin_diagnostic_only_not_formal_training")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def pairs(items):
        value = {}
        for k, v in items:
            if k in value:
                raise ValueError("Duplicate handoff field: " + k)
            value[k] = v
        return value
    def bad(value):
        raise ValueError("Nonfinite handoff field: " + value)
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
        raise ValueError("Bounded immutable handoff bytes required")
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    if not isinstance(value, dict) or value != _CONFIG or set(value) != set(_CONFIG) \
            or type(value.get("schema_version")) is not int \
            or value.get("enabled_by_default") is not False \
            or any(type(x) not in (int, float) or not np.isfinite(x)
                   for x in value.get("parameters", {}).values()):
        raise ValueError("Exact isolated handoff candidate required")
    return value


@dataclass(frozen=True)
class HandoffProfile:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sha256: str

    @property
    def parameters(self):
        return copy.deepcopy(_parse(self.source_bytes)["parameters"])

    def validate_source(self):
        _parse(self.source_bytes)
        if self.source_path.read_bytes() != self.source_bytes or _sha(self.source_bytes) != self.source_sha256 \
                or _sha(Path(__file__).read_bytes()) != self.implementation_sha256:
            raise ValueError("Handoff profile or implementation changed")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, config_sha256=self.source_sha256,
            implementation_sha256=self.implementation_sha256,
            configuration=copy.deepcopy(_parse(self.source_bytes)), default_installed=False,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            physical_state_reset=False, score_or_physical_caps_changed=False)


def load_handoff_profile(path=DEFAULT_PATH):
    if isinstance(path, HandoffProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return HandoffProfile(path, raw, _sha(raw), _sha(Path(__file__).read_bytes())).validate_source()


class SharedHandoffRetreat:
    def __init__(self, bounds, caps, gains, damping, initial_reference=None, *, profile,
                 control_bounds=None):
        self.profile = load_handoff_profile(profile)
        self._p = self.profile.parameters
        self._bounds = _array(bounds, (7, 2), "physical bounds")
        self._caps = _array(caps, (7,), "force caps")
        self._gains = _array(gains, (7,), "position gains")
        self._damping = _array(damping, (7,), "velocity gains")
        self._control_bounds = _array(bounds if control_bounds is None else control_bounds,
                                     (7, 2), "actuator control bounds")
        if (np.any(self._bounds[:, 0] >= self._bounds[:, 1]) or np.any(self._caps <= 0)
                or np.any(self._gains <= 0) or np.any(self._damping < 0)
                or np.any(self._control_bounds[:, 0] >= self._control_bounds[:, 1])):
            raise LimitRetreatError("Ordered bounds and valid same-servo gains required")
        for arr in (self._bounds, self._caps, self._gains, self._damping, self._control_bounds):
            arr.flags.writeable = False
        self._initialized, self._failure, self._generation = False, None, 0
        self._phase, self._activations, self._steps = 'inactive', 0, 0
        self._last, self._previous_nominal = np.zeros(7), np.zeros(7)
        self._rate, self._risk, self._hold = np.zeros(7), np.zeros(7), np.zeros(7)
        self._settled = self._joined = 0.
        if initial_reference is not None:
            self.reset(initial_reference)

    @property
    def last(self):
        return self._last.copy()

    @property
    def active(self):
        return self._phase != "inactive"

    @property
    def activations(self):
        return self._activations

    @property
    def phase(self):
        return self._phase

    @property
    def parameters(self):
        return copy.deepcopy(self._p)

    def identity(self):
        value = self.profile.identity()
        value.update(physical_binding=dict(bounds_rad=self._bounds.tolist(),
            torque_caps_nm=self._caps.tolist(), position_gains=self._gains.tolist(),
            damping_gains=self._damping.tolist(), actuator_control_bounds=self._control_bounds.tolist()),
            states=["inactive", "protect", "settle", "rejoin"],
            torque_goal="kp*(clip(reference+gravity_compensation/kp,ctrlrange)-q)-kv*qdot within original force caps when feasible",
            no_instant_state_or_reference_projection=True,
            inactive_branch="exact legacy v1 reference slew without extra gating")
        return value

    def state(self):
        return dict(version=VERSION, initialized=self._initialized, failure=self._failure,
            generation=self._generation, phase=self._phase, activations=self._activations,
            last_reference=self._last.tolist(), last_reference_rate=self._rate.tolist(),
            risk_direction=self._risk.tolist(), settle_elapsed_s=self._settled,
            rejoin_elapsed_s=self._joined, steps=self._steps)

    def reset(self, initial_reference):
        self._initialized = False
        try:
            self.profile.validate_source()
            value = _array(initial_reference, (7,), "initial reference")
            if np.any(value < self._bounds[:, 0]) or np.any(value > self._bounds[:, 1]):
                raise LimitRetreatError("Initial reference outside physical bounds")
        except Exception as exc:
            self._failure = type(exc).__name__ + ": " + str(exc)
            raise
        self._last, self._previous_nominal = value.copy(), value.copy()
        self._rate, self._risk = np.zeros(7), np.zeros(7)
        self._hold = value.copy()
        self._phase, self._activations, self._steps = "inactive", 0, 0
        self._settled = self._joined = 0.
        self._failure, self._initialized = None, True
        self._generation += 1

    def update(self, q, qdot, nominal, grip_jacobian, radial_outward, gravity_ff, dt=.01,
               *, nominal_rate=None):
        if not self._initialized or self._failure is not None:
            raise LimitRetreatError("Explicit successful reset required before update")
        try:
            value, stats, state = self._calculate(q, qdot, nominal, grip_jacobian,
                                                radial_outward, gravity_ff, dt, nominal_rate)
        except Exception as exc:
            self._failure = type(exc).__name__ + ": " + str(exc)
            raise
        # Publish no internal state until all validation and calculations pass.
        for key, item in state.items():
            setattr(self, key, item)
        return value.copy(), stats

    def _calculate(self, q, qdot, nominal, jac, radial, gravity_ff, dt, nominal_rate):
        q = _array(q, (7,), "own q")
        qdot = _array(qdot, (7,), "own qdot")
        nominal = _array(nominal, (7,), "own nominal reference")
        jac = _array(jac, (3, 7), "own grip Jacobian")
        radial = _array(radial, (3,), "own radial direction")
        gravity_ff = _array(gravity_ff, (7,), "same servo gravity compensation")
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, numbers.Real) or dt != .01:
            raise LimitRetreatError("Exact 10ms control period required")
        if np.any(nominal < self._bounds[:, 0]-1e-10) or np.any(nominal > self._bounds[:, 1]+1e-10):
            raise LimitRetreatError("Nominal reference outside physical bounds")
        p = self._p
        phase, risk, hold = self._phase, self._risk.copy(), self._hold.copy()
        activations, settled, joined = self._activations, self._settled, self._joined
        lower, upper = q-self._bounds[:, 0], self._bounds[:, 1]-q
        distance = np.minimum(lower, upper)
        inward = np.where(lower <= upper, 1., -1.)
        outward_speed = np.maximum(0., -inward*qdot)
        hazard = ((distance < p['reserve_rad']+p['prediction_s']*outward_speed)
                  & (outward_speed > p['minimum_outward_speed_rad_s'])
                  & (inward*(nominal-q) > self._caps/self._gains))
        if hazard.any():
            if phase == 'inactive':
                activations += 1
            phase, settled, joined = 'protect', 0., 0.
            risk[hazard] = inward[hazard]
        protected = risk != 0
        safe_band = bool(protected.any() and np.all(distance[protected] > p['reserve_rad']*1.1)
                         and np.all(outward_speed[protected] < .02))
        if phase == 'protect' and safe_band and not hazard.any():
            phase, hold, settled = 'settle', self._last.copy(), 0.
        if phase == 'settle' and not safe_band:
            phase, settled = 'protect', 0.
        desired = nominal.copy()
        if phase == 'protect':
            length = float(np.linalg.norm(radial))
            if length < 1e-9:
                raise LimitRetreatError("Own horizontal radial direction undefined")
            desired_hand = -p['radial_retreat_m_s']*radial/length + np.array([0., 0., p['lift_m_s']])
            rate_goal = np.zeros(7)
            rate_goal[protected] = risk[protected]*p['inward_reference_speed_rad_s']
            free = ~protected
            weights = np.sqrt(self._caps[free]/self._caps.max())
            jw = jac[:, free]*weights
            residual = desired_hand-jac[:, protected]@rate_goal[protected]
            rate_goal[free] = weights*(jw.T@np.linalg.solve(
                jw@jw.T+p['jacobian_damping_m']**2*np.eye(3), residual))
            peak = np.max(np.abs(rate_goal))
            if peak > p['reference_speed_rad_s']:
                rate_goal *= p['reference_speed_rad_s']/peak
            desired = self._last+dt*rate_goal
        elif phase == 'settle':
            desired = hold.copy()
        # Direct callers default to an absolute-reference stream. Incremental
        # adapters must provide their own requested rate before our output is
        # written back, never infer command velocity from that feedback.
        nominal_rate = (_array(nominal_rate, (7,), "own requested reference rate")
                        if nominal_rate is not None else (nominal-self._previous_nominal)/dt)
        # Invert the existing servo including position_control's ctrlrange clip.
        # At high actual speed no physically allowed reference may yield a
        # within-cap unsaturated demand; use its nearest-to-zero goal and mark
        # infeasibility, never pretend this rewrites the actual force limit.
        center = q+(self._damping*qdot-gravity_ff)/self._gains
        ctrl_center = q+self._damping*qdot/self._gains
        ctrl_lo, ctrl_hi = ctrl_center-self._caps/self._gains, ctrl_center+self._caps/self._gains
        cmin, cmax = self._control_bounds[:, 0], self._control_bounds[:, 1]
        reachable_min = np.clip(self._bounds[:, 0]+gravity_ff/self._gains, cmin, cmax)
        reachable_max = np.clip(self._bounds[:, 1]+gravity_ff/self._gains, cmin, cmax)
        corridor_feasible = (ctrl_hi >= reachable_min) & (ctrl_lo <= reachable_max)
        lo = np.where(ctrl_lo <= cmin, self._bounds[:, 0], ctrl_lo-gravity_ff/self._gains)
        hi = np.where(ctrl_hi >= cmax, self._bounds[:, 1], ctrl_hi-gravity_ff/self._gains)
        lo, hi = np.maximum(lo, self._bounds[:, 0]), np.minimum(hi, self._bounds[:, 1])
        nearest = np.clip(center, self._bounds[:, 0], self._bounds[:, 1])
        lo, hi = np.where(corridor_feasible, lo, nearest), np.where(corridor_feasible, hi, nearest)
        goal_clamped = np.zeros(7, dtype=bool)
        physical_bound_clamped = np.zeros(7, dtype=bool)
        if phase == 'inactive':
            result = self._last+np.clip(nominal-self._last,
                -p['reference_speed_rad_s']*dt, p['reference_speed_rad_s']*dt)
            result = np.clip(result, self._bounds[:, 0], self._bounds[:, 1])
            rate = (result-self._last)/dt
        else:
            bounded = np.clip(desired, lo, hi)
            bounded = np.clip(bounded, self._bounds[:, 0], self._bounds[:, 1])
            goal_clamped = np.abs(bounded-desired) > 1e-12
            error = bounded-self._last
            if phase == 'protect':
                desired_rate = np.clip(error/dt,
                    -p['reference_speed_rad_s'], p['reference_speed_rad_s'])
            else:
                # Only correct accumulated phase lag, not the nominal step
                # already represented by feedforward. For an incremental
                # command this lag is zero by construction: its own filtered
                # movement must never be recycled as fresh acceleration.
                a = p['managed_reference_acceleration_rad_s2']
                feedforward = (np.where(goal_clamped, 0., nominal_rate)
                               if phase == 'rejoin' else np.zeros(7))
                phase_error = error-dt*feedforward
                stop_rate = np.sqrt((a*dt*.5)**2+2*a*np.abs(phase_error))-a*dt*.5
                correction = np.sign(phase_error)*np.minimum(stop_rate, np.abs(phase_error)/dt)
                desired_rate = np.clip(feedforward+correction,
                    -p['reference_speed_rad_s'], p['reference_speed_rad_s'])
            accel_step = p['managed_reference_acceleration_rad_s2']*dt
            rate = np.clip(desired_rate, self._rate-accel_step, self._rate+accel_step)
            rate = np.clip(rate, -p['reference_speed_rad_s'], p['reference_speed_rad_s'])
            proposed = self._last+dt*rate
            result = np.clip(proposed, self._bounds[:, 0], self._bounds[:, 1])
            physical_bound_clamped = np.abs(proposed-result) > 1e-12
            rate = (result-self._last)/dt
            if phase == 'settle':
                stable = (safe_band and np.all(np.abs(qdot[protected]) <= p['settle_actual_speed_rad_s'])
                    and np.all(np.abs(result[protected]-q[protected]) <= p['settle_reference_error_rad'])
                    and np.all(np.abs(rate[protected]) <= p['settle_reference_speed_rad_s']))
                settled = settled+dt if stable else 0.
                if settled >= p['settle_dwell_s']-1e-12:
                    phase, joined = 'rejoin', 0.
            elif phase == 'rejoin':
                same = (np.max(np.abs(result-nominal)) <= p['rejoin_position_error_rad']
                    and np.max(np.abs(rate-nominal_rate)) <= p['rejoin_rate_error_rad_s'])
                joined = joined+dt if same else 0.
                if joined >= p['rejoin_dwell_s']-1e-12:
                    phase, risk, settled, joined = 'inactive', np.zeros(7), 0., 0.
        if not np.isfinite(result).all() or np.max(np.abs(rate)) > p['reference_speed_rad_s']+1e-8:
            raise LimitRetreatError("Invalid or over-speed handoff reference")
        unsaturated_control = result+gravity_ff/self._gains
        clipped_control = np.clip(unsaturated_control, cmin, cmax)
        requested_torque = self._gains*(clipped_control-q)-self._damping*qdot
        unclipped_requested_torque = self._gains*(result-q)+gravity_ff-self._damping*qdot
        stats = dict(phase=phase, active=phase != 'inactive', hazard_joints=np.flatnonzero(hazard).tolist(),
            protected_joints=np.flatnonzero(risk).tolist(), activations=activations,
            minimum_distance_rad=float(distance.min()), max_reference_rate_rad_s=float(np.max(np.abs(rate))),
            reference_changed=bool(np.max(np.abs(result-nominal)) > 1e-10),
            reference_rate=rate.tolist(), requested_torque=requested_torque.tolist(),
            requested_reference_rate=nominal_rate.tolist(),
            unclipped_requested_torque=unclipped_requested_torque.tolist(),
            control_range_clipped_joints=np.flatnonzero(unsaturated_control != clipped_control).tolist(),
            goal_corridor=dict(lower=lo.tolist(), upper=hi.tolist()),
            infeasible_goal_corridor_joints=np.flatnonzero(~corridor_feasible).tolist(),
            torque_goal_clamped_joints=np.flatnonzero(goal_clamped).tolist(),
            transient_torque_corridor_excess_nm=np.maximum(0., np.abs(requested_torque)-self._caps).tolist(),
            physical_bound_clamped_joints=np.flatnonzero(physical_bound_clamped).tolist(),
            settle_elapsed_s=settled, rejoin_elapsed_s=joined,
            actual_speed_max_rad_s=float(np.max(np.abs(qdot))))
        state=dict(_last=result.copy(), _rate=rate.copy(), _previous_nominal=nominal.copy(),
            _risk=risk.copy(), _hold=hold.copy(), _phase=phase, _activations=activations,
            _settled=settled, _joined=joined, _steps=self._steps+1)
        return result, stats, state
