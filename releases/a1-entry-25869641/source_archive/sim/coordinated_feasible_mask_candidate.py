"""Isolated v6 engineering filter for the existing v5 action35 candidate.

Only offer the generated action1 recovery if its reference can satisfy the
existing bounds and speed proof. Queries use an immutable in-memory template;
integrity checks remain at construction/reset/request, not on every mask read.
No v5 path, gate, ordinary action, continuous A2 input or physical rule changes.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_graph_env import ACTUAL_LIMIT_TOL_RAD
from .a1_recovery import RECOVER_ACTION_NAME
from .a1_release import DEFAULT_PACKAGE
from .coordinated_relative_route_candidate import DEFAULT_PATH
from .coordinated_route_candidate import ACTION1, _resting_endpoint_derivatives
from .coordinated_pass_through_candidate import (
    VERSION as GATE_VERSION, CoordinatedPassThroughExecutor, make_coordinated_pass_through_env,
)
from .motion_spline import C2JointSpline


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_feasible_mask_candidate_v6"
FACTORY = "sim.coordinated_feasible_mask_candidate:make_coordinated_feasible_mask_env"
_SOURCES = ("sim/coordinated_feasible_mask_candidate.py", "sim/coordinated_pass_through_candidate.py",
    "sim/coordinated_relative_route_candidate.py", "sim/coordinated_route_candidate.py",
    "sim/a1_graph_env.py", "sim/feedback_policy.py", "sim/motion_spline.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class FeasibleMaskBinding:
    implementation_sources: tuple

    def validate_source(self):
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Feasibility-mask implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, implementation_sha256=dict(self.implementation_sources),
            active_gate_version=GATE_VERSION, reference_and_gate_unchanged=True,
            filter_scope="only action1 generated recovery selector35; action11 and ordinary actions unchanged",
            query="pure current own-state feasibility, no file access and no state cache",
            speed_proof="double-rest quintic peak=1.875*abs(endpoint_delta)/duration; within1e-12 of2 uses same in-memory analytic spline check",
            actual_anchor_tolerance_rad=ACTUAL_LIMIT_TOL_RAD,
            bad_numeric_or_integrity_evidence="error, never silently masked",
            public_recovery_available="exactly the final action35 mask entry",
            automatic_recovery=False, physics_limits_and_scoring_unchanged=True,
            admitted_to_training=False, admitted_to_formal_comparison=False)


def load_feasible_mask_binding():
    return FeasibleMaskBinding(tuple((name, _sha((ROOT/name).read_bytes()))
        for name in _SOURCES)).validate_source()


def _speed_feasible(a, b, duration):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        peak = 1.875*np.abs(b-a)/duration
    if not np.isfinite(peak).all():
        return False
    if np.any(np.abs(peak-2.) <= 1e-12):
        # Match the existing full builder's floating-point boundary decision,
        # instead of promising a curve it can subsequently reject by one ULP.
        curve = C2JointSpline([0., duration], [a, b])
        actual = np.asarray(curve.analytic_extrema()["peak_speed_rad_s"])
        return bool(np.isfinite(actual).all() and np.all(actual <= 2.))
    return bool(np.all(peak <= 2.))


class FeasibleRecoveryTemplate:
    """Compile static proofs once; mask checks do not read or modify files."""
    def __init__(self, executor):
        executor.coordinated_profile.validate_source()
        cfg = executor.coordinated_profile.configuration
        action = executor.actions[ACTION1]
        self.bounds = np.array(executor._relative_bounds, dtype=float, copy=True)
        self.nominal_end = np.array(executor.nodes[action.end_node], dtype=float, copy=True)
        self.original_start = np.array(executor.nodes[action.start_node], dtype=float, copy=True)
        self.delta = np.array(cfg["release_delta_rad"], dtype=float)
        self.release_duration_s = float(cfg["release_duration_s"])
        self.route_points = np.array(cfg["route_waypoints"], dtype=float)
        self.route_durations_s = tuple(float(t) for t in cfg["route_segment_durations_s"])
        if (action.curve.knot_time_s[0] != 0.
                or not np.array_equal(action.curve.knot_qpos[0], self.original_start)
                or not np.array_equal(action.curve.knot_qpos[-1], self.nominal_end)):
            raise ValueError("Feasibility template must bind exact original endpoints")
        velocity, acceleration = _resting_endpoint_derivatives(action.curve)
        if np.any(velocity != 0.) or np.any(acceleration != 0.):
            raise ValueError("Original resting C2 endpoints required")
        fixed = np.vstack((self.route_points, self.original_start))
        if (np.any(fixed < self.bounds[:, 0]) or np.any(fixed > self.bounds[:, 1])
                or np.any(self.nominal_end < self.bounds[:, 0])
                or np.any(self.nominal_end > self.bounds[:, 1])):
            raise ValueError("Static recovery template outside original reference bounds")
        for a, b, duration in zip(fixed[:-1], fixed[1:], self.route_durations_s[1:]):
            curve = C2JointSpline([0., duration], [a, b])
            if np.any(np.asarray(curve.analytic_extrema()["peak_speed_rad_s"]) > 2.):
                raise ValueError("Static recovery suffix exceeds original reference speed")
        for value in (self.bounds, self.nominal_end, self.original_start, self.delta, self.route_points):
            value.setflags(write=False)

    def check(self, anchor_q, nominal_start):
        anchor, nominal = np.asarray(anchor_q, float), np.asarray(nominal_start, float)
        if (anchor.shape != (7,) or nominal.shape != (7,)
                or not np.isfinite([anchor, nominal]).all()):
            raise ValueError("Finite current own state and nominal reference required")
        if (np.any(anchor < self.bounds[:, 0]-ACTUAL_LIMIT_TOL_RAD)
                or np.any(anchor > self.bounds[:, 1]+ACTUAL_LIMIT_TOL_RAD)):
            raise ValueError("Actual anchor outside existing physical-state tolerance")
        if not np.array_equal(nominal, self.nominal_end):
            raise ValueError("Recovery eligibility contradicts original resting nominal endpoint")
        target = anchor+self.delta
        if (not np.isfinite(target).all() or np.any(target < self.bounds[:, 0])
                or np.any(target > self.bounds[:, 1])):
            return False, "generated_release_target_outside_reference_bounds"
        if not _speed_feasible(nominal, target, self.release_duration_s):
            return False, "generated_release_reference_over_speed"
        if not _speed_feasible(target, self.route_points[0], self.route_durations_s[0]):
            return False, "generated_first_route_reference_over_speed"
        return True, None


class CoordinatedFeasibleMaskExecutor(CoordinatedPassThroughExecutor):
    def __init__(self, original, binding=None):
        if (not isinstance(original, CoordinatedPassThroughExecutor)
                or original.active is not None or original.coordinated_path is not None):
            raise ValueError("A fresh unstarted v5 executor is required")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.feasible_mask_binding = load_feasible_mask_binding() if binding is None else binding.validate_source()
        self.feasibility_template = FeasibleRecoveryTemplate(original)

    def _current_own_state(self, now=None):
        native_time, own_q = self._own_state_provider()
        if (isinstance(native_time, (bool, np.bool_))
                or not isinstance(native_time, (int, float, np.integer, np.floating))
                or not np.isfinite(native_time)):
            raise ValueError("Finite current mask time required")
        expected = self._last_observed_time if now is None else now
        if (isinstance(expected, (bool, np.bool_))
                or not isinstance(expected, (int, float, np.integer, np.floating))
                or not np.isfinite(expected) or float(native_time) != float(expected)):
            raise ValueError("Own-state provider must match the exact current mask time")
        return float(native_time), own_q

    def recovery_feasibility(self, now):
        native_time, own_q = self._current_own_state(now)
        return self.feasibility_template.check(own_q, self.target(native_time))

    def recovery_mask_diagnostics(self, now=None):
        """Pure diagnostic: a blocked generated path is not a solved state."""
        names = super().available()
        eligible = RECOVER_ACTION_NAME in names
        applies = bool(eligible and self.active == ACTION1)
        result = dict(raw_recovery_eligible=eligible, feasibility_filter_applies=applies,
            effective_recovery_available=eligible, rejection_reason=None)
        if applies:
            native_time, own_q = self._current_own_state(now)
            feasible, reason = self.feasibility_template.check(own_q, self.target(native_time))
            result.update(effective_recovery_available=feasible, rejection_reason=reason,
                          native_time_s=native_time)
        return result

    def available(self):
        names = super().available()
        if self.active != ACTION1 or RECOVER_ACTION_NAME not in names:
            return names
        native_time, own_q = self._current_own_state()
        feasible, _ = self.feasibility_template.check(own_q, self.target(native_time))
        return names if feasible else tuple(name for name in names if name != RECOVER_ACTION_NAME)

    def request(self, action, now):
        self.feasible_mask_binding.validate_source()
        return super().request(action, now)


def _install_hooks(graph, binding, slots):
    if "_coordinated_feasible_mask_hook" in vars(graph):
        raise ValueError("Feasible mask cannot be installed twice")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        binding.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            executors[slot] = CoordinatedFeasibleMaskExecutor(executors[slot], binding)
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing feasible masks changed native state")

    def observe(instance, slot):
        result = old_observe(slot)
        if isinstance(instance.executors[slot], CoordinatedFeasibleMaskExecutor):
            result = dict(result, recovery_available=bool(result["mask"][35]))
        return result

    def reset(instance, *args, **kwargs):
        binding.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedFeasibleMaskExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate feasible-mask executors")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe, graph.reset = MethodType(observe, graph), MethodType(reset, graph)
    graph._coordinated_feasible_mask_hook = True


class CoordinatedFeasibleMaskEnv:
    def __init__(self, env, graph, slots, binding=None):
        self.env, self.graph, self.graph_slots = env, graph, tuple(slots)
        self.binding = load_feasible_mask_binding() if binding is None else binding.validate_source()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        self.binding.validate_source()
        result = copy.deepcopy(self.env.identity())
        result["pass_through_gate_binding"] = result.pop("active_coordinated_recovery_candidate")
        result.update(factory=FACTORY, environment_purpose="isolated_action35_feasible_mask_engineering_candidate",
            active_coordinated_recovery_candidate=self.binding.identity(),
            checkpoint_resume_compatible=False, admitted_to_training=False,
            admitted_to_formal_comparison=False)
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def recovery_mask_diagnostics(self):
        return {slot: self.graph.executors[slot].recovery_mask_diagnostics()
                for slot in self.graph_slots}

    def reset(self, **kwargs):
        self.binding.validate_source()
        return self.env.reset(**kwargs)

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info["pass_through_gate_binding"] = info.pop("active_coordinated_recovery_candidate")
        info["active_coordinated_recovery_candidate"] = dict(version=VERSION,
            implementation_sha256=dict(self.binding.implementation_sources),
            active_gate_version=GATE_VERSION, automatic_selection=False, admitted_to_training=False)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_coordinated_feasible_mask_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    binding = load_feasible_mask_binding()
    env = make_coordinated_pass_through_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=common_preparation, exact_check=exact_check,
        recovery_profile=recovery_profile, handoff_profile=handoff_profile)
    try:
        graph, slots = env.graph, env.graph_slots
        if graph is not None:
            _install_hooks(graph, binding, slots)
        return CoordinatedFeasibleMaskEnv(env, graph, slots, binding)
    except BaseException:
        env.close()
        raise
