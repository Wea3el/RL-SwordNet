"""Explicit-entry route candidate, reusing the unchanged v2 execution gates.

Only the route definition differs: its first absolute waypoint need not equal
the original endpoint plus a common offset. No physics, control, action size,
actual-ready tolerance, default factory, or formal admission is changed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_release import DEFAULT_PACKAGE
from .feedback_policy import SkillGraphExecutor
from .motion_spline import C2JointSpline
from .handoff_recovery_candidate import make_handoff_recovery_env
from .coordinated_route_candidate import (
    ACTION1, VERSION as PREVIOUS_VERSION, CoordinatedRouteProfile,
    CoordinatedRoutePath, CoordinatedRouteExecutor, CoordinatedRouteEnv,
    _finite_number, _vector, _resting_endpoint_derivatives, _native_graph,
)


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_entry_route_candidate_v3"
FACTORY = "sim.coordinated_entry_route_candidate:make_coordinated_entry_route_env"
DEFAULT_PATH = ROOT / "config/a1_coordinated_entry_route_candidate_v3.json"
_SOURCES = ("sim/coordinated_entry_route_candidate.py", "sim/coordinated_route_candidate.py",
    "sim/coordinated_recovery_candidate.py", "sim/feedback_policy.py", "sim/motion_spline.py",
    "sim/a1_graph_env.py", "sim/a1_attack_patch.py", "sim/a1_action_subset.py",
    "sim/handoff_recovery_candidate.py")
_FIELDS = {"schema_version", "name", "departure_duration_s", "return_duration_s",
           "middle_waypoints", "middle_segment_durations_s"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def unique(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate explicit-entry route field: " + key)
            value[key] = item
        return value
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 65536:
        raise ValueError("Bounded source-bound explicit-entry route bytes required")
    cfg = json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite value: " + x)))
    if (not isinstance(cfg, dict) or set(cfg) != _FIELDS
            or type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 3
            or cfg.get("name") != VERSION
            or any(not _finite_number(cfg.get(key)) or cfg[key] != 1.2
                   for key in ("departure_duration_s", "return_duration_s"))):
        raise ValueError("Exact schema3 explicit-entry candidate with fixed 1.2s end segments required")
    points, durations = cfg["middle_waypoints"], cfg["middle_segment_durations_s"]
    if (not isinstance(points, list) or len(points) < 2 or not all(_vector(p) for p in points)
            or not isinstance(durations, list) or len(durations) != len(points)-1
            or any(not _finite_number(t) or t <= 0. for t in durations)):
        raise ValueError("Absolute seven-joint route and one positive duration per middle edge required")
    return cfg


@dataclass(frozen=True)
class CoordinatedEntryRouteProfile(CoordinatedRouteProfile):
    @property
    def configuration(self):
        return copy.deepcopy(_parse(self.source_bytes))

    def validate_source(self):
        _parse(self.source_bytes)
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Explicit-entry route configuration changed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Explicit-entry route implementation changed: " + name)
        return self

    def identity(self):
        result = super().identity()
        result.update(version=VERSION,
            middle_waypoint_coordinates="absolute CAD joint radians, independent explicit entry and final middle point",
            common_offset_constraint=False,
            execution_gate_source="unchanged coordinated_route_candidate v2 measured-state gate and progress state machine")
        return result


def load_coordinated_entry_route_profile(path=DEFAULT_PATH):
    if isinstance(path, CoordinatedEntryRouteProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return CoordinatedEntryRouteProfile(path, raw,
        tuple((name, _sha((ROOT/name).read_bytes())) for name in _SOURCES)).validate_source()


class CoordinatedEntryRoutePath(CoordinatedRoutePath):
    """Use v2 sampling API, with independently specified entry/route points."""
    def __init__(self, original_curve, start_q, end_q, profile, bounds):
        if not isinstance(original_curve, C2JointSpline):
            raise ValueError("Existing original action1 C2 curve required")
        self.profile = load_coordinated_entry_route_profile(profile)
        cfg = self.profile.configuration
        start, end, limits = np.asarray(start_q, float), np.asarray(end_q, float), np.asarray(bounds, float)
        if (start.shape != (7,) or end.shape != (7,) or limits.shape != (7, 2)
                or not np.isfinite([start, end]).all() or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1]) or original_curve.knot_time_s[0] != 0.
                or not np.array_equal(original_curve.knot_qpos[0], start)
                or not np.array_equal(original_curve.knot_qpos[-1], end)):
            raise ValueError("Exact original endpoints and finite ordered seven-joint bounds required")
        velocity, acceleration = _resting_endpoint_derivatives(original_curve)
        if np.any(velocity != 0.) or np.any(acceleration != 0.):
            raise ValueError("Original endpoints must be resting for continuous route handoff")
        self.original = original_curve
        self.middle_waypoints = np.array(cfg["middle_waypoints"], dtype=float)
        self.departure = C2JointSpline([0., cfg["departure_duration_s"]], [end, self.middle_waypoints[0]])
        self.middle = tuple(C2JointSpline([0., duration], [a, b])
            for duration, a, b in zip(cfg["middle_segment_durations_s"],
                                       self.middle_waypoints[:-1], self.middle_waypoints[1:]))
        self.returning = C2JointSpline([0., cfg["return_duration_s"]], [self.middle_waypoints[-1], start])
        self.stages = (self.departure, *self.middle, self.returning)
        self.stage_names = ("departure", *(f"middle_{i}" for i in range(len(self.middle))), "return")
        self.stage_durations_s = tuple(curve.duration_s for curve in self.stages)
        self.stage_endpoints = tuple(curve.knot_qpos[-1].copy() for curve in self.stages)
        self.duration_s = sum(self.stage_durations_s)
        if not np.isfinite(self.duration_s):
            raise ValueError("Finite total nominal route duration required")
        self.middle_waypoints.setflags(write=False)
        for endpoint in self.stage_endpoints:
            endpoint.setflags(write=False)
        peaks = []
        for index, curve in enumerate(self.stages):
            controls = curve.bezier_controls
            if np.any(controls < limits[:, 0]) or np.any(controls > limits[:, 1]):
                raise ValueError("Explicit-entry route exceeds unchanged joint envelope")
            velocity, acceleration = _resting_endpoint_derivatives(curve)
            if np.any(velocity != 0.) or np.any(acceleration != 0.):
                raise ValueError("Every explicit-entry segment must have resting C2 endpoints")
            if index and not np.array_equal(self.stages[index-1].knot_qpos[-1], curve.knot_qpos[0]):
                raise ValueError("Explicit-entry route stage endpoints are not exactly continuous")
            peak = np.asarray(curve.analytic_extrema()["peak_speed_rad_s"])
            if not np.isfinite(peak).all() or np.any(peak > 2.):
                raise ValueError("Explicit-entry route exceeds unchanged 2rad/s reference speed")
            peaks.append(peak)
        self.certificate = dict(stage_names=list(self.stage_names),
            stage_durations_s=list(self.stage_durations_s), total_nominal_duration_s=self.duration_s,
            actual_waits_add_native_time=True, middle_waypoints_absolute_rad=self.middle_waypoints.tolist(),
            stage_peak_reference_speed_rad_s=[p.tolist() for p in peaks],
            peak_reference_speed_rad_s=np.max(peaks, axis=0).tolist(),
            joint_envelope_verified=True, endpoint_and_stage_join_velocity_zero=True,
            endpoint_and_stage_join_acceleration_zero=True,
            original_coefficients_sha256=_sha(original_curve.coefficients.tobytes()),
            departure_start_exact_original_end=True, independent_entry_waypoint=True,
            common_offset_constraint=False, middle_route_replaces_original_reverse=True,
            final_node_exact=True, reference_only_not_physical_escape_certificate=True)


class CoordinatedEntryRouteExecutor(CoordinatedRouteExecutor):
    def __init__(self, original, profile, bounds):
        if not isinstance(original, SkillGraphExecutor) or original.active is not None:
            raise ValueError("Install explicit-entry executor only on a fresh inactive executor")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.coordinated_profile = load_coordinated_entry_route_profile(profile)
        action = self.actions.get(ACTION1)
        if action is None or self.recovery_profile is None or ACTION1 not in self.recovery_profile.eligible_action_names:
            raise ValueError("Explicit original action1 recovery eligibility required")
        self.coordinated_path = CoordinatedEntryRoutePath(action.curve, self.nodes[action.start_node],
            self.nodes[action.end_node], self.coordinated_profile, bounds)
        self.coordinated_active, self.coordinated_stage = False, None
        self._coordinated_stage_start = self._coordinated_start = None
        self._coordinated_completed_waits = [0.]*len(self.coordinated_path.stages)
        self._coordinated_completed = False

    def _tag_new_events(self, start):
        # The inherited execution equations are identical. Only their event
        # provenance must identify the independently bound route version.
        for event in self.events[start:]:
            for key in ("profile", "recovery_reference"):
                if event.get(key) == PREVIOUS_VERSION:
                    event[key] = VERSION

    def request(self, action, now):
        start = len(self.events)
        super().request(action, now)
        self._tag_new_events(start)

    def observe(self, now, q, velocity):
        start = len(self.events)
        super().observe(now, q, velocity)
        self._tag_new_events(start)


def _install_hooks(graph, profile, slots):
    if any(key in vars(graph) for key in (
            "_coordinated_recovery_hook", "_coordinated_route_hook", "_coordinated_entry_route_hook")):
        raise ValueError("Explicit-entry candidate cannot be nested with another recovery overlay")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        profile.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            joints = [instance.scene.model.joint(slot+"_J"+str(i)).id for i in range(7)]
            executors[slot] = CoordinatedEntryRouteExecutor(executors[slot], profile,
                                                           instance.scene.model.jnt_range[joints])
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing explicit-entry executors changed native state")

    def observe(instance, slot):
        value = old_observe(slot)
        executor = instance.executors[slot]
        if isinstance(executor, CoordinatedEntryRouteExecutor) and executor.coordinated_active:
            value = dict(value, progress=executor.coordinated_progress(instance.scene.data.time))
        return value

    def reset(instance, *args, **kwargs):
        profile.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedEntryRouteExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate the explicit-entry executor")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe, graph.reset = MethodType(observe, graph), MethodType(reset, graph)
    graph._coordinated_entry_route_hook = True


class CoordinatedEntryRouteEnv(CoordinatedRouteEnv):
    def identity(self):
        result = super().identity()
        result.update(factory=FACTORY, environment_purpose="isolated_explicit_entry_action1_route_diagnostic")
        return result

    def step(self, actions):
        observations, rewards, done, info = super().step(actions)
        info["active_coordinated_recovery_candidate"]["version"] = VERSION
        return observations, rewards, done, info


def make_coordinated_entry_route_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    profile = load_coordinated_entry_route_profile(recovery_profile)
    env = make_handoff_recovery_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=common_preparation, exact_check=exact_check, handoff_profile=handoff_profile)
    try:
        graph = _native_graph(env)
        slots = () if kind == "a2" else ("a1", "a2") if kind == "graph" else (graph_slot,)
        if bool(slots) != (graph is not None):
            raise ValueError("Concrete graph and declared control kind disagree")
        if graph is not None:
            if graph.action_count != 36 or graph.action_names[1] != ACTION1 or graph.recover_action_id != 35:
                raise ValueError("Original action1 and selector35 numbering required")
            _install_hooks(graph, profile, slots)
        return CoordinatedEntryRouteEnv(env, profile, graph, slots)
    except BaseException:
        env.close()
        raise
