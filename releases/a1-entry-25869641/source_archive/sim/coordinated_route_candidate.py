"""Isolated, policy-selected action1 return route; never a default or admission.

The original forward action1 and action11 reverse are unchanged. Selector35
may instead traverse a separately certified sequence of resting C2 segments
after action1 has finished but the measured endpoint is not stable. Every
segment waits for the existing measured-state gate, without native resets.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_recovery import RECOVER_ACTION_NAME
from .a1_release import DEFAULT_PACKAGE
from .coordinated_recovery_candidate import _native_graph
from .feedback_policy import SkillGraphExecutor
from .handoff_recovery_candidate import make_handoff_recovery_env
from .motion_spline import C2JointSpline


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_route_candidate_v2"
FACTORY = "sim.coordinated_route_candidate:make_coordinated_route_env"
DEFAULT_PATH = ROOT / "config/a1_coordinated_route_candidate_v2.json"
ACTION1 = "cut_down_left_to_right"
_SOURCES = (
    "sim/coordinated_route_candidate.py", "sim/coordinated_recovery_candidate.py",
    "sim/feedback_policy.py", "sim/motion_spline.py", "sim/a1_graph_env.py",
    "sim/a1_attack_patch.py", "sim/a1_action_subset.py",
    "sim/handoff_recovery_candidate.py",
)
_FIELDS = {"schema_version", "name", "offset_rad", "departure_duration_s",
           "return_duration_s", "middle_waypoints", "middle_segment_durations_s"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _finite_number(value):
    return type(value) in (int, float) and np.isfinite(value)


def _vector(value):
    return isinstance(value, list) and len(value) == 7 and all(_finite_number(x) for x in value)


def _parse(raw):
    def unique(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate coordinated-route field: " + key)
            value[key] = item
        return value
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 65536:
        raise ValueError("Bounded source-bound coordinated-route JSON bytes required")
    cfg = json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite value: " + x)))
    if (not isinstance(cfg, dict) or set(cfg) != _FIELDS
            or type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 2
            or cfg.get("name") != VERSION or not _vector(cfg.get("offset_rad"))
            or any(not _finite_number(cfg.get(key)) or cfg[key] != 1.2
                   for key in ("departure_duration_s", "return_duration_s"))):
        raise ValueError("Exact schema2 route candidate and fixed 1.2s end segments required")
    points, durations = cfg["middle_waypoints"], cfg["middle_segment_durations_s"]
    if (not isinstance(points, list) or len(points) < 2 or not all(_vector(p) for p in points)
            or not isinstance(durations, list) or len(durations) != len(points)-1
            or any(not _finite_number(t) or t <= 0. for t in durations)):
        raise ValueError("Absolute seven-joint waypoints and one positive duration per middle edge required")
    return cfg


@dataclass(frozen=True)
class CoordinatedRouteProfile:
    source_path: Path
    source_bytes: bytes
    implementation_sources: tuple

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    @property
    def configuration(self):
        return copy.deepcopy(_parse(self.source_bytes))

    def validate_source(self):
        _parse(self.source_bytes)
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Coordinated-route configuration changed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Coordinated-route implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, configuration=self.configuration,
            config_sha256=self.source_sha256,
            implementation_sha256=dict(self.implementation_sources),
            selector=35, original_action_id=1, original_action_name=ACTION1,
            selector_label="legacy recover_reverse_original_C2_v1; this candidate action1 path is a new route",
            other_recovery="action11 retains exact original reverse behavior",
            middle_waypoint_coordinates="absolute CAD joint radians including exact end+offset and start+offset",
            stage_gate=dict(position_error_rad=.05, actual_speed_rad_s=.10, stable_s=.10),
            stage_clock="native time; every measured wait freezes cumulative nominal progress",
            progress_semantics="completed nominal stage durations plus current clamped stage time, divided by total nominal duration",
            public_layout_version="own_graph_explicit_recovery_v2",
            automatic_recovery=False, physical_state_reset=False,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            certificate_scope="resting C2/range/speed reference only, not native collision or escape")


def load_coordinated_route_profile(path=DEFAULT_PATH):
    if isinstance(path, CoordinatedRouteProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return CoordinatedRouteProfile(path, raw,
        tuple((name, _sha((ROOT/name).read_bytes())) for name in _SOURCES)).validate_source()


def _resting_endpoint_derivatives(curve):
    controls, intervals = curve.bezier_controls, np.diff(curve.knot_time_s)
    velocity = np.stack((5*(controls[0, 1]-controls[0, 0])/intervals[0],
                         5*(controls[-1, -1]-controls[-1, -2])/intervals[-1]))
    acceleration = np.stack((
        20*((controls[0, 2]-controls[0, 1])-(controls[0, 1]-controls[0, 0]))/intervals[0]**2,
        20*((controls[-1, -1]-controls[-1, -2])-(controls[-1, -2]-controls[-1, -3]))/intervals[-1]**2))
    return velocity, acceleration


class CoordinatedRoutePath:
    """Independent double-rest C2 segments, not a shifted old reverse curve."""
    def __init__(self, original_curve, start_q, end_q, profile, bounds):
        if not isinstance(original_curve, C2JointSpline):
            raise ValueError("Existing original action1 C2 curve required")
        self.profile = load_coordinated_route_profile(profile)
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
        self.offset = np.array(cfg["offset_rad"], dtype=float)
        self.middle_waypoints = np.array(cfg["middle_waypoints"], dtype=float)
        if (not np.array_equal(self.middle_waypoints[0], end+self.offset)
                or not np.array_equal(self.middle_waypoints[-1], start+self.offset)):
            raise ValueError("Middle route must include exact original end+offset and start+offset")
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
        self.offset.setflags(write=False)
        self.middle_waypoints.setflags(write=False)
        for endpoint in self.stage_endpoints:
            endpoint.setflags(write=False)
        peaks = []
        for index, curve in enumerate(self.stages):
            controls = curve.bezier_controls
            if np.any(controls < limits[:, 0]) or np.any(controls > limits[:, 1]):
                raise ValueError("Coordinated route exceeds unchanged joint envelope")
            velocity, acceleration = _resting_endpoint_derivatives(curve)
            if np.any(velocity != 0.) or np.any(acceleration != 0.):
                raise ValueError("Every route segment must have resting C2 endpoints")
            if index and not np.array_equal(self.stages[index-1].knot_qpos[-1], curve.knot_qpos[0]):
                raise ValueError("Route stage endpoints are not exactly continuous")
            peak = np.asarray(curve.analytic_extrema()["peak_speed_rad_s"])
            if not np.isfinite(peak).all() or np.any(peak > 2.):
                raise ValueError("Coordinated route exceeds unchanged 2rad/s reference speed")
            peaks.append(peak)
        self.certificate = dict(stage_names=list(self.stage_names),
            stage_durations_s=list(self.stage_durations_s), total_nominal_duration_s=self.duration_s,
            actual_waits_add_native_time=True, middle_waypoints_absolute_rad=self.middle_waypoints.tolist(),
            stage_peak_reference_speed_rad_s=[p.tolist() for p in peaks],
            peak_reference_speed_rad_s=np.max(peaks, axis=0).tolist(),
            joint_envelope_verified=True, endpoint_and_stage_join_velocity_zero=True,
            endpoint_and_stage_join_acceleration_zero=True,
            original_coefficients_sha256=_sha(original_curve.coefficients.tobytes()),
            middle_route_replaces_original_reverse=True, offset_rad=self.offset.tolist(),
            final_node_exact=True, reference_only_not_physical_escape_certificate=True)

    def _stage(self, stage):
        if type(stage) is not int or not 0 <= stage < len(self.stages):
            raise ValueError("Explicit in-range coordinated-route stage required")
        return self.stages[stage]

    def sample(self, stage, elapsed):
        curve = self._stage(stage)
        if not np.isfinite(elapsed):
            raise ValueError("Finite route time required")
        return curve.sample(float(np.clip(elapsed, 0., curve.duration_s)))

    def stage_bezier_controls(self, stage):
        return self._stage(stage).bezier_controls.copy()


class CoordinatedRouteExecutor(SkillGraphExecutor):
    def __init__(self, original, profile, bounds):
        if not isinstance(original, SkillGraphExecutor) or original.active is not None:
            raise ValueError("Install route executor only on a fresh inactive original executor")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.coordinated_profile = load_coordinated_route_profile(profile)
        action = self.actions.get(ACTION1)
        if action is None or self.recovery_profile is None or ACTION1 not in self.recovery_profile.eligible_action_names:
            raise ValueError("Explicit original action1 recovery eligibility required")
        self.coordinated_path = CoordinatedRoutePath(action.curve, self.nodes[action.start_node],
            self.nodes[action.end_node], self.coordinated_profile, bounds)
        self.coordinated_active = False
        self.coordinated_stage = None
        self._coordinated_stage_start = self._coordinated_start = None
        self._coordinated_completed_waits = [0.]*len(self.coordinated_path.stages)
        self._coordinated_completed = False

    def request(self, action, now):
        selected = action == RECOVER_ACTION_NAME and self.active == ACTION1 and self.recovery_available
        if selected:
            self.coordinated_profile.validate_source()
        super().request(action, now)
        if selected:
            self.coordinated_active, self.coordinated_stage = True, 0
            self._coordinated_stage_start = self._coordinated_start = float(now)
            self._coordinated_completed_waits = [0.]*len(self.coordinated_path.stages)
            self._coordinated_completed = False
            self.events.append(dict(event="coordinated_route_reference_started", action=action,
                                    time_s=float(now), profile=VERSION))

    def target(self, now):
        if self.coordinated_active:
            return self.coordinated_path.sample(self.coordinated_stage, float(now)-self._coordinated_stage_start)
        return super().target(now)

    def observe(self, now, q, velocity):
        if not self.coordinated_active:
            return super().observe(now, q, velocity)
        q, velocity = np.asarray(q), np.asarray(velocity)
        if (q.shape != (7,) or velocity.shape != (7,) or not np.isfinite([q, velocity]).all()
                or not np.isfinite(now) or float(now) < self._coordinated_stage_start):
            raise ValueError("Finite monotone own-state observation required")
        stage = self.coordinated_stage
        elapsed = float(now)-self._coordinated_stage_start
        finished = elapsed >= self.coordinated_path.stage_durations_s[stage]
        final_stage = stage == len(self.coordinated_path.stages)-1
        self.reference_finished = bool(final_stage and finished)
        self.ready, self.recovery_available = False, False
        stable = bool(finished and np.max(np.abs(q-self.coordinated_path.stage_endpoints[stage])) <= .05
                      and np.max(np.abs(velocity)) <= .10)
        if not stable:
            self.stable_since_s = None
            return
        if self.stable_since_s is None:
            self.stable_since_s = float(now)
        if float(now)-self.stable_since_s < .1-1e-9:
            return
        self._coordinated_completed_waits[stage] = max(0., elapsed-self.coordinated_path.stage_durations_s[stage])
        self.events.append(dict(event="coordinated_route_stage_completed", stage=stage,
            stage_name=self.coordinated_path.stage_names[stage], time_s=float(now),
            measured_wait_s=self._coordinated_completed_waits[stage]))
        if not final_stage:
            self.coordinated_stage += 1
            self._coordinated_stage_start = float(now)
            self.stable_since_s = None
            self.reference_finished = False
        else:
            destination = self.actions[ACTION1].start_node
            self.events.append(dict(event="recovered", action=ACTION1, time_s=float(now),
                                    node=destination, recovery_reference=VERSION))
            self.active, self.started_s, self.node = None, None, destination
            self.recovering, self.recovery_started_s = False, None
            self.recovery_available, self.ready, self.reference_finished = False, True, True
            self.coordinated_active, self._coordinated_completed = False, True
            self.coordinated_stage = None

    def coordinated_progress(self, now):
        if not self.coordinated_active:
            return 1. if self._coordinated_completed else 0.
        prior = sum(self.coordinated_path.stage_durations_s[:self.coordinated_stage])
        elapsed = np.clip(float(now)-self._coordinated_stage_start, 0.,
                          self.coordinated_path.stage_durations_s[self.coordinated_stage])
        return float((prior+elapsed)/self.coordinated_path.duration_s)

    def coordinated_diagnostics(self, now):
        stage = self.coordinated_stage
        return dict(active=self.coordinated_active, stage=stage,
            stage_name=None if stage is None else self.coordinated_path.stage_names[stage],
            progress=self.coordinated_progress(now), reference_finished=self.reference_finished,
            completed_waits_s=list(self._coordinated_completed_waits),
            total_nominal_duration_s=self.coordinated_path.duration_s,
            actual_elapsed_s=None if self._coordinated_start is None else float(now)-self._coordinated_start,
            certificate=copy.deepcopy(self.coordinated_path.certificate))


def _install_hooks(graph, profile, slots):
    if "_coordinated_recovery_hook" in vars(graph) or "_coordinated_route_hook" in vars(graph):
        raise ValueError("Route candidate cannot be nested with an existing recovery overlay")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        profile.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            joints = [instance.scene.model.joint(slot+"_J"+str(i)).id for i in range(7)]
            executors[slot] = CoordinatedRouteExecutor(executors[slot], profile,
                                                       instance.scene.model.jnt_range[joints])
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing route executors changed native state")

    def observe(instance, slot):
        value = old_observe(slot)
        executor = instance.executors[slot]
        if isinstance(executor, CoordinatedRouteExecutor) and executor.coordinated_active:
            value = dict(value, progress=executor.coordinated_progress(instance.scene.data.time))
        return value

    def reset(instance, *args, **kwargs):
        profile.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedRouteExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate the route executor")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe = MethodType(observe, graph)
    graph.reset = MethodType(reset, graph)
    graph._coordinated_route_hook = True


class CoordinatedRouteEnv:
    def __init__(self, env, profile, graph, slots):
        self.env, self.profile, self.graph, self.graph_slots = env, profile, graph, tuple(slots)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        self.profile.validate_source()
        result = copy.deepcopy(self.env.identity())
        inherited = result.pop("active_action1_recovery_candidate", None)
        result.update(factory=FACTORY, environment_purpose="isolated_coordinated_action1_route_diagnostic",
            historical_action1_reverse_profile_not_active=inherited,
            active_coordinated_recovery_candidate=self.profile.identity(),
            coordinated_graph_slots=list(self.graph_slots), action11_original_reverse_unchanged=True,
            graph_action_count=36 if self.graph_slots else None,
            graph_feature_size=181 if self.graph_slots else None, continuous_action_dimension=7,
            inherited_action1_certificate_scope="historical original reverse only; independent route has its own certificate",
            admitted_to_training=False, admitted_to_formal_comparison=False,
            formal_trainer_entrypoint=False, checkpoint_resume_compatible=False)
        if self.graph is not None and self.graph.executors:
            result["coordinated_reference_certificates"] = {slot: copy.deepcopy(
                self.graph.executors[slot].coordinated_path.certificate) for slot in self.graph_slots}
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def reset(self, **kwargs):
        self.profile.validate_source()
        return self.env.reset(**kwargs)

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info.pop("active_action1_recovery_candidate", None)
        info["active_coordinated_recovery_candidate"] = dict(version=VERSION,
            config_sha256=self.profile.source_sha256, graph_slots=list(self.graph_slots),
            admitted_to_training=False, automatic_selection=False)
        if self.graph is not None:
            info["coordinated_recovery"] = {slot: self.graph.executors[slot].coordinated_diagnostics(
                self.graph.scene.data.time) for slot in self.graph_slots}
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_coordinated_route_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    profile = load_coordinated_route_profile(recovery_profile)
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
        return CoordinatedRouteEnv(env, profile, graph, slots)
    except BaseException:
        env.close()
        raise
