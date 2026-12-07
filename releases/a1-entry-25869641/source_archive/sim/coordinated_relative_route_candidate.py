"""Own-state-anchored voluntary release template, isolated from all defaults.

At an explicit legal action35 choice, the fixed template anchors its first
goal at current own q plus a fixed delta. Its reference still starts at the
existing nominal endpoint. Generation proves bounds/C2/speed before any
executor state changes; no native state, force cap, or ordinary action changes.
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
from .a1_recovery import RECOVER_ACTION_NAME
from .a1_graph_env import ACTUAL_LIMIT_TOL_RAD
from .feedback_policy import SkillGraphExecutor
from .motion_spline import C2JointSpline
from .handoff_recovery_candidate import make_handoff_recovery_env
from .coordinated_route_candidate import (
    ACTION1, VERSION as BASE_VERSION, CoordinatedRouteProfile, CoordinatedRoutePath,
    CoordinatedRouteExecutor, _finite_number, _vector,
    _resting_endpoint_derivatives, _native_graph,
)


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_relative_route_candidate_v4"
FACTORY = "sim.coordinated_relative_route_candidate:make_coordinated_relative_route_env"
DEFAULT_PATH = ROOT / "config/a1_coordinated_relative_route_candidate_v4.json"
_FIELDS = {"schema_version", "name", "release_delta_rad", "release_duration_s",
           "route_waypoints", "route_segment_durations_s", "projection_min"}
_SOURCES = ("sim/coordinated_relative_route_candidate.py", "sim/coordinated_route_candidate.py",
    "sim/coordinated_recovery_candidate.py", "sim/feedback_policy.py", "sim/motion_spline.py",
    "sim/a1_graph_env.py", "sim/a1_attack_patch.py", "sim/a1_action_subset.py",
    "sim/handoff_recovery_candidate.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def unique(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate relative-route field: " + key)
            value[key] = item
        return value
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 65536:
        raise ValueError("Bounded source-bound relative-route bytes required")
    cfg = json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite value: " + x)))
    if (not isinstance(cfg, dict) or set(cfg) != _FIELDS
            or type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 4
            or cfg.get("name") != VERSION or not _vector(cfg.get("release_delta_rad"))
            or not _finite_number(cfg.get("release_duration_s")) or cfg["release_duration_s"] != 1.2
            or not _finite_number(cfg.get("projection_min")) or cfg["projection_min"] != .8):
        raise ValueError("Exact schema4 relative template, 1.2s release and 0.8 projection required")
    delta = np.asarray(cfg["release_delta_rad"], dtype=float)
    if not np.isfinite(delta@delta) or delta@delta <= 0.:
        raise ValueError("Finite nonzero release direction required")
    points, durations = cfg["route_waypoints"], cfg["route_segment_durations_s"]
    if (not isinstance(points, list) or not points or not all(_vector(p) for p in points)
            or not isinstance(durations, list) or len(durations) != len(points)+1
            or any(not _finite_number(t) or t <= 0. for t in durations)):
        raise ValueError("Absolute route points and positive durations through the original start required")
    return cfg


@dataclass(frozen=True)
class CoordinatedRelativeRouteProfile(CoordinatedRouteProfile):
    @property
    def configuration(self):
        return copy.deepcopy(_parse(self.source_bytes))

    def validate_source(self):
        _parse(self.source_bytes)
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Relative-route configuration changed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Relative-route implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, configuration=self.configuration,
            config_sha256=self.source_sha256, implementation_sha256=dict(self.implementation_sources),
            selector=35, original_action_id=1, original_action_name=ACTION1,
            anchor_rule="at explicit legal35: read current own q and native time, freeze anchor; no opponent or contact information",
            reference_start_rule="existing nominal action1 endpoint, never instantaneous actual-q projection",
            release_goal_rule="anchor_q + fixed release_delta_rad",
            actual_anchor_limit_tolerance_rad=ACTUAL_LIMIT_TOL_RAD,
            stage_gate=dict(position_error_rad=.05, actual_speed_rad_s=.10, stable_s=.10),
            release_extra_gate="dot(actual_q-anchor_q,delta)/dot(delta,delta)>=0.8 for the same full stable dwell",
            public_layout_version="own_graph_explicit_recovery_v2",
            progress_semantics="cumulative nominal stage duration; measured waits freeze progress",
            runtime_evidence_scope="anchor, generated coefficients and certificate only in diagnostics, never contract identity",
            automatic_recovery=False, online_path_planning=False, physical_state_reset=False,
            other_recovery="action11 remains exact original reverse",
            required_before_training="mask feasible generation before offering35",
            current_candidate_mask="unchanged; invalid requested generation is explicitly rejected atomically",
            admitted_to_training=False, admitted_to_formal_comparison=False,
            certificate_scope="generated reference bounds/C2/speed only, not physical release or contact safety")


def load_coordinated_relative_route_profile(path=DEFAULT_PATH):
    if isinstance(path, CoordinatedRelativeRouteProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return CoordinatedRelativeRouteProfile(path, raw,
        tuple((name, _sha((ROOT/name).read_bytes())) for name in _SOURCES)).validate_source()


class CoordinatedRelativeRoutePath(CoordinatedRoutePath):
    def __init__(self, original_curve, start_q, end_q, profile, bounds, *, anchor_q, nominal_start):
        if not isinstance(original_curve, C2JointSpline):
            raise ValueError("Existing original action1 C2 curve required")
        self.profile = load_coordinated_relative_route_profile(profile)
        cfg = self.profile.configuration
        start, end = np.asarray(start_q, float), np.asarray(end_q, float)
        limits = np.asarray(bounds, float)
        anchor, nominal = np.asarray(anchor_q, float), np.asarray(nominal_start, float)
        if (any(a.shape != (7,) for a in (start, end, anchor, nominal)) or limits.shape != (7, 2)
                or not np.isfinite([start, end, anchor, nominal]).all() or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1]) or original_curve.knot_time_s[0] != 0.
                or not np.array_equal(original_curve.knot_qpos[0], start)
                or not np.array_equal(original_curve.knot_qpos[-1], end)
                or not np.array_equal(nominal, end)):
            raise ValueError("Finite own anchor and exact original/nominal endpoints required")
        if (np.any(anchor < limits[:, 0]-ACTUAL_LIMIT_TOL_RAD)
                or np.any(anchor > limits[:, 1]+ACTUAL_LIMIT_TOL_RAD)):
            raise ValueError("Own anchor outside the existing actual-state joint tolerance")
        velocity, acceleration = _resting_endpoint_derivatives(original_curve)
        if np.any(velocity != 0.) or np.any(acceleration != 0.):
            raise ValueError("Resting original endpoint required for continuous release start")
        self.original = original_curve
        self.anchor_q, self.nominal_start = anchor.copy(), nominal.copy()
        self.release_delta = np.array(cfg["release_delta_rad"], dtype=float)
        self.release_target = self.anchor_q+self.release_delta
        self.route_waypoints = np.array(cfg["route_waypoints"], dtype=float)
        points = np.vstack((nominal, self.release_target, self.route_waypoints, start))
        durations = (cfg["release_duration_s"], *cfg["route_segment_durations_s"])
        self.stages = tuple(C2JointSpline([0., duration], [a, b])
            for duration, a, b in zip(durations, points[:-1], points[1:]))
        self.departure, self.returning = self.stages[0], self.stages[-1]
        self.middle = self.stages[1:-1]
        self.stage_names = ("relative_release", *(f"route_{i}" for i in range(len(self.middle))), "return")
        self.stage_durations_s = tuple(curve.duration_s for curve in self.stages)
        self.stage_endpoints = tuple(curve.knot_qpos[-1].copy() for curve in self.stages)
        self.duration_s = sum(self.stage_durations_s)
        if not np.isfinite(self.duration_s):
            raise ValueError("Finite generated nominal duration required")
        peaks = []
        for index, curve in enumerate(self.stages):
            controls = curve.bezier_controls
            if np.any(controls < limits[:, 0]) or np.any(controls > limits[:, 1]):
                raise ValueError("Generated relative route exceeds unchanged joint envelope")
            velocity, acceleration = _resting_endpoint_derivatives(curve)
            if np.any(velocity != 0.) or np.any(acceleration != 0.):
                raise ValueError("Every generated route segment must have resting C2 endpoints")
            if index and not np.array_equal(self.stages[index-1].knot_qpos[-1], curve.knot_qpos[0]):
                raise ValueError("Generated route endpoints are not exactly continuous")
            peak = np.asarray(curve.analytic_extrema()["peak_speed_rad_s"])
            if not np.isfinite(peak).all() or np.any(peak > 2.):
                raise ValueError("Generated relative route exceeds unchanged 2rad/s speed")
            peaks.append(peak)
        for value in (self.anchor_q, self.nominal_start, self.release_delta,
                      self.release_target, self.route_waypoints, *self.stage_endpoints):
            value.setflags(write=False)
        self.certificate = dict(stage_names=list(self.stage_names),
            stage_durations_s=list(self.stage_durations_s), total_nominal_duration_s=self.duration_s,
            anchor_q=self.anchor_q.tolist(), nominal_start=self.nominal_start.tolist(),
            release_delta_rad=self.release_delta.tolist(), release_target=self.release_target.tolist(),
            stage_peak_reference_speed_rad_s=[p.tolist() for p in peaks],
            peak_reference_speed_rad_s=np.max(peaks, axis=0).tolist(),
            stage_coefficients_sha256=[_sha(c.coefficients.tobytes()) for c in self.stages],
            joint_envelope_verified=True, endpoint_and_stage_join_velocity_zero=True,
            endpoint_and_stage_join_acceleration_zero=True, final_node_exact=True,
            actual_waits_add_native_time=True, projection_min=.8,
            reference_only_not_physical_escape_certificate=True)

    def release_projection(self, q):
        value = np.asarray(q, float)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError("Finite own q required for release projection")
        return float((value-self.anchor_q)@self.release_delta/(self.release_delta@self.release_delta))


class CoordinatedRelativeRouteExecutor(CoordinatedRouteExecutor):
    def __init__(self, original, profile, bounds, *, own_state_provider):
        if not isinstance(original, SkillGraphExecutor) or original.active is not None or not callable(own_state_provider):
            raise ValueError("Fresh original executor and read-only own-state provider required")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.coordinated_profile = load_coordinated_relative_route_profile(profile)
        if ACTION1 not in self.actions or self.recovery_profile is None or ACTION1 not in self.recovery_profile.eligible_action_names:
            raise ValueError("Explicit action1 recovery eligibility required")
        self._relative_bounds = np.array(bounds, dtype=float, copy=True)
        if (self._relative_bounds.shape != (7, 2) or not np.isfinite(self._relative_bounds).all()
                or np.any(self._relative_bounds[:, 0] >= self._relative_bounds[:, 1])):
            raise ValueError("Ordered finite physical bounds required")
        self._relative_bounds.setflags(write=False)
        self._own_state_provider = own_state_provider
        self.coordinated_path = None
        self.coordinated_active, self.coordinated_stage = False, None
        self._coordinated_stage_start = self._coordinated_start = None
        self._coordinated_completed_waits, self._coordinated_completed = [], False
        self._last_observed_q, self._last_observed_time = None, None
        self.anchor_native_time_s = None

    def preview_recovery(self, now):
        """Pure generation check. No cache, executor mutation, or native write."""
        self.coordinated_profile.validate_source()
        if self.active != ACTION1 or not self.recovery_available or not np.isfinite(now):
            raise ValueError("A legal explicit action1 recovery choice is required before generation")
        native_time, own_q = self._own_state_provider()
        if not _finite_number(native_time) or float(native_time) != float(now):
            raise ValueError("Own-state provider must return the exact current request time")
        action = self.actions[ACTION1]
        return CoordinatedRelativeRoutePath(action.curve, self.nodes[action.start_node],
            self.nodes[action.end_node], self.coordinated_profile, self._relative_bounds,
            anchor_q=own_q, nominal_start=self.target(now))

    def request(self, action, now):
        selected = action == RECOVER_ACTION_NAME and self.active == ACTION1 and self.recovery_available
        if not selected:
            return SkillGraphExecutor.request(self, action, now)
        path = self.preview_recovery(now)
        # All generated-geometry validation is complete before the original
        # legal-request method is allowed to mutate any executor state.
        SkillGraphExecutor.request(self, action, now)
        self.coordinated_path = path
        self.coordinated_active, self.coordinated_stage = True, 0
        self._coordinated_stage_start = self._coordinated_start = float(now)
        self._coordinated_completed_waits = [0.]*len(path.stages)
        self._coordinated_completed = False
        self.anchor_native_time_s = float(now)
        self._last_observed_q, self._last_observed_time = path.anchor_q.copy(), float(now)
        self.events.append(dict(event="coordinated_relative_route_started", action=action,
            time_s=float(now), profile=VERSION, anchor_q=path.anchor_q.tolist(),
            nominal_start=path.nominal_start.tolist(), certificate=copy.deepcopy(path.certificate)))

    def observe(self, now, q, velocity):
        value, speed = np.asarray(q, float), np.asarray(velocity, float)
        if (value.shape != (7,) or speed.shape != (7,) or not np.isfinite([value, speed]).all()
                or not np.isfinite(now)):
            raise ValueError("Finite own measured state required")
        if (self.coordinated_active and self.coordinated_stage == 0
                and self.coordinated_path.release_projection(value) < .8):
            if float(now) < self._coordinated_stage_start:
                raise ValueError("Monotone native observation time required")
            self.reference_finished, self.ready, self.recovery_available = False, False, False
            self.stable_since_s = None
        else:
            start = len(self.events)
            super().observe(now, value, speed)
            for event in self.events[start:]:
                if event.get("recovery_reference") == BASE_VERSION:
                    event["recovery_reference"] = VERSION
        self._last_observed_q, self._last_observed_time = value.copy(), float(now)

    def coordinated_diagnostics(self, now):
        path = self.coordinated_path
        cfg = self.coordinated_profile.configuration
        return dict(active=self.coordinated_active, stage=self.coordinated_stage,
            stage_name=None if self.coordinated_stage is None else path.stage_names[self.coordinated_stage],
            progress=self.coordinated_progress(now), reference_finished=self.reference_finished,
            completed_waits_s=list(self._coordinated_completed_waits),
            total_nominal_duration_s=cfg["release_duration_s"]+sum(cfg["route_segment_durations_s"]),
            actual_elapsed_s=None if self._coordinated_start is None else float(now)-self._coordinated_start,
            path_generated=path is not None, anchor_native_time_s=self.anchor_native_time_s,
            measurement_native_time_s=self._last_observed_time,
            release_projection=None if path is None or self._last_observed_q is None
                else path.release_projection(self._last_observed_q),
            certificate=None if path is None else copy.deepcopy(path.certificate),
            generated_path_scope="last explicitly selected action1 recovery only")


def _install_hooks(graph, profile, slots):
    if any(key in vars(graph) for key in ("_coordinated_recovery_hook", "_coordinated_route_hook",
            "_coordinated_entry_route_hook", "_coordinated_relative_route_hook")):
        raise ValueError("Relative route cannot be nested with another recovery overlay")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        profile.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            joints = [instance.scene.model.joint(slot+"_J"+str(i)).id for i in range(7)]
            def own_state(slot=slot):
                data = instance.scene.data
                return float(data.time), data.qpos[instance.scene.agents[slot]["qpos_ids"]].copy()
            executors[slot] = CoordinatedRelativeRouteExecutor(executors[slot], profile,
                instance.scene.model.jnt_range[joints], own_state_provider=own_state)
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing relative-route executors changed native state")

    def observe(instance, slot):
        result = old_observe(slot)
        executor = instance.executors[slot]
        if isinstance(executor, CoordinatedRelativeRouteExecutor) and executor.coordinated_active:
            result = dict(result, progress=executor.coordinated_progress(instance.scene.data.time))
        return result

    def reset(instance, *args, **kwargs):
        profile.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedRelativeRouteExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate relative-route executors")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe, graph.reset = MethodType(observe, graph), MethodType(reset, graph)
    graph._coordinated_relative_route_hook = True


class CoordinatedRelativeRouteEnv:
    def __init__(self, env, profile, graph, slots):
        self.env, self.profile, self.graph, self.graph_slots = env, profile, graph, tuple(slots)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        self.profile.validate_source()
        result = copy.deepcopy(self.env.identity())
        inherited = result.pop("active_action1_recovery_candidate", None)
        result.update(factory=FACTORY, environment_purpose="isolated_own_state_relative_release_diagnostic",
            historical_action1_reverse_profile_not_active=inherited,
            active_coordinated_recovery_candidate=self.profile.identity(),
            coordinated_graph_slots=list(self.graph_slots), action11_original_reverse_unchanged=True,
            graph_action_count=36 if self.graph_slots else None,
            graph_feature_size=181 if self.graph_slots else None, continuous_action_dimension=7,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            formal_trainer_entrypoint=False, checkpoint_resume_compatible=False)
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


def make_coordinated_relative_route_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    profile = load_coordinated_relative_route_profile(recovery_profile)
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
        return CoordinatedRelativeRouteEnv(env, profile, graph, slots)
    except BaseException:
        env.close()
        raise
