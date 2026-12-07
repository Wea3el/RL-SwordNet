"""Explicit three-stage action-1 recovery overlay; never a default factory.

Only a policy-selected 35 while the completed original action is 1 enters this
branch. All normal actions and action-11 reverse recovery use the old executor.
Intermediate waits use measured state and never advance or reset native time.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_graph_env import A1GraphEnv
from .a1_recovery import RECOVER_ACTION_NAME
from .a1_release import DEFAULT_PACKAGE
from .feedback_policy import SkillGraphExecutor
from .handoff_recovery_candidate import make_handoff_recovery_env
from .motion_spline import C2JointSpline


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_exit_candidate_v1"
FACTORY = "sim.coordinated_recovery_candidate:make_coordinated_recovery_env"
DEFAULT_PATH = ROOT / "config/a1_coordinated_recovery_candidate_v1.json"
ACTION1 = "cut_down_left_to_right"
_SOURCES = ("sim/coordinated_recovery_candidate.py", "sim/feedback_policy.py",
            "sim/motion_spline.py", "sim/a1_graph_env.py", "sim/a1_attack_patch.py",
            "sim/a1_action_subset.py", "sim/handoff_recovery_candidate.py")
_FIELDS = {"schema_version", "name", "offset_rad", "departure_duration_s", "return_duration_s"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def pairs(items):
        value = {}
        for k, v in items:
            if k in value:
                raise ValueError("Duplicate coordinated-recovery field: " + k)
            value[k] = v
        return value
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
        raise ValueError("Bounded source-bound coordinated-recovery bytes required")
    cfg = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite value: " + x)))
    if (not isinstance(cfg, dict) or set(cfg) != _FIELDS
            or type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 1
            or cfg.get("name") != VERSION
            or not isinstance(cfg.get("offset_rad"), list) or len(cfg["offset_rad"]) != 7
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in cfg["offset_rad"])
            or any(type(cfg.get(k)) not in (int, float) or cfg[k] != 1.2
                   for k in ("departure_duration_s", "return_duration_s"))):
        raise ValueError("Exact action1 coordinated candidate and fixed 1.2s end segments required")
    return cfg


@dataclass(frozen=True)
class CoordinatedRecoveryProfile:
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
            raise ValueError("Coordinated recovery configuration changed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT / name).read_bytes()) != digest:
                raise ValueError("Coordinated recovery implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, configuration=self.configuration,
            config_sha256=self.source_sha256, implementation_sha256=dict(self.implementation_sources),
            selector=35, original_action_id=1, original_action_name=ACTION1,
            other_recovery="action11 retains exact original reverse behavior",
            stage_gate=dict(position_error_rad=.05, actual_speed_rad_s=.10, stable_s=.10),
            stage_clock="native time; measured waits do not count as nominal reference progress",
            progress_semantics="sum of completed stage nominal durations plus current clamped stage time; measured waits freeze progress",
            public_layout_version="own_graph_explicit_recovery_v2",
            automatic_recovery=False, physical_state_reset=False,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            certificate_scope="three-stage nominal C2/range/speed only, not contact or physical escape")


def load_coordinated_recovery_profile(path=DEFAULT_PATH):
    if isinstance(path, CoordinatedRecoveryProfile):
        return path.validate_source()
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse(raw)
    return CoordinatedRecoveryProfile(path, raw,
        tuple((name, _sha((ROOT / name).read_bytes())) for name in _SOURCES)).validate_source()


class CoordinatedRecoveryPath:
    """Two resting end segments around the exact shifted original reverse."""
    def __init__(self, original_curve, start_q, end_q, profile, bounds):
        if not isinstance(original_curve, C2JointSpline):
            raise ValueError("Original action1 must be the existing C2 spline")
        self.profile = load_coordinated_recovery_profile(profile)
        cfg = self.profile.configuration
        start, end = np.asarray(start_q, float), np.asarray(end_q, float)
        limits = np.asarray(bounds, float)
        if (start.shape != (7,) or end.shape != (7,) or limits.shape != (7, 2)
                or not np.isfinite([start, end]).all() or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1])
                or original_curve.knot_time_s[0] != 0.
                or not np.array_equal(original_curve.knot_qpos[0], start)
                or not np.array_equal(original_curve.knot_qpos[-1], end)):
            raise ValueError("Exact original endpoints and ordered finite seven-joint bounds required")
        self.original = original_curve
        self.offset = np.array(cfg["offset_rad"], dtype=float)
        self.departure = C2JointSpline([0., cfg["departure_duration_s"]], [end, end+self.offset])
        self.returning = C2JointSpline([0., cfg["return_duration_s"]], [start+self.offset, start])
        self.stage_durations_s = (self.departure.duration_s, original_curve.duration_s, self.returning.duration_s)
        self.stage_endpoints = (end+self.offset, start+self.offset, start.copy())
        self.offset.setflags(write=False)
        for endpoint in self.stage_endpoints:
            endpoint.setflags(write=False)
        self.duration_s = sum(self.stage_durations_s)
        reverse_controls = original_curve.bezier_controls[::-1, ::-1] + self.offset
        controls = (self.departure.bezier_controls, reverse_controls, self.returning.bezier_controls)
        if any(np.any(c < limits[:, 0]) or np.any(c > limits[:, 1]) for c in controls):
            raise ValueError("Coordinated recovery exceeds the unchanged joint envelope")
        # Inspect the original polynomial controls, not clamped endpoint sampling.
        c, h = original_curve.bezier_controls, np.diff(original_curve.knot_time_s)
        v = np.stack((5*(c[0, 1]-c[0, 0])/h[0], 5*(c[-1, -1]-c[-1, -2])/h[-1]))
        # Difference-of-differences matches the exact original endpoint proof.
        a = np.stack((20*((c[0, 2]-c[0, 1])-(c[0, 1]-c[0, 0]))/h[0]**2,
                      20*((c[-1, -1]-c[-1, -2])-(c[-1, -2]-c[-1, -3]))/h[-1]**2))
        if np.any(v != 0.) or np.any(a != 0.):
            raise ValueError("Resting original endpoints required for C2 holds and stage joins")
        extrema = [curve.analytic_extrema() for curve in (self.departure, original_curve, self.returning)]
        peak = np.max(np.array([e["peak_speed_rad_s"] for e in extrema]), axis=0)
        if not np.isfinite(peak).all() or np.any(peak > 2.):
            raise ValueError("Coordinated recovery exceeds the unchanged 2rad/s reference limit")
        self.certificate = dict(stage_durations_s=list(self.stage_durations_s),
            total_nominal_duration_s=self.duration_s, actual_waits_add_native_time=True,
            peak_reference_speed_rad_s=peak.tolist(), joint_envelope_verified=True,
            endpoint_and_stage_join_velocity_zero=True, endpoint_and_stage_join_acceleration_zero=True,
            original_coefficients_sha256=_sha(original_curve.coefficients.tobytes()),
            offset_rad=self.offset.tolist(), final_node_exact=True,
            reference_only_not_physical_escape_certificate=True)

    def sample(self, stage, elapsed):
        if type(stage) is not int or not 0 <= stage < 3 or not np.isfinite(elapsed):
            raise ValueError("Finite time and explicit coordinated stage required")
        t = float(np.clip(elapsed, 0., self.stage_durations_s[stage]))
        if stage == 0:
            return self.departure.sample(t)
        if stage == 1:
            return self.original.sample(self.original.duration_s-t) + self.offset
        return self.returning.sample(t)

    def stage_bezier_controls(self, stage):
        """Independent polynomial inspection, including true endpoint derivatives."""
        if type(stage) is not int or not 0 <= stage < 3:
            raise ValueError("Explicit coordinated stage required")
        if stage == 0:
            return self.departure.bezier_controls.copy()
        if stage == 1:
            return self.original.bezier_controls[::-1, ::-1].copy() + self.offset
        return self.returning.bezier_controls.copy()


class CoordinatedRecoveryExecutor(SkillGraphExecutor):
    """Fresh subclass preserving original state/actions without curve replacement."""
    def __init__(self, original, profile, bounds):
        if not isinstance(original, SkillGraphExecutor) or original.active is not None:
            raise ValueError("Install coordinated executor only on a fresh inactive executor")
        # Preserve readiness and all original reference objects exactly. No
        # native data is owned or rewritten by this object.
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.coordinated_profile = load_coordinated_recovery_profile(profile)
        action = self.actions.get(ACTION1)
        if action is None or self.recovery_profile is None or ACTION1 not in self.recovery_profile.eligible_action_names:
            raise ValueError("Explicit original action1 recovery eligibility required")
        self.coordinated_path = CoordinatedRecoveryPath(action.curve,
            self.nodes[action.start_node], self.nodes[action.end_node], self.coordinated_profile, bounds)
        self.coordinated_active = False
        self.coordinated_stage = None
        self._coordinated_stage_start = None
        self._coordinated_start = None
        self._coordinated_completed_waits = [0., 0., 0.]
        self._coordinated_completed = False

    def request(self, action, now):
        selected = (action == RECOVER_ACTION_NAME and self.active == ACTION1 and self.recovery_available)
        if selected:
            self.coordinated_profile.validate_source()
        super().request(action, now)
        if selected:
            self.coordinated_active, self.coordinated_stage = True, 0
            self._coordinated_stage_start = self._coordinated_start = float(now)
            self._coordinated_completed_waits = [0., 0., 0.]
            self._coordinated_completed = False
            self.events.append(dict(event="coordinated_reference_started", action=action,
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
        self.reference_finished = bool(stage == 2 and finished)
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
        self.events.append(dict(event="coordinated_stage_completed", stage=stage,
                                time_s=float(now), measured_wait_s=self._coordinated_completed_waits[stage]))
        if stage < 2:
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
        return dict(active=self.coordinated_active, stage=self.coordinated_stage,
            progress=self.coordinated_progress(now), reference_finished=self.reference_finished,
            completed_waits_s=list(self._coordinated_completed_waits),
            total_nominal_duration_s=self.coordinated_path.duration_s,
            actual_elapsed_s=None if self._coordinated_start is None else float(now)-self._coordinated_start,
            certificate=copy.deepcopy(self.coordinated_path.certificate))


def _native_graph(env):
    """Find concrete A1GraphEnv instances through real instance fields only."""
    seen, found, pending = set(), [], [env]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, A1GraphEnv):
            found.append(item)
            continue
        try:
            fields = object.__getattribute__(item, "__dict__")
        except (AttributeError, TypeError):
            continue
        pending.extend(fields[key] for key in ("env", "_env", "graph") if key in fields)
    if len(found) > 1:
        raise ValueError("Exactly one concrete native graph is supported")
    return found[0] if found else None


def _install_hooks(graph, profile, slots):
    if "_coordinated_recovery_hook" in vars(graph):
        raise ValueError("Coordinated recovery cannot be installed twice")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        profile.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            joints = [instance.scene.model.joint(slot+"_J"+str(i)).id for i in range(7)]
            executors[slot] = CoordinatedRecoveryExecutor(executors[slot], profile,
                                                        instance.scene.model.jnt_range[joints])
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing coordinated executors changed native state")

    def observe(instance, slot):
        value = old_observe(slot)
        executor = instance.executors[slot]
        if isinstance(executor, CoordinatedRecoveryExecutor) and executor.coordinated_active:
            value = dict(value, progress=executor.coordinated_progress(instance.scene.data.time))
        return value

    def reset(instance, *args, **kwargs):
        profile.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedRecoveryExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate the coordinated executor")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe = MethodType(observe, graph)
    graph.reset = MethodType(reset, graph)
    graph._coordinated_recovery_hook = True


class CoordinatedRecoveryEnv:
    def __init__(self, env, profile, graph, slots):
        self.env, self.profile, self.graph, self.graph_slots = env, profile, graph, tuple(slots)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        self.profile.validate_source()
        result = copy.deepcopy(self.env.identity())
        inherited = result.pop("active_action1_recovery_candidate", None)
        result.update(factory=FACTORY, environment_purpose="isolated_coordinated_action1_recovery_diagnostic",
            historical_action1_reverse_profile_not_active=inherited,
            active_coordinated_recovery_candidate=self.profile.identity(),
            coordinated_graph_slots=list(self.graph_slots),
            action11_original_reverse_unchanged=True,
            graph_action_count=36 if self.graph_slots else None,
            graph_feature_size=181 if self.graph_slots else None,
            continuous_action_dimension=7,
            inherited_action1_certificate_scope="historical original reverse only; active three-stage certificate provided separately",
            admitted_to_training=False, admitted_to_formal_comparison=False,
            formal_trainer_entrypoint=False, checkpoint_resume_compatible=False)
        if self.graph is not None and self.graph.executors:
            result["coordinated_reference_certificates"] = {s: copy.deepcopy(
                self.graph.executors[s].coordinated_path.certificate) for s in self.graph_slots}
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
            info["coordinated_recovery"] = {s: self.graph.executors[s].coordinated_diagnostics(
                self.graph.scene.data.time) for s in self.graph_slots}
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_coordinated_recovery_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    profile = load_coordinated_recovery_profile(recovery_profile)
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
        return CoordinatedRecoveryEnv(env, profile, graph, slots)
    except BaseException:
        env.close()
        raise
