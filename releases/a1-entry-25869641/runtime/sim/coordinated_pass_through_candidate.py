"""Isolated v5 comparison: pass through intermediate reference endpoints.

The v4 fixed path template, current-own-q anchor, continuous C2 references,
physics and final actual-ready gate are unchanged. Intermediate transitions
do not assert actual arrival: release requires its measured displacement and
elapsed reference duration; later intermediate stages require duration only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_release import DEFAULT_PACKAGE
from .coordinated_relative_route_candidate import (
    DEFAULT_PATH, VERSION as TEMPLATE_VERSION, CoordinatedRelativeRouteExecutor,
    make_coordinated_relative_route_env,
)


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_pass_through_candidate_v5"
FACTORY = "sim.coordinated_pass_through_candidate:make_coordinated_pass_through_env"
_SOURCES = ("sim/coordinated_pass_through_candidate.py",
    "sim/coordinated_relative_route_candidate.py", "sim/coordinated_route_candidate.py",
    "sim/feedback_policy.py", "sim/a1_graph_env.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PassThroughGateBinding:
    implementation_sources: tuple

    def validate_source(self):
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Pass-through candidate implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, implementation_sha256=dict(self.implementation_sources),
            release_transition=dict(reference_duration_complete=True, actual_projection_min=.8,
                actual_position_gate=False, actual_speed_gate=False, dwell_s=0.),
            intermediate_transition=dict(reference_duration_complete=True, actual_position_gate=False,
                actual_speed_gate=False, dwell_s=0.),
            final_transition=dict(position_error_rad=.05, actual_speed_rad_s=.10, stable_s=.10,
                                  actual_original_start_node_required=True),
            reference_template=TEMPLATE_VERSION, reference_C2_and_speed_unchanged=True,
            intermediate_actual_arrival_claimed=False,
            intermediate_transition_logs="actual endpoint error, actual velocity and release projection",
            no_native_state_reset=True, automatic_recovery=False,
            physics_limits_and_scoring_unchanged=True,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            required_before_training="mask feasible generation before offering35")


def load_pass_through_gate_binding():
    return PassThroughGateBinding(tuple((name, _sha((ROOT/name).read_bytes()))
        for name in _SOURCES)).validate_source()


class CoordinatedPassThroughExecutor(CoordinatedRelativeRouteExecutor):
    """Wrap only fresh v4 executors; preserve their path generator and provider."""
    def __init__(self, original, binding=None):
        if (not isinstance(original, CoordinatedRelativeRouteExecutor)
                or original.active is not None or original.coordinated_path is not None):
            raise ValueError("A fresh unstarted v4 executor is required")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.pass_through_binding = (load_pass_through_gate_binding()
                                     if binding is None else binding.validate_source())

    def request(self, action, now):
        self.pass_through_binding.validate_source()
        start = len(self.events)
        super().request(action, now)
        for event in self.events[start:]:
            if event.get("event") == "coordinated_relative_route_started":
                event.update(path_template_version=TEMPLATE_VERSION, profile=VERSION,
                             gate_version=VERSION)

    def observe(self, now, q, velocity):
        path = self.coordinated_path
        if not self.coordinated_active or self.coordinated_stage == len(path.stages)-1:
            start = len(self.events)
            super().observe(now, q, velocity)
            for event in self.events[start:]:
                if event.get("recovery_reference") == TEMPLATE_VERSION:
                    event.update(path_template_version=TEMPLATE_VERSION,
                                 recovery_reference=VERSION, gate_version=VERSION)
            return
        value, speed = np.asarray(q, float), np.asarray(velocity, float)
        if (value.shape != (7,) or speed.shape != (7,) or not np.isfinite([value, speed]).all()
                or not np.isfinite(now) or float(now) < self._coordinated_stage_start):
            raise ValueError("Finite monotone own-state observation required")
        stage = self.coordinated_stage
        elapsed = float(now)-self._coordinated_stage_start
        projection = path.release_projection(value)
        advance = (elapsed >= path.stage_durations_s[stage]
                   and (stage != 0 or projection >= .8))
        # Intermediate reference completion is explicitly NOT actual-node
        # readiness. Neither ordinary actions nor another recovery are offered.
        self.reference_finished, self.ready, self.recovery_available = False, False, False
        self.stable_since_s = None
        self._last_observed_q, self._last_observed_time = value.copy(), float(now)
        if not advance:
            return
        error = value-path.stage_endpoints[stage]
        self._coordinated_completed_waits[stage] = max(0., elapsed-path.stage_durations_s[stage])
        self.events.append(dict(event="coordinated_pass_through_transition", gate_version=VERSION,
            stage=stage, stage_name=path.stage_names[stage], time_s=float(now),
            measured_wait_s=self._coordinated_completed_waits[stage],
            actual_endpoint_error_rad=error.tolist(), maximum_actual_endpoint_error_rad=float(np.max(np.abs(error))),
            actual_velocity_rad_s=speed.tolist(), maximum_actual_speed_rad_s=float(np.max(np.abs(speed))),
            release_projection=projection, actual_arrival_certified=False))
        self.coordinated_stage += 1
        self._coordinated_stage_start = float(now)

    def coordinated_diagnostics(self, now):
        result = super().coordinated_diagnostics(now)
        result.update(active_gate_version=VERSION, path_template_version=TEMPLATE_VERSION,
                      intermediate_actual_arrival_claimed=False)
        return result


def _install_hooks(graph, binding, slots):
    if "_coordinated_pass_through_hook" in vars(graph):
        raise ValueError("Pass-through gate cannot be installed twice")
    old_install, old_reset = graph._install_recovery_executors, graph.reset

    def install(instance):
        binding.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            executors[slot] = CoordinatedPassThroughExecutor(executors[slot], binding)
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing pass-through gate changed native state")

    def reset(instance, *args, **kwargs):
        binding.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[slot], CoordinatedPassThroughExecutor) for slot in slots):
            raise ValueError("Native reset did not recreate pass-through executors")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.reset = MethodType(reset, graph)
    # The existing v4 observe wrapper applies to this subclass and computes
    # cumulative path progress without any changes to the181-field layout.
    graph._coordinated_pass_through_hook = True


class CoordinatedPassThroughEnv:
    def __init__(self, env, graph, slots, binding=None):
        self.env, self.graph, self.graph_slots = env, graph, tuple(slots)
        self.binding = load_pass_through_gate_binding() if binding is None else binding.validate_source()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        self.binding.validate_source()
        result = copy.deepcopy(self.env.identity())
        old = result.pop("active_coordinated_recovery_candidate")
        # V4 geometry/config remains bound, but its intermediate gate is not
        # represented as the active v5 gate and cannot be inherited as proof.
        result.update(factory=FACTORY, environment_purpose="isolated_intermediate_pass_through_comparison",
            reference_template_binding=dict(version=TEMPLATE_VERSION,
                config_sha256=old["config_sha256"], configuration=old["configuration"],
                implementation_sha256=old["implementation_sha256"],
                scope="v4 path generator only; v4 intermediate arrival gates are not active"),
            active_coordinated_recovery_candidate=self.binding.identity(),
            checkpoint_resume_compatible=False, admitted_to_training=False,
            admitted_to_formal_comparison=False)
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def reset(self, **kwargs):
        self.binding.validate_source()
        return self.env.reset(**kwargs)

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        old = info.pop("active_coordinated_recovery_candidate")
        info["reference_template_binding"] = dict(version=TEMPLATE_VERSION,
            config_sha256=old["config_sha256"], scope="reference template only, not active v4 gate")
        info["active_coordinated_recovery_candidate"] = dict(version=VERSION,
            implementation_sha256=dict(self.binding.implementation_sources),
            graph_slots=list(self.graph_slots), automatic_selection=False, admitted_to_training=False)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_coordinated_pass_through_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None):
    binding = load_pass_through_gate_binding()
    env = make_coordinated_relative_route_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=common_preparation, exact_check=exact_check,
        recovery_profile=recovery_profile, handoff_profile=handoff_profile)
    try:
        graph, slots = env.graph, env.graph_slots
        if graph is not None:
            _install_hooks(graph, binding, slots)
        return CoordinatedPassThroughEnv(env, graph, slots, binding)
    except BaseException:
        env.close()
        raise
