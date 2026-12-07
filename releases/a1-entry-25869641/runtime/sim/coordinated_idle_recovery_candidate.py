"""Explicit v7 idle-displacement recovery; not a default training admission.

The original action may already be complete when contact pushes its declared
end node out of the ready envelope. This mode preserves that completed state
and only runs the existing v6 reference template after a new policy choice35.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import MethodType

import numpy as np

from .a1_graph_policy import GraphEncoder, PHYSICAL_PUBLIC_VERSION
from .a1_recovery import RECOVER_ACTION_NAME
from .a1_recovery_diagnostics import RecoveryDiagnostics, diagnostic_identity
from .a1_release import DEFAULT_PACKAGE
from .coordinated_relative_route_candidate import DEFAULT_PATH, CoordinatedRelativeRoutePath
from .coordinated_route_candidate import ACTION1
from .coordinated_feasible_mask_candidate import (
    CoordinatedFeasibleMaskExecutor, make_coordinated_feasible_mask_env,
)


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action1_coordinated_idle_displacement_candidate_v7"
FACTORY = "sim.coordinated_idle_recovery_candidate:make_coordinated_idle_recovery_env"
OBSERVATION_VERSION = "own_graph_explicit_idle_recovery_v3"
ENCODER_VERSION = "public_plus_own_graph_state_idle_recovery_v3"
IDLE_POSITION_ERROR_RAD = .05
_SOURCES = ("sim/coordinated_idle_recovery_candidate.py", "sim/coordinated_feasible_mask_candidate.py",
    "sim/coordinated_pass_through_candidate.py", "sim/coordinated_relative_route_candidate.py",
    "sim/coordinated_route_candidate.py", "sim/a1_graph_policy.py", "sim/a1_graph_env.py",
    "sim/feedback_policy.py", "sim/motion_spline.py", "sim/a1_recovery_diagnostics.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class IdleRecoveryBinding:
    implementation_sources: tuple

    def validate_source(self):
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Idle recovery implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, implementation_sha256=dict(self.implementation_sources),
            origin="explicit idle_displacement, not an unfinished original action",
            eligibility=dict(active=None, ready=False, recovering=False,
                node="exact action1 end node", own_position_error_gt_rad=IDLE_POSITION_ERROR_RAD),
            selector=35, observation_version=OBSERVATION_VERSION,
            encoder_version=ENCODER_VERSION, graph_features=181, graph_actions=36,
            reference_template_and_gates="unchanged v6 feasible-mask/v5 pass-through reference",
            preserved_idle_state="active=None, started_s=None and origin node until actual final arrival",
            final_arrival=dict(position_error_rad=.05, actual_speed_rad_s=.1, dwell_s=.1),
            old_active_recovery_and_action11_unchanged=True, continuous_A2_interface_unchanged=True,
            current_own_state_only=True, automatic_recovery=False,
            physics_limits_and_scoring_unchanged=True,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            checkpoint_exact_resume_allowed=False)


def load_idle_recovery_binding():
    return IdleRecoveryBinding(tuple((name, _sha((ROOT/name).read_bytes()))
        for name in _SOURCES)).validate_source()


class CoordinatedIdleRecoveryExecutor(CoordinatedFeasibleMaskExecutor):
    def __init__(self, original, binding=None):
        if (not isinstance(original, CoordinatedFeasibleMaskExecutor)
                or original.active is not None or original.coordinated_path is not None):
            raise ValueError("A fresh unstarted v6 executor is required")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.idle_recovery_binding = load_idle_recovery_binding() if binding is None else binding.validate_source()
        self.idle_recovery_active = False
        self.recovery_origin = None
        self.idle_origin_node = None

    def _idle_candidate(self, now=None):
        """No file reads, no state writes, and no contact/opponent oracle."""
        action = self.actions[ACTION1]
        if (self.active is not None or self.ready or self.recovering or self.coordinated_active
                or self.node != action.end_node):
            return None
        native_time, own_q = self._current_own_state(now)
        value = np.asarray(own_q, dtype=float)
        bounds = self.feasibility_template.bounds
        from .a1_graph_env import ACTUAL_LIMIT_TOL_RAD
        if (value.shape != (7,) or not np.isfinite(value).all()
                or np.any(value < bounds[:, 0]-ACTUAL_LIMIT_TOL_RAD)
                or np.any(value > bounds[:, 1]+ACTUAL_LIMIT_TOL_RAD)):
            raise ValueError("Finite own state within existing physical-state tolerance required")
        error = float(np.max(np.abs(value-self.nodes[action.end_node])))
        if error <= IDLE_POSITION_ERROR_RAD:
            return None
        feasible, reason = self.feasibility_template.check(value, self.target(native_time))
        return dict(native_time_s=native_time, own_q=value, position_error_rad=error,
                    feasible=feasible, reason=reason)

    def available(self):
        names = super().available()
        idle = self._idle_candidate()
        if idle is not None and idle["feasible"]:
            return (*names, RECOVER_ACTION_NAME)
        return names

    def recovery_mask_diagnostics(self, now=None):
        result = super().recovery_mask_diagnostics(now)
        result.update(recovery_origin=self.recovery_origin, raw_idle_displacement_eligible=False,
                      idle_position_error_rad=None)
        idle = self._idle_candidate(now)
        if idle is not None:
            result.update(raw_recovery_eligible=True, feasibility_filter_applies=True,
                effective_recovery_available=idle["feasible"], rejection_reason=idle["reason"],
                raw_idle_displacement_eligible=True, idle_position_error_rad=idle["position_error_rad"],
                native_time_s=idle["native_time_s"], recovery_origin="idle_displacement")
        return result

    def preview_idle_recovery(self, now):
        self.idle_recovery_binding.validate_source()
        self.coordinated_profile.validate_source()
        idle = self._idle_candidate(now)
        if idle is None or not idle["feasible"]:
            raise ValueError("Idle displacement recovery is unavailable" if idle is None
                             else "Idle displacement reference rejected: " + idle["reason"])
        action = self.actions[ACTION1]
        return CoordinatedRelativeRoutePath(action.curve, self.nodes[action.start_node],
            self.nodes[action.end_node], self.coordinated_profile, self._relative_bounds,
            anchor_q=idle["own_q"], nominal_start=self.target(float(now)))

    def request(self, action, now):
        self.idle_recovery_binding.validate_source()
        if action != RECOVER_ACTION_NAME or self.active is not None:
            old_event_count = len(self.events)
            result = super().request(action, now)
            if len(self.events) > old_event_count and action == RECOVER_ACTION_NAME:
                self.recovery_origin = "active_original"
            return result
        # Do not invoke original reverse-request logic with a fabricated
        # active action. All potentially failing checks precede this commit.
        path = self.preview_idle_recovery(now)
        origin_node = self.node
        self.coordinated_path = path
        self.coordinated_active, self.coordinated_stage = True, 0
        self._coordinated_stage_start = self._coordinated_start = float(now)
        self._coordinated_completed_waits = [0.]*len(path.stages)
        self._coordinated_completed = False
        self.anchor_native_time_s = float(now)
        self._last_observed_q, self._last_observed_time = path.anchor_q.copy(), float(now)
        self.idle_recovery_active, self.recovery_origin = True, "idle_displacement"
        self.idle_origin_node = origin_node
        self.recovering, self.recovery_started_s = True, float(now)
        self.ready, self.stable_since_s, self.recovery_available = False, None, False
        self.reference_finished = False
        self.events.append(dict(event="idle_displacement_recovery_started", action=action,
            time_s=float(now), profile=VERSION, origin="idle_displacement", origin_node=origin_node,
            no_original_action_active=True, anchor_q=path.anchor_q.tolist(),
            nominal_start=path.nominal_start.tolist(), certificate=copy.deepcopy(path.certificate)))

    def observe(self, now, q, velocity):
        was_idle, event_count = self.idle_recovery_active, len(self.events)
        result = super().observe(now, q, velocity)
        if was_idle and not self.coordinated_active:
            self.idle_recovery_active = False
            for event in self.events[event_count:]:
                if event.get("event") == "recovered":
                    event.update(event="idle_displacement_recovery_completed", action=RECOVER_ACTION_NAME,
                        origin="idle_displacement", origin_node=self.idle_origin_node,
                        recovery_reference=VERSION)
        return result

    def coordinated_diagnostics(self, now):
        result = super().coordinated_diagnostics(now)
        result.update(recovery_origin=self.recovery_origin, idle_recovery_active=self.idle_recovery_active,
            idle_origin_node=self.idle_origin_node,
            generated_path_scope="last explicitly selected35 with recorded origin, not a claim that old action remained active")
        return result


@dataclass(frozen=True)
class IdleRecoveryGraphEncoder(GraphEncoder):
    observation_version: str = OBSERVATION_VERSION
    idle_recovery_node_idx: int | None = None

    def __post_init__(self):
        GraphEncoder(self.public_size, self.node_count, self.action_count,
                     public_observation_version=self.public_observation_version)
        if (self.observation_version != OBSERVATION_VERSION
                or type(self.idle_recovery_node_idx) is not int
                or not 0 <= self.idle_recovery_node_idx < self.node_count
                or self.action_count < 3):
            raise ValueError("Explicit idle recovery observation and bound node required")

    @property
    def explicit_recovery(self):
        return True

    def metadata(self):
        value = super().metadata()
        value.update(version=ENCODER_VERSION, idle_recovery_node_idx=self.idle_recovery_node_idx,
            idle_recovery_semantics="no active original action; idle action_idx0, not ready, displaced from bound node; explicit35 only")
        return value

    @classmethod
    def from_metadata(cls, metadata):
        if not isinstance(metadata, dict):
            raise ValueError("Explicit idle recovery encoder metadata required")
        result = cls(metadata.get("public_size"), metadata.get("node_count"), metadata.get("action_count"),
            observation_version=metadata.get("observation_version"),
            public_observation_version=metadata.get("public_observation_version", PHYSICAL_PUBLIC_VERSION),
            idle_recovery_node_idx=metadata.get("idle_recovery_node_idx"))
        if result.metadata() != metadata:
            raise ValueError("Idle recovery encoder metadata differs from its exact contract")
        return result

    def encode(self, observation):
        # Same public/node/action/progress/mask feature layout as181-v2. The
        # extra accepted state is explicitly idle; no substitute action is
        # ever injected just to pass the previous encoder's guard.
        public = np.asarray(observation["public"], dtype=np.float32)
        mask = np.asarray(observation["mask"])
        if public.shape != (self.public_size,) or not np.isfinite(public).all():
            raise ValueError("Public observation has wrong shape or nonfinite values")
        if observation.get("public_observation_version", PHYSICAL_PUBLIC_VERSION) != self.public_observation_version:
            raise ValueError("Public observation version differs")
        if mask.shape != (self.action_count,) or mask.dtype.kind != "b" or not mask[0]:
            raise ValueError("Boolean mask including wait required")
        ready, node, action = observation["ready"], observation["node_idx"], observation["action_idx"]
        if not isinstance(ready, (bool, np.bool_)):
            raise ValueError("Own ready flag must be Boolean")
        for value, count in ((node, self.node_count), (action, self.action_count)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not -1 <= value < count):
                raise ValueError("Own graph index outside current graph")
        progress = observation["progress"]
        if isinstance(progress, (bool, np.bool_)) or not np.isfinite(progress) or not 0. <= progress <= 1.:
            raise ValueError("Finite own progress in[0,1] required")
        if observation.get("graph_observation_version") != OBSERVATION_VERSION:
            raise ValueError("Explicit idle recovery observation version required")
        flags = [observation.get(k) for k in ("reference_finished", "recovery_available", "recovering")]
        if any(not isinstance(v, (bool, np.bool_)) for v in flags):
            raise ValueError("Explicit Boolean reference/recovery flags required")
        finished, available, recovering = map(bool, flags)
        if bool(mask[-1]) != available:
            raise ValueError("Recovery availability and appended action mask disagree")
        if available:
            ordinary_origin = 0 < action < self.action_count-1
            idle_origin = action == 0 and node == self.idle_recovery_node_idx and progress == 0.
            if ready or not finished or recovering or mask[1:-1].any() or not (ordinary_origin or idle_origin):
                raise ValueError("Recovery requires a truthful finished original or bound displaced idle state")
        if recovering and (ready or available or action != self.action_count-1 or mask[1:].any()):
            raise ValueError("Executing recovery cannot be ready or selectable")
        if not ready and mask[1:-1].any():
            raise ValueError("Ordinary graph edges unavailable while physically busy")
        effective = mask.copy()
        choice = bool((ready and effective[1:-1].any()) or available)
        if not choice:
            effective[:] = False
            effective[0] = True
        node_hot, action_hot = np.zeros(self.node_count+1), np.zeros(self.action_count+1)
        node_hot[int(node)+1], action_hot[int(action)+1] = 1., 1.
        features = np.concatenate((public, node_hot, action_hot, [float(progress), float(ready)],
            effective, [float(finished), float(available), float(recovering)])).astype(np.float32)
        if features.shape != (self.size,) or not np.isfinite(features).all():
            raise ValueError("Invalid idle recovery graph observation")
        return features, effective, choice


def _install_hooks(graph, binding, slots):
    if "_coordinated_idle_recovery_hook" in vars(graph):
        raise ValueError("Idle recovery cannot be installed twice")
    old_install, old_observe, old_reset = graph._install_recovery_executors, graph.observe, graph.reset

    def install(instance):
        binding.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            executors[slot] = CoordinatedIdleRecoveryExecutor(executors[slot], binding)
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing idle recovery changed native state")

    def observe(instance, slot):
        result = old_observe(slot)
        e = instance.executors[slot]
        if isinstance(e, CoordinatedIdleRecoveryExecutor):
            result = dict(result, graph_observation_version=OBSERVATION_VERSION,
                          recovery_available=bool(result["mask"][35]))
            if e.idle_recovery_active:
                result.update(action_idx=35, recovering=True, ready=False,
                              progress=e.coordinated_progress(instance.scene.data.time))
        return result

    def reset(instance, *args, **kwargs):
        binding.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[s], CoordinatedIdleRecoveryExecutor) for s in slots):
            raise ValueError("Native reset did not recreate idle recovery executors")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.observe, graph.reset = MethodType(observe, graph), MethodType(reset, graph)
    graph._coordinated_idle_recovery_hook = True


class CoordinatedIdleRecoveryEnv:
    def __init__(self, env, graph, slots, binding=None, *, recovery_diagnostics=True):
        if type(recovery_diagnostics) is not bool:
            raise ValueError("Explicit Boolean recovery diagnostics setting required")
        self.env, self.graph, self.graph_slots = env, graph, tuple(slots)
        self.binding = load_idle_recovery_binding() if binding is None else binding.validate_source()
        self._recovery_diagnostics = RecoveryDiagnostics(self.graph_slots) if recovery_diagnostics else None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    @property
    def graph_observation_version(self):
        return OBSERVATION_VERSION if self.graph_slots else None

    def identity(self):
        self.binding.validate_source()
        result = copy.deepcopy(self.env.identity())
        result["prior_feasible_mask_binding"] = result.pop("active_coordinated_recovery_candidate")
        result.update(factory=FACTORY, environment_purpose="isolated_policy_chosen_idle_displacement_recovery",
            active_coordinated_recovery_candidate=self.binding.identity(),
            graph_observation_version=self.graph_observation_version,
            graph_feature_size=181 if self.graph_slots else None,
            checkpoint_resume_compatible=False, admitted_to_training=False,
            admitted_to_formal_comparison=False, formal_trainer_entrypoint=False,
            recovery_diagnostics=diagnostic_identity(self._recovery_diagnostics is not None))
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def reset(self, **kwargs):
        self.binding.validate_source()
        observations = self.env.reset(**kwargs)
        if self._recovery_diagnostics is not None:
            self._recovery_diagnostics.reset(self.graph, observations)
        return observations

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info["prior_feasible_mask_binding"] = info.pop("active_coordinated_recovery_candidate")
        info["active_coordinated_recovery_candidate"] = dict(version=VERSION,
            implementation_sha256=dict(self.binding.implementation_sources),
            graph_slots=list(self.graph_slots), automatic_selection=False, admitted_to_training=False)
        if self._recovery_diagnostics is not None:
            info["recovery_diagnostics"] = self._recovery_diagnostics.collect(
                self.graph, observations, actions, done=done, native_info=info)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_coordinated_idle_recovery_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
        common_preparation=True, exact_check=False, recovery_profile=DEFAULT_PATH, handoff_profile=None,
        recovery_diagnostics=True):
    binding = load_idle_recovery_binding()
    env = make_coordinated_feasible_mask_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=common_preparation, exact_check=exact_check,
        recovery_profile=recovery_profile, handoff_profile=handoff_profile)
    try:
        graph, slots = env.graph, env.graph_slots
        if graph is not None:
            _install_hooks(graph, binding, slots)
        return CoordinatedIdleRecoveryEnv(env, graph, slots, binding, recovery_diagnostics=recovery_diagnostics)
    except BaseException:
        env.close()
        raise


def build_encoder(env, observations):
    """Candidate-only opt-in; the formal trainer's encoder is not modified."""
    if (not getattr(env, "graph_slots", ()) or env.graph_observation_version != OBSERVATION_VERSION
            or not isinstance(observations, dict)):
        raise ValueError("An explicit idle recovery graph candidate is required")
    graph = env.graph
    end_node = graph.executors[env.graph_slots[0]].actions[ACTION1].end_node
    encoder = IdleRecoveryGraphEncoder(int(env.public_size), int(graph.node_count), int(graph.action_count),
        public_observation_version=env.public_observation_version,
        idle_recovery_node_idx=graph._node_ids[end_node])
    for slot in env.graph_slots:
        encoder.encode(observations[slot])
    return encoder


build_idle_recovery_encoder = build_encoder
