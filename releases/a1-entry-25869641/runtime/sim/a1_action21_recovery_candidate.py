"""Isolated voluntary reverse of the unchanged action21 C2 reference.

This adds no trajectory or automatic decision. The existing 1/11 recovery
profile remains unchanged. Action21 is admitted here only to a separately
bound, policy-selected reverse after its real nominal reference has ended.
No physical escape or final-training capability is certified by this module.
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
from .a1_recovery_exit_candidate import make_graph_env as make_exit_env
from .coordinated_idle_recovery_candidate import (
    CoordinatedIdleRecoveryExecutor, build_encoder as build_idle_encoder,
)
from .coordinated_route_candidate import _resting_endpoint_derivatives
from .feedback_policy import SkillGraphExecutor
from .motion_spline import C2JointSpline
from .timed_training import CONTACT_REVIEW_PATH


ROOT = Path(__file__).resolve().parents[1]
VERSION = "action21_original_c2_reverse_candidate_v1"
FACTORY = "sim.a1_action21_recovery_candidate:make_graph_env"
ACTION_ID = 21
ACTION_NAME = "upright_side_ready_to_right_high_retracted_140mm_v3"
START_NODE = "upright_side_ready"
END_NODE = "right_high_retracted_140mm_v3"
ORIGINAL_CATALOG_SHA256 = "23dbfc0056fba651f955142d5e321e7f4befc9b2a5bc0e874f4eeb5ceb200a70"
_SOURCES = ("sim/a1_action21_recovery_candidate.py", "sim/a1_recovery_exit_candidate.py",
    "sim/coordinated_idle_recovery_candidate.py", "sim/feedback_policy.py", "sim/motion_spline.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Action21RecoveryBinding:
    implementation_sources: tuple
    catalog_path: Path
    catalog_bytes: bytes

    def validate_source(self):
        if (_sha(self.catalog_bytes) != ORIGINAL_CATALOG_SHA256
                or self.catalog_path.read_bytes() != self.catalog_bytes):
            raise ValueError("Action21 original catalog changed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Action21 reverse implementation changed: " + name)
        return self

    def certify(self, actions, nodes, bounds):
        """Check original C2 polynomial, endpoints and whole speed envelope."""
        self.validate_source()
        catalog = json.loads(self.catalog_bytes)
        if catalog["policy_order"][ACTION_ID-1] != ACTION_NAME:
            raise ValueError("Exact original action21 numbering required")
        row = catalog["actions"][ACTION_NAME]
        original = C2JointSpline(row["knot_time_s"], row["knot_qpos"])
        action = actions.get(ACTION_NAME)
        limits = np.asarray(bounds, dtype=float)
        if (action is None or not isinstance(action.curve, C2JointSpline)
                or action.start_node != START_NODE or action.end_node != END_NODE
                or original.duration_s != 2. or original.knot_time_s[0] != 0.
                or limits.shape != (7, 2) or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1])):
            raise ValueError("Exact original action21 topology, duration and physical bounds required")
        curve = action.curve
        if (not np.array_equal(curve.knot_time_s, original.knot_time_s)
                or not np.array_equal(curve.knot_qpos, original.knot_qpos)
                or not np.array_equal(curve.coefficients, original.coefficients)
                or not np.array_equal(curve.bezier_controls, original.bezier_controls)
                or not np.array_equal(curve.knot_qpos[0], nodes[START_NODE])
                or not np.array_equal(curve.knot_qpos[-1], nodes[END_NODE])):
            raise ValueError("Action21 reverse may not substitute a new curve or endpoint")
        velocity, acceleration = _resting_endpoint_derivatives(curve)
        peak = np.asarray(curve.analytic_extrema()["peak_speed_rad_s"])
        if (np.any(velocity != 0.) or np.any(acceleration != 0.)
                or not np.isfinite(peak).all() or np.any(peak > 2.)
                or np.any(curve.bezier_controls < limits[:, 0])
                or np.any(curve.bezier_controls > limits[:, 1])):
            raise ValueError("Original action21 lacks bounded resting C2 reverse certificate")
        return dict(action_id=ACTION_ID, action=ACTION_NAME, original_start=START_NODE,
            original_end=END_NODE, reversed_duration_s=curve.duration_s,
            original_coefficients_sha256=_sha(curve.coefficients.tobytes()),
            peak_reference_speed_rad_s=peak.tolist(), endpoints_zero_velocity=True,
            endpoints_zero_acceleration=True, physical_joint_envelope_checked=True,
            scope="original reference reversal only; not a contact or dynamic escape certificate")

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, implementation_sha256=dict(self.implementation_sources),
            original_catalog_sha256=_sha(self.catalog_bytes), additional_recoverable_action_id=ACTION_ID,
            action=ACTION_NAME, selector=35, automatic_selection=False,
            unchanged_original_recovery_profile_ids=[1, 11],
            original_action_curves_unchanged=True, score_and_physics_unchanged=True,
            old_dynamic_evidence_inherited=False, old_checkpoint_exact_resume=False,
            admitted_to_training=False, admitted_to_formal_comparison=False)


def load_action21_binding(package=DEFAULT_PACKAGE):
    path = Path(package).resolve()/"catalog.json"
    return Action21RecoveryBinding(tuple((name, _sha((ROOT/name).read_bytes())) for name in _SOURCES),
                                   path, path.read_bytes()).validate_source()


class Action21RecoveryExecutor(CoordinatedIdleRecoveryExecutor):
    def __init__(self, original, binding):
        if (type(original) is not CoordinatedIdleRecoveryExecutor or original.active is not None
                or original.coordinated_active or original.recovering):
            raise ValueError("Install action21 reverse only on a fresh original v7 executor")
        self.__dict__.update(original.__dict__)
        self.events = list(original.events)
        self.action21_binding = binding.validate_source()
        self.action21_certificate = binding.certify(self.actions, self.nodes, self._relative_bounds)
        self._action21_observed_velocity = None

    def observe(self, now, q, velocity):
        result = super().observe(now, q, velocity)
        self._action21_observed_velocity = np.array(velocity, dtype=float, copy=True)
        if self.active == ACTION_NAME and not self.recovering and not self.coordinated_active:
            action = self.actions[ACTION_NAME]
            finished = float(now) >= self.started_s+action.curve.duration_s
            stable = bool(finished and np.max(np.abs(np.asarray(q)-self.nodes[END_NODE])) <= .05
                          and np.max(np.abs(velocity)) <= .1)
            self.reference_finished = bool(finished)
            self.recovery_available = bool(finished and not stable)
        return result

    def request(self, action, now):
        if action != RECOVER_ACTION_NAME or self.active != ACTION_NAME:
            return super().request(action, now)
        self.action21_binding.validate_source()
        self.action21_binding.certify(self.actions, self.nodes, self._relative_bounds)
        if (self.recovering or self.coordinated_active or not self.recovery_available
                or self._last_observed_time != float(now)
                or float(now) < self.started_s+self.actions[ACTION_NAME].curve.duration_s
                or not np.array_equal(self.target(now), self.nodes[END_NODE])):
            raise ValueError("Action21 reverse requires current observed unfinished-arrival state and exact ended nominal reference")
        # Original SkillGraphExecutor performs the exact nominal endpoint join
        # and reverse clock. Do not use effective filtered qref as this start.
        SkillGraphExecutor.request(self, action, now)
        self.recovery_origin = "active_action21"
        self.events[-1].update(recovery_origin="active_action21",
            reverse_reference_version=VERSION, certificate=copy.deepcopy(self.action21_certificate))

    def recovery_mask_diagnostics(self, now=None):
        result = super().recovery_mask_diagnostics(now)
        if self.active == ACTION_NAME:
            result.update(recovery_origin="active_action21",
                action21_reference_only_certificate=True,
                action21_original_nominal_finished=bool(self._last_observed_time is not None
                    and self._last_observed_time >= self.started_s+self.actions[ACTION_NAME].curve.duration_s),
                action21_original_curve_sha256=self.action21_certificate["original_coefficients_sha256"])
        return result

    def coordinated_diagnostics(self, now):
        result = super().coordinated_diagnostics(now)
        result["action21_original_reverse"] = dict(
            active=bool(self.active == ACTION_NAME and self.recovering),
            selected_origin=self.recovery_origin,
            certificate=copy.deepcopy(self.action21_certificate),
            nominal_reference_not_filtered_reference=True)
        return result


def _install_hooks(graph, slots, binding):
    if "_action21_recovery_hook" in vars(graph) or vars(graph).get("executors") != {}:
        raise ValueError("Action21 reverse hook must be installed exactly once before first reset")
    old_install, old_reset = graph._install_recovery_executors, graph.reset

    def install(instance):
        binding.validate_source()
        q, v = instance.scene.data.qpos.copy(), instance.scene.data.qvel.copy()
        old_install()
        executors = dict(instance.executors)
        for slot in slots:
            executors[slot] = Action21RecoveryExecutor(executors[slot], binding)
        instance.executors = instance.physics.executors = executors
        if not np.array_equal(q, instance.scene.data.qpos) or not np.array_equal(v, instance.scene.data.qvel):
            raise AssertionError("Installing action21 reverse changed native state")

    def reset(instance, *args, **kwargs):
        binding.validate_source()
        result = old_reset(*args, **kwargs)
        if any(not isinstance(instance.executors[s], Action21RecoveryExecutor) for s in slots):
            raise ValueError("Reset did not recreate action21 reverse executors")
        return result

    graph._install_recovery_executors = MethodType(install, graph)
    graph.reset = MethodType(reset, graph)
    graph._action21_recovery_hook = True


class Action21RecoveryEnv:
    def __init__(self, env, binding):
        self.env, self.binding = env, binding.validate_source()
        self.graph, self.graph_slots = env.graph, tuple(env.graph_slots)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        result = copy.deepcopy(self.env.identity())
        candidate = self.binding.identity()
        candidate["applied_graph_slots"] = list(self.graph_slots)
        result.update(factory=FACTORY, action21_recovery_candidate=candidate,
            checkpoint_resume_compatible=False, formal_trainer_entrypoint=False)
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
        info["action21_recovery_candidate"] = dict(version=VERSION,
            graph_slots=list(self.graph_slots), automatic_selection=False,
            original_reference_reverse_only=True)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None, common_preparation=True,
                   timed_profile=CONTACT_REVIEW_PATH, kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, **kwargs):
    binding = load_action21_binding(package)
    env = make_exit_env(scene, package=package, episode_s=episode_s,
        common_preparation=common_preparation, timed_profile=timed_profile, kind=kind,
        graph_slot=graph_slot, exact_check=exact_check, shared_limit_profile=shared_limit_profile, **kwargs)
    try:
        if env.graph_slots:
            _install_hooks(env.graph, tuple(env.graph_slots), binding)
        return Action21RecoveryEnv(env, binding)
    except BaseException:
        env.close()
        raise


make_action21_recovery_env = make_graph_env


def build_encoder(env, observations):
    if not isinstance(env, Action21RecoveryEnv):
        raise ValueError("Explicit action21 reverse candidate required")
    env.binding.validate_source()
    return build_idle_encoder(env.env, observations)
