"""Mixed A1 graph / continuous A2 diagnostic on one shared native loop.

The current common candidate is deliberately explicit: A2 rate-limited target
increments, zero extra interior margins, old 0.1 observation-error units, and
the selected common physics/referee. Published legacy A2 policies were not
trained under this entire contract; executable input/output is not transfer
performance certification. Existing environment/trainer defaults are unchanged.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np

from .a1_action_subset import SubsetA1GraphEnv
from .a1_attack_patch import PatchedA1GraphEnv
from .a1_graph_env import A1GraphEnv, ACTUAL_LIMIT_TOL_RAD, ROOT, SLOTS
from .a1_release import DEFAULT_PACKAGE


CONTRACT_VERSION = "mixed_a1_a2_common_candidate_v1"


class _ReferenceRouter:
    """Explicit per-instance command adapter; no second simulation or reset."""
    def __init__(self, physics, graph_slot):
        self.physics, self.graph_slot = physics, graph_slot
        self.graph_govern = physics._govern

    def __call__(self, slot, action):
        if slot == self.graph_slot:
            return self.graph_govern(slot, action)
        p = self.physics
        q = p.scene.data.qpos[p.scene.agents[slot]["qpos_ids"]]
        if not np.isfinite(q).all() or not np.isfinite(p.q_ref[slot]).all():
            return "nonfinite_native_state"
        if np.any(q < p.lo-ACTUAL_LIMIT_TOL_RAD) or np.any(q > p.hi+ACTUAL_LIMIT_TOL_RAD):
            return "governor_q_outside_physical_bounds"
        # Called twice per 20ms decision by the unchanged A2Duel native loop.
        desired = p.q_ref[slot] + np.clip(action, -1., 1.) * .02
        p.q_ref[slot] = np.clip(desired, p.lo, p.hi)
        p.governed[slot] = (desired < p.lo) | (desired > p.hi)
        return None


def _make_graph(scene, *, package, action_subset, attack_patch, **kwargs):
    if action_subset is not None:
        return SubsetA1GraphEnv(scene, action_subset=action_subset,
                              attack_patch=attack_patch, package=package, **kwargs)
    if attack_patch is not None:
        return PatchedA1GraphEnv(scene, attack_patch=attack_patch, package=package, **kwargs)
    return A1GraphEnv(scene, package=package, **kwargs)


class A1A2Duel:
    """Graph observation/action for graph_slot; physical 83/7 for other slot.

    Caller obtains both observations before selecting either action. ``step``
    rejects all malformed requests before requesting any skill or stepping.
    Only the current graph actor's own state is exposed, never its skill ID to
    the continuous opponent. The same observer and referee serve both slots.
    """
    decision_dt = .02
    development_only = True

    def __init__(self, scene_dir, *, graph_slot="a1", package=DEFAULT_PACKAGE,
                 action_subset=None, attack_patch=None, episode_s=60.,
                 exact_check=False, contact_profile=None, mechanical_stop_policy=None,
                 recovery_profile=None):
        if graph_slot not in SLOTS:
            raise ValueError("graph_slot must be a1 or a2")
        self.graph_slot = graph_slot
        self.continuous_slot = SLOTS[1-SLOTS.index(graph_slot)]
        self.graph = _make_graph(scene_dir, package=package, action_subset=action_subset,
            attack_patch=attack_patch, episode_s=episode_s, exact_check=exact_check,
            contact_profile=contact_profile, mechanical_stop_policy=mechanical_stop_policy,
            recovery_profile=recovery_profile)
        base = self.graph._env if isinstance(self.graph, SubsetA1GraphEnv) else self.graph
        self._base, self.physics = base, base.physics
        cfg = self.physics.cfg
        if (cfg.max_reference_speed_rad_s != 2. or cfg.tracking_leash_rad != .1
                or any(cfg.joint_margin_rad)):
            raise ValueError("Mixed candidate requires 2rad/s, zero extra margins and old 0.1 observation units")
        self._router = _ReferenceRouter(self.physics, self.graph_slot)
        self.physics._govern = self._router

    @property
    def scene(self):
        return self.physics.scene

    @property
    def graph_observation_version(self):
        return self.graph.graph_observation_version

    @property
    def contract_identity(self):
        result = self.graph.identity()
        result.update(mixed_contract_version=CONTRACT_VERSION,
            policy_type_by_slot={self.graph_slot: "A1_graph", self.continuous_slot: "A2_continuous"},
            continuous_control=dict(reference_mode="rate_limit_only", joint_margin_rad=[0.]*7,
                tracking_leash_rad=None, observation_error_scale_rad=.1,
                action_order=["J"+str(i) for i in range(7)],
                input="finite raw 7-vector clipped[-1,1]",
                reference_increment_per_10ms_rad=.02,
                actual_limit_tolerance_rad=ACTUAL_LIMIT_TOL_RAD),
            continuous_observation="existing 83 physical features, same ordering and local frames",
            common_step="same predecision snapshot; one20ms native loop; two10ms controls; 1ms physics",
            legacy_A2_contract_preserved=False, old_A2_performance_certified=False,
            admitted_to_formal_comparison=False,
            source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                for name in ("sim/a1_a2_duel.py", "sim/a2_frozen_policy.py",
                             "sim/a2_env.py", "sim/a1_graph_env.py")})
        return copy.deepcopy(result)

    def observe(self, slot):
        if slot not in SLOTS:
            raise ValueError("Unknown physical slot")
        return self.graph.observe(slot) if slot == self.graph_slot else self.physics.observe(slot)

    def reset(self, goal=None):
        self.graph.reset(goal=goal)
        return {slot: self.observe(slot) for slot in SLOTS}

    def step(self, actions):
        if self.physics.done:
            raise RuntimeError("reset() required")
        if not isinstance(actions, dict) or set(actions) != set(SLOTS):
            raise ValueError("Exactly one action per physical slot required")
        discrete = actions[self.graph_slot]
        if isinstance(discrete, (bool, np.bool_)) or not isinstance(discrete, (int, np.integer)) \
                or not 0 <= discrete < self.graph.action_count:
            raise ValueError("A1 action must be an in-range integer")
        if not self.graph.action_mask(self.graph_slot)[discrete]:
            raise ValueError("Unavailable A1 action; no queue, bridge or interrupt")
        continuous = np.asarray(actions[self.continuous_slot])
        if continuous.shape != (7,) or continuous.dtype.kind not in "fi" \
                or not np.isfinite(continuous).all():
            raise ValueError("A2 action must be a finite numerical seven-vector")
        continuous = continuous.astype(float, copy=True)
        if not np.isfinite(continuous).all():
            raise ValueError("A2 action is not representable as a finite control vector")
        # No mutations above this line: a bad second action cannot start A1.
        self._base._observe_executors()
        if discrete:
            self._base.executors[self.graph_slot].request(
                self.graph.action_names[discrete], float(self.scene.data.time))
        before = self.physics.q_ref[self.graph_slot].copy()
        _, rewards, done, info = self.physics.step({self.graph_slot: np.zeros(7),
                                                  self.continuous_slot: continuous})
        # Preserve A1's prior observation convention, but do not overwrite A2's
        # actual clipped last action with a graph/reference interpretation.
        self.physics.last_action[self.graph_slot] = (
            self.physics.q_ref[self.graph_slot]-before)/.04
        info = dict(info, invalid=info["status"] == "invalid", development_only=True,
                    mixed_contract_version=CONTRACT_VERSION)
        if info["invalid"]:
            return None, rewards, done, info
        self._base._observe_executors()
        return {slot: self.observe(slot) for slot in SLOTS}, rewards, done, info
