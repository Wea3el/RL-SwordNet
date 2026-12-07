"""Opt-in native adapter for the identical two-slot reference filter.

The original command generators, actuator caps, scoring and validity guards
remain in place. Only their reference is filtered immediately before the
existing 10 ms control application. No native position/velocity is rewritten.
"""
from __future__ import annotations

import copy

import mujoco
import numpy as np

from .shared_limit_retreat import SharedLimitRetreat, load_shared_limit_profile

SLOTS = ("a1", "a2")


class SharedLimitControl:
    def __init__(self, physics, profile):
        if getattr(physics, "shared_limit_control", None) is not None:
            raise ValueError("Shared reference filtering cannot be nested")
        self.physics = physics
        self.profile = load_shared_limit_profile(profile)
        self._identity = copy.deepcopy(self.profile.identity())
        self._original_control = physics._control
        self.controllers = {}
        self.last_stats = {}
        self.totals = {}
        self.reset()
        physics.shared_limit_control = self
        physics._control = self.control

    def identity(self):
        self.profile.validate_source()
        return dict(profile=copy.deepcopy(self._identity),
            physical_slots=list(SLOTS), control_tick_s=.01,
            input="own_q_qdot_nominal_reference_grip_jacobian_and_own_base",
            output="effective_reference_only_before_existing_position_control",
            public_governed_flags="original_governor_OR_filter_changed_OR_latched_protected_joint",
            same_filter_for_graph_and_continuous=True,
            no_native_state_rewrite=True, actuator_caps_and_joint_ranges_unchanged=True,
            score_and_safety_checks_unchanged=True, default_enabled=False,
            candidate_only=True, learned_performance_certified=False)

    def reset(self):
        """Called before native reset; initialize from its fresh guard later."""
        self.profile.validate_source()
        self._initializing = True
        self.controllers.clear()
        self.last_stats = {}
        self.totals = {s: dict(control_calls=0, changed_calls=0, active_calls=0,
                              maximum_reference_rate_rad_s=0.) for s in SLOTS}

    def finish_reset(self):
        """Close the only window in which a fresh reference may be rebased."""
        p = self.physics
        if not self._initializing or int(p.tick) != 0 or float(p.scene.data.time) != 0.:
            raise ValueError("Shared control reset must finish at the fresh native origin")
        if set(self.controllers) != set(SLOTS):
            raise ValueError("Both shared controllers must initialize during native reset")
        self._initializing = False

    def _initialize(self):
        p, m = self.physics, self.physics.scene.model
        for slot in SLOTS:
            ids = p.scene.agents[slot]
            joints = [m.joint(slot+"_J"+str(i)).id for i in range(7)]
            aids = ids["actuator_ids"]
            ranges = m.actuator_forcerange[aids]
            caps = np.minimum(-ranges[:, 0], ranges[:, 1])
            self.controllers[slot] = SharedLimitRetreat(m.jnt_range[joints], caps,
                m.actuator_gainprm[aids, 0], p.q_ref[slot], profile=self.profile)

    def control(self):
        p, m, d = self.physics, self.physics.scene.model, self.physics.scene.data
        if self._initializing:
            if int(p.tick) != 0 or float(d.time) != 0.:
                raise ValueError("Shared control native reset window was not closed")
            # Graph reset may first load the keyframe and then a declared
            # initial node. Neither is a simulated control interval. Rebase
            # both only inside this explicit zero-time reset window.
            self._initialize()
        elif not self.controllers:
            raise ValueError("Explicit shared controller reset is required")
        # Compute both proposed updates before publishing either reference.
        # Errors still invalidate this native attempt; never silently bypass.
        outputs = {}
        for slot in SLOTS:
            ids = p.scene.agents[slot]
            site = ids["sites"]["shinai_grip"]
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jac, None, site)
            radial = np.asarray(d.site_xpos[site]-p.base[slot], dtype=float).copy()
            radial[2] = 0.
            nominal = np.asarray(p.q_ref[slot], dtype=float).copy()
            effective, stats = self.controllers[slot].update(
                d.qpos[ids["qpos_ids"]], d.qvel[ids["dof_ids"]], nominal,
                jac[:, ids["dof_ids"]], radial, .01)
            original_flags = np.asarray(p.governed[slot], dtype=bool).copy()
            filter_flags = np.abs(effective-nominal) > 1e-10
            filter_flags[np.asarray(stats["protected_joints"], dtype=int)] = True
            outputs[slot] = (effective, original_flags | filter_flags,
                dict(stats, nominal_reference=nominal.tolist(), effective_reference=effective.tolist(),
                     original_governor_flags=original_flags.tolist(), filter_flags=filter_flags.tolist()))
        for slot, (effective, flags, stats) in outputs.items():
            p.q_ref[slot] = effective
            p.governed[slot] = flags
            self.last_stats[slot] = stats
            totals = self.totals[slot]
            totals["control_calls"] += 1
            totals["changed_calls"] += int(stats["reference_changed"])
            totals["active_calls"] += int(stats["active"])
            totals["maximum_reference_rate_rad_s"] = max(
                totals["maximum_reference_rate_rad_s"], stats["max_reference_rate_rad_s"])
        return self._original_control()

    def diagnostics(self):
        return dict(slots={slot: dict(self.totals[slot],
            activations=self.controllers[slot].activations if slot in self.controllers else 0,
            last=copy.deepcopy(self.last_stats.get(slot))) for slot in SLOTS},
            candidate_only=True, filtered_reference_visible_in_public_observation=True)

    state = diagnostics
