"""Isolated shared-handoff diagnostic; no default or formal factory is changed.

This replaces only the opt-in common reference filter. The action-1/11
voluntary reverse candidate, native physics and v3 scoring remain the same.
Both graph and continuous slots receive the identical own-state controller.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import mujoco
import numpy as np

from .a1_release import DEFAULT_PACKAGE
from .action1_recovery_candidate import (
    Action1RecoveryDiagnosticEnv, load_action1_recovery_profile,
)
from .shared_limit_adapter import SharedLimitControl, SLOTS
from .shared_limit_handoff import HandoffProfile, SharedHandoffRetreat, load_handoff_profile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "shared_handoff_action1_recovery_diagnostic_v2"
FACTORY = "sim.handoff_recovery_candidate:make_handoff_recovery_env"
_SOURCES = (
    "sim/handoff_recovery_candidate.py", "sim/shared_limit_adapter.py",
    "sim/action1_recovery_candidate.py",
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _load_profile(value):
    if isinstance(value, HandoffProfile):
        return value.validate_source()
    return load_handoff_profile() if value is None else load_handoff_profile(value)


class SharedHandoffControl(SharedLimitControl):
    """Same two-slot hook and reset lifecycle, with fresh own gravity bias."""

    def __init__(self, physics, profile=None, *, reference_mode_by_slot):
        if getattr(physics, "shared_limit_control", None) is not None:
            raise ValueError("Shared reference filtering cannot be nested")
        if (not isinstance(reference_mode_by_slot, dict)
                or set(reference_mode_by_slot) != set(SLOTS)
                or any(mode not in ("absolute", "incremental")
                       for mode in reference_mode_by_slot.values())):
            raise ValueError("Explicit absolute/incremental reference mode for both slots required")
        self.physics = physics
        self._reference_mode_by_slot = dict(reference_mode_by_slot)
        self.profile = _load_profile(profile)
        self._identity = copy.deepcopy(self.profile.identity())
        self._implementation_sources = tuple(
            (name, _sha((ROOT / name).read_bytes())) for name in _SOURCES)
        self._original_control = physics._control
        self.controllers, self.last_stats, self.totals = {}, {}, {}
        self._previous_nominal = {}
        self.reset()
        physics.shared_limit_control = self
        physics._control = self.control

    @property
    def reference_mode_by_slot(self):
        return dict(self._reference_mode_by_slot)

    def _validate(self):
        self.profile.validate_source()
        for name, digest in self._implementation_sources:
            if _sha((ROOT / name).read_bytes()) != digest:
                raise ValueError("Shared handoff integration changed: " + name)

    def identity(self):
        self._validate()
        return dict(version=VERSION, profile=copy.deepcopy(self._identity),
            implementation_sha256=dict(self._implementation_sources),
            physical_slots=list(SLOTS), control_tick_s=.01,
            input="own_q_qdot_nominal_reference_intended_reference_velocity_grip_jacobian_own_base_and_fresh_gravity_bias",
            reference_mode_by_slot=copy.deepcopy(self.reference_mode_by_slot),
            intended_reference_velocity="absolute: unfiltered nominal finite difference; incremental: current governed nominal minus last effective reference",
            output="effective_reference_only_before_existing_position_control",
            gravity_bias="same auxiliary gravity data and zero velocity convention as position_control",
            public_governed_flags="original_governor_OR_filter_changed_OR_latched_protected_joint",
            same_filter_for_graph_and_continuous=True,
            no_native_state_rewrite=True, actuator_caps_and_joint_ranges_unchanged=True,
            score_and_safety_checks_unchanged=True, default_enabled=False,
            candidate_only=True, admitted_to_training=False,
            admitted_to_formal_comparison=False, learned_performance_certified=False)

    def reset(self):
        self._validate()
        super().reset()
        self._previous_nominal = {}

    def _initialize(self):
        p, m = self.physics, self.physics.scene.model
        for slot in SLOTS:
            ids = p.scene.agents[slot]
            joints = [m.joint(slot + "_J" + str(i)).id for i in range(7)]
            aids = ids["actuator_ids"]
            ranges = m.actuator_forcerange[aids]
            caps = np.minimum(-ranges[:, 0], ranges[:, 1])
            self.controllers[slot] = SharedHandoffRetreat(
                m.jnt_range[joints], caps, m.actuator_gainprm[aids, 0],
                -m.actuator_biasprm[aids, 2], p.q_ref[slot], profile=self.profile,
                control_bounds=m.actuator_ctrlrange[aids])
            self._previous_nominal[slot] = np.asarray(p.q_ref[slot], dtype=float).copy()

    def control(self):
        p, m, d = self.physics, self.physics.scene.model, self.physics.scene.data
        if self._initializing:
            if int(p.tick) != 0 or float(d.time) != 0.:
                raise ValueError("Shared handoff native reset window was not closed")
            self._initialize()
        elif not self.controllers:
            raise ValueError("Explicit shared handoff reset is required")

        # This is the existing position_control gravity convention on its
        # auxiliary MjData. Never forward, rewrite or reset the actual state.
        p.gravity.qpos[:] = d.qpos
        p.gravity.qvel[:] = 0.
        mujoco.mj_forward(m, p.gravity)
        outputs = {}
        for slot in SLOTS:
            ids = p.scene.agents[slot]
            site = ids["sites"]["shinai_grip"]
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jac, None, site)
            radial = np.asarray(d.site_xpos[site] - p.base[slot], dtype=float).copy()
            radial[2] = 0.
            nominal = np.asarray(p.q_ref[slot], dtype=float).copy()
            previous = (self._previous_nominal[slot]
                        if self._reference_mode_by_slot[slot] == "absolute"
                        else self.controllers[slot].last)
            intended_rate = (nominal - previous) / .01
            effective, stats = self.controllers[slot].update(
                d.qpos[ids["qpos_ids"]], d.qvel[ids["dof_ids"]], nominal,
                jac[:, ids["dof_ids"]], radial,
                p.gravity.qfrc_bias[ids["dof_ids"]].copy(), .01,
                nominal_rate=intended_rate)
            original_flags = np.asarray(p.governed[slot], dtype=bool).copy()
            filter_flags = np.abs(effective - nominal) > 1e-10
            filter_flags[np.asarray(stats["protected_joints"], dtype=int)] = True
            outputs[slot] = (effective, original_flags | filter_flags, nominal,
                dict(stats, nominal_reference=nominal.tolist(),
                     effective_reference=effective.tolist(),
                     reference_mode=self._reference_mode_by_slot[slot],
                     intended_reference_velocity_rad_s=intended_rate.tolist(),
                     gravity_feedforward_nm=p.gravity.qfrc_bias[ids["dof_ids"]].tolist(),
                     original_governor_flags=original_flags.tolist(),
                     filter_flags=filter_flags.tolist()))

        # Publish neither side until both updates have been computed.
        for slot, (effective, flags, nominal, stats) in outputs.items():
            p.q_ref[slot], p.governed[slot] = effective, flags
            self._previous_nominal[slot] = nominal.copy()
            self.last_stats[slot] = stats
            totals = self.totals[slot]
            totals["control_calls"] += 1
            totals["changed_calls"] += int(stats["reference_changed"])
            totals["active_calls"] += int(stats["active"])
            totals["maximum_reference_rate_rad_s"] = max(
                totals["maximum_reference_rate_rad_s"], stats["max_reference_rate_rad_s"])
        return self._original_control()


class HandoffRecoveryDiagnosticEnv:
    """Separate identity, preserving the existing voluntary-action overlay."""

    def __init__(self, env, control):
        self.env, self.control = env, control
        self._step_identity = dict(version=VERSION,
            config_sha256=control.profile.source_sha256,
            candidate_only=True, admitted_to_training=False)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    @property
    def contract_identity(self):
        result = copy.deepcopy(self.env.identity())
        result.update(factory=FACTORY,
            environment_purpose="isolated_shared_handoff_and_action1_recovery_diagnostic",
            shared_limit_control=self.control.identity(),
            active_handoff_candidate=self.control.identity(),
            old_shared_radial_control_active=False,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            research_training_authorized=False, formal_trainer_entrypoint=False,
            checkpoint_resume_compatible=False, learned_recovery_demonstrated=False)
        return result

    def identity(self):
        return self.contract_identity

    def reset(self, **kwargs):
        self.control._validate()
        return self.env.reset(**kwargs)

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info["active_handoff_candidate"] = copy.deepcopy(self._step_identity)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_handoff_recovery_env(scene, package=DEFAULT_PACKAGE, *, kind="graph",
        graph_slot="a1", common_preparation=True, exact_check=False, handoff_profile=None):
    """Create, but do not reset, the explicit common-control diagnostic.

    Graph sides retain 36 selectors and only the action-1/11 voluntary reverse
    whitelist. Continuous sides retain seven inputs and no recovery privilege.
    Scoring, mechanical checks, validity and model properties are not changed.
    """
    from .interaction_training import RECOVERY_TRAINING_PATH, load_interaction_profile
    from .interaction_candidate_env import make_interaction_candidate_env
    from .timed_training import (CONTACT_REVIEW_PATH, load_timed_profile,
                                TimedTrainingEnv, TimedPreparationEnv)
    if kind not in ("graph", "mixed", "a2") or graph_slot not in SLOTS \
            or (kind != "mixed" and graph_slot != "a1") \
            or type(common_preparation) is not bool or type(exact_check) is not bool:
        raise ValueError("Explicit diagnostic kind, mixed graph slot and Boolean options required")
    selected = _load_profile(handoff_profile)
    recovery = load_action1_recovery_profile()
    physical = load_interaction_profile(RECOVERY_TRAINING_PATH)
    options = physical.candidate_options(kind)
    options.pop("recovery_profile", None)
    if kind != "a2":
        options["recovery_profile"] = recovery
    binding = dict(purpose="same_physical_definitions_only_not_old_recovery_admission",
        validity_kind=options["validity_kind"],
        files={key: dict(path=str(options[key]), sha256=_sha(Path(options[key]).read_bytes()))
               for key in ("validity_path", "manifold_path", "events_path")})
    base = make_interaction_candidate_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=False, exact_check=exact_check, **options)
    try:
        timed = TimedTrainingEnv(base, load_timed_profile(CONTACT_REVIEW_PATH), kind=kind,
            graph_slot=graph_slot, exact_check=exact_check, common_preparation=common_preparation,
            shared_limit_profile=None)
        modes = {slot: "absolute" if kind == "graph" or
                 (kind == "mixed" and slot == graph_slot) else "incremental"
                 for slot in SLOTS}
        control = SharedHandoffControl(timed.physics, selected,
                                       reference_mode_by_slot=modes)
        timed.shared_limit_control = control
        timed.parameters.update(shared_handoff_profile=str(selected.source_path),
                                shared_reference_control_factory=FACTORY,
                                reference_mode_by_slot=copy.deepcopy(modes))
        prepared = TimedPreparationEnv(timed) if common_preparation else timed
        action_env = Action1RecoveryDiagnosticEnv(prepared, recovery, kind=kind,
                                                 physical_binding=binding)
        return HandoffRecoveryDiagnosticEnv(action_env, control)
    except BaseException:
        base.close()
        raise
