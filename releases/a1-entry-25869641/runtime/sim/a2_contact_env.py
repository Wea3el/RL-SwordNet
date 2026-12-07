"""Opt-in A2 adapter for the same explicit contact candidate used by A1.

Existing A2Duel remains untouched. Legacy reference generation is the default;
removing its tracking leash is a separately named, opt-in control experiment.
Both wrapper modes enforce the same 1e-6 rad actual-joint validity tolerance as
the A1 candidate, not the legacy A2 5e-3 rad tolerance. The package and cache
bind the BASELINE model; transforms are new, unadmitted candidates, not an
assertion that old motion certificates or checkpoints carry over.
The unchanged legacy generator additionally has a zero-tolerance precheck;
only rate_limit_only uses the common 1e-6 tolerance at both check locations.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .a2_env import A2Config, A2Duel
from .a1_release import DEFAULT_PACKAGE
from .a1_graph_env import (ACTUAL_LIMIT_TOL_RAD, ROOT, SLOTS,
                          _apply_contact_candidate, _selected_release, _sha, _validate_model)


REFERENCE_MODES = ('legacy_leash', 'rate_limit_only')
REFERENCE_GENERATOR_VERSION = 'a2_explicit_reference_candidate_v2'


class A2ContactDuel(A2Duel):
    def __init__(self, scene_dir, cfg=None, *, contact_profile=None, package=DEFAULT_PACKAGE,
                 reference_mode='legacy_leash', mechanical_stop_policy=None):
        if reference_mode not in REFERENCE_MODES:
            raise ValueError('Unknown reference mode; use legacy_leash or rate_limit_only')
        self.reference_mode = reference_mode
        super().__init__(scene_dir, A2Config() if cfg is None else cfg)
        release, catalog, physical, binding = _selected_release(package)
        _validate_model(self, catalog, physical)
        self.contact_application = _apply_contact_candidate(self, contact_profile)
        self.mechanical_stop_policy = None
        if mechanical_stop_policy is not None:
            from .mechanical_stop import MechanicalStopPolicy, load_mechanical_stop_policy
            self.mechanical_stop_policy = (mechanical_stop_policy
                if isinstance(mechanical_stop_policy, MechanicalStopPolicy)
                else load_mechanical_stop_policy(mechanical_stop_policy))
            self.mechanical_stop_policy.validate_source()
        folder = Path(scene_dir)
        self._contact_identity = dict(
            schema_version=1, status='candidate_not_final_adopted', admitted_to_training=False,
            baseline_scene_files_sha256={name: _sha((folder / name).read_bytes())
                                         for name in ('scene.mjb', 'scene_meta.json')},
            baseline_package_manifest_sha256=_sha(release.manifest_bytes),
            physical_source_binding=binding,
            physical_source_binding_scope='baseline inputs only; optional transform requires new validation',
            contact_candidate=None if self.contact_application is None else copy.deepcopy(self.contact_application.identity),
            implementation_sha256={name: _sha((ROOT / name).read_bytes()) for name in
                                   ('sim/a2_env.py', 'sim/a2_contact_env.py', 'sim/contact_profile.py')},
            continuous_control=('legacy A2Duel reference governor, unchanged margins, clocks and position servo'
                if reference_mode == 'legacy_leash' else
                'candidate rate-limited increment integration without tracking leash; unchanged margins, clocks and position servo'),
            reference_mode=reference_mode,
            reference_generator_version=REFERENCE_GENERATOR_VERSION,
            reference_generator=dict(mode=reference_mode,
                max_reference_speed_rad_s=self.cfg.max_reference_speed_rad_s,
                control_period_s=.01,
                max_reference_step_rad=self.cfg.max_reference_speed_rad_s * .01,
                joint_margin_rad=list(self.cfg.joint_margin_rad),
                tracking_leash_rad=self.cfg.tracking_leash_rad if reference_mode == 'legacy_leash' else None,
                actual_joint_limit_tolerance_rad=ACTUAL_LIMIT_TOL_RAD,
                governor_precheck_actual_tolerance_rad=(0. if reference_mode == 'legacy_leash'
                                                       else ACTUAL_LIMIT_TOL_RAD),
                old_A2_checkpoints_admitted=False),
            config=copy.deepcopy(vars(self.cfg)))
        if self.mechanical_stop_policy is not None:
            self._contact_identity.update(mechanical_stop_policy=self.mechanical_stop_policy.identity(),
                mechanical_stop_source_sha256=_sha((ROOT / 'sim/mechanical_stop.py').read_bytes()))

    @property
    def contract_identity(self):
        return copy.deepcopy(self._contact_identity)

    def _govern(self, slot, action):
        if self.reference_mode == 'legacy_leash':
            return super()._govern(slot, action)
        # Same input/action scale, reference clock, confirmed joint ranges,
        # margins and force-limited servo. Only the state-dependent tracking
        # leash is absent; actual q is never overwritten or clamped.
        q = self.scene.data.qpos[self.scene.agents[slot]['qpos_ids']]
        if np.any(q < self.lo - ACTUAL_LIMIT_TOL_RAD) or np.any(q > self.hi + ACTUAL_LIMIT_TOL_RAD):
            return 'governor_q_outside_physical_bounds'
        step = self.cfg.max_reference_speed_rad_s * .01
        desired = self.q_ref[slot] + np.clip(np.asarray(action, float), -1., 1.) * step
        self.q_ref[slot] = np.clip(desired, self.interior[0], self.interior[1])
        self.governed[slot] = (desired < self.interior[0]) | (desired > self.interior[1])
        return None

    def _faults(self):
        faults = super()._faults()
        for slot in SLOTS:
            q = self.scene.data.qpos[self.scene.agents[slot]['qpos_ids']]
            if np.any(q < self.lo - ACTUAL_LIMIT_TOL_RAD) \
                    or np.any(q > self.hi + ACTUAL_LIMIT_TOL_RAD):
                faults.append(f'actual_confirmed_joint_limit_exceeded:{slot}')
        return faults

    def reset(self, goal=None):
        if self.mechanical_stop_policy is not None:
            self.mechanical_stop_policy.validate_source()
        if self.contact_application is not None:
            self.contact_application.verify(self.scene.model)
        result = super().reset(goal=goal)
        if self.contact_application is not None:
            self.contact_application.verify(self.scene.model)
        return result
