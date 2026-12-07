"""Opt-in, uncalibrated legal-weapon compression validity candidate.

This module neither changes dynamics nor settles a match.  A caller may use
its faults ONLY in place of the old penetration-depth check, never to remove
another numerical/evidence/foul/scoring fault.  Omission keeps the old 5 mm
rule.  The 6 mm / 10 ms numbers are an offline research envelope, not measured
shinai compliance or a proof that the blades cannot pass through each other.

An encounter spans ALL blade/guard segments of BOTH weapons.  Brief dips below
5 mm do not refund exposure.  Only 10 consecutive native milliseconds without
any geometrically touching or loaded legal weapon contact close the encounter.
Validity is causal at the current frame; no future recovery cancels a hit or
retroactively validates a past frame.  Positive manifold force, not force on
the deepest individual redundant contact, is required for the new allowance.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .duel_scene import classify_contact
from .foul_attribution import UNIT_NORMAL_TOLERANCE


VERSION = 'legal_weapon_transient_validity_candidate_v1'
LEGAL = frozenset(('cross_blade_blade', 'cross_blade_guard'))
_CONFIG = dict(schema_version=1, name=VERSION, status='offline_candidate_not_admitted',
    scope='cross_blade_blade_and_cross_blade_guard_only', physics_timestep_s=.001,
    legacy_penetration_limit_m=.005, hard_penetration_limit_m=.006,
    maximum_over_legacy_per_encounter_s=.01, encounter_separation_dwell_s=.01,
    budget_scope='both_weapons_all_segments_one_encounter',
    require_positive_legal_normal_force=True, future_recovery_required=False,
    reward_or_physics_change=False, hardware_or_no_crossing_certification=False)
_STATE = ('qpos', 'qvel', 'qacc', 'ctrl', 'actuator_force')
_MODEL_ARRAYS = ('geom_type', 'geom_bodyid', 'geom_size', 'geom_pos', 'geom_quat',
    'geom_contype', 'geom_conaffinity', 'geom_solref', 'geom_solimp', 'geom_solmix',
    'geom_priority', 'geom_margin', 'geom_gap', 'geom_friction')


class WeaponContactValidityEvidenceError(RuntimeError):
    """A broken inspection protocol must never silently renew the allowance."""
    def __init__(self, reason, **details):
        self.details = dict(status='evidence_error', reason=reason, **details)
        super().__init__(str(self.details))


def _parse(source):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate contact-validity field: ' + key)
            value[key] = item
        return value
    def bad_constant(value):
        raise ValueError('Nonfinite contact-validity field: ' + value)
    raw = json.loads(source, object_pairs_hook=unique, parse_constant=bad_constant)
    if not isinstance(raw, dict) or set(raw) != set(_CONFIG):
        raise ValueError('Exact reviewed contact-validity candidate fields required')
    for key, expected in _CONFIG.items():
        value = raw[key]
        if isinstance(expected, bool):
            valid_type = type(value) is bool
        elif isinstance(expected, int):
            valid_type = type(value) is int
        elif isinstance(expected, float):
            valid_type = type(value) in (float, int) and np.isfinite(value)
        else:
            valid_type = type(value) is str
        if not valid_type or value != expected:
            raise ValueError('Unreviewed contact-validity candidate field: ' + key)
    return raw


def _tick(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise WeaponContactValidityEvidenceError('nonnegative_integer_native_tick_required')
    return int(value)


def _array_hash(digest, name, value):
    array = np.asarray(value)
    digest.update(str((name, array.dtype.str, array.shape)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())


def _model_hash(model):
    # Collision/decision geometry only: no CAD mesh buffers, MJB serialization,
    # or file I/O. Full source/physics identity remains the outer env's job.
    digest = hashlib.sha256()
    digest.update(str((model.nq, model.nv, model.nu, model.ngeom,
                       float(model.opt.timestep), int(model.opt.integrator))).encode())
    digest.update(model.names)
    collidable = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    _array_hash(digest, 'collidable_geom_ids', collidable)
    for name in _MODEL_ARRAYS:
        _array_hash(digest, name, getattr(model, name)[collidable])
    return digest.hexdigest()


class WeaponContactValidityGuard:
    """Per-environment state; reset explicitly, then inspect every native tick.

    ``reset(scene, tick=0)`` and ``inspect(scene, tick)`` return detached
    ``{'faults': [...], 'diagnostics': {...}}``.  Only the old depth fault string
    ``excessive_proxy_penetration`` is emitted for rejected penetration.
    Nonfinite state/contact produces its own hard fault; protocol violations
    raise WeaponContactValidityEvidenceError.  Invalid results latch until
    reset; replaying an identical tick is idempotent, not a new millisecond.
    """
    def __init__(self, path, source):
        self.source_path = Path(path).resolve()
        self.source_bytes = bytes(source)
        self._config = _parse(self.source_bytes)
        self.source_sha256 = hashlib.sha256(self.source_bytes).hexdigest()
        self._implementation_path = Path(__file__).resolve()
        self._classification_path = self._implementation_path.with_name('duel_scene.py')
        self._implementation_bytes = self._implementation_path.read_bytes()
        self._classification_bytes = self._classification_path.read_bytes()
        self._implementation_sha256 = hashlib.sha256(self._implementation_bytes).hexdigest()
        self._classification_sha256 = hashlib.sha256(self._classification_bytes).hexdigest()
        self._ready = False

    @property
    def config(self):
        return copy.deepcopy(self._config)

    def _reject(self, reason, **details):
        self._protocol_failure = (reason, details)
        raise WeaponContactValidityEvidenceError(reason, **details)

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError('Contact-validity candidate source changed after loading')
        if self._implementation_path.read_bytes() != self._implementation_bytes:
            raise ValueError('Contact-validity implementation source changed after loading')
        if self._classification_path.read_bytes() != self._classification_bytes:
            raise ValueError('Contact classification source changed after loading')
        _parse(self.source_bytes)

    def identity(self):
        return dict(version=VERSION, configuration=copy.deepcopy(self.config),
            config_sha256=self.source_sha256,
            implementation_sha256=self._implementation_sha256,
            classification_sha256=self._classification_sha256,
            candidate_only=True, admitted_to_training=False,
            current_frame_only_no_future_recovery=True,
            scope='penetration classification only; all other checks and settlements retained')

    def _frame(self, scene):
        model, data = scene.model, scene.data
        digest = hashlib.sha256()
        now = float(data.time)
        _array_hash(digest, 'time', now)
        finite = bool(np.isfinite(now))
        for name in _STATE:
            value = np.asarray(getattr(data, name))
            finite = finite and bool(np.isfinite(value).all())
            _array_hash(digest, name, value)
        _array_hash(digest, 'warnings', data.warning.number)
        _array_hash(digest, 'warning_lastinfo', data.warning.lastinfo)
        physical_warning = any(count and index != int(mujoco.mjtWarning.mjWARN_VGEOMFULL)
                               for index, count in enumerate(data.warning.number))
        contacts, force = [], np.zeros(6)
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            mujoco.mj_contactForce(model, data, index, force)
            numeric = np.r_[contact.dist, contact.pos, contact.frame, force]
            _array_hash(digest, f'contact_{index}', numeric)
            _array_hash(digest, f'geom_{index}', [contact.geom1, contact.geom2])
            if not np.isfinite(numeric).all():
                finite = False
            elif abs(float(np.linalg.norm(np.asarray(contact.frame)[:3]))-1.) > UNIT_NORMAL_TOLERANCE:
                raise WeaponContactValidityEvidenceError('nonunit_native_contact_normal')
            category = classify_contact(model, contact, rules_version='whole_blade_first_touch_v2')
            contacts.append(dict(category=category, distance_m=float(contact.dist),
                normal_force_n=float(force[0]),
                geoms=[model.geom(int(gid)).name for gid in (contact.geom1, contact.geom2)]))
        return now, finite, bool(physical_warning), contacts, digest.hexdigest()

    def reset(self, scene, tick=0):
        self.validate_source()
        try:
            tick = _tick(tick)
        except WeaponContactValidityEvidenceError as exc:
            self._protocol_failure = (exc.details['reason'], {})
            raise
        self._ready = False
        if not np.isfinite(scene.model.opt.timestep) or scene.model.opt.timestep != .001:
            raise WeaponContactValidityEvidenceError('candidate_requires_unchanged_1ms_native_timestep')
        self._model, self._data = scene.model, scene.data
        self._model_digest = _model_hash(scene.model)
        self._over_ticks = self._clear_ticks = self._encounter = 0
        self._protocol_failure = None
        self._active = False
        self._encounter_peak = self._episode_peak = 0.
        self._last_tick, self._last_time = tick, float(scene.data.time)
        if not np.isfinite(self._last_time):
            raise WeaponContactValidityEvidenceError('nonfinite_native_reset_time')
        try:
            frame = self._frame(scene)
        except WeaponContactValidityEvidenceError as exc:
            self._protocol_failure = (exc.details['reason'], {})
            raise
        self._last_signature = frame[-1]
        self._last_result = self._evaluate(tick, frame, initialization=True)
        self._ready = True
        return copy.deepcopy(self._last_result)

    def inspect(self, scene, tick):
        if not self._ready:
            raise WeaponContactValidityEvidenceError('explicit_reset_required')
        if self._protocol_failure is not None:
            reason, details = self._protocol_failure
            raise WeaponContactValidityEvidenceError(reason, **details)
        try:
            tick = _tick(tick)
        except WeaponContactValidityEvidenceError as exc:
            self._protocol_failure = (exc.details['reason'], {})
            raise
        if scene.model is not self._model or scene.data is not self._data:
            self._reject('native_model_or_data_identity_changed')
        if _model_hash(scene.model) != self._model_digest:
            self._reject('native_model_numeric_identity_changed')
        try:
            frame = self._frame(scene)
        except WeaponContactValidityEvidenceError as exc:
            self._protocol_failure = (exc.details['reason'], {})
            raise
        now = frame[0]
        if tick == self._last_tick:
            if frame[-1] != self._last_signature:
                self._reject('same_tick_native_state_or_contact_changed')
            return copy.deepcopy(self._last_result)
        if self._last_result['faults']:
            self._reject('invalid_result_latched_reset_required')
        if tick != self._last_tick + 1 or not np.isfinite(now) \
                or abs(now - self._last_time - .001) > 1e-9:
            self._reject('noncontiguous_native_tick_or_time',
                         previous_tick=self._last_tick, supplied_tick=tick)
        result = self._evaluate(tick, frame, initialization=False)
        self._last_tick, self._last_time, self._last_signature = tick, now, frame[-1]
        self._last_result = result
        return copy.deepcopy(result)

    def _evaluate(self, tick, frame, *, initialization):
        now, finite, warning, contacts, _ = frame
        faults, reasons = [], []
        legal = [row for row in contacts if row['category'] in LEGAL]
        illegal = [row for row in contacts if row['category'] not in LEGAL]
        deepest = min(contacts, key=lambda row: row['distance_m'], default=None)
        depth = max(0., -deepest['distance_m']) if deepest is not None and finite else None
        legal_depth = max((max(0., -row['distance_m']) for row in legal), default=0.)
        illegal_depth = max((max(0., -row['distance_m']) for row in illegal), default=0.)
        loaded = sum(max(0., row['normal_force_n']) for row in legal)
        touching = any(row['distance_m'] <= 0. or row['normal_force_n'] > 0. for row in legal)
        if not finite:
            faults.append('nonfinite_native_state_or_contact')
            reasons.append('no_transient_allowance_for_nonfinite_evidence')
        if warning:
            faults.append('mujoco_warning')
            reasons.append('no_transient_allowance_for_physical_engine_warning')
        eligible = finite and not warning
        if eligible:
            self._episode_peak = max(self._episode_peak, depth or 0.)
            if not initialization:
                if touching:
                    if not self._active:
                        self._encounter += 1
                        self._over_ticks, self._encounter_peak = 0, 0.
                        self._active = True
                    self._clear_ticks = 0
                else:
                    self._clear_ticks += 1
                    if self._clear_ticks >= 10:
                        self._active = False
                        self._over_ticks, self._encounter_peak = 0, 0.
                if touching:
                    self._encounter_peak = max(self._encounter_peak, legal_depth)
                    if legal_depth > .005:
                        self._over_ticks += 1
            if illegal_depth > .005:
                reasons.append('illegal_contact_exceeded_unchanged_legacy_limit')
            if legal_depth > .006:
                reasons.append('legal_weapon_exceeded_immediate_hard_limit')
            if legal_depth > .005 and initialization:
                reasons.append('initial_overlap_has_no_transient_history')
            if legal_depth > .005 and loaded <= 0.:
                reasons.append('over_limit_weapon_manifold_has_no_positive_normal_response')
            if self._over_ticks > 10:
                reasons.append('legal_weapon_encounter_exposure_budget_exhausted')
            if reasons:
                faults.append('excessive_proxy_penetration')
        allowed = eligible and not faults and legal_depth > .005
        return dict(faults=sorted(set(faults)), diagnostics=dict(
            version=VERSION, candidate_only=True, admitted_to_training=False,
            native_tick=tick, native_time_s=now if np.isfinite(now) else None,
            native_finite=finite, physical_engine_warning=warning,
            initialization_snapshot=initialization,
            maximum_penetration_m=depth, legal_weapon_penetration_m=legal_depth if finite else None,
            illegal_penetration_m=illegal_depth if finite else None,
            deepest_contact=copy.deepcopy(deepest) if finite else None,
            positive_legal_normal_force_sum_n=loaded if finite else None,
            transient_allowance_used=bool(allowed), reasons=reasons,
            encounter_index=self._encounter, encounter_active=self._active,
            encounter_over_legacy_ticks=self._over_ticks,
            encounter_over_legacy_s=self._over_ticks*.001,
            consecutive_no_legal_contact_ticks=self._clear_ticks,
            encounter_peak_penetration_m=self._encounter_peak,
            episode_peak_penetration_m=self._episode_peak,
            allowance_does_not_certify_no_complete_crossing=True,
            changes_physics_or_reward=False))


def load_weapon_contact_validity(path):
    """Loading constructs a fresh, inactive guard; no environment is changed."""
    path = Path(path)
    return WeaponContactValidityGuard(path, path.read_bytes())
