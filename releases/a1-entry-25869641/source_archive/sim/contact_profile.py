"""Explicit, symmetric blade/guard contact candidates for diagnostic copies.

This does not modify source XML, defaults, scoring, or any model on import.
Every profile is an experiment candidate, not a final physics adoption.  A
profile changes only the two ``geom_solref`` values of every named blade
segment and sword guard on BOTH slots.  Because MuJoCo mixes geom contact
parameters, blade/guard contact with an arm, handle, or floor can also change;
it is not restricted to weapon/weapon pairs.  Revalidation must include these
contacts and both A1 and A2, not only a successful block.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np


SCHEMA_VERSION = 1
STATUS = 'candidate_not_final_adopted'
SCOPE = 'both_slots_blade_segments_and_guard_geoms'
SLOTS = ('a1', 'a2')
_FIELDS = {'schema_version', 'name', 'status', 'scope', 'time_constant_s', 'damping_ratio'}
_BLADE = re.compile(r'^(a1|a2)_shinai_blade_collision_(0|[1-9][0-9]*)$')

# Small physical/solver arrays, not the hundreds of MB of immutable CAD mesh
# buffers. Writing geom_solref cannot alias those mesh buffers. Keep both the
# whole geom_solref array and every physical property this utility might
# plausibly alter in a future edit under explicit postcondition checks.
PROTECTED_ARRAYS = (
    'geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_bodyid',
    'geom_contype', 'geom_conaffinity', 'geom_condim', 'geom_priority',
    'geom_friction', 'geom_solmix', 'geom_solimp', 'geom_margin', 'geom_gap',
    'geom_fluid', 'geom_matid', 'geom_rbound',
    'body_mass', 'body_inertia', 'body_pos', 'body_quat', 'body_ipos', 'body_iquat',
    'body_gravcomp', 'jnt_type', 'jnt_limited', 'jnt_range', 'jnt_solref',
    'jnt_solimp', 'jnt_margin', 'dof_armature', 'dof_damping', 'dof_frictionloss',
    'actuator_trnid', 'actuator_gear', 'actuator_gaintype', 'actuator_biastype',
    'actuator_dyntype', 'actuator_gainprm', 'actuator_biasprm', 'actuator_dynprm',
    'actuator_ctrllimited', 'actuator_ctrlrange', 'actuator_forcelimited',
    'actuator_forcerange', 'actuator_actlimited', 'actuator_actrange',
    'pair_geom1', 'pair_geom2', 'pair_solref', 'pair_solreffriction', 'pair_solimp',
    'pair_friction', 'pair_margin', 'pair_gap',
)
PROTECTED_OPTIONS = (
    'timestep', 'integrator', 'solver', 'iterations', 'ls_iterations',
    'tolerance', 'ls_tolerance', 'cone', 'jacobian', 'disableflags', 'enableflags',
    'ccd_iterations', 'ccd_tolerance',
    'impratio', 'o_solref', 'o_solimp', 'o_friction', 'gravity',
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _array_record(value):
    a = np.asarray(value)
    return a.dtype.str, a.shape, a.tobytes(order='C')


def _snapshot(model):
    arrays = {key: _array_record(getattr(model, key))
              for key in PROTECTED_ARRAYS if hasattr(model, key)}
    options = {key: _array_record(getattr(model.opt, key))
               for key in PROTECTED_OPTIONS if hasattr(model.opt, key)}
    return arrays, options


def _selected(model):
    """Require complete, symmetric numerical blade enumerations and guards."""
    found = {s: {} for s in SLOTS}
    guards = {}
    for gid in range(int(model.ngeom)):
        name = model.geom(gid).name or ''
        match = _BLADE.fullmatch(name)
        if match:
            slot, number = match.group(1), int(match.group(2))
            if number in found[slot]:
                raise ValueError('Duplicate blade segment name')
            found[slot][number] = (gid, name)
        elif name in (s + '_shinai_guard_collision' for s in SLOTS):
            slot = name.split('_', 1)[0]
            if slot in guards:
                raise ValueError('Duplicate sword guard name')
            guards[slot] = (gid, name)
        elif any(name.startswith(s + '_shinai_blade_collision_') for s in SLOTS):
            raise ValueError('Malformed named blade segment')
    for slot in SLOTS:
        if not found[slot] or set(found[slot]) != set(range(len(found[slot]))) or slot not in guards:
            raise ValueError('Both slots require contiguous blade segments and one sword guard')
    if len(found['a1']) != len(found['a2']):
        raise ValueError('Both slots must have the same number of blade segments')
    result = tuple(row for s in SLOTS
                   for row in (*[found[s][i] for i in range(len(found[s]))], guards[s]))
    # An explicit pair overrides the geom parameters; do not pretend a geom
    # profile describes the effective contact parameters in such a model.
    if hasattr(model, 'pair_geom1') and hasattr(model, 'pair_geom2'):
        selected = {row[0] for row in result}
        if any(int(a) in selected or int(b) in selected
               for a, b in zip(model.pair_geom1, model.pair_geom2)):
            raise ValueError('Explicit contact pairs involving selected geoms need a separate profile')
    return result


@dataclass(frozen=True)
class ContactProfile:
    name: str
    time_constant_s: float
    damping_ratio: float
    source_bytes: bytes

    def __post_init__(self):
        if not isinstance(self.source_bytes, bytes):
            raise ValueError('Profile source must be immutable bytes')
        try:
            raw = json.loads(self.source_bytes)
        except (TypeError, ValueError) as exc:
            raise ValueError('Profile requires exact JSON source bytes') from exc
        if not isinstance(raw, dict) or set(raw) != _FIELDS \
                or type(raw['schema_version']) is not int or raw['schema_version'] != SCHEMA_VERSION \
                or raw['status'] != STATUS or raw['scope'] != SCOPE:
            raise ValueError('Expected explicit symmetric candidate profile schema')
        if not isinstance(self.name, str) or not self.name.strip() or raw['name'] != self.name:
            raise ValueError('Nonempty profile name must match the source')
        for key in ('time_constant_s', 'damping_ratio'):
            value = getattr(self, key)
            if isinstance(value, (bool, str)) or not isinstance(value, (int, float)) \
                    or not np.isfinite(value) or value <= 0 or raw[key] != value:
                raise ValueError('Positive finite parameters must match the source')
        if self.damping_ratio != 1.:
            raise ValueError('This candidate family changes only time constant; damping ratio remains one')

    @property
    def source_sha256(self):
        return hashlib.sha256(self.source_bytes).hexdigest()

    @property
    def solref(self):
        return (float(self.time_constant_s), float(self.damping_ratio))

    def identity(self, model):
        selected = _selected(model)
        value = dict(schema_version=SCHEMA_VERSION, status=STATUS, scope=SCOPE,
                     name=self.name, profile_sha256=self.source_sha256,
                     selected_geoms=[dict(id=i, name=n, solref=list(self.solref)) for i, n in selected],
                     mixing_scope='geom mixing also affects selected weapon vs unselected geometry contacts',
                     unchanged='geometry, mass, caps, joints, friction, solimp, clocks, scoring; no final adoption')
        value['identity_sha256'] = hashlib.sha256(_canonical(value)).hexdigest()
        return value

    def assert_applied(self, model):
        ids = [i for i, _ in _selected(model)]
        wanted = np.tile(self.solref, (len(ids), 1))
        if not np.array_equal(np.asarray(model.geom_solref)[ids], wanted):
            raise ValueError('Selected contact parameters differ from profile')
        return self.identity(model)

    def apply_to_model(self, model, data=None):
        """Apply at creation/reset only, preserving all unrelated parameters.

        Pass the matching MjData when one exists; nonzero simulation time is
        rejected. With no data the caller asserts that the model has not yet
        entered an episode. An application receipt can re-check immutability.
        """
        if data is not None and (not np.isfinite(data.time) or float(data.time) != 0.):
            raise ValueError('Contact candidates may only be applied before an episode, at t=0')
        # mjENBL_OVERRIDE is bit 0 in the native MuJoCo option enum. With the
        # override enabled geom_solref would not be the effective contact
        # reference, so fail instead of reporting a profile that is not used.
        if int(getattr(model.opt, 'enableflags', 0)) & 1:
            raise ValueError('Global contact override would bypass per-geom candidates')
        dt = float(model.opt.timestep)
        if not np.isfinite(dt) or dt <= 0 or self.time_constant_s < 2 * dt:
            raise ValueError('Candidate time constant must be at least twice the physical step')
        selected = _selected(model)
        ids = tuple(i for i, _ in selected)
        solref = np.asarray(model.geom_solref)
        if solref.shape != (int(model.ngeom), 2) or not np.isfinite(solref).all():
            raise ValueError('Finite native per-geom solref array required')
        before = solref.copy()
        protected = _snapshot(model)
        model.geom_solref[list(ids)] = self.solref
        receipt = ContactApplication(self, ids, before, protected, self.identity(model))
        try:
            receipt.verify(model)
        except Exception:
            model.geom_solref[:] = before
            raise
        return receipt


@dataclass(frozen=True)
class ContactApplication:
    profile: ContactProfile
    selected_ids: tuple[int, ...]
    _before_solref: np.ndarray
    _protected: tuple
    identity: dict

    def verify(self, model):
        """Reject a changed selected profile or ANY unselected/protected field."""
        self.profile.assert_applied(model)
        if self.profile.identity(model) != self.identity:
            raise ValueError('Contact profile selected geometry identity changed')
        expected = self._before_solref.copy()
        expected[list(self.selected_ids)] = self.profile.solref
        if not np.array_equal(np.asarray(model.geom_solref), expected):
            raise ValueError('Unselected geom contact parameters changed')
        if _snapshot(model) != self._protected:
            raise ValueError('An unrelated physical or solver parameter changed')
        return True


def load_contact_profile(path):
    source = Path(path).read_bytes()
    try:
        raw = json.loads(source)
        return ContactProfile(raw['name'], raw['time_constant_s'], raw['damping_ratio'], source)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid contact candidate profile: {path}') from exc


def builtin_contact_profile(name):
    """Baseline and three declared scan candidates; nothing is auto-selected."""
    values = {'baseline_20ms': .02, 'candidate_10ms': .01,
              'candidate_5ms': .005, 'candidate_3ms': .003}
    if name not in values:
        raise ValueError('Unknown contact candidate')
    raw = dict(schema_version=SCHEMA_VERSION, name=name, status=STATUS, scope=SCOPE,
               time_constant_s=values[name], damping_ratio=1.)
    return ContactProfile(name, values[name], 1., _canonical(raw))
