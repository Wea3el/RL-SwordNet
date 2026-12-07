"""Opt-in sampled contact convention; NOT a swept/RK4/hardware certificate.

Only blade/blade depth and elapsed-compression rejection are replaced. Illegal
contacts keep 5 mm; blade/guard keeps 6 mm and ten over-5-mm native ticks per
encounter. Old defaults and the v1 implementation are not changed. Strict
analytic surface equality is intentionally NOT an admission condition for
finite-accuracy native EPA witnesses. No future recovery regrades a frame.

This engineering convention can miss a between-sample excursion returning to
the same endpoints. The displacement screen and observed side continuity do
not claim otherwise. A2's arbitrary controls receive exactly the same checks.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from . import weapon_contact_validity as legacy
from .weapon_solid_evidence import (cylinders_from_native, segment_union_intrusions,
    aggregate_normal_reaction, _blade_axis, _closest_axis_direction, roundoff_slack)


VERSION = "sampled_blade_solid_validity_candidate_v2"
DEFAULT_PATH = Path(__file__).resolve().parents[1]/"config/sampled_weapon_validity_candidate_v2.json"
_EXPECTED = dict(schema_version=2, name=VERSION, status="local_research_candidate_not_admitted",
    physics_timestep_s=.001, legacy_penetration_limit_m=.005,
    blade_guard_hard_limit_m=.006, blade_guard_over_legacy_per_encounter_s=.01,
    encounter_separation_dwell_s=.01,
    blade_blade_rule="finite_axis_core_exclusion_and_positive_geometric_normal_reaction_and_sampled_history",
    history_rule="every_native_frame; no_force_selected_direction; unknown_retained_until_encounter_closes",
    jump_rule="sum_endpoint_displacements_must_be_less_than_minimum_adjacent_sample_axis_distance",
    strict_surface_witness_equality_required=False, sampled_engineering_convention_only=True,
    complete_RK4_interval_certificate=False, hardware_or_compliance_certification=False,
    same_endpoint_between_sample_excursion_may_be_unobserved=True, reward_or_physics_change=False)
_OPTIONS = ("timestep", "integrator", "solver", "iterations", "ls_iterations", "tolerance",
    "ls_tolerance", "cone", "jacobian", "disableflags", "enableflags", "ccd_iterations",
    "ccd_tolerance", "impratio", "o_solref", "o_solimp", "o_friction", "gravity")


def _parse(source):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate sampled-validity field: "+key)
            result[key] = value
        return result
    value = json.loads(source, object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite field: "+value)))
    if not isinstance(value, dict) or set(value) != set(_EXPECTED):
        raise ValueError("Exact sampled-validity candidate fields required")
    for key, expected in _EXPECTED.items():
        actual = value[key]
        if type(expected) is float:
            valid = type(actual) in (float, int) and np.isfinite(actual)
        else:
            valid = type(actual) is type(expected)
        if not valid or actual != expected:
            raise ValueError("Unreviewed sampled-validity field: "+key)
    return value


def _option_hash(model):
    digest = hashlib.sha256()
    for name in _OPTIONS:
        legacy._array_hash(digest, name, getattr(model.opt, name))
    return digest.hexdigest()


class SampledWeaponValidityGuard(legacy.WeaponContactValidityGuard):
    """Reuse v1's unchanged clock, model hash, same-tick and fault latch protocol."""
    def __init__(self, path, source):
        self.source_path = Path(path).resolve()
        self.source_bytes = bytes(source)
        self._config = _parse(self.source_bytes)
        self.source_sha256 = hashlib.sha256(self.source_bytes).hexdigest()
        folder = Path(__file__).resolve().parent
        self._sources = {path: path.read_bytes() for path in
            (Path(__file__).resolve(), Path(legacy.__file__).resolve(),
             folder/"weapon_solid_evidence.py", folder/"duel_scene.py")}
        self._ready = False

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Sampled-validity config changed after loading")
        for path, source in self._sources.items():
            if path.read_bytes() != source:
                raise ValueError("Sampled-validity implementation changed: "+path.name)
        _parse(self.source_bytes)

    def identity(self):
        return dict(version=VERSION, configuration=self.config, config_sha256=self.source_sha256,
            source_sha256={path.name: hashlib.sha256(source).hexdigest() for path, source in self._sources.items()},
            candidate_only=True, admitted_to_training=False, admitted_to_formal_comparison=False,
            sampled_engineering_convention_only=True, strict_witness_equality_required=False,
            complete_RK4_interval_certificate=False, hardware_or_compliance_certification=False,
            changes_physics_or_reward=False,
            scope="blade-blade structural sample convention only; all other faults and settlement retained")

    def reset(self, scene, tick=0):
        self._ready = False
        self._sample_previous = None
        self._history_reasons = set()
        self._guard_over_ticks = self._blade_over_ticks = 0
        self._options_digest = _option_hash(scene.model)
        solids = {slot: cylinders_from_native(scene.model, scene.data, slot, include_guard=True)
                  for slot in ("a1", "a2")}
        self._end_geoms, selected = {}, []
        for slot, solid in solids.items():
            _blade_axis(solid)  # reject unsupported/gapped/noncoaxial compiled blade
            blade = sorted((c for c in solid if "_shinai_blade_collision_" in c.name),
                           key=lambda c: int(c.name.rsplit("_", 1)[1]))
            if len({int(scene.model.geom_bodyid[c.geom_id]) for c in solid}) != 1:
                raise ValueError("Each blade/guard solid must remain one rigid native body")
            self._end_geoms[slot] = (blade[0].geom_id, blade[-1].geom_id)
            selected.extend(c.geom_id for c in solid)
        self._selected_geoms = np.array(sorted(selected), dtype=int)
        self._sampled_scene = scene
        return super().reset(scene, tick)

    def _frame(self, scene):
        if _option_hash(scene.model) != self._options_digest:
            raise legacy.WeaponContactValidityEvidenceError("native_solver_option_identity_changed")
        now, finite, warning, contacts, signature = super()._frame(scene)
        model, data = scene.model, scene.data
        digest = hashlib.sha256(signature.encode())
        for name in ("geom_xpos", "geom_xmat"):
            values = getattr(data, name)[self._selected_geoms]
            finite = finite and bool(np.isfinite(values).all())
            legacy._array_hash(digest, name, values)
        sample = dict(axes={}, direction=None, axis_distance_m=None)
        if finite:
            for slot, (first, last) in self._end_geoms.items():
                start = data.geom_xpos[first]-model.geom_size[first, 1]*data.geom_xmat[first].reshape(3, 3)[:, 2]
                end = data.geom_xpos[last]+model.geom_size[last, 1]*data.geom_xmat[last].reshape(3, 3)[:, 2]
                if not float(np.linalg.norm(end-start)) > roundoff_slack(start, end):
                    raise legacy.WeaponContactValidityEvidenceError("degenerate_native_blade_axis")
                sample["axes"][slot] = (start.copy(), end.copy())
            sample["direction"], sample["axis_distance_m"] = _closest_axis_direction(
                sample["axes"]["a1"], sample["axes"]["a2"])
        self._sample_current = sample
        self._sampled_scene = scene
        return now, finite, warning, contacts, digest.hexdigest()

    def _history(self, *, finite, touching, initialization):
        current, previous = self._sample_current, self._sample_previous
        reasons, movement = [], None
        if finite and current["direction"] is None:
            reasons.append("sampled_axis_separation_direction_undefined")
        if finite and previous is not None and previous["axes"] and current["axes"]:
            movement = sum(max(float(np.linalg.norm(current["axes"][slot][i]-previous["axes"][slot][i]))
                               for i in (0, 1)) for slot in ("a1", "a2"))
            if current["axis_distance_m"] is None or previous["axis_distance_m"] is None:
                reasons.append("sampled_axis_distance_history_unknown")
            elif movement >= min(current["axis_distance_m"], previous["axis_distance_m"])-roundoff_slack(movement):
                reasons.append("sampled_endpoint_displacement_may_skip_axis_encounter")
            if previous["direction"] is not None and current["direction"] is not None \
                    and float(previous["direction"]@current["direction"]) < -roundoff_slack(1.):
                reasons.append("sampled_axis_separation_direction_reversed")
        if not initialization and (touching or self._active):
            self._history_reasons.update(reasons)
        # Ten completely contact-free native frames, not a segment change or
        # a dip below depth 5 mm, close this shared encounter's history.
        if not self._active and self._clear_ticks >= 10:
            self._history_reasons.clear()
        self._sample_previous = copy.deepcopy(current)
        return dict(current_reasons=reasons, encounter_reasons=sorted(self._history_reasons),
            summed_max_endpoint_displacement_m=movement,
            sampled_axis_distance_m=current["axis_distance_m"],
            independent_direction_a1_to_a2=None if current["direction"] is None else current["direction"].tolist())

    def _structural_evidence(self):
        scene = self._sampled_scene
        solids = {slot: cylinders_from_native(scene.model, scene.data, slot, include_guard=True)
                  for slot in ("a1", "a2")}
        axes = {slot: _blade_axis(solid) for slot, solid in solids.items()}
        core = {slot: segment_union_intrusions(*axes[slot], solids["a2" if slot == "a1" else "a1"])
                for slot in ("a1", "a2")}
        states = {slot: True if item["strict_core_intrusion"] else
            None if item["boundary_or_roundoff_ambiguous"] else False for slot, item in core.items()}
        force, contacts = np.zeros(6), []
        for index in range(self._sampled_scene.data.ncon):
            c = scene.data.contact[index]
            names = [scene.model.geom(int(g)).name or "" for g in (c.geom1, c.geom2)]
            if names[0][:2] == names[1][:2] or not all("_shinai_blade_collision_" in name for name in names):
                continue
            mujoco.mj_contactForce(scene.model, scene.data, index, force)
            contacts.append(dict(geoms=names, normal=c.frame[:3].tolist(), normal_force_n=float(force[0])))
        direction = self._sample_current["direction"]
        reaction = aggregate_normal_reaction(contacts, direction) if direction is not None else None
        geometry = {slot: [dict(geom_id=c.geom_id, center=c.center.tolist(), axis=c.axis.tolist(),
            radius=c.radius, half_length=c.half_length) for c in solid] for slot, solid in solids.items()}
        return dict(core_intrusion=states,
            core_intrusion_geom_ids={slot: [r["geom_id"] for r in item["intrusions"]] for slot, item in core.items()},
            normal_reaction=reaction,
            native_geometry_transform_sha256=hashlib.sha256(json.dumps(geometry,
                sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            strict_surface_witness_used=False, current_frame_only=True)

    def _evaluate(self, tick, frame, *, initialization):
        now, finite, warning, contacts, _ = frame
        # Reuse exactly the v1 finite/warning/encounter bookkeeping. Replace
        # its penetration-only decision below, never its other fault classes.
        original = super()._evaluate(tick, frame, initialization=initialization)
        diagnostics = original["diagnostics"]
        faults = [f for f in original["faults"] if f != "excessive_proxy_penetration"]
        blade = [r for r in contacts if r["category"] == "cross_blade_blade"]
        guard = [r for r in contacts if r["category"] == "cross_blade_guard"]
        blade_depth = max((max(0., -r["distance_m"]) for r in blade), default=0.)
        guard_depth = max((max(0., -r["distance_m"]) for r in guard), default=0.)
        touching = any(r["distance_m"] <= 0. or r["normal_force_n"] > 0.
                       for r in contacts if r["category"] in legacy.LEGAL)
        if not self._active and self._clear_ticks >= 10:
            self._guard_over_ticks = self._blade_over_ticks = 0
        if finite and not warning and not initialization and touching:
            self._guard_over_ticks += int(guard_depth > .005)
            self._blade_over_ticks += int(blade_depth > .005)
        history = self._history(finite=finite, touching=touching, initialization=initialization)
        reasons = [reason for reason in diagnostics["reasons"] if reason in
            ("no_transient_allowance_for_nonfinite_evidence", "no_transient_allowance_for_physical_engine_warning")]
        structural = None
        eligible = finite and not warning
        if eligible:
            if diagnostics["illegal_penetration_m"] > .005:
                reasons.append("illegal_contact_exceeded_unchanged_legacy_limit")
            if guard_depth > .006:
                reasons.append("blade_guard_exceeded_unchanged_immediate_hard_limit")
            if self._guard_over_ticks > 10:
                reasons.append("blade_guard_encounter_exposure_budget_exhausted")
            if initialization and max(blade_depth, guard_depth) > .005:
                reasons.append("initial_overlap_has_no_sampled_contact_history")
            if guard_depth > .005 and sum(max(0., r["normal_force_n"]) for r in contacts
                                         if r["category"] in legacy.LEGAL) <= 0.:
                reasons.append("over_limit_weapon_manifold_has_no_positive_normal_response")
            if blade_depth > .005 and not initialization:
                if self._history_reasons:
                    reasons.append("blade_blade_sampled_encounter_history_unknown")
                try:
                    structural = self._structural_evidence()
                    if any(value is not False for value in structural["core_intrusion"].values()):
                        reasons.append("blade_blade_core_intrusion_or_geometric_unknown")
                    reaction = structural["normal_reaction"]
                    if reaction is None or not reaction["positive_separating_reaction"]:
                        reasons.append("blade_blade_missing_positive_separating_normal_reaction")
                except (ValueError, KeyError, FloatingPointError) as error:
                    structural = dict(evidence_error=str(error)[:500])
                    reasons.append("blade_blade_structural_evidence_unknown")
            if reasons:
                faults.append("excessive_proxy_penetration")
        diagnostics.update(version=VERSION, sampled_engineering_convention_only=True,
            complete_RK4_interval_certificate=False,
            same_endpoint_between_sample_excursion_may_be_unobserved=True,
            hardware_or_compliance_certification=False, reasons=reasons,
            blade_blade_penetration_m=blade_depth if finite else None,
            blade_guard_penetration_m=guard_depth if finite else None,
            encounter_blade_over_legacy_ticks=self._blade_over_ticks,
            encounter_guard_over_legacy_ticks=self._guard_over_ticks,
            sampled_history=history, structural_evidence=structural,
            strict_surface_witness_used=False,
            transient_allowance_used=bool(eligible and not faults and max(blade_depth, guard_depth) > .005))
        return dict(faults=sorted(set(faults)), diagnostics=diagnostics)


def load_sampled_weapon_validity(path=DEFAULT_PATH):
    path = Path(path)
    return SampledWeaponValidityGuard(path, path.read_bytes())
