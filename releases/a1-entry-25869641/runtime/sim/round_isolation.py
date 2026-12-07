"""Explicit round-local fault containment; native safety still stops unchanged.

Complete finite physical stops may retain a *previous-observation* prefix.
Localized numerical/contact-evidence failures discard the entire round. Unknown
faults, contradictory provenance, cap failures and changed source/model remain
hard. This module never repairs state, awards points, or retries a round.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import mujoco
import numpy as np

from .settled_contact_ledger import component_catalog
from .sword_arm_safety_cutoff import (_STATE_SHAPES, _model_hash, _native_clock,
                                     _plain, _digest)

VERSION = "source_bound_round_isolation_candidate_v1"
PREFIX_STATUS = "sword_arm_safety_cutoff"
DISCARD_STATUS = "isolated_round_discard"
ROOT = Path(__file__).resolve().parents[1]
PROFILE_SOURCE = "config/round_isolation_candidate_v1.json"
SLOTS = ("a1", "a2")
_SOURCES = ("sim/round_isolation.py", "sim/sword_arm_safety_cutoff.py",
    "sim/a2_env.py", "sim/a1_graph_env.py", "sim/a2_contact_env.py", "sim/timed_scoring.py", "sim/settled_contact_ledger.py",
    "sim/assembly.py", "sim/weapon_contact_validity.py",
    "sim/sampled_weapon_validity_candidate.py", "sim/training_contacts.py")
_PROFILE = dict(schema_version=1, name=VERSION, native_timestep_s=.001,
    unchanged_illegal_contact_limit_m=.005, unchanged_guard_hard_limit_m=.006,
    unchanged_joint_range_slack_rad=.005, unchanged_actuator_slack_nm=1e-6,
    unchanged_graph_actual_limit_tolerance_rad=1e-6,
    contact_scope="all_complete_known_native_physical_components",
    finite_physical_stop="previous_control_observation_prefix",
    localized_numerical_or_contact_evidence_failure="discard_whole_round_rebuild",
    unknown_or_contradictory_or_cap_failure="hard_stop",
    max_consecutive_empty_batches=3, max_consecutive_rebuilds=3,
    automatic_retry_same_round=False, changes_physics_or_scoring=False,
    enabled_by_default=False)
_PHYSICAL_REASONS = frozenset(("illegal_contact_exceeded_unchanged_legacy_limit",
    "blade_guard_exceeded_unchanged_immediate_hard_limit",
    "blade_guard_encounter_exposure_budget_exhausted",
    "blade_blade_core_intrusion_or_geometric_unknown"))
_UNTRUSTED_REASONS = frozenset(("blade_blade_sampled_encounter_history_unknown",
    "blade_blade_structural_evidence_unknown",
    "over_limit_weapon_manifold_has_no_positive_normal_response",
    "blade_blade_missing_positive_separating_normal_reaction"))
_NUMERICAL = frozenset(("nonfinite_native_state", "nonfinite_native_state_or_contact",
    "nonfinite_complete_native_state", "mujoco_warning"))
_CONTACT_FAILURES = frozenset(("unusable_first_contact_manifold",
    "unusable_first_contact_evidence_under_manifold_candidate"))
_PHYSICAL = frozenset(("excessive_proxy_penetration", "joint_left_hypothetical_range",
                      "governor_q_outside_physical_bounds"))


def _encoded(value):
    """Lossless JSON diagnostic encoding; never converts NaN into a valid zero."""
    if isinstance(value, np.ndarray):
        return _encoded(value.tolist())
    if isinstance(value, np.generic):
        return _encoded(value.item())
    if type(value) is float and not np.isfinite(value):
        return {"nonfinite_float": "nan" if np.isnan(value) else "+inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        if any(type(k) is not str for k in value):
            raise ValueError("Diagnostic dictionary keys must be strings")
        return {k:_encoded(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [_encoded(v) for v in value]
    return _plain(value)


def _decoded(value):
    if type(value) is dict:
        if set(value)=={"nonfinite_float"}:
            if value["nonfinite_float"] not in ("nan","+inf","-inf"):
                raise ValueError("Unknown nonfinite diagnostic token")
            return float(value["nonfinite_float"])
        return {k:_decoded(v) for k,v in value.items()}
    if type(value) is list:
        return [_decoded(v) for v in value]
    return value


class RoundIsolationProfile:
    def __init__(self, path=None):
        self.path=ROOT/PROFILE_SOURCE
        if path is not None and Path(path).resolve()!=self.path.resolve():
            raise ValueError("Only the frozen explicit isolation profile is supported")
        self.source=self.path.read_bytes()
        data=json.loads(self.source)
        if (type(data) is not dict or data!=_PROFILE
                or any(type(data[k]) is not int for k in
                       ("schema_version","max_consecutive_empty_batches","max_consecutive_rebuilds"))):
            raise ValueError("Isolation profile differs from its frozen contract")
        self._identity=dict(source=PROFILE_SOURCE,sha256=hashlib.sha256(self.source).hexdigest(),data=data)

    def validate_source(self):
        if self.path.read_bytes()!=self.source:
            raise ValueError("Isolation profile changed")
        return self

    def identity(self):
        self.validate_source()
        return copy.deepcopy(self._identity)

    def limits(self):
        return {k:_PROFILE[k] for k in ("max_consecutive_empty_batches","max_consecutive_rebuilds")}


def load_round_isolation_profile(path=None):
    return RoundIsolationProfile(path)


def _geom(model, gid):
    g=model.geom(gid); body=int(g.bodyid[0])
    return dict(id=int(gid),name=g.name,body_id=body,body_name=model.body(body).name,
        type=int(g.type[0]),contype=int(g.contype[0]),conaffinity=int(g.conaffinity[0]),
        margin_m=float(g.margin[0]),gap_m=float(g.gap[0]))


def _binding(model, caps):
    catalog=component_catalog(model)  # Unknown collidable model components fail here.
    return _plain(dict(dimensions={k:int(getattr(model,k)) for k in ("nq","nv","nu","na","nbody")},
        geoms=[dict(_geom(model,gid),owner=value[0],role=value[1]) for gid,value in sorted(catalog.items())],
        joints=[dict(name=model.joint(j).name,qpos_adr=int(model.jnt_qposadr[j]),
            range=model.jnt_range[j],limited=bool(model.jnt_limited[j])) for j in range(model.njnt)],
        actuator_caps=np.asarray(caps),timestep_s=float(model.opt.timestep)))


def _full_model_hash(model):
    digest=hashlib.sha256(model.names)
    # Compiled model arrays, including ranges, forces, collision filters,
    # damping and body inertias. Data arrays are deliberately not part of it.
    for name in sorted(dir(model)):
        if name.startswith("_"):
            continue
        value=getattr(model,name)
        if isinstance(value,np.ndarray):
            digest.update(str((name,value.dtype.str,value.shape)).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
    for name in ("timestep","integrator","solver","iterations","tolerance","disableflags","enableflags",
                 "gravity","wind","magnetic","density","viscosity"):
        digest.update(str((name,np.asarray(getattr(model.opt,name)).tolist())).encode())
    return digest.hexdigest()


def capture_isolation_evidence(physics, raw):
    m,d=physics.scene.model,physics.scene.data
    contacts=[]
    for i in range(int(d.ncon)):
        c=d.contact[i]; force=np.zeros(6)
        mujoco.mj_contactForce(m,d,i,force)
        contacts.append(dict(index=i,geoms=[_geom(m,int(c.geom1)),_geom(m,int(c.geom2))],
            distance_m=float(c.dist),position=c.pos.copy(),frame=c.frame.copy(),force=force,
            exclude=int(c.exclude),dim=int(c.dim),efc_address=int(c.efc_address)))
    return _encoded(dict(dimensions={k:int(getattr(m if k not in ("ncon","nefc") else d,k))
            for k in ("nq","nv","nu","na","nbody","ncon","nefc")},
        native_tick=int(physics.tick),native_time_s=float(d.time),timestep_s=float(m.opt.timestep),
        competitive_origin_tick=int(physics.timed_match.origin_tick),
        state={**{k:np.asarray(getattr(d,k)).copy() for k in _STATE_SHAPES},"xfrc_applied":d.xfrc_applied.copy()},
        warning_counts=d.warning.number.copy(),warning_lastinfo=d.warning.lastinfo.copy(),
        contacts=contacts,constraints=dict(type=d.efc_type[:d.nefc].copy(),
            id=d.efc_id[:d.nefc].copy(),force=d.efc_force[:d.nefc].copy()),
        original_result=raw))


def _array(value, shape, name):
    array=np.asarray(_decoded(value))
    if array.shape!=shape or array.dtype.kind not in "fiu":
        raise ValueError("Malformed complete native field: "+name)
    return array


def _faults(raw):
    if (type(raw) is not dict or raw.get("terminal") is not True
            or raw.get("valid_for_learning") is not False
            or raw.get("winner") is not None or raw.get("match_winner") is not None):
        raise ValueError("Complete original unscored stop required")
    if raw.get("status")=="safety_aborted":
        if raw.get("safety_causal_attribution_available") is not False:
            raise ValueError("An attributed terminal may not become an isolation stop")
        faults=raw.get("original_faults")
    elif raw.get("status")=="invalid" and raw.get("invalid") is True:
        faults=raw.get("fault")
        if faults==["unrecognized_or_hard_native_fault"]:
            details=raw.get("fault_details")
            if type(details) is not dict or details.get("reason")!="unrecognized_or_hard_native_fault":
                raise ValueError("Unconfirmed wrapped native fault")
            faults=details.get("original_faults")
    else:
        raise ValueError("Only a stopped invalid/unattributed physical round is eligible")
    if not isinstance(faults,list) or not faults or any(type(f) is not str for f in faults):
        raise ValueError("Concrete original native faults required")
    for fault in faults:
        if fault in _PHYSICAL|_NUMERICAL|_CONTACT_FAILURES:
            continue
        if fault.startswith("unidentified_joint_limit_assistance:"):
            names=fault.split(":",1)[1].split(",")
            if names!=sorted(set(names)) or any(re.fullmatch(r"a[12]_J[0-6]",n) is None for n in names):
                raise ValueError("Malformed joint-limit attribution")
            continue
        if fault.startswith("actual_confirmed_joint_limit_exceeded:") and fault.split(":",1)[1] in SLOTS:
            continue
        raise ValueError("Unknown fault or actuator cap failure remains hard: "+fault)
    return faults


def _validate(evidence, identity):
    if type(evidence) is not dict or set(evidence)!={"dimensions","native_tick","native_time_s",
            "timestep_s","competitive_origin_tick","state","warning_counts","warning_lastinfo","contacts","constraints","original_result"}:
        raise ValueError("Complete isolation native evidence schema required")
    _plain(evidence)  # Only explicit nonfinite tokens, never bare NaN in a record.
    binding=identity["model_binding"]
    dims=evidence["dimensions"]
    if (type(dims) is not dict or set(dims)!=set(binding["dimensions"])|{"ncon","nefc"}
            or any(type(v) is not int or v<0 for v in dims.values())
            or any(dims[k]!=v for k,v in binding["dimensions"].items())
            or (dims["nq"],dims["nv"],dims["nu"])!=(14,14,14)):
        raise ValueError("Native dimensions contradict the bound model")
    tick=evidence["native_tick"]; t=evidence["native_time_s"]
    if (type(tick) is not int or tick<1 or type(t) not in (int,float) or not np.isfinite(t)
            or evidence["timestep_s"]!=.001 or binding["timestep_s"]!=.001 or abs(t-tick*.001)>1e-9):
        raise ValueError("Noncontiguous or unknown native clock remains hard")
    origin=evidence["competitive_origin_tick"]
    if type(origin) is not int or not 0<=origin<=tick:
        raise ValueError("Exact competitive clock origin required")
    raw=evidence["original_result"]; faults=_faults(raw)
    if raw.get("tick")!=tick or type(raw.get("time_s")) not in (int,float) or abs(raw["time_s"]-tick*.001)>1e-9:
        raise ValueError("Original/native stopping clock contradicts")
    state=evidence["state"]
    if type(state) is not dict or set(state)!=set(_STATE_SHAPES)|{"xfrc_applied"}:
        raise ValueError("Complete dynamic state required")
    arrays={k:_array(state[k],(dims[v],),k) for k,v in _STATE_SHAPES.items()}
    arrays["xfrc_applied"]=_array(state["xfrc_applied"],(dims["nbody"],6),"xfrc_applied")
    finite=all(np.isfinite(a).all() for a in arrays.values())
    caps=_array(binding["actuator_caps"],(14,),"model caps")
    forces=arrays["actuator_force"]
    if not np.isfinite(caps).all() or np.any(caps<=0) or np.any(np.abs(forces[np.isfinite(forces)])>caps[np.isfinite(forces)]+1e-6):
        raise ValueError("Actual actuator cap failure remains hard")
    counts=evidence["warning_counts"]; last=evidence["warning_lastinfo"]
    if (not isinstance(counts,list) or not counts or len(counts)!=len(last)
            or any(type(v) is not int or v<0 for v in counts)
            or any(type(v) is not int for v in last)):
        raise ValueError("Complete native warning counters required")
    warned=any(counts)
    catalog={g["id"]:g for g in binding["geoms"]}
    contacts=evidence["contacts"]
    if not isinstance(contacts,list) or len(contacts)!=dims["ncon"]:
        raise ValueError("Complete native contact manifold required")
    contact_finite=True; max_depth=0.; categories=set()
    illegal_depth=blade_depth=guard_depth=legal_force=0.
    for i,row in enumerate(contacts):
        if (type(row) is not dict or set(row)!={"index","geoms","distance_m","position","frame","force","exclude","dim","efc_address"}
                or row["index"]!=i or type(row["exclude"]) is not int or type(row["dim"]) is not int
                or type(row["efc_address"]) is not int or not isinstance(row["geoms"],list) or len(row["geoms"])!=2):
            raise ValueError("Malformed native contact record")
        roles=[]
        for g in row["geoms"]:
            if type(g) is not dict or g.get("id") not in catalog:
                raise ValueError("Unknown native physical geometry remains hard")
            bound=catalog[g["id"]]
            if g!={k:v for k,v in bound.items() if k not in ("owner","role")}:
                raise ValueError("Contact geometry contradicts source-bound model")
            roles.append((bound["owner"],bound["role"]))
        if row["geoms"][0]["id"]==row["geoms"][1]["id"]:
            raise ValueError("A contact cannot reference the same geometry twice")
        a,b=row["geoms"]
        if not ((a["contype"]&b["conaffinity"]) or (b["contype"]&a["conaffinity"])):
            raise ValueError("Disabled geometry cannot support native isolation evidence")
        distance=_array(row["distance_m"],(),"distance")
        pos=_array(row["position"],(3,),"position")
        frame=_array(row["frame"],(9,),"frame")
        force=_array(row["force"],(6,),"force")
        current=all(np.isfinite(a).all() for a in (distance,pos,frame,force))
        contact_finite &= current
        if current:
            if abs(np.linalg.norm(frame[:3])-1.)>1e-6:
                raise ValueError("Contradictory native contact normal")
            max_depth=max(max_depth,max(0.,-float(distance)))
            owners={owner for owner,_ in roles};parts={role for _,role in roles}
            depth=max(0.,-float(distance))
            if owners==set(SLOTS) and parts=={"blade"}:
                blade_depth=max(blade_depth,depth);legal_force+=max(0.,float(force[0]))
            elif owners==set(SLOTS) and parts=={"blade","guard"}:
                guard_depth=max(guard_depth,depth);legal_force+=max(0.,float(force[0]))
            else:
                illegal_depth=max(illegal_depth,depth)
        categories.add("/".join(owner+":"+role for owner,role in sorted(roles)))
    con=evidence["constraints"]
    if type(con) is not dict or set(con)!={"type","id","force"}:
        raise ValueError("Complete native constraints required")
    types=_array(con["type"],(dims["nefc"],),"constraint type")
    ids=_array(con["id"],(dims["nefc"],),"constraint id")
    constraint_force=_array(con["force"],(dims["nefc"],),"constraint force")
    if ((dims["nefc"] and (types.dtype.kind not in "iu" or ids.dtype.kind not in "iu"))
            or np.any(types<0) or np.any(types>int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)) or np.any(ids<0)):
        raise ValueError("Unknown native constraint identity")
    finite &= bool(np.isfinite(constraint_force).all())
    joint_names={r["name"] for r in binding["joints"]}
    if joint_names!={s+"_J"+str(j) for s in SLOTS for j in range(7)}:
        raise ValueError("Bound joint model incomplete")
    range_violations=[]; actual_range_violations=[]
    for row in binding["joints"]:
        q=arrays["qpos"][row["qpos_adr"]]
        if np.isfinite(q) and min(q-row["range"][0],row["range"][1]-q)<-.005:
            range_violations.append(row["name"])
        if np.isfinite(q) and min(q-row["range"][0],row["range"][1]-q)<-1e-6:
            actual_range_violations.append(row["name"])
    joint_constraint=types==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    if np.any(ids[joint_constraint]>=14):
        raise ValueError("Unknown constrained joint")
    limit_force=bool(np.any(np.abs(constraint_force[joint_constraint])>identity["limit_force_ceiling_nm"]))
    diag=raw.get("fault_diagnostics")
    if raw.get("status")=="invalid":
        if type(diag) is not dict or diag.get("native_tick")!=tick:
            raise ValueError("Original native diagnostic is missing or contradictory")
        expected={k:bool(np.isfinite(arrays[k]).all()) for k in ("qpos","qvel","qacc","ctrl","actuator_force")}
        if diag.get("native_state_finite")!=expected or diag.get("native_time_finite") is not True or abs(diag.get("native_time_s",float("inf"))-t)>1e-9:
            raise ValueError("Original/native state evidence contradicts")
        if contact_finite:
            deepest=min(contacts,key=lambda row:row["distance_m"],default=None)
            expected_deepest=None
            if deepest is not None:
                gs=deepest["geoms"]; parts=[catalog[g["id"]] for g in gs]
                roles={g["role"] for g in parts};owners={g["owner"] for g in parts}
                category=("illegal_floor_contact" if "floor" in roles else
                    "illegal_self_contact" if len(owners)==1 else
                    "cross_blade_blade" if roles=={"blade"} else
                    "cross_blade_guard" if roles=={"blade","guard"} else
                    "illegal_cross_robot_nonblade_contact")
                expected_deepest=dict(geom_ids=[g["id"] for g in gs],geoms=[g["name"] for g in gs],
                    category=category,distance_m=deepest["distance_m"])
            if diag.get("deepest_contact")!=expected_deepest or diag.get("maximum_contact_penetration_m")!=max_depth:
                raise ValueError("Original deepest contact contradicts complete native manifold")
    localized_numerical=bool(set(faults)&_NUMERICAL)
    localized_contact=bool(set(faults)&_CONTACT_FAILURES)
    prior_validity=raw.get("interaction_validity")
    if isinstance(prior_validity,dict):
        history=prior_validity.get("sampled_history")
        if isinstance(history,dict) and history.get("encounter_reasons"):
            if (not isinstance(history["encounter_reasons"],list)
                    or any(type(reason) is not str for reason in history["encounter_reasons"])):
                raise ValueError("Malformed prior native contact history")
            # A finite current frame cannot restore an already unknown episode.
            localized_contact=True
    if set(faults)&_CONTACT_FAILURES:
        details=raw.get("fault_details")
        if (not contacts or type(details) is not dict or details.get("reason") not in _CONTACT_FAILURES
                or details.get("physics_tick")!=tick):
            raise ValueError("Contact failure lacks a localized current native episode")
        pair=details.get("geom_pair")
        if pair is not None and (not isinstance(pair,list) or len(pair)!=2
                or any(type(g) is not int or g not in catalog for g in pair)):
            raise ValueError("Contact evidence failure refers to unknown geometry")
    if "mujoco_warning" in faults and not warned:
        raise ValueError("Claimed warning absent from native evidence")
    if set(faults)&(_NUMERICAL-{"mujoco_warning"}) and finite and contact_finite:
        raise ValueError("Claimed nonfinite fault absent from native evidence")
    if (not finite or not contact_finite or warned) and not localized_numerical:
        raise ValueError("Numerical evidence disagrees with original fault classification")
    reasons=[]
    if "excessive_proxy_penetration" in faults:
        validity=raw.get("interaction_validity")
        if (type(validity) is not dict or validity.get("version")!="sampled_blade_solid_validity_candidate_v2"
                or validity.get("native_tick")!=tick or abs(validity.get("native_time_s",float("inf"))-t)>1e-9
                or not isinstance(validity.get("reasons"),list) or not validity["reasons"]):
            raise ValueError("Complete source-bound sampled-validity evidence required")
        reasons=validity["reasons"]
        if any(r not in _PHYSICAL_REASONS|_UNTRUSTED_REASONS for r in reasons):
            raise ValueError("Unknown contact-validity reason remains hard")
        if max_depth<=.005:
            raise ValueError("Claimed penetration has no native over-limit contact")
        if (validity.get("initialization_snapshot") is not False or validity.get("native_finite") is not True
                or validity.get("physical_engine_warning") is not False):
            raise ValueError("Penetration prefix needs an established finite warning-free contact frame")
        for key,observed in (("illegal_penetration_m",illegal_depth),("blade_blade_penetration_m",blade_depth),
                ("blade_guard_penetration_m",guard_depth),("positive_legal_normal_force_sum_n",legal_force)):
            value=validity.get(key)
            if type(value) not in (int,float) or not np.isfinite(value) or abs(value-observed)>1e-12:
                raise ValueError("Original validity statistic contradicts native manifold: "+key)
        deepest=min(contacts,key=lambda row:row["distance_m"])
        kinds=[catalog[g["id"]] for g in deepest["geoms"]]
        parts={g["role"] for g in kinds};owners={g["owner"] for g in kinds}
        category=("illegal_floor_contact" if "floor" in parts else "illegal_self_contact" if len(owners)==1
            else "cross_blade_blade" if parts=={"blade"} else "cross_blade_guard" if parts=={"blade","guard"}
            else "illegal_cross_robot_nonblade_contact")
        expected_deepest=dict(geoms=[g["name"] for g in deepest["geoms"]],category=category,
            distance_m=deepest["distance_m"],normal_force_n=deepest["force"][0])
        if validity.get("deepest_contact")!=expected_deepest:
            raise ValueError("Original validity deepest contact contradicts native manifold")
        guard_ticks=validity.get("encounter_guard_over_legacy_ticks")
        if type(guard_ticks) is not int or guard_ticks<0:
            raise ValueError("Exact guard exposure count required")
        predicates={"illegal_contact_exceeded_unchanged_legacy_limit":illegal_depth>.005,
            "blade_guard_exceeded_unchanged_immediate_hard_limit":guard_depth>.006,
            "blade_guard_encounter_exposure_budget_exhausted":guard_ticks>10,
            "over_limit_weapon_manifold_has_no_positive_normal_response":guard_depth>.005 and legal_force<=0.}
        for reason,observed in predicates.items():
            if (reason in reasons)!=observed:
                raise ValueError("Original contact reason contradicts its native predicate: "+reason)
        localized_contact |= bool(set(reasons)&_UNTRUSTED_REASONS)
        blade_reasons={"blade_blade_core_intrusion_or_geometric_unknown",
            "blade_blade_sampled_encounter_history_unknown","blade_blade_structural_evidence_unknown",
            "blade_blade_missing_positive_separating_normal_reaction"}
        if set(reasons)&blade_reasons and blade_depth<=.005:
            raise ValueError("Blade structural reason has no over-limit blade contact")
        if blade_depth>.005:
            history=validity.get("sampled_history",{}).get("encounter_reasons")
            if not isinstance(history,list) or any(type(value) is not str for value in history):
                raise ValueError("Complete blade contact history disposition required")
            if ("blade_blade_sampled_encounter_history_unknown" in reasons)!=bool(history):
                raise ValueError("Claimed unknown blade history contradicts recorded history")
            structural=validity.get("structural_evidence")
            source_error=isinstance(structural,dict) and bool(structural.get("evidence_error"))
            if ("blade_blade_structural_evidence_unknown" in reasons)!=source_error:
                raise ValueError("Unknown blade structural evidence requires its source error")
            if not source_error:
                core=structural.get("core_intrusion") if isinstance(structural,dict) else None
                unknown=not isinstance(core,dict) or set(core)!=set(SLOTS) or any(type(v) is not bool for v in core.values())
                core_reason=unknown or any(core.values())
                if ("blade_blade_core_intrusion_or_geometric_unknown" in reasons)!=core_reason:
                    raise ValueError("Core intrusion reason contradicts structural states")
                reaction=structural.get("normal_reaction") if isinstance(structural,dict) else None
                missing_reaction=not isinstance(reaction,dict) or reaction.get("positive_separating_reaction") is not True
                if ("blade_blade_missing_positive_separating_normal_reaction" in reasons)!=missing_reaction:
                    raise ValueError("Missing-reaction reason contradicts response evidence")
                localized_contact |= unknown or missing_reaction
        if "blade_blade_core_intrusion_or_geometric_unknown" in reasons:
            structural=validity.get("structural_evidence")
            core=structural.get("core_intrusion") if isinstance(structural,dict) else None
            unknown=not isinstance(core,dict) or set(core)!=set(SLOTS) or any(type(v) is not bool for v in core.values())
            if not unknown and not any(core.values()):
                raise ValueError("Claimed core intrusion contradicts both false native states")
            localized_contact |= unknown
        if "blade_blade_missing_positive_separating_normal_reaction" in reasons:
            structural=validity.get("structural_evidence")
            reaction=structural.get("normal_reaction") if isinstance(structural,dict) else None
            if isinstance(reaction,dict) and reaction.get("positive_separating_reaction") is True:
                raise ValueError("Claimed missing reaction contradicts positive native reaction")
    if "joint_left_hypothetical_range" in faults and not range_violations:
        raise ValueError("Claimed joint range fault has no native range violation")
    for fault in faults:
        if fault.startswith("unidentified_joint_limit_assistance:"):
            indices=set(ids[joint_constraint & (np.abs(constraint_force)>identity["limit_force_ceiling_nm"])].tolist())
            observed={binding["joints"][j]["name"] for j in indices}
            if set(fault.split(":",1)[1].split(","))!=observed or not limit_force:
                raise ValueError("Claimed joint-limit force/joints are absent")
        if fault.startswith("actual_confirmed_joint_limit_exceeded:"):
            if not any(name.startswith(fault.split(":",1)[1]+"_") for name in actual_range_violations):
                raise ValueError("Claimed actual joint violation is absent")
        if fault=="governor_q_outside_physical_bounds" and not actual_range_violations:
            raise ValueError("Claimed governor physical violation is absent")
    if not localized_numerical and not localized_contact and not any(
            f in _PHYSICAL or f.startswith(("unidentified_joint_limit_assistance:","actual_confirmed_joint_limit_exceeded:")) for f in faults):
        raise ValueError("No source-confirmed physical stop")
    disposition="discard_episode" if localized_numerical or localized_contact else "keep_prefix"
    return dict(disposition=disposition, reason=("localized_numerical_or_contact_evidence_failure"
        if disposition=="discard_episode" else "finite_known_physical_safety_stop"),
        original_faults=faults, contact_categories=sorted(categories),
        range_violation_joints=range_violations, maximum_native_penetration_m=max_depth,
        whole_round_discarded=disposition=="discard_episode", requires_environment_rebuild=disposition=="discard_episode")


def classify_isolation(evidence, identity):
    try:
        classification=_validate(evidence,identity)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError,RecursionError) as exc:
        return dict(disposition="hard_stop",reason=str(exc))
    return classification


def validate_isolation_record(record):
    if type(record) is not dict or set(record)!={"schema_version","version","policy_identity","evidence","evidence_sha256","classification","disposition"}:
        raise ValueError("Complete round-isolation record required")
    identity=record["policy_identity"]
    if (record["schema_version"]!=1 or type(record["schema_version"]) is not int or record["version"]!=VERSION
            or type(identity) is not dict or set(identity)!={"version","profile","implementation_sha256","model_sha256","complete_model_sha256","model_binding","model_binding_sha256","limit_force_ceiling_nm"}
            or identity["version"]!=VERSION or type(identity["profile"]) is not dict
            or identity["profile"].get("source")!=PROFILE_SOURCE
            or identity["profile"].get("data")!=_PROFILE
            or type(identity["profile"]["data"].get("schema_version")) is not int
            or set(identity["implementation_sha256"])!=set(_SOURCES)
            or any(re.fullmatch(r"[0-9a-f]{64}",str(v)) is None for v in identity["implementation_sha256"].values())
            or any(re.fullmatch(r"[0-9a-f]{64}",str(identity[k])) is None for k in ("model_sha256","complete_model_sha256"))
            or re.fullmatch(r"[0-9a-f]{64}",str(identity["profile"].get("sha256"))) is None
            or type(identity["limit_force_ceiling_nm"]) not in (int,float)
            or not np.isfinite(identity["limit_force_ceiling_nm"]) or identity["limit_force_ceiling_nm"]<=0):
        raise ValueError("Complete isolation source/model identity required")
    if identity["model_binding_sha256"]!=_digest(identity["model_binding"]):
        raise ValueError("Model metadata binding checksum differs")
    if record["evidence_sha256"]!=_digest(record["evidence"]):
        raise ValueError("Isolation evidence checksum differs")
    result=classify_isolation(record["evidence"],identity)
    if result.get("disposition")=="hard_stop" or result!=record["classification"] or record["disposition"]!=result["disposition"]:
        raise ValueError("Isolation classification rejected: "+result["reason"])
    return copy.deepcopy(record)


def validate_isolation_info(info, guard=None):
    if type(info) is not dict or info.get("terminal") is not True or info.get("valid_for_learning") is not False:
        raise ValueError("Explicit stopped non-learning result required")
    record=validate_isolation_record(info.get("round_isolation"))
    expected=record["disposition"]
    allowed=(PREFIX_STATUS,"safety_aborted") if expected=="keep_prefix" else ("invalid",DISCARD_STATUS)
    if info.get("status") not in allowed or info.get("winner") is not None or info.get("match_winner") is not None:
        raise ValueError("Isolation result contradicts its verified disposition")
    evidence=record["evidence"]
    if info.get("tick")!=evidence["native_tick"] or abs(float(info.get("time_s",float("inf")))-evidence["native_tick"]*.001)>1e-9:
        raise ValueError("Isolation shifted the stopping clock")
    if expected=="keep_prefix":
        if (info.get("invalid") is not False or info.get("prefix_boundary")!="previous_control_observation"
                or info.get("discard_current_control_step") is not True or info.get("bootstrap_from_cutoff") is not False):
            raise ValueError("Trusted previous-observation prefix contract required")
    elif info.get("requires_environment_rebuild") is not True:
        raise ValueError("Discarded numerical/evidence round requires fresh environment")
    if guard is not None:
        guard.validate_source()
        if record["policy_identity"]!=guard.identity():
            raise ValueError("Isolation record belongs to another source/model")
    return record


def finalize_isolation_result(result, guard):
    """Apply discard status only outside graph/mixed wrappers that re-observe."""
    obs,rewards,done,info=result
    if not isinstance(info,dict) or "round_isolation" not in info:
        return result
    record=validate_isolation_info(info,guard)
    if record["disposition"]=="discard_episode":
        if obs is not None or done is not True or rewards!={s:0. for s in SLOTS}:
            raise ValueError("Discard must not expose an invalid observation or reward")
        info=dict(info,status=DISCARD_STATUS,invalid=False)
        validate_isolation_info(info,guard)
        return None,rewards,done,info
    return result


class RoundIsolation:
    def __init__(self, physics, profile):
        if getattr(physics,"sword_arm_safety_policy",None) is not None or getattr(physics,"round_isolation_policy",None) is not None:
            raise ValueError("Do not stack fault guards")
        if _native_clock(physics)!=(0,0.):
            raise ValueError("Install isolation only before native reset")
        self.physics=physics;self.profile=profile
        self.model=physics.scene.model;self.data=physics.scene.data
        self._sources={name:(ROOT/name).read_bytes() for name in _SOURCES}
        self._complete_hash=_full_model_hash(self.model)
        self._binding=_binding(self.model,physics.caps)
        self._identity=dict(version=VERSION,profile=profile.identity(),
            implementation_sha256={name:hashlib.sha256(raw).hexdigest() for name,raw in self._sources.items()},
            model_sha256=_model_hash(self.model),complete_model_sha256=self._complete_hash,
            model_binding=self._binding,model_binding_sha256=_digest(self._binding),
            limit_force_ceiling_nm=float(physics.rt["hypothetical_limit_force_ceiling_nm"]))
        if physics.rt["penetration_limit_m"]!=.005:
            raise ValueError("Original native safety thresholds required")
        self._invalid=physics._invalid;self._step=physics.step
        self.validate_source()
        physics.sword_arm_safety_policy=physics.round_isolation_policy=self
        physics._invalid=self.invalid;physics.step=self.step

    def validate_source(self):
        if self.physics.scene.model is not self.model or self.physics.scene.data is not self.data:
            raise ValueError("Isolation model/data object changed")
        _native_clock(self.physics);self.profile.validate_source()
        if any((ROOT/name).read_bytes()!=raw for name,raw in self._sources.items()):
            raise ValueError("Isolation implementation source changed")
        if _full_model_hash(self.model)!=self._complete_hash or _binding(self.model,self.physics.caps)!=self._binding:
            raise ValueError("Isolation physical model/caps changed")
        if (self.physics.rt["penetration_limit_m"]!=.005 or
                self.physics.rt["hypothetical_limit_force_ceiling_nm"]!=self._identity["limit_force_ceiling_nm"]):
            raise ValueError("Isolation native safety thresholds changed")
        return self

    def identity(self):
        self.validate_source();return copy.deepcopy(self._identity)

    def limits(self):
        return self.profile.limits()

    def _contain(self, original):
        # Fail closed: exceptions/unknown evidence never produce an isolation record.
        try:
            self.validate_source()
            if not isinstance(original,tuple) or len(original)!=4 or original[2] is not True:
                return original
            evidence=capture_isolation_evidence(self.physics,copy.deepcopy(original[3]))
            identity=self.identity();classification=classify_isolation(evidence,identity)
            if classification["disposition"]=="hard_stop":
                return original
            record=dict(schema_version=1,version=VERSION,policy_identity=identity,
                evidence=evidence,evidence_sha256=_digest(evidence),classification=classification,
                disposition=classification["disposition"])
            validate_isolation_record(record)
            info=copy.deepcopy(original[3])
            info.update(round_isolation=record,winner=None,match_winner=None,terminal=True,
                valid_for_learning=False,requires_environment_rebuild=classification["requires_environment_rebuild"],
                match_time_s=(evidence["native_tick"]-evidence["competitive_origin_tick"])*.001)
            if classification["disposition"]=="discard_episode":
                info=_encoded(info)
                info.update(status="invalid",invalid=True)
                return None,{s:0. for s in SLOTS},True,info
            before=_digest(evidence["state"])
            obs={s:self.physics.observe(s) for s in SLOTS};_plain(obs)
            if before!=_digest(_encoded({**{k:np.asarray(getattr(self.data,k)).copy() for k in _STATE_SHAPES},"xfrc_applied":self.data.xfrc_applied.copy()})):
                raise ValueError("Observation mutated native state")
            info.update(status=PREFIX_STATUS,invalid=False,prefix_boundary="previous_control_observation",
                discard_current_control_step=True,bootstrap_from_cutoff=False)
            validate_isolation_info(info,self)
            return obs,{s:0. for s in SLOTS},True,info
        except (ValueError,TypeError,KeyError,IndexError,OverflowError,OSError,AttributeError,RecursionError):
            return original

    def invalid(self,faults,info,*,details=None):
        return self._contain(self._invalid(faults,info,details=details))

    def step(self,actions):
        result=self._step(actions)
        if (isinstance(result,tuple) and len(result)==4 and isinstance(result[3],dict)
                and result[3].get("status")=="safety_aborted" and result[3].get("original_faults")):
            return self._contain(result)
        return result


def install_round_isolation(physics,profile=None):
    if not isinstance(profile,RoundIsolationProfile):
        profile=load_round_isolation_profile(profile)
    return RoundIsolation(physics,profile)
