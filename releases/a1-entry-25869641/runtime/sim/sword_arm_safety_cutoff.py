"""Opt-in classification of identified finite contact stops, never continuation.

The 5 mm native cutoff is unchanged.  The returned observation is diagnostic:
the whole interrupted control step, including its reward and observation, must
be excluded.  Only the previous independently accepted control observation may
be a learning boundary.  This module installs no default factory or collector.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import mujoco
import numpy as np


VERSION = "sword_arm_depth_safety_cutoff_candidate_v1"
CONTACT_VERSION = "sword_contact_depth_safety_cutoff_candidate_v2"
STATUS = "sword_arm_safety_cutoff"
SLOTS = ("a1", "a2")
LIMIT_M = .005
ROOT = Path(__file__).resolve().parents[1]
_SOURCES = ("sim/sword_arm_safety_cutoff.py", "sim/a2_env.py",
    "sim/duel_scene.py", "sim/weapon_contact_validity.py",
    "sim/sampled_weapon_validity_candidate.py")
_CONTACT_SOURCES = _SOURCES + ("sim/assembly.py",)
CONTACT_PROFILE_SOURCE = "config/sword_contact_safety_cutoff_candidate_v2.json"
_ARM_CATEGORY = "cross_blade_arm_proxy_1_5"
_HANDLE_CATEGORY = "cross_blade_handle"
_ARM_BODY_SUFFIXES = {1: "front_side_plate", 2: "j2_base_plate", 3: "side_plate_1",
    4: "j5_baseplate", 5: "j5_driven_drum"}
_CONTACT_PROFILE = dict(schema_version=1,
    name="sword_contact_safety_cutoff_candidate_v2", version=CONTACT_VERSION,
    allowed_contact_categories=[_ARM_CATEGORY, _HANDLE_CATEGORY],
    native_penetration_limit_m=LIMIT_M)
_STATE_SHAPES = {"qpos": "nq", "qvel": "nv", "qacc": "nv", "ctrl": "nu",
    "act": "na", "act_dot": "na", "actuator_force": "nu",
    "qacc_warmstart": "nv", "qfrc_applied": "nv", "qfrc_bias": "nv",
    "qfrc_passive": "nv", "qfrc_actuator": "nv", "qfrc_constraint": "nv"}
_MODEL_ARRAYS = ("geom_type", "geom_bodyid", "geom_contype", "geom_conaffinity",
    "geom_size", "geom_pos", "geom_quat", "geom_margin", "geom_gap",
    "geom_condim", "geom_solref", "geom_solimp", "geom_friction",
    "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_range", "jnt_limited",
    "actuator_forcerange", "actuator_forcelimited")
_SPEC = dict(limit_m=LIMIT_M, native_timestep_s=.001,
    allowed_arm_proxy_indices=[1, 2, 3, 4, 5], excluded_base_proxy_index=0,
    excluded_hand_proxy_index=6, original_depth_fault="excessive_proxy_penetration",
    required_validity_version="sampled_blade_solid_validity_candidate_v2",
    required_reason="illegal_contact_exceeded_unchanged_legacy_limit",
    same_tick_stop=True, continue_after_cutoff=False,
    prefix_boundary="previous_control_observation", discard_current_control_step=True,
    cutoff_observation_for_learning=False, cutoff_reward_for_learning=False,
    bootstrap_from_cutoff=False, infer_responsibility=False,
    default_enabled=False, admitted_to_formal_comparison=False)
_CONTACT_SPEC = dict(_SPEC, allowed_contact_categories=[_ARM_CATEGORY, _HANDLE_CATEGORY],
    explicit_profile_required=True)


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        if any(type(k) is not str for k in value):
            raise ValueError("Diagnostic mapping keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and np.isfinite(value):
        return value
    raise ValueError("Nonfinite or unsupported cutoff evidence")


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class SwordContactSafetyProfile:
    """One frozen opt-in scope; no caller-provided category/threshold overrides."""

    def __init__(self, path=None):
        self._path = ROOT / CONTACT_PROFILE_SOURCE
        if path is not None and Path(path).resolve() != self._path.resolve():
            raise ValueError("Only the explicit frozen sword-contact profile is supported")
        self._source = self._path.read_bytes()
        data = json.loads(self._source)
        if (type(data) is not dict or type(data.get("schema_version")) is not int
                or data != _CONTACT_PROFILE):
            raise ValueError("Sword-contact profile differs from its frozen approved scope")
        self._identity = dict(source=CONTACT_PROFILE_SOURCE,
            sha256=hashlib.sha256(self._source).hexdigest(), data=copy.deepcopy(data))

    def validate_source(self):
        if self._path.read_bytes() != self._source:
            raise ValueError("Sword-contact profile changed after loading")
        return self

    def identity(self):
        self.validate_source()
        return copy.deepcopy(self._identity)


def load_sword_contact_profile(path=None):
    return SwordContactSafetyProfile(path)


def _validate_profile_identity(identity):
    if (type(identity) is not dict or set(identity) != {"source", "sha256", "data"}
            or identity["source"] != CONTACT_PROFILE_SOURCE
            or re.fullmatch(r"[0-9a-f]{64}", str(identity["sha256"])) is None
            or type(identity["data"]) is not dict
            or type(identity["data"].get("schema_version")) is not int
            or identity["data"] != _CONTACT_PROFILE):
        raise ValueError("Frozen source-bound sword-contact profile required")
    return (_ARM_CATEGORY, _HANDLE_CATEGORY)


def _finite_array(value, shape, name):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Complete finite native evidence required: " + name)
    return a


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid native integer: " + name)
    return value


def _original_faults(raw):
    if (type(raw) is not dict or raw.get("status") != "invalid"
            or raw.get("invalid") is not True or raw.get("terminal") is not True
            or raw.get("valid_for_learning") is not False
            or raw.get("winner") is not None or raw.get("match_winner") is not None):
        raise ValueError("Complete original invalid result required")
    faults = raw.get("fault")
    if faults == ["excessive_proxy_penetration"]:
        return faults
    details = raw.get("fault_details")
    if (faults == ["unrecognized_or_hard_native_fault"] and type(details) is dict
            and details.get("reason") == "unrecognized_or_hard_native_fault"
            and details.get("status") == "evidence_error"
            and details.get("original_faults") == ["excessive_proxy_penetration"]):
        return details["original_faults"]
    raise ValueError("Only the sole original depth fault is eligible")


def _geom_pair_category(a, b):
    arm = re.fullmatch(r"(a[12])_arm_proxy_([1-5])", a["name"])
    blade = re.fullmatch(r"(a[12])_shinai_blade_collision_(\d+)", b["name"])
    if arm and blade and arm[1] != blade[1]:
        return "sword_arm"
    for blade_geom, handle_geom in ((a, b), (b, a)):
        blade = re.fullmatch(r"(a[12])_shinai_blade_collision_(\d+)", blade_geom["name"])
        handle = re.fullmatch(r"(a[12])_shinai_handle_collision_([0-3])", handle_geom["name"])
        if blade and handle and blade[1] != handle[1]:
            return "sword_handle"
    arm = re.fullmatch(r"(a[12])_arm_proxy_([1-5])", b["name"])
    blade = re.fullmatch(r"(a[12])_shinai_blade_collision_(\d+)", a["name"])
    if arm and blade and arm[1] != blade[1]:
        return "sword_arm"
    blades = [re.fullmatch(r"(a[12])_shinai_blade_collision_(\d+)", g["name"]) for g in (a, b)]
    if all(blades) and blades[0][1] != blades[1][1]:
        return "cross_blade_blade"
    for blade_geom, guard_geom in ((a, b), (b, a)):
        blade = re.fullmatch(r"(a[12])_shinai_blade_collision_(\d+)", blade_geom["name"])
        guard = re.fullmatch(r"(a[12])_shinai_guard_collision", guard_geom["name"])
        if blade and guard and blade[1] != guard[1]:
            return "cross_blade_guard"
    return "other"


def _validate_scoped_pair(a, b, category, row, nefc):
    """Check physical component ownership as well as the semantic pair name.

    Geometry IDs/body metadata are captured directly from the bound model.
    A visual cylinder, hand/fixture, disabled pair, or wrong-body renamed geom
    is not eligible even when a name superficially resembles an allowed part.
    """
    blade, other = (a, b) if "_shinai_blade_collision_" in a["name"] else (b, a)
    blade_owner, other_owner = blade["name"][:2], other["name"][:2]
    if (blade_owner not in SLOTS or other_owner not in SLOTS or blade_owner == other_owner
            or blade["body_name"] != blade_owner + "_shinai"
            or blade["type"] != int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        raise ValueError("Allowed sword contact must use the opposite native shinai body")
    if category == "sword_arm":
        index = int(other["name"].rsplit("_", 1)[1])
        other_body_valid = other["body_name"] == other_owner + "_" + _ARM_BODY_SUFFIXES[index]
        other_type = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    elif category == "sword_handle":
        other_body_valid = other["body_name"] == other_owner + "_shinai"
        other_type = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    else:
        raise ValueError("Unapproved physical contact component category")
    if (not other_body_valid or other["type"] != other_type
            or row["exclude"] != 0 or row["dim"] != 3
            or not 0 <= row["efc_address"] < nefc
            or any(g["margin_m"] != 0. or g["gap_m"] != 0. for g in (a, b))
            or not ((a["contype"] & b["conaffinity"]) or (b["contype"] & a["conaffinity"]))):
        raise ValueError("Allowed sword contact is not original physical collision geometry")


def _validate_native(evidence, allowed_categories=(_ARM_CATEGORY,)):
    if type(evidence) is not dict or set(evidence) != {
            "dimensions", "native_tick", "native_time_s", "timestep_s", "state",
            "warning_counts", "warning_lastinfo", "contacts", "constraints",
            "joints", "actuator_caps", "runtime_limits", "original_invalid_info"}:
        raise ValueError("Complete cutoff evidence schema required")
    dims = evidence["dimensions"]
    if type(dims) is not dict or set(dims) != {"nq", "nv", "nu", "na", "nbody", "ncon", "nefc"}:
        raise ValueError("Complete native dimensions required")
    for name, value in dims.items():
        _integer(value, name)
    if (dims["nq"], dims["nv"], dims["nu"]) != (14, 14, 14):
        raise ValueError("Original two fixed seven-joint arms required")
    tick = _integer(evidence["native_tick"], "tick", 1)
    t = evidence["native_time_s"]
    if (type(t) not in (int, float) or not np.isfinite(t)
            or evidence["timestep_s"] != .001 or abs(t-tick*.001) > 1e-9):
        raise ValueError("Exact original native tick/time required")
    state = evidence["state"]
    if type(state) is not dict or set(state) != set(_STATE_SHAPES) | {"xfrc_applied"}:
        raise ValueError("All native dynamic state fields required")
    for name, dimension in _STATE_SHAPES.items():
        _finite_array(state[name], (dims[dimension],), name)
    _finite_array(state["xfrc_applied"], (dims["nbody"], 6), "xfrc_applied")
    counts = evidence["warning_counts"]
    if not isinstance(counts, list) or not counts or any(type(v) is not int or v != 0 for v in counts):
        raise ValueError("Any native warning remains outside this candidate")
    last = evidence["warning_lastinfo"]
    if not isinstance(last, list) or len(last) != len(counts) or any(type(v) is not int for v in last):
        raise ValueError("Complete warning diagnostics required")
    limits = evidence["runtime_limits"]
    if (type(limits) is not dict or set(limits) != {"penetration_limit_m", "limit_force_ceiling_nm",
            "range_slack_rad", "actuator_slack_nm"} or limits["penetration_limit_m"] != LIMIT_M
            or limits["range_slack_rad"] != .005 or limits["actuator_slack_nm"] != 1e-6
            or type(limits["limit_force_ceiling_nm"]) not in (int, float)
            or not np.isfinite(limits["limit_force_ceiling_nm"]) or limits["limit_force_ceiling_nm"] <= 0):
        raise ValueError("Unchanged original native safety limits required")
    caps = _finite_array(evidence["actuator_caps"], (dims["nu"],), "actuator_caps")
    if np.any(caps <= 0) or np.any(np.abs(np.asarray(state["actuator_force"])) > caps+1e-6):
        raise ValueError("A concurrent actuator cap fault cannot become a safety prefix")
    joints = evidence["joints"]
    if not isinstance(joints, list) or len(joints) != 14:
        raise ValueError("Complete original joint limits required")
    seen = set()
    seen_addresses = set()
    for row in joints:
        if type(row) is not dict or set(row) != {"name", "qpos_adr", "range", "limited"}:
            raise ValueError("Complete joint limit record required")
        if re.fullmatch(r"a[12]_J[0-6]", row["name"]) is None or row["name"] in seen or row["limited"] is not True:
            raise ValueError("Original named limited joints required")
        seen.add(row["name"])
        adr = _integer(row["qpos_adr"], "joint address")
        bounds = _finite_array(row["range"], (2,), "joint range")
        if adr >= dims["nq"] or adr in seen_addresses or bounds[0] >= bounds[1]:
            raise ValueError("Invalid original joint bounds")
        seen_addresses.add(adr)
        q = state["qpos"][adr]
        if min(q-bounds[0], bounds[1]-q) < -.005:
            raise ValueError("A concurrent joint range fault cannot become a safety prefix")
    constraints = evidence["constraints"]
    if type(constraints) is not dict or set(constraints) != {"type", "id", "force"}:
        raise ValueError("Complete native constraint evidence required")
    types = _finite_array(constraints["type"], (dims["nefc"],), "constraint type")
    ids = _finite_array(constraints["id"], (dims["nefc"],), "constraint id")
    forces = _finite_array(constraints["force"], (dims["nefc"],), "constraint force")
    if (types.dtype.kind not in "iu" or ids.dtype.kind not in "iu"
            or np.any(types < 0) or np.any(types > int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC))
            or np.any(ids < 0)):
        raise ValueError("Unknown native constraint identity")
    if np.any(np.abs(forces[types == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)]) > limits["limit_force_ceiling_nm"]):
        raise ValueError("Concurrent joint-limit assistance remains hard")
    raw = evidence["original_invalid_info"]
    _original_faults(raw)
    fault_diag = raw.get("fault_diagnostics")
    if (type(fault_diag) is not dict or fault_diag.get("native_tick") != tick
            or fault_diag.get("native_time_s") != t
            or fault_diag.get("native_time_finite") is not True
            or fault_diag.get("native_warning_diagnostics") != []
            or fault_diag.get("native_state_finite") != dict.fromkeys(
                ("qpos", "qvel", "qacc", "ctrl", "actuator_force"), True)):
        raise ValueError("Original invalid native diagnostic disagrees with current frame")
    diagnostics = raw.get("interaction_validity")
    if (type(diagnostics) is not dict or diagnostics.get("version") != _SPEC["required_validity_version"]
            or diagnostics.get("reasons") != [_SPEC["required_reason"]]
            or diagnostics.get("native_finite") is not True
            or diagnostics.get("physical_engine_warning") is not False
            or diagnostics.get("initialization_snapshot") is not False
            or diagnostics.get("native_tick") != tick
            or abs(diagnostics.get("native_time_s", float("inf"))-t) > 1e-12
            or raw.get("tick") != tick or abs(raw.get("time_s", float("inf"))-tick*.001) > 1e-9):
        raise ValueError("Exact sole sampled-validity depth rejection required")
    contacts = evidence["contacts"]
    if not isinstance(contacts, list) or len(contacts) != dims["ncon"] or not contacts:
        raise ValueError("Every native contact must be present")
    illegal_depth = blade_depth = guard_depth = legal_force = 0.
    rejected = []
    geom_ids = {}
    for index, row in enumerate(contacts):
        if type(row) is not dict or set(row) != {"index", "geoms", "distance_m", "position", "frame", "force", "exclude", "dim", "efc_address"}:
            raise ValueError("Complete native contact fields required")
        if (row["index"] != index or type(row["exclude"]) is not int
                or type(row["dim"]) is not int or type(row["efc_address"]) is not int):
            raise ValueError("Contiguous native contact evidence required")
        distance = row["distance_m"]
        if type(distance) not in (int, float) or not np.isfinite(distance):
            raise ValueError("Nonfinite contact distance")
        _finite_array(row["position"], (3,), "contact position")
        frame = _finite_array(row["frame"], (9,), "contact frame")
        if abs(np.linalg.norm(frame[:3])-1.) > 1e-6:
            raise ValueError("Nonunit contact normal")
        force = _finite_array(row["force"], (6,), "contact force")
        geoms = row["geoms"]
        if not isinstance(geoms, list) or len(geoms) != 2:
            raise ValueError("Both native contact geoms required")
        for geom in geoms:
            if type(geom) is not dict or set(geom) != {"id", "name", "body_id", "body_name", "type", "contype", "conaffinity", "margin_m", "gap_m"}:
                raise ValueError("Complete native geom identity required")
            for key in ("id", "body_id", "type", "contype", "conaffinity"):
                _integer(geom[key], "geom " + key)
            if type(geom["name"]) is not str or type(geom["body_name"]) is not str:
                raise ValueError("Native named geom/body required")
            for key in ("margin_m", "gap_m"):
                if type(geom[key]) not in (int, float) or not np.isfinite(geom[key]):
                    raise ValueError("Finite geom contact envelope required")
            previous = geom_ids.setdefault(geom["id"], geom)
            if previous != geom:
                raise ValueError("Inconsistent native geom identity")
        a, b = geoms
        if a["id"] == b["id"]:
            raise ValueError("A contact needs distinct geoms")
        category = _geom_pair_category(a, b)
        depth = max(0., -distance)
        if category in ("cross_blade_blade", "cross_blade_guard"):
            legal_force += max(0., force[0])
            if category == "cross_blade_blade": blade_depth = max(blade_depth, depth)
            else: guard_depth = max(guard_depth, depth)
        else:
            illegal_depth = max(illegal_depth, depth)
            if depth > LIMIT_M:
                scope = {"sword_arm": _ARM_CATEGORY, "sword_handle": _HANDLE_CATEGORY}.get(category)
                if scope not in allowed_categories:
                    raise ValueError("Another over-limit nonweapon pair is outside candidate scope")
                _validate_scoped_pair(a, b, category, row, dims["nefc"])
                rejected.append(index)
    if not rejected or illegal_depth <= LIMIT_M:
        raise ValueError("No over-limit cross-slot contact in the frozen allowed scope")
    deepest = min(contacts, key=lambda row: row["distance_m"])
    expected_deepest = dict(geom_ids=[g["id"] for g in deepest["geoms"]],
        geoms=[g["name"] for g in deepest["geoms"]], distance_m=deepest["distance_m"],
        category="illegal_cross_robot_nonblade_contact" if _geom_pair_category(*deepest["geoms"]) in ("sword_arm", "sword_handle", "other")
                 else _geom_pair_category(*deepest["geoms"]))
    if (fault_diag.get("deepest_contact") != expected_deepest
            or fault_diag.get("maximum_contact_penetration_m") != -deepest["distance_m"]):
        raise ValueError("Original deepest contact disagrees with complete native manifold")
    validity_deepest = {k: expected_deepest[k] for k in ("geoms", "category", "distance_m")}
    validity_deepest["normal_force_n"] = deepest["force"][0]
    if diagnostics.get("deepest_contact") != validity_deepest:
        raise ValueError("Original contact-validity force/geometry is not the captured native manifold")
    for key, measured in (("illegal_penetration_m", illegal_depth), ("blade_blade_penetration_m", blade_depth),
            ("blade_guard_penetration_m", guard_depth), ("positive_legal_normal_force_sum_n", legal_force)):
        value = diagnostics.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or abs(value-measured) > 1e-12:
            raise ValueError("Native contact list disagrees with original validity: " + key)
    # Keep the original legal-weapon allowance; do not invent a new 5 mm gate.
    if guard_depth > .006 or diagnostics.get("encounter_guard_over_legacy_ticks", 11) > 10:
        raise ValueError("Concurrent legal-guard validity violation")
    if guard_depth > .005 and legal_force <= 0.:
        raise ValueError("Concurrent unloaded legal-guard validity violation")
    if blade_depth > .005:
        structural = diagnostics.get("structural_evidence")
        if (type(structural) is not dict or structural.get("core_intrusion") != {"a1": False, "a2": False}
                or type(structural.get("normal_reaction")) is not dict
                or structural["normal_reaction"].get("positive_separating_reaction") is not True
                or diagnostics.get("sampled_history", {}).get("encounter_reasons") != []):
            raise ValueError("Existing legal-blade allowance evidence required")
    return rejected


def classify_sword_arm_cutoff(evidence):
    """Pure, fail-closed classification; never edits its input."""
    try:
        indices = _validate_native(evidence)
        _plain(evidence)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError, RecursionError) as exc:
        return dict(eligible=False, reason=str(exc), version=VERSION)
    return dict(eligible=True, reason="finite_sword_arm_depth_stop", version=VERSION,
        over_limit_contact_indices=indices, prefix_boundary="previous_control_observation")


def _classify_sword_contact_cutoff(evidence, profile_identity):
    try:
        categories = _validate_profile_identity(profile_identity)
        indices = _validate_native(evidence, categories)
        _plain(evidence)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError, RecursionError) as exc:
        return dict(eligible=False, reason=str(exc), version=CONTACT_VERSION)
    return dict(eligible=True, reason="finite_identified_sword_contact_depth_stop",
        version=CONTACT_VERSION, over_limit_contact_indices=indices,
        contact_categories=[{"sword_arm": _ARM_CATEGORY, "sword_handle": _HANDLE_CATEGORY}[
            _geom_pair_category(*evidence["contacts"][i]["geoms"])] for i in indices],
        prefix_boundary="previous_control_observation")


def classify_sword_contact_cutoff(evidence, profile=None):
    """Explicit v2 scope; the legacy classifier remains arms-only."""
    profile = load_sword_contact_profile() if profile is None else profile
    if not isinstance(profile, SwordContactSafetyProfile):
        raise ValueError("A loaded frozen sword-contact profile is required")
    return _classify_sword_contact_cutoff(evidence, profile.identity())


def _model_hash(model):
    digest = hashlib.sha256(model.names)
    for name in _MODEL_ARRAYS:
        a = np.asarray(getattr(model, name))
        digest.update(str((name, a.dtype.str, a.shape)).encode())
        digest.update(np.ascontiguousarray(a).tobytes())
    digest.update(str((float(model.opt.timestep), int(model.opt.integrator),
        int(model.opt.disableflags), int(model.opt.enableflags))).encode())
    return digest.hexdigest()


def _native_clock(physics):
    """Fresh constructors may not have assigned tick; never initialize it here."""
    time = float(physics.scene.data.time)
    missing = object()
    tick = getattr(physics, "tick", missing)
    if tick is missing:
        if time != 0.:
            raise ValueError("Missing native tick is allowed only before reset at time zero")
        tick = 0
    if (isinstance(tick, (bool, np.bool_)) or not isinstance(tick, (int, np.integer))
            or tick < 0 or not np.isfinite(time) or abs(time-int(tick)*.001) > 1e-9):
        raise ValueError("Exact finite native clock required for cutoff lifecycle")
    return int(tick), time


def capture_native_cutoff(physics, raw_info):
    """Read the already stopped native frame; no forward/step/reset calls."""
    m, d = physics.scene.model, physics.scene.data
    contacts = []
    for index in range(int(d.ncon)):
        c = d.contact[index]
        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, index, force)
        geoms = []
        for gid in (int(c.geom1), int(c.geom2)):
            g = m.geom(gid)
            geoms.append(dict(id=gid, name=g.name, body_id=int(g.bodyid[0]),
                body_name=m.body(int(g.bodyid[0])).name, type=int(g.type[0]),
                contype=int(g.contype[0]), conaffinity=int(g.conaffinity[0]),
                margin_m=float(g.margin[0]), gap_m=float(g.gap[0])))
        contacts.append(dict(index=index, geoms=geoms, distance_m=float(c.dist),
            position=c.pos.copy(), frame=c.frame.copy(), force=force,
            exclude=int(c.exclude), dim=int(c.dim), efc_address=int(c.efc_address)))
    joints = [dict(name=m.joint(j).name, qpos_adr=int(m.jnt_qposadr[j]),
        range=m.jnt_range[j].copy(), limited=bool(m.jnt_limited[j])) for j in range(m.njnt)]
    return _plain(dict(dimensions={k: int(getattr(m if k not in ("ncon", "nefc") else d, k))
            for k in ("nq", "nv", "nu", "na", "nbody", "ncon", "nefc")},
        native_tick=int(physics.tick), native_time_s=float(d.time), timestep_s=float(m.opt.timestep),
        state={**{k: np.asarray(getattr(d, k)).copy() for k in _STATE_SHAPES},
               "xfrc_applied": d.xfrc_applied.copy()},
        warning_counts=d.warning.number.copy(), warning_lastinfo=d.warning.lastinfo.copy(),
        contacts=contacts, constraints=dict(type=d.efc_type[:d.nefc].copy(),
            id=d.efc_id[:d.nefc].copy(), force=d.efc_force[:d.nefc].copy()),
        joints=joints, actuator_caps=np.asarray(physics.caps).copy(),
        runtime_limits=dict(penetration_limit_m=physics.rt["penetration_limit_m"],
            limit_force_ceiling_nm=physics.rt["hypothetical_limit_force_ceiling_nm"],
            range_slack_rad=.005, actuator_slack_nm=1e-6), original_invalid_info=raw_info))


def validate_cutoff_record(record):
    """Pure full-record validation; a status string alone is never sufficient."""
    if type(record) is not dict or set(record) != {"schema_version", "version", "policy_identity",
            "evidence", "evidence_sha256", "classification", "prefix_boundary",
            "discard_current_control_step", "bootstrap_from_cutoff"}:
        raise ValueError("Complete sword/arm cutoff record required")
    version = record["version"]
    if (record["schema_version"] != 1 or type(record["schema_version"]) is not int
            or version not in (VERSION, CONTACT_VERSION) or record["prefix_boundary"] != "previous_control_observation"
            or record["discard_current_control_step"] is not True or record["bootstrap_from_cutoff"] is not False):
        raise ValueError("Previous-control-observation cutoff contract required")
    identity = record["policy_identity"]
    extended = version == CONTACT_VERSION
    identity_keys = {"version", "specification", "implementation_sha256", "model_sha256"}
    if extended:
        identity_keys.add("profile")
    if (type(identity) is not dict or set(identity) != identity_keys
            or identity["version"] != version or identity["specification"] != (_CONTACT_SPEC if extended else _SPEC)
            or type(identity["implementation_sha256"]) is not dict
            or set(identity["implementation_sha256"]) != set(_CONTACT_SOURCES if extended else _SOURCES)
            or any(re.fullmatch(r"[0-9a-f]{64}", str(v)) is None for v in identity["implementation_sha256"].values())
            or re.fullmatch(r"[0-9a-f]{64}", str(identity["model_sha256"])) is None):
        raise ValueError("Source and model bound cutoff identity required")
    if record["evidence_sha256"] != _digest(record["evidence"]):
        raise ValueError("Cutoff evidence digest mismatch")
    result = (_classify_sword_contact_cutoff(record["evidence"], identity["profile"])
              if extended else classify_sword_arm_cutoff(record["evidence"]))
    if not result["eligible"] or result != record["classification"]:
        raise ValueError("Cutoff classification rejected: " + result["reason"])
    return copy.deepcopy(record)


def validate_cutoff_info(info, guard=None):
    """Validate complete terminal metadata before a collector may keep a prefix."""
    if (type(info) is not dict or info.get("status") != STATUS
            or info.get("terminal") is not True or info.get("invalid") is not False
            or info.get("valid_for_learning") is not False
            or info.get("prefix_boundary") != "previous_control_observation"
            or info.get("discard_current_control_step") is not True
            or info.get("bootstrap_from_cutoff") is not False
            or info.get("winner") is not None or info.get("match_winner") is not None):
        raise ValueError("Explicit non-learning terminal cutoff metadata required")
    record = validate_cutoff_record(info.get("sword_arm_safety_cutoff"))
    raw = record["evidence"]["original_invalid_info"]
    if info.get("tick") != raw.get("tick") or info.get("time_s") != raw.get("time_s"):
        raise ValueError("Cutoff may not shift the native stopping tick")
    if guard is not None:
        guard.validate_source()
        if record["policy_identity"] != guard.identity():
            raise ValueError("Cutoff record belongs to a different source/model")
    return record


class SwordArmSafetyCutoff:
    def __init__(self, physics, *, profile=None):
        if getattr(physics, "sword_arm_safety_policy", None) is not None:
            raise ValueError("Sword/arm cutoff cannot be installed twice")
        tick, time = _native_clock(physics)
        if tick != 0 or time != 0.:
            raise ValueError("Install cutoff only before the first native reset")
        self.physics = physics
        self.model, self.data = physics.scene.model, physics.scene.data
        if profile is not None and not isinstance(profile, SwordContactSafetyProfile):
            raise ValueError("A loaded frozen sword-contact profile is required")
        self._profile = profile
        self._version = CONTACT_VERSION if profile is not None else VERSION
        source_names = _CONTACT_SOURCES if profile is not None else _SOURCES
        self._sources = {name: (ROOT/name).read_bytes() for name in source_names}
        self._model_hash = _model_hash(self.model)
        self._original_invalid = physics._invalid
        self._identity = dict(version=self._version,
            specification=copy.deepcopy(_CONTACT_SPEC if profile is not None else _SPEC),
            implementation_sha256={name: hashlib.sha256(value).hexdigest() for name, value in self._sources.items()},
            model_sha256=self._model_hash)
        if profile is not None:
            self._identity["profile"] = profile.identity()
        self.validate_source()
        physics.sword_arm_safety_policy = self
        physics._invalid = self.invalid

    def validate_source(self):
        if self.physics.scene.model is not self.model or self.physics.scene.data is not self.data:
            raise ValueError("Cutoff model or data identity changed")
        _native_clock(self.physics)
        if any((ROOT/name).read_bytes() != raw for name, raw in self._sources.items()):
            raise ValueError("Cutoff source changed after installation")
        if self._profile is not None:
            self._profile.validate_source()
            if self._profile.identity() != self._identity["profile"]:
                raise ValueError("Cutoff profile identity changed after installation")
        if _model_hash(self.model) != self._model_hash:
            raise ValueError("Cutoff physical model changed after installation")
        return self

    def identity(self):
        self.validate_source()
        return copy.deepcopy(self._identity)

    def invalid(self, faults, info, *, details=None):
        original = self._original_invalid(faults, info, details=details)
        # Any incomplete/unknown evidence keeps the exact hard-invalid result.
        try:
            self.validate_source()
            if (not isinstance(original, tuple) or len(original) != 4
                    or original[0] is not None or original[2] is not True):
                return original
            raw = _plain(copy.deepcopy(original[3]))
            evidence = capture_native_cutoff(self.physics, raw)
            classification = (classify_sword_arm_cutoff(evidence) if self._profile is None
                              else classify_sword_contact_cutoff(evidence, self._profile))
            if not classification["eligible"]:
                return original
            record = dict(schema_version=1, version=self._version, policy_identity=self.identity(),
                evidence=evidence, evidence_sha256=_digest(evidence), classification=classification,
                prefix_boundary="previous_control_observation", discard_current_control_step=True,
                bootstrap_from_cutoff=False)
            validate_cutoff_record(record)
            # Do not update the referee, engine, controller or executor here.
            state_before = _digest({"time": float(self.data.time), **evidence["state"]})
            observations = {s: self.physics.observe(s) for s in SLOTS}
            _plain(observations)
            state_after = _digest({"time": float(self.data.time), **{
                k: np.asarray(getattr(self.data, k)).copy() for k in evidence["state"]}})
            if state_before != state_after:
                raise ValueError("Cutoff observation changed native state")
            result = copy.deepcopy(raw)
            result.update(status=STATUS, invalid=False, terminal=True, valid_for_learning=False,
                winner=None, match_winner=None, original_candidate_status="invalid",
                prefix_boundary="previous_control_observation", discard_current_control_step=True,
                bootstrap_from_cutoff=False, sword_arm_safety_cutoff=record)
            validate_cutoff_info(result, self)
            return observations, {s: 0. for s in SLOTS}, True, result
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError, AttributeError, RecursionError):
            return original


def install_sword_arm_safety_cutoff(physics):
    """Explicit factory hook; omission preserves the old invalidity behavior."""
    return SwordArmSafetyCutoff(physics)


def install_sword_contact_safety_cutoff(physics, profile=None):
    """Explicit v2 factory hook; never changes the legacy arm-only installer."""
    if not isinstance(profile, SwordContactSafetyProfile):
        profile = load_sword_contact_profile(profile)
    return SwordArmSafetyCutoff(physics, profile=profile)
