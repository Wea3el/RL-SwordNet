"""Explicit, opt-in candidate settlement for finite mechanical constraints.

This module detects neither contacts nor physical limits. The caller retains
the original checks and must supply their complete fault list and finiteness
of the full native state. Unknown/hard faults and simultaneous scoring events
are deliberately left to the original invalid path. No robot is blamed and
no victory is awarded; both receive the same separately recorded safety cost.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numbers
from pathlib import Path
import re


POLICY_VERSION = "mechanical_stop_candidate_v1"
APPROVED_SAFETY_COST = .25
SLOTS = ("a1", "a2")
_JOINT = re.compile(r"a[12]_J[0-6]")
_SLOT = re.compile(r"a[12]")
_CONFIG = {
    "schema_version": 1,
    "name": POLICY_VERSION,
    "status": "candidate_not_final_adopted",
    "safety_cost_per_agent": APPROVED_SAFETY_COST,
    "attribution": "none_common_cost",
    "simultaneous_scoring_event": "defer_to_existing_invalid",
}


def _sha(source):
    return hashlib.sha256(source).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate mechanical-stop configuration field: " + key)
        result[key] = value
    return result


def _parse(source):
    def reject_constant(value):
        raise ValueError("Nonfinite mechanical-stop configuration: " + value)

    cfg = json.loads(source, object_pairs_hook=_unique_object, parse_constant=reject_constant)
    if not isinstance(cfg, dict) or set(cfg) != set(_CONFIG):
        raise ValueError("Exact mechanical-stop schema-1 fields are required")
    if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
        raise ValueError("Mechanical-stop schema_version must be integer 1")
    if (type(cfg["safety_cost_per_agent"]) not in (int, float)
            or cfg["safety_cost_per_agent"] != APPROVED_SAFETY_COST):
        raise ValueError("Only the approved 0.25 common safety cost is allowed")
    if any(cfg[key] != expected for key, expected in _CONFIG.items()):
        raise ValueError("Only the explicitly approved mechanical-stop candidate is supported")
    return cfg


def _empty_events(value):
    # The live caller uses lists. Accept other concrete collections, but never
    # interpret None, a string, or a lazy/unverifiable object as "no event".
    return isinstance(value, (tuple, list, set, frozenset)) and len(value) == 0


@dataclass(frozen=True)
class MechanicalStopPolicy:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sha256: str

    def identity(self):
        """Fresh serializable identity; mutable caller copies cannot change policy."""
        return dict(policy_version=POLICY_VERSION,
            status="candidate_not_final_adopted", admitted_to_formal_comparison=False,
            config_sha256=self.source_sha256,
            implementation_sha256=self.implementation_sha256,
            configuration=_parse(self.source_bytes),
            scope="explicit candidate testing only; no fault-check or physics changes")

    def validate_source(self):
        """Reject changed or removed configuration, including whitespace edits."""
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Mechanical-stop configuration changed after loading")
        _parse(self.source_bytes)

    def settle(self, faults, *, finite_native, hit_agents=(), contact_verdicts=(), tick):
        """Return a candidate stop only for a complete, finite mechanical event.

        ``finite_native`` must cover qpos, qvel, qacc, ctrl and actuator force
        (not merely the available trace). ``None`` always means use the old
        invalid handling unchanged; it never means keep stepping. A real hit
        or contact verdict at the same tick is outside this candidate's scope.
        """
        if type(finite_native) is not bool:
            raise ValueError("finite_native must be an explicit complete-state Boolean")
        self.validate_source()
        if (not finite_native or not isinstance(tick, numbers.Integral)
                or isinstance(tick, bool) or tick < 1
                or not _empty_events(hit_agents) or not _empty_events(contact_verdicts)
                or not isinstance(faults, (list, tuple)) or not faults):
            return None
        names, slots = set(), set()
        for fault in faults:
            if not isinstance(fault, str) or not fault or fault != fault.strip():
                return None
            if fault.startswith("unidentified_joint_limit_assistance:"):
                affected = fault.split(":", 1)[1].split(",")
                if not affected or not all(_JOINT.fullmatch(name) for name in affected):
                    return None
                names.update(affected)
                slots.update(name.split("_", 1)[0] for name in affected)
            elif fault.startswith("actual_confirmed_joint_limit_exceeded:"):
                slot = fault.split(":", 1)[1]
                if not _SLOT.fullmatch(slot):
                    return None
                slots.add(slot)
            else:
                return None
        return dict(status="mechanical_safety_stop", terminal=True, invalid=False,
            tick=int(tick), physics_tick=int(tick), winner=None, match_winner=None,
            responsible=[], responsible_owners=[],
            match_reward={slot: 0. for slot in SLOTS},
            safety_cost={slot: APPROVED_SAFETY_COST for slot in SLOTS},
            rl_reward={slot: -APPROVED_SAFETY_COST for slot in SLOTS},
            original_faults=list(faults), named_joints=sorted(names), affected_slots=sorted(slots),
            policy_identity=self.identity(), candidate_only=True,
            attribution="no blame inferred from affected joints or contact pressure")


def load_mechanical_stop_policy(path):
    """Load the single approved candidate; absence must be handled as opt-out."""
    path = Path(path).resolve()
    source = path.read_bytes()
    _parse(source)
    return MechanicalStopPolicy(path, source, _sha(source), _sha(Path(__file__).read_bytes()))
