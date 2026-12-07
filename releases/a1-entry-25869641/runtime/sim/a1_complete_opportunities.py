"""Explicit course *definitions*, not a new trainer or a physics certificate.

All descriptors remain pending until their exact direction, start type, delay
and physical slot have native WAIT/success/negative-control evidence. Loading
this file never enables a course in the legacy formal trainer. The learner's
policy, observations, legal mask and shared physical rewards remain unchanged.

``common_initial`` leaves the learner entirely in charge from the ordinary
common reset. ``teacher_prepared`` explicitly reuses the old left/right native
prelude; its non-learning prefix and consumed original clock must be recorded.
No upper teacher prelude is invented. Continuous references concatenate whole
existing cycles through their actual-ready shared node, with no hidden bridge,
state reset or forced learner response. Their suffixes are topology candidates,
not evidence that the learner has time to enter, defend or change sides.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

from .a1_defence_curriculum import SPECIFICATIONS, make_defence_setup
from .a1_opponents import Curriculum, ReferenceOpponent, bind_reference, load_curriculum


VERSION = "a1_complete_opportunity_definitions_v1_candidate"
MAX_BYTES = 16384
SLOTS = ("a1", "a2")
REGIONS = ("left", "right", "upper")
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config/a1_complete_opportunities_v1_candidate.json"
_TEMPLATES = [
    dict(name="common_left_single", start_type="common_initial", reference_regions=["left"]),
    dict(name="common_right_single", start_type="common_initial", reference_regions=["right"]),
    dict(name="common_upper_single", start_type="common_initial", reference_regions=["upper"]),
    dict(name="teacher_left_single", start_type="teacher_prepared", reference_regions=["left"]),
    dict(name="teacher_right_single", start_type="teacher_prepared", reference_regions=["right"]),
    dict(name="common_left_right_continuous", start_type="common_initial", reference_regions=["left", "right"]),
    dict(name="common_right_left_continuous", start_type="common_initial", reference_regions=["right", "left"]),
]
_SCOPE = dict(native_validation_status="pending_for_each_exact_descriptor_and_physical_slot",
    upper_teacher_prepared_supported=False, topology_is_physical_admission=False,
    timing_tolerance_inherited=False,
    continuous_threat_after_first_settlement="diagnostic_only_not_additional_match_reward",
    learner_observation_labels_added=False, learner_mask_restricted=False,
    learner_action_forced_during_interaction=False, action_rewards_added=False,
    mid_round_qpos_or_clock_reset=False)
_FIELDS = {"schema_version", "name", "status", "admitted_to_training", "episode_s",
    "decision_dt_s", "start_delays_s", "continuous_cycle_gap_s", "reference_source",
    "interaction_profile", "templates", "evidence_scope"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _parse(raw):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
        raise ValueError("Bounded exact opportunity JSON bytes required")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate opportunity field: " + key)
            result[key] = value
        return result
    cfg = json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(cfg, dict) or set(cfg) != _FIELDS:
        raise ValueError("Exact opportunity definition schema fields required")
    fixed = dict(schema_version=1, status="candidate_definitions_pending_native_evidence",
        admitted_to_training=False, episode_s=60, decision_dt_s=.02,
        start_delays_s=[0., .2, .4], continuous_cycle_gap_s=.2,
        templates=_TEMPLATES, evidence_scope=_SCOPE)
    for key, expected in fixed.items():
        if type(cfg[key]) is not type(expected) or _canonical(cfg[key]) != _canonical(expected):
            raise ValueError("Unreviewed opportunity setting: " + key)
    if not isinstance(cfg["name"], str) or not 1 <= len(cfg["name"]) <= 120:
        raise ValueError("Bounded opportunity name required")
    for key, filename in (("reference_source", "a1_curriculum_v1.json"),
                          ("interaction_profile", "shared_interaction_recovery_training_v2.json")):
        row = cfg[key]
        if not isinstance(row, dict) or set(row) != {"filename", "sha256"} or \
                row["filename"] != filename or not _hash(row["sha256"]):
            raise ValueError("Exact neighbouring source binding required: " + key)
    return cfg


@dataclass(frozen=True)
class OpportunityCatalog:
    source_bytes: bytes
    source_path: Path
    reference_curriculum: Curriculum
    interaction_profile_bytes: bytes
    implementation_sources: tuple = field(init=False, repr=False)

    def __post_init__(self):
        sources = ("a1_complete_opportunities.py", "a1_opponents.py", "a1_defence_curriculum.py")
        object.__setattr__(self, "implementation_sources", tuple(
            ("sim/" + name, _sha(Path(__file__).with_name(name).read_bytes())) for name in sources))

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Opportunity definitions changed after loading")
        cfg = _parse(self.source_bytes)
        self.reference_curriculum.validate_source()
        if self.reference_curriculum.source_sha256 != cfg["reference_source"]["sha256"]:
            raise ValueError("Historical reference source identity mismatch")
        path = self.source_path.parent / cfg["interaction_profile"]["filename"]
        if path.read_bytes() != self.interaction_profile_bytes or \
                _sha(self.interaction_profile_bytes) != cfg["interaction_profile"]["sha256"]:
            raise ValueError("Shared interaction profile identity mismatch")
        for name, expected in self.implementation_sources:
            if _sha(Path(__file__).with_name(Path(name).name).read_bytes()) != expected:
                raise ValueError("Named opportunity implementation changed after loading: " + name)
        return self

    @property
    def config(self):
        self.validate_source()
        return _parse(self.source_bytes)

    def descriptors(self, learner_slot=None):
        """Return detached pending definitions; no native availability is implied.

        Without a slot, return 21 generic definitions. A declared slot returns
        those same 21 exact-slot descriptors. Use both slots for bilateral tests.
        The delay shifts the reference's entire cycle, not the learner's clock.
        """
        if learner_slot is not None and learner_slot not in SLOTS:
            raise ValueError("Explicit physical learner slot required")
        cfg, rows = self.config, []
        refs = self.reference_curriculum.references
        for template in cfg["templates"]:
            regions = template["reference_regions"]
            teacher = template["start_type"] == "teacher_prepared"
            region = regions[0]
            for delay in cfg["start_delays_s"]:
                suffix = f"d{round(delay * 100):03d}"
                row = dict(id=template["name"] + "_" + suffix,
                    region=region, reference_name=region if len(regions) == 1 else "+".join(regions),
                    reference_regions=copy.deepcopy(regions),
                    reference_ids=[e["action_id"] for r in regions for e in refs[r]["chain"]],
                    start_type=template["start_type"], start_delay_s=delay,
                    learner_setup="existing_native_defence_prelude" if teacher else None,
                    learner_preparation_id=SPECIFICATIONS[region]["preparation_id"] if teacher else None,
                    continuous=len(regions) > 1, episode_s=60.,
                    learner_interaction_actions="unrestricted_actual_legal_mask_same_policy",
                    native_evidence_status="pending", admitted_to_training=False,
                    capability_admission=False, upper_means="upper_scoring_region_not_new_pose",
                    opportunity_definition_sha256=self.source_sha256)
                if learner_slot is not None:
                    row["learner_slot"] = learner_slot
                rows.append(row)
        return rows

    def get_descriptor(self, opportunity_id, learner_slot="a1"):
        if not isinstance(opportunity_id, str):
            raise ValueError("Explicit opportunity id required")
        if learner_slot not in SLOTS:
            raise ValueError("Explicit physical learner slot required")
        for row in self.descriptors(learner_slot):
            if row["id"] == opportunity_id:
                return row
        raise ValueError("Unknown opportunity id; no implicit direction/start/timing fallback")

    def identity(self):
        cfg = self.config
        return dict(version=VERSION, opportunity_definitions_sha256=self.source_sha256,
            configuration=cfg, reference_source_sha256=self.reference_curriculum.source_sha256,
            implementation_sources=dict(self.implementation_sources),
            admitted_to_training=False, learned_capability_certified=False,
            native_evidence_status="pending", learner_observation_changed=False,
            learner_mask_changed=False, reward_changed=False, common_clock_restarted=False,
            provenance_scope="named definitions and controller sources; not a whole-repository training receipt")

    def bind_environment(self, env):
        """Validate exact topology/input identity without a native step or reset."""
        cfg = self.config
        try:
            self.reference_curriculum.validate_environment(env)
            identity = env.identity()
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed graph environment identity") from exc
        if not isinstance(identity, dict) or any(not isinstance(identity.get(key), dict)
                for key in ("common_preparation", "interaction_profile", "action_subset")):
            raise ValueError("Explicit structured common environment identity required")
        if identity.get("common_preparation", {}).get("version") != "common_native_preparation_v1" or \
                identity.get("interaction_profile", {}).get("source_sha256") != cfg["interaction_profile"]["sha256"] or \
                identity.get("reward_contract") != "shared_physical_reward_contract_v2_interaction" or \
                identity.get("public_observation_size") != 83 or \
                identity.get("graph_action_schema") != "original_0_to_34_plus_explicit_recover_35_v2" or \
                len(env.action_names) != 36 or abs(env.decision_dt - .02) > 1e-12:
            raise ValueError("Exact common-prepared recovery-v2/60-second graph environment required")
        allowed = set(identity["action_subset"]["effective_action_ids"])
        bound = {region: bind_reference(spec, env.node_names, env.action_names, env.catalog, allowed)
                 for region, spec in self.reference_curriculum.references.items()}
        for region, spec in SPECIFICATIONS.items():
            prep_id = spec["preparation_id"]
            if prep_id not in allowed:
                raise ValueError("Declared teacher preparation is unavailable")
            row = env.catalog["actions"][env.action_names[prep_id]]
            if row["start_guard"] != env.catalog["initial_guard"] or row["end_guard"] != spec["end_node"]:
                raise ValueError("Teacher preparation topology differs; no bridge allowed")
        # Validate every suffix against the exact graph, not merely its name.
        for row in self.descriptors():
            self._bound_reference(row, bound, env)
        return dict(status="topology_only_bound_native_evidence_pending",
                    admitted_to_training=False, native_steps_performed=0,
                    descriptor_count=len(self.descriptors()), bound_reference_regions=list(bound))

    def _bound_reference(self, descriptor, bound, env):
        chain, offset, node = [], 0., env.catalog["initial_guard"]
        for region in descriptor["reference_regions"]:
            source = bound[region]
            if source["initial_node"] != node:
                raise ValueError("Disconnected continuous cycle; no bridge allowed")
            for edge in source["chain"]:
                row = copy.deepcopy(edge)
                if row["start_node"] != node:
                    raise ValueError("Disconnected reference suffix; no implicit bridge allowed")
                row["not_before_s"] = round(offset + edge["not_before_s"], 9)
                node = row["end_node"]
                chain.append(row)
            if node != env.catalog["initial_guard"]:
                raise ValueError("Each cycle must return through the shared actual-ready node")
            # Next cycle is scheduled after the existing recovery reference;
            # ReferenceOpponent additionally shifts for actual readiness delay.
            offset = math.ceil((chain[-1]["not_before_s"] + chain[-1]["duration_s"] - 1e-10) / .02) * .02
            offset += self.config["continuous_cycle_gap_s"]
        if chain[-1]["not_before_s"] + chain[-1]["duration_s"] + descriptor["start_delay_s"] >= 60.:
            raise ValueError("Reference chain has no nominal full-cycle 60-second budget")
        return dict(name=descriptor["reference_name"], initial_node=env.catalog["initial_guard"],
            chain=chain, provenance=dict(definition_sha256=self.source_sha256,
            source_reference_sha256=self.reference_curriculum.source_sha256,
            status="topology_only_native_evidence_pending",
            continuous_clock="whole-cycle nominal offsets plus cumulative actual-readiness shifts"))

    def make_opponent(self, opportunity_id, env):
        """Construct a fresh own-state-only reference; never step the environment."""
        descriptor = self.get_descriptor(opportunity_id)
        self.bind_environment(env)
        bound = {r: bind_reference(s, env.node_names, env.action_names, env.catalog)
                 for r, s in self.reference_curriculum.references.items()}
        spec = self._bound_reference(descriptor, bound, env)
        return ReferenceOpponent(spec, env.node_names, env.action_names,
                                 start_delay_s=descriptor["start_delay_s"])

    def make_learner_setup(self, opportunity_id):
        """Return None for autonomous entry, or the explicitly labelled old hook."""
        descriptor = self.get_descriptor(opportunity_id)
        if descriptor["start_type"] == "common_initial":
            return None
        return make_defence_setup(descriptor["region"])


def load_opportunities(path=DEFAULT_PATH):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Expected bounded opportunity definition JSON file")
    raw = path.read_bytes()
    cfg = _parse(raw)
    reference = load_curriculum(path.parent / cfg["reference_source"]["filename"])
    profile = path.parent / cfg["interaction_profile"]["filename"]
    return OpportunityCatalog(raw, path, reference, profile.read_bytes()).validate_source()
