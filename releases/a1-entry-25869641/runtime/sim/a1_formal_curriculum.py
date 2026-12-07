"""Central, checkpointable 24/12/12 exposure deck for a new A1 candidate.

This schedules opportunities, not actions or rewards.  Its role labels stay in
audit records, never in learner observations.  Both physical slots are paired
for each task; the worker cannot choose its own task, target or reference timing.
No new physics, active-target definition, skill mask or referee is implemented.

Only zero-delay left/right prepared-defence cases have current native evidence;
that is not proof of robust timing or learned feedback.  Upper remains an attack
practice target, not a falsely certified isolated-defence task.  Old curriculum
bytes and their 36/6/6 experiment remain separate and unchanged.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch

from .a1_opponents import Curriculum, PassiveOpponent, ReferenceOpponent, load_curriculum


VERSION = "a1_formal_mixed_curriculum_v2_candidate"
SLOTS = ("a1", "a2")
ATTACK_REGIONS = ("left", "right", "upper")
DEFENCE_REGIONS = ("left", "right")
MAX_BYTES = 16384
_FIELDS = {"schema_version", "name", "status", "admitted_to_training", "episode_s",
           "block_rounds", "selfplay_pairs", "passive_pairs_per_region",
           "defence_pairs_per_region", "attack_regions", "defence_regions", "train_delays_s",
           "max_stage_rounds", "max_stage_updates", "max_stage_wall_seconds",
           "target_charged_physics_seconds", "reference_source", "required_identity", "evidence_scope"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _parse(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("Bounded exact formal-curriculum bytes required")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate formal-curriculum key: " + key)
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique,
                       parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise ValueError("Exact formal-curriculum schema fields required")
    fixed = {"schema_version": 2, "status": "candidate_not_approved", "admitted_to_training": False,
             "episode_s": 60, "block_rounds": 48, "selfplay_pairs": 12,
             "passive_pairs_per_region": 2, "defence_pairs_per_region": 3,
             "attack_regions": list(ATTACK_REGIONS), "defence_regions": list(DEFENCE_REGIONS),
             "train_delays_s": [0.0], "max_stage_rounds": 20000, "max_stage_updates": 10000,
             "max_stage_wall_seconds": 86400, "target_charged_physics_seconds": 21600}
    for key, expected in fixed.items():
        if value[key] != expected or type(value[key]) is not type(expected) or \
                (isinstance(expected, list) and json.dumps(value[key]) != json.dumps(expected)):
            raise ValueError("Unreviewed formal-curriculum setting: " + key)
    if not isinstance(value["name"], str) or not 1 <= len(value["name"]) <= 120:
        raise ValueError("Bounded candidate name required")
    source = value["reference_source"]
    if not isinstance(source, dict) or set(source) != {"filename", "sha256"} or \
            source["filename"] != "a1_curriculum_v1.json" or not _hash(source["sha256"]):
        raise ValueError("Exact neighbouring immutable reference source required")
    identity = value["required_identity"]
    hash_fields = {"package_manifest_sha256", "attack_patch_sha256", "action_subset_sha256",
                   "contact_profile_sha256", "mechanical_stop_policy_sha256"}
    if not isinstance(identity, dict) or set(identity) != hash_fields | {
            "common_preparation_version", "reward_contract_version"} or \
            any(not _hash(identity[k]) for k in hash_fields):
        raise ValueError("Explicit shared-model and rule identity required")
    if identity["common_preparation_version"] != "common_native_preparation_v1" or \
            identity["reward_contract_version"] != "shared_physical_reward_contract_v1":
        raise ValueError("Reviewed common preparation and reward guard required")
    scope = value["evidence_scope"]
    expected_scope = dict(native_prelude_regions=list(DEFENCE_REGIONS),
        native_prelude_learner_slots=["a1"], native_prelude_start_delays_s=[0.0],
        upper_defence_isolation_validated=False, arbitrary_reaction_tolerance_validated=False,
        counterattack_shortcut_excluded=False, learned_feedback_validated=False,
        future_delay_randomization_requires_new_native_probe=True,
        deterministic_reference_timing_memorization_risk=True)
    if json.dumps(scope, sort_keys=True) != json.dumps(expected_scope, sort_keys=True):
        raise ValueError("Do not enlarge native evidence scope without a new candidate version")
    return value


@dataclass(frozen=True)
class FormalCurriculum:
    source_bytes: bytes
    source_path: Path
    reference_curriculum: Curriculum

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Formal curriculum changed after loading")
        cfg = _parse(self.source_bytes)
        self.reference_curriculum.validate_source()
        if self.reference_curriculum.source_sha256 != cfg["reference_source"]["sha256"]:
            raise ValueError("Historical reference source identity mismatch")
        old_identity = self.reference_curriculum.config["required_identity"]
        if any(old_identity[k] != cfg["required_identity"][k] for k in old_identity):
            raise ValueError("Formal and historical references bind different physical inputs")
        return self

    @property
    def config(self):
        self.validate_source()
        return _parse(self.source_bytes)

    @property
    def references(self):
        self.validate_source()
        refs = self.reference_curriculum.references
        return {region: copy.deepcopy(refs[region]) for region in DEFENCE_REGIONS}

    def identity(self):
        cfg = self.config
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
            implementation_sha256=_sha(Path(__file__).read_bytes()), config=cfg,
            historical_reference_sha256=self.reference_curriculum.source_sha256,
            learner_reward_changed=False, learner_mask_changed=False,
            opponent_labels_in_learner_observation=False,
            schedule="central RNG shuffles 24 two-slot pairs per 48-round block; checkpoint central generator separately",
            scope="training exposure candidate only; deterministic reference timing risk; not learned-capability admission")

    def validate_environment(self, env):
        self.validate_source()
        self.reference_curriculum.validate_environment(env)
        identity = env.identity()
        if identity.get("common_preparation", {}).get("version") != self.config["required_identity"]["common_preparation_version"]:
            raise ValueError("Formal candidate requires shared native common preparation")
        if identity.get("public_observation_size") != 83:
            raise ValueError("Unchanged 83-field common public observation required")

    def validate_budget(self, completed_rounds, requested_rounds, episode_s,
                        episodes_per_update, max_wall_seconds):
        cfg = self.config
        if any(type(v) is not int or v < 0 for v in (completed_rounds, requested_rounds)) or requested_rounds <= 0:
            raise ValueError("Explicit nonnegative completed and positive requested rounds required")
        if type(episodes_per_update) is not int or episodes_per_update < 2 or episodes_per_update % 2 or \
                completed_rounds % 2 or requested_rounds % episodes_per_update:
            raise ValueError("Complete two-slot update pairs required")
        if isinstance(episode_s, bool) or episode_s != 60 or \
                isinstance(max_wall_seconds, bool) or not isinstance(max_wall_seconds, (int, float)) or \
                not math.isfinite(max_wall_seconds) or not 0 < max_wall_seconds <= cfg["max_stage_wall_seconds"]:
            raise ValueError("Common 60-second episodes and finite candidate wall budget required")
        if completed_rounds + requested_rounds > cfg["max_stage_rounds"] or \
                (completed_rounds + requested_rounds) // episodes_per_update > cfg["max_stage_updates"]:
            raise ValueError("Formal candidate stage budget exceeded")

    def validate_assignment(self, assignment):
        fields = {"opponent_type", "learner_slot", "reference_name", "goal", "start_delay_s"}
        if not isinstance(assignment, dict) or set(assignment) != fields or assignment["learner_slot"] not in SLOTS:
            raise ValueError("Explicit complete central task assignment required")
        kind, ref, goal, delay = (assignment[k] for k in ("opponent_type", "reference_name", "goal", "start_delay_s"))
        if isinstance(delay, bool) or type(delay) not in (float, int) or delay != 0.:
            raise ValueError("Only the natively checked zero reference delay is enabled")
        if kind == "selfplay":
            valid = ref is None and goal is None
        elif kind == "passive":
            valid = ref is None and goal in ATTACK_REGIONS
        elif kind == "defence_opportunity":
            valid = ref in DEFENCE_REGIONS and goal is None
        else:
            valid = False
        if not valid:
            raise ValueError("Task, reference and active target contradict the candidate")
        return assignment

    def describe_assignment(self, assignment, env, snapshot=None):
        """Construct worker descriptors without consuming any random numbers."""
        self.validate_source()
        self.validate_assignment(assignment)
        kind = assignment["opponent_type"]
        setup = None
        if kind == "selfplay":
            if not isinstance(snapshot, dict) or set(snapshot) != {"id", "state_dict"} or \
                    not _hash(snapshot["id"]) or not isinstance(snapshot["state_dict"], dict):
                raise ValueError("A centrally selected frozen snapshot is required")
            opponent = dict(kind="selfplay", state_dict=copy.deepcopy(snapshot["state_dict"]),
                            identity_sha256=snapshot["id"])
        else:
            if snapshot is not None:
                raise ValueError("A reference/passive task cannot use a hidden policy snapshot")
            if kind == "passive":
                controller = PassiveOpponent()
                opponent = dict(kind="passive", identity_sha256=_digest(controller.identity()))
            else:
                region = assignment["reference_name"]
                spec = self.references[region]
                controller = ReferenceOpponent(spec, env.node_names, env.action_names,
                    catalog=env.catalog, start_delay_s=assignment["start_delay_s"])
                opponent = dict(kind="reference_attack", reference=copy.deepcopy(spec),
                    start_delay_s=assignment["start_delay_s"], identity_sha256=_digest(controller.identity()))
                setup = dict(factory="sim.a1_defence_curriculum:make_defence_setup",
                             kwargs=dict(region=region, max_prelude_s=5.))
        return dict(opponent=opponent, reset_kwargs={"goal": assignment["goal"]}, setup_spec=setup,
                    evidence_base=dict(curriculum_version=VERSION, curriculum_sha256=self.source_sha256,
                        curriculum_assignment=copy.deepcopy(assignment), learning_task=kind,
                        candidate_only=True, task_metadata_is_not_policy_input=True,
                        native_evidence_scope=copy.deepcopy(self.config["evidence_scope"])))


def load_formal_curriculum(path):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Bounded formal-curriculum JSON file required")
    raw = path.read_bytes()
    cfg = _parse(raw)
    reference = load_curriculum(path.parent / cfg["reference_source"]["filename"])
    return FormalCurriculum(raw, path, reference).validate_source()


class FormalCurriculumSchedule:
    """Balanced central deck; workers have no task-selection or retry RNG."""
    def __init__(self, curriculum):
        if not isinstance(curriculum, FormalCurriculum):
            raise ValueError("Loaded formal curriculum required")
        self.curriculum = curriculum
        self.block_index, self.cursor, self.rounds_drawn, self.deck = -1, 0, 0, []

    def _refill(self, generator):
        cfg = self.curriculum.config
        pairs = [("selfplay", None)] * cfg["selfplay_pairs"]
        pairs += [("passive", r) for r in ATTACK_REGIONS for _ in range(cfg["passive_pairs_per_region"])]
        pairs += [("defence_opportunity", r) for r in DEFENCE_REGIONS for _ in range(cfg["defence_pairs_per_region"])]
        self.deck = []
        for index in torch.randperm(len(pairs), generator=generator).tolist():
            kind, region = pairs[index]
            slots = SLOTS if int(torch.randint(2, (1,), generator=generator)) == 0 else tuple(reversed(SLOTS))
            for slot in slots:
                self.deck.append(dict(opponent_type=kind, learner_slot=slot,
                    reference_name=region if kind == "defence_opportunity" else None,
                    goal=region if kind == "passive" else None, start_delay_s=0.))
        self.block_index += 1
        self.cursor = 0

    def next(self, generator):
        if not isinstance(generator, torch.Generator):
            raise ValueError("Explicit central torch RNG generator required")
        if self.rounds_drawn >= self.curriculum.config["max_stage_rounds"]:
            raise ValueError("Formal curriculum stage exhausted")
        if self.cursor == len(self.deck):
            self._refill(generator)
        result = copy.deepcopy(self.deck[self.cursor])
        self.cursor += 1
        self.rounds_drawn += 1
        return result

    def state_dict(self):
        return dict(version=VERSION, curriculum_sha256=self.curriculum.source_sha256,
                    block_index=self.block_index, cursor=self.cursor,
                    rounds_drawn=self.rounds_drawn, deck=copy.deepcopy(self.deck))

    def load_state_dict(self, state, expected_rounds):
        fields = {"version", "curriculum_sha256", "block_index", "cursor", "rounds_drawn", "deck"}
        if not isinstance(state, dict) or set(state) != fields or state["version"] != VERSION or \
                state["curriculum_sha256"] != self.curriculum.source_sha256 or \
                type(expected_rounds) is not int or not 0 <= expected_rounds <= self.curriculum.config["max_stage_rounds"] or \
                any(type(state[k]) is not int for k in ("block_index", "cursor", "rounds_drawn")) or \
                state["rounds_drawn"] != expected_rounds:
            raise ValueError("Formal curriculum checkpoint identity/boundary mismatch")
        if expected_rounds == 0:
            if state != self.state_dict() or self.rounds_drawn != 0:
                raise ValueError("Exact fresh empty schedule required")
        else:
            deck = state["deck"]
            if not isinstance(deck, list) or len(deck) != 48 or state["block_index"] != (expected_rounds - 1) // 48 or \
                    state["cursor"] != (expected_rounds - 1) % 48 + 1:
                raise ValueError("Formal curriculum deck does not match completed rounds")
            counts = Counter()
            for row in deck:
                self.curriculum.validate_assignment(row)
                counts[(row["opponent_type"], row["learner_slot"], row["reference_name"], row["goal"])] += 1
            expected = Counter({("selfplay", s, None, None): 12 for s in SLOTS})
            expected.update({("passive", s, None, r): 2 for s in SLOTS for r in ATTACK_REGIONS})
            expected.update({("defence_opportunity", s, r, None): 3 for s in SLOTS for r in DEFENCE_REGIONS})
            if counts != expected:
                raise ValueError("Formal curriculum must retain exact 24/12/12 coverage")
            for index in range(0, 48, 2):
                a, b = deck[index:index+2]
                if a["learner_slot"] == b["learner_slot"] or any(a[k] != b[k] for k in a if k != "learner_slot"):
                    raise ValueError("Each central task pair must exchange physical slots")
        self.block_index, self.cursor, self.rounds_drawn = (state[k] for k in ("block_index", "cursor", "rounds_drawn"))
        self.deck = copy.deepcopy(state["deck"])
