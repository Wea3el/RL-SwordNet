"""Bounded left-target exposure candidate, with no learner interventions.

Only the passive target allocation changes. The existing timed curriculum
still constructs all worker descriptors, verifies opportunity evidence and
binds the shared environment. A new campaign must use verified parent weights
only; exact resumption is supported only inside this candidate's own ledger.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from .a1_complete_curriculum import (
    CompleteCurriculumSchedule,
    DEFAULT_PATH as COMPLETE_DEFAULT_PATH,
    SLOTS,
    _digest,
    _json,
)
from .a1_timed_curriculum import load_timed_curriculum


VERSION = "a1_entry_timing_exposure_candidate_v1"
SCHEDULE_VERSION = "a1_entry_timing_pair_ledger_v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config/a1_entry_timing_v1.json"
WEIGHT_DENOMINATOR = 1200
GROUP_WEIGHTS = {
    "selfplay": 600,
    "attack:left": 120,
    "attack:right": 30,
    "attack:upper": 30,
    "threat:single:left": 35,
    "threat:single:right": 140,
    "threat:single:upper": 140,
    "threat:continuous:left": 105,
}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse_config(raw):
    cfg = _json(raw)
    expected = dict(
        schema_version=1,
        name=VERSION,
        status="bounded_training_candidate_not_capability_certificate",
        episode_s=30.0,
        weight_denominator=WEIGHT_DENOMINATOR,
        category_share_percent={"selfplay": 50, "credible_threat": 35, "passive": 15},
        passive_region_weight={"left": 120, "right": 30, "upper": 30},
        group_weights=GROUP_WEIGHTS,
        max_stage_rounds=20000,
        sampling_account="actual_interaction_ticks_of_complete_physical_slot_pairs",
        scope="passive_target_exposure_only_preserve_original_timed_courses",
        learner_actions_forced=False,
        learner_observation_changed=False,
        learner_mask_changed=False,
        reward_changed=False,
        physical_rules_changed=False,
        old_checkpoint_exact_resume_allowed=False,
    )
    if not isinstance(cfg, dict) or _digest(cfg) != _digest(expected):
        raise ValueError("Exact entry-timing exposure candidate configuration required")
    return cfg


class EntryTimingCurriculum:
    """Identity-bearing wrapper, not a replacement environment or opponent."""

    def __init__(self, base, source_path, source_bytes):
        self.base = base
        self.source_path = Path(source_path).resolve()
        self.source_bytes = source_bytes
        self._implementation_sha = _sha(Path(__file__).read_bytes())
        self.validate_source()

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def source_sha256(self):
        return _digest(dict(base=self.base.source_sha256,
                            configuration=_sha(self.source_bytes),
                            implementation=self._implementation_sha))

    @property
    def config(self):
        self.validate_source()
        return _parse_config(self.source_bytes)

    def validate_source(self):
        self.base.validate_source()
        if self.source_path.read_bytes() != self.source_bytes or \
                _sha(Path(__file__).read_bytes()) != self._implementation_sha:
            raise ValueError("Entry-timing configuration or implementation changed after loading")
        cfg = _parse_config(self.source_bytes)
        if self.base.timed_profile.episode_s != cfg["episode_s"]:
            raise ValueError("Entry-timing candidate requires the unchanged 30-second timed profile")
        return self

    def identity(self):
        self.validate_source()
        return dict(
            version=VERSION,
            base_timed_curriculum=self.base.identity(),
            configuration=self.config,
            configuration_sha256=_sha(self.source_bytes),
            implementation_sha256=self._implementation_sha,
            curriculum_sha256=self.source_sha256,
            category_weights_unchanged=True,
            passive_region_weights_changed=True,
            opportunity_definitions_unchanged=True,
            environment_unchanged=True,
            action_rewards=False,
            labels_in_observation=False,
            forced_attack_defence_switching=False,
            learned_capability_certified=False,
            old_checkpoint_exact_resume_allowed=False,
        )


def load_entry_curriculum(*, timed_profile, path=DEFAULT_PATH,
                          base_path=COMPLETE_DEFAULT_PATH, evidence_registry=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    _parse_config(raw)
    base = load_timed_curriculum(base_path, timed_profile=timed_profile,
                                 evidence_registry=evidence_registry)
    return EntryTimingCurriculum(base, path, raw)


class EntryTimingSchedule(CompleteCurriculumSchedule):
    """Use the existing actual-time deficit algorithm with new passive weights."""

    def __init__(self, curriculum):
        if not isinstance(curriculum, EntryTimingCurriculum):
            raise ValueError("Entry-timing scheduler requires its explicitly bound curriculum")
        curriculum.validate_source()
        super().__init__(curriculum)
        self.weights = copy.deepcopy(curriculum.config["group_weights"])
        # The same group set preserves the complete original ledger schema.
        self.group_ticks = {key: 0 for key in self.weights}

    def _validate_binding(self):
        if _digest(self.weights) != _digest(self.curriculum.config["group_weights"]):
            raise ValueError("Entry-timing scheduler weights differ from their bound configuration")

    def reserve_pair(self, generator):
        self._validate_binding()
        return super().reserve_pair(generator)

    def record_pair(self, assignments, evidences):
        self._validate_binding()
        return super().record_pair(assignments, evidences)

    def state_dict(self):
        self._validate_binding()
        state = super().state_dict()
        state["version"] = SCHEDULE_VERSION
        state["weights"] = copy.deepcopy(self.weights)
        return state

    def load_state_dict(self, state, expected_rounds):
        # Do not call the old loader: it reconstructs the old equal-target
        # scheduler internally. Re-run every original ledger check here, using
        # the new source-bound scheduler for deficit replay.
        self._validate_binding()
        keys = {"version", "curriculum_sha256", "registry_sha256", "completed_rounds",
                "history", "totals", "group_ticks", "weights"}
        if not isinstance(state, dict) or set(state) != keys or \
                state["version"] != SCHEDULE_VERSION or \
                state["curriculum_sha256"] != self.curriculum.source_sha256 or \
                state["registry_sha256"] != _sha(self.curriculum.registry_bytes) or \
                _digest(state["weights"]) != _digest(self.weights) or \
                type(expected_rounds) is not int or expected_rounds < 0 or expected_rounds % 2 or \
                type(state["completed_rounds"]) is not int or \
                state["completed_rounds"] != expected_rounds or \
                not isinstance(state["history"], list) or \
                len(state["history"]) * 2 != expected_rounds or \
                expected_rounds > self.curriculum.config["max_stage_rounds"]:
            raise ValueError("Invalid entry-timing curriculum checkpoint boundary")
        fresh = EntryTimingSchedule(self.curriculum)
        for index, record in enumerate(state["history"]):
            if not isinstance(record, dict) or set(record) != {
                    "assignment", "slots", "interaction_ticks", "preparation_ticks"} or \
                    not isinstance(record["assignment"], dict) or \
                    record["assignment"].get("pair_index") != index or \
                    record["slots"] not in (list(SLOTS), list(reversed(SLOTS))):
                raise ValueError("Malformed recorded entry-timing slot pair")
            for slot in SLOTS:
                self.curriculum.validate_assignment(dict(record["assignment"], learner_slot=slot))
            total = max(fresh.totals["interaction_ticks"], 1)
            deficits = {key: weight * total - WEIGHT_DENOMINATOR * fresh.group_ticks[key]
                        for key, weight in fresh.weights.items()}
            if deficits[fresh._group(record["assignment"])] != max(deficits.values()):
                raise ValueError("Recorded task contradicts the entry-timing interaction-deficit schedule")
            for key in ("interaction_ticks", "preparation_ticks"):
                values = record[key]
                if not isinstance(values, list) or len(values) != 2 or any(
                        type(value) is not int or value < (1 if key == "interaction_ticks" else 0)
                        or value > 61000 for value in values):
                    raise ValueError("Malformed recorded entry-timing physical tick counts")
            fresh._apply(record)
            fresh.history.append(copy.deepcopy(record))
        if _digest(fresh.totals) != _digest(state["totals"]) or \
                _digest(fresh.group_ticks) != _digest(state["group_ticks"]):
            raise ValueError("Entry-timing aggregate ledger does not match its complete pair history")
        self.history = fresh.history
        self.totals = fresh.totals
        self.group_ticks = fresh.group_ticks
        self.pending = None
