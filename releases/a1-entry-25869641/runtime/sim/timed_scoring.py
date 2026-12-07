"""Explicit cumulative-score candidate; no native dynamics or legacy rule change.

One outside-to-inside whole-blade entry can score once per attacking sword,
even when several target spheres overlap. After a score the whole blade must
be outside *all active target regions* by 2 mm continuously for 20 ms before
another score is possible. These are public, versioned de-duplication candidate
parameters, not an enlarged collision or scoring shell. Native sweep geometry
still owns detection. Foul episodes use an analogous contact-free dwell, so a
held forbidden contact or multiple manifold points cannot score every tick.

There is deliberately no causal mechanical-blame inference here. Existing
finite mechanical classifications may stop a match, but cannot identify who
caused them. They become unscored safety interruptions, not draws or losses.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import re

import numpy as np

from .fencing_rules import _DISTANCE_EPS_M
from .training_contacts import TrainingEnvironmentError, settle_training_tick
from .triangle_task import REGIONS
from .settled_contact_ledger import SettledContactLedger

VERSION = "shared_timed_score_candidate_v1"
THIRTY_SECOND_VERSION = "shared_timed_score_30s_candidate_v2"
CONTACT_REVIEW_VERSION = "shared_timed_score_30s_contact_review_candidate_v3"
SUPPORTED_HORIZONS = {VERSION: 60., THIRTY_SECOND_VERSION: 30., CONTACT_REVIEW_VERSION: 30.}
PUBLIC_OBSERVATION_VERSION = "shared_timed_score_public_v1"
TIMED_PUBLIC_FIELDS = ("own_score", "opponent_score", "own_hit_armed",
    "opponent_hit_armed", "own_rearm_fraction", "opponent_rearm_fraction")
TIMED_OBS_DIM = 83 + len(TIMED_PUBLIC_FIELDS)
SLOTS = ("a1", "a2")
OTHER = {"a1": "a2", "a2": "a1"}


@dataclass(frozen=True)
class TimedScoringConfig:
    version: str = VERSION
    episode_s: float = 60.
    rearm_clearance_m: float = .002
    rearm_dwell_s: float = .020
    foul_rearm_dwell_s: float = .020

    def __post_init__(self):
        if self.version not in SUPPORTED_HORIZONS or self.episode_s != SUPPORTED_HORIZONS[self.version]:
            raise ValueError("Explicit version-matched 30- or 60-second timed candidate required")
        for name in ("episode_s", "rearm_clearance_m", "rearm_dwell_s", "foul_rearm_dwell_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Finite positive timed-scoring configuration required: " + name)
        for name in ("rearm_dwell_s", "foul_rearm_dwell_s"):
            if abs(getattr(self, name)/.001-round(getattr(self, name)/.001)) > 1e-9:
                raise ValueError("Rearm dwell must align to the native 1ms clock")

    def identity(self):
        result = dict(configuration=asdict(self),
            public_observation_version=PUBLIC_OBSERVATION_VERSION,
            public_observation_dimension=TIMED_OBS_DIM,
            appended_observer_relative_fields=list(TIMED_PUBLIC_FIELDS),
            scoring="each_rearmed_valid_whole_blade_entry_one_point",
            double_touch="both_score_one_continue",
            foul="reliably_attributed_opponent_one_point_continue",
            same_tick_priority="hard_invalidity_then_safety_interruption_then_foul_then_hit",
            unresolved_foul="safety_aborted_no_winner_no_learning",
            mechanical_attribution="none_without_independent_causal_validator",
            mechanical_stop="safety_aborted_no_winner_no_learning",
            reward="score_difference_increment_no_action_or_terminal_bonus",
            physical_state_after_score="unchanged_continue",
            partial_observability="foul_episode_ledger_and_contact_history_are_audited_not_public_policy_fields",
            final_competition_admitted=False)
        if self.version in (THIRTY_SECOND_VERSION, CONTACT_REVIEW_VERSION):
            from .settled_contact_ledger import VERSION as LEDGER_VERSION
            result["foul_event_deduplication"] = LEDGER_VERSION
            result["foul_release_evidence"] = "same_physical_component_pair_geometrically_absent_for_20_native_ms"
        if self.version == CONTACT_REVIEW_VERSION:
            result["unresolved_foul"] = "record_only_no_points_continue_only_when_native_safety_passes"
            result["same_tick_priority"] = "hard_invalidity_then_mechanical_safety_then_attributed_foul_then_hit"
            result["unresolved_contact_scope"] = "exact_ambiguous_verdict_ids_only_no_component_or_robot_immunity"
        return result


def _error(reason, *, classification="evidence_error", **details):
    raise TrainingEnvironmentError(dict(status=classification, reason=reason,
        timed_scoring_version=VERSION, **details))


def finite_mechanical_faults(faults):
    """Exact existing mechanical whitelist, without inferring responsibility."""
    if not isinstance(faults, (list, tuple)) or not faults:
        return False
    for value in faults:
        if not isinstance(value, str):
            return False
        if value.startswith("unidentified_joint_limit_assistance:"):
            names = value.split(":", 1)[1].split(",")
            if not names or any(re.fullmatch(r"a[12]_J[0-6]", name) is None for name in names):
                return False
        elif value.startswith("actual_confirmed_joint_limit_exceeded:"):
            if value.split(":", 1)[1] not in SLOTS:
                return False
        else:
            return False
    return True


class TimedMatchState:
    """Stateful score/referee bookkeeping on an unchanged contiguous clock."""
    def __init__(self, config=None):
        self.config = TimedScoringConfig() if config is None else config
        if not isinstance(self.config, TimedScoringConfig):
            raise TypeError("TimedScoringConfig required")
        self._initialized = False

    def reset(self, *, tick, clearance, active_regions):
        if type(tick) is not int or tick < 0:
            _error("timed_reset_requires_native_tick")
        active = tuple(active_regions)
        if not active or any(region not in REGIONS for region in active):
            _error("timed_reset_requires_public_active_regions")
        self.active_regions = active
        self.active_indices = [REGIONS.index(region) for region in active]
        self.last_tick = self.origin_tick = tick
        self.score = {slot: 0 for slot in SLOTS}
        self.clearance = self._clearances(clearance)
        self.armed = {slot: bool(np.min(self.clearance[slot][self.active_indices]) > _DISTANCE_EPS_M)
                      for slot in SLOTS}
        self.clear_since = {slot: None for slot in SLOTS}
        self.foul_armed = {slot: True for slot in SLOTS}
        self.foul_clear_since = None
        self.seen_foul_episodes = set()
        self.settled_contact_ledger = (SettledContactLedger(tick)
            if self.config.version in (THIRTY_SECOND_VERSION, CONTACT_REVIEW_VERSION) else None)
        self.terminal = False
        self._initialized = True

    def start_competitive_clock(self, *, tick):
        """Explicit post-preparation boundary; no native state or time reset."""
        if not self._initialized or type(tick) is not int or tick != self.last_tick:
            _error("competitive_origin_must_be_current_native_tick")
        self.reset(tick=tick, clearance=self.clearance, active_regions=self.active_regions)

    @staticmethod
    def _clearances(clearance):
        if not isinstance(clearance, dict) or set(clearance) != set(SLOTS):
            _error("complete_two_slot_clearance_required")
        result = {}
        for slot in SLOTS:
            value = np.asarray(clearance[slot], float)
            if value.shape != (len(REGIONS),) or not np.isfinite(value).all():
                _error("finite_three_region_clearance_required", slot=slot)
            result[slot] = value.copy()
        return result

    def public_fields(self, slot):
        if slot not in SLOTS or not self._initialized:
            _error("timed_public_fields_require_initialized_slot")
        other = OTHER[slot]
        def fraction(owner):
            if self.armed[owner]:
                return 1.
            start = self.clear_since[owner]
            return 0. if start is None else min(1., (self.last_tick-start)*.001/self.config.rearm_dwell_s)
        return np.asarray([self.score[slot], self.score[other], self.armed[slot],
            self.armed[other], fraction(slot), fraction(other)], dtype=np.float32)

    def _advance_gates(self, tick, clearance, forbidden_contact_active):
        self.clearance = self._clearances(clearance)
        for slot in SLOTS:
            clear = bool(np.min(self.clearance[slot][self.active_indices]) > self.config.rearm_clearance_m)
            if clear:
                if self.clear_since[slot] is None:
                    self.clear_since[slot] = tick
                if (tick-self.clear_since[slot])*.001 >= self.config.rearm_dwell_s-1e-12:
                    self.armed[slot] = True
            else:
                self.clear_since[slot] = None
        if forbidden_contact_active:
            self.foul_clear_since = None
        else:
            if self.foul_clear_since is None:
                self.foul_clear_since = tick
            if (tick-self.foul_clear_since)*.001 >= self.config.foul_rearm_dwell_s-1e-12:
                self.foul_armed = {slot: True for slot in SLOTS}

    @staticmethod
    def _episode_id(verdict):
        # Multiple manifold point IDs share one physical geom-pair episode.
        return str(verdict["contact_id"]).split(":point", 1)[0].split(":untracked_manifold", 1)[0]

    def update(self, *, tick, entries, clearance, contact_verdicts=(), faults=(),
               finite_native=True, forbidden_contact_active=False, geometric_active_pairs=None):
        if not self._initialized or self.terminal or type(tick) is not int or tick != self.last_tick+1:
            _error("timed_referee_requires_contiguous_live_native_ticks")
        if type(finite_native) is not bool or type(forbidden_contact_active) is not bool:
            _error("explicit_native_finiteness_and_contact_state_required")
        if not isinstance(entries, (list, tuple)) or any(not isinstance(item, (list, tuple))
                or len(item) != 2 or item[0] not in SLOTS or item[1] not in REGIONS for item in entries):
            _error("concrete_valid_target_entries_required")
        if not isinstance(contact_verdicts, (list, tuple)) or not isinstance(faults, (list, tuple)):
            _error("complete_concrete_fault_and_verdict_lists_required")
        hits = sorted({slot for slot, region in entries if region in self.active_regions})
        # The existing shared referee validates exact native-tick provenance,
        # finite evidence and every contact responsibility/status combination.
        source = settle_training_tick(tick, contacts=contact_verdicts, hit_agents=hits)
        if not finite_native:
            _error("nonfinite_complete_native_state", classification="numerical_fault")
        if faults and not finite_mechanical_faults(faults):
            _error("unrecognized_or_hard_native_fault", original_faults=list(faults))
        pair_suppressed_ids = set()
        if self.settled_contact_ledger is not None:
            try:
                pair_suppressed_ids = self.settled_contact_ledger.begin_tick(tick,
                    geometric_active_pairs=geometric_active_pairs, verdicts=contact_verdicts)
            except ValueError as error:
                _error("invalid_settled_contact_pair_evidence", detail=str(error))
        before = dict(self.score)
        self.last_tick = tick
        self._advance_gates(tick, clearance, forbidden_contact_active)
        result = dict(status="ongoing", terminal=False, winner=None, match_winner=None,
            valid_for_learning=True, timed_events=[], source_settlement=source,
            raw_target_hit_agents=hits, suppressed_hit_agents=[],
            timed_scoring_version=self.config.version)
        # The raw referee still validates every verdict, including a previously
        # charged held contact. Its repeated appearance is not a fresh foul,
        # and must not create immunity from otherwise valid later target hits.
        non_scoring_ids = set()
        for item in contact_verdicts:
            episode = self._episode_id(item)
            if item["contact_id"] in pair_suppressed_ids or episode in self.seen_foul_episodes:
                non_scoring_ids.add(episode)
            elif item["status"] in ("single_foul", "double_foul") and not any(
                    self.foul_armed[slot] for slot in item["responsible_owners"]):
                non_scoring_ids.add(episode)
        effective_contacts = [item for item in contact_verdicts
                              if self._episode_id(item) not in non_scoring_ids]
        effective = settle_training_tick(tick, contacts=effective_contacts, hit_agents=hits)
        ambiguous = any(item["status"] == "ambiguous_foul" for item in effective_contacts)
        event_source = dict(hit_agents=hits, contact_verdicts=copy.deepcopy(list(contact_verdicts)),
                            non_scoring_foul_episode_ids=sorted(non_scoring_ids))
        review_candidate = self.config.version == CONTACT_REVIEW_VERSION
        if review_candidate:
            # Only a valid native tick without a mechanical stop can continue.
            # Keep the complete raw verdicts above. Exclude exact ambiguous IDs
            # only from point attribution, never their component, episode, or
            # robot: another contact may already be reliably attributable.
            reviewed = [item for item in effective_contacts
                        if item["status"] == "ambiguous_foul"] if not faults else []
            reviewed_ids = sorted(item["contact_id"] for item in reviewed)
            event_source["reviewed_unresolved_contact_ids"] = reviewed_ids
            result["unresolved_contact_events"] = [dict(
                kind="unresolved_contact_review", tick=tick,
                contact_id=item["contact_id"], awarded_points=0,
                disposition="record_only_continue_native_safety_passed",
                source_verdict=copy.deepcopy(item)) for item in reviewed]
            if reviewed:
                effective_contacts = [item for item in effective_contacts
                                      if item["contact_id"] not in reviewed_ids]
                effective = settle_training_tick(tick, contacts=effective_contacts, hit_agents=hits)
        if faults or (ambiguous and not review_candidate):
            self.terminal = True
            result.update(status="safety_aborted", terminal=True, valid_for_learning=False,
                interruption_reason="finite_mechanical_event_unattributed" if faults else "unresolved_foul",
                original_faults=list(faults), responsible_owners=[],
                safety_causal_attribution_available=False)
        else:
            guilty = set(effective["responsible_owners"])
            if guilty:
                fresh = [item for item in effective_contacts if item["status"] in ("single_foul", "double_foul")]
                new_guilty = {slot for item in fresh for slot in item["responsible_owners"]
                              if self.foul_armed[slot]}
                credited = sorted({OTHER[slot] for slot in new_guilty})
                self.seen_foul_episodes.update(self._episode_id(item) for item in fresh)
                for slot in new_guilty:
                    self.foul_armed[slot] = False
                if credited:
                    if self.settled_contact_ledger is not None:
                        self.settled_contact_ledger.mark_scored([item for item in fresh
                            if any(slot in new_guilty for slot in item["responsible_owners"])])
                    result["timed_events"].append(dict(kind="foul", tick=tick, credited_slots=credited,
                        source=event_source))
                result["suppressed_hit_agents"] = hits
            else:
                credited = [slot for slot in hits if self.armed[slot]]
                if credited:
                    result["timed_events"].append(dict(kind="target_hit", tick=tick, credited_slots=credited,
                        source=event_source))
                result["suppressed_hit_agents"] = [slot for slot in hits if slot not in credited]
            # Cooldown-neutralized episodes remain neutralized while held;
            # contact release and a new episode are needed for another foul.
            self.seen_foul_episodes.update(self._episode_id(item) for item in contact_verdicts
                if item["status"] in ("single_foul", "double_foul"))
            for event in result["timed_events"]:
                for slot in event["credited_slots"]:
                    self.score[slot] += 1
        if self.settled_contact_ledger is not None:
            diagnostics = self.settled_contact_ledger.diagnostics()
            event_source["settled_contact_ledger"] = copy.deepcopy(diagnostics)
            result["settled_contact_ledger"] = diagnostics
            result["source_contact_verdicts"] = copy.deepcopy(list(contact_verdicts))
        # Even a suppressed entry consumes that blade's contact episode.
        for slot in hits:
            self.armed[slot] = False
            self.clear_since[slot] = None
        result.update(score_before=before, score=dict(self.score),
            score_delta={slot: self.score[slot]-before[slot] for slot in SLOTS})
        delta = result["score_delta"]["a1"]-result["score_delta"]["a2"]
        result.update(rl_reward={"a1": float(delta), "a2": float(-delta)},
            match_reward={"a1": float(delta), "a2": float(-delta)},
            safety_cost={slot: 0. for slot in SLOTS},
            foul_armed=dict(self.foul_armed),
            non_scoring_foul_episode_ids=sorted(non_scoring_ids))
        return result

    def finish(self, *, tick):
        if type(tick) is not int or tick != self.last_tick or self.terminal:
            _error("timed_finish_requires_current_live_native_tick")
        self.terminal = True
        winner = None if self.score["a1"] == self.score["a2"] else max(self.score, key=self.score.get)
        return dict(status="timed_complete", terminal=True, winner=winner,
                    match_winner=winner, valid_for_learning=True)
