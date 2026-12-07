"""Strict score-difference accounting for the explicit timed candidate only.

This validates accounting and source verdicts, not geometry or causal blame.
Native swept geometry, episode gates and contact evidence remain upstream.
No action, switch, survival-time or terminal-win reward is permitted.
"""
from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral

from .a1_reward_contract import (SLOTS, TIMED_CONTRACT_VERSION, _number,
    _same_value, _slot_values, _reject_nested_reward_channels)
from .training_contacts import settle_training_tick


def _points(value, name):
    if not isinstance(value, Mapping) or set(value) != set(SLOTS):
        raise ValueError(name + " must name exactly both physical slots")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in value.values()):
        raise ValueError(name + " requires nonnegative integer points")
    return dict(value)


@lru_cache(maxsize=3)
def _trusted_profile(version):
    from .timed_training import (load_timed_profile, DEFAULT_PATH, LEGACY_PATH,
        VERSION, LEGACY_VERSION, CONTACT_REVIEW_VERSION, CONTACT_REVIEW_PATH)
    paths = {VERSION: DEFAULT_PATH, LEGACY_VERSION: LEGACY_PATH,
             CONTACT_REVIEW_VERSION: CONTACT_REVIEW_PATH}
    if version not in paths:
        raise ValueError("Unknown timed candidate profile version")
    return load_timed_profile(paths[version]).identity()


def _validated_unresolved_reviews(events, end_tick):
    """Validate no-point review records without accepting them as score events."""
    from .settled_contact_ledger import canonical_pair, canonical_component_pair
    if not isinstance(events, list) or len(events) > 16384:
        raise ValueError("Bounded unresolved-contact review records required")
    records, previous = {}, -1
    for event in events:
        if not isinstance(event, dict) or set(event) != {
                "kind", "tick", "contact_id", "awarded_points", "disposition", "source_verdict"}:
            raise ValueError("Exact unresolved-contact review event fields required")
        tick = event["tick"]
        if (isinstance(tick, bool) or not isinstance(tick, Integral)
                or not max(previous-1, end_tick-20) < tick <= end_tick):
            raise ValueError("Unresolved-contact review outside contiguous native interval")
        previous = tick
        item = event["source_verdict"]
        if not isinstance(item, dict) or item.get("status") != "ambiguous_foul" \
                or event["contact_id"] != item.get("contact_id") \
                or event["kind"] != "unresolved_contact_review" \
                or type(event["awarded_points"]) is not int or event["awarded_points"] != 0 \
                or event["disposition"] != "record_only_continue_native_safety_passed":
            raise ValueError("Only exact ambiguous contacts can receive zero-point review")
        settle_training_tick(tick, contacts=[item], hit_agents=[])
        canonical_pair(item.get("geom_pair"))
        canonical_component_pair(item.get("component_pair"))
        key = (tick, item["contact_id"])
        if key in records:
            raise ValueError("Duplicate same-tick unresolved-contact review")
        records[key] = item
    return records


def validate_timed_reward_step(rewards, done, info):
    from .timed_scoring import SUPPORTED_HORIZONS, THIRTY_SECOND_VERSION, CONTACT_REVIEW_VERSION
    if type(done) is not bool or not isinstance(info, Mapping):
        raise ValueError("Explicit done and timed settlement required")
    version = info.get("timed_scoring_version")
    if info.get("reward_contract") != TIMED_CONTRACT_VERSION or \
            version not in SUPPORTED_HORIZONS or \
            not _same_value(info.get("timed_scoring_profile"), _trusted_profile(version)):
        raise ValueError("Exact source-bound timed score profile required")
    status = info.get("status")
    if status not in ("ongoing", "timed_complete", "safety_aborted") or done != (status != "ongoing"):
        raise ValueError("Timed status and termination disagree")
    if info.get("terminal") is not done or any(info.get(k) for k in
            ("invalid", "numerical_fault", "evidence_fault", "numerical_faults", "evidence_errors")):
        raise ValueError("A true invalidity cannot become a timed learning sample")
    eligible = status != "safety_aborted"
    if info.get("valid_for_learning") is not eligible:
        raise ValueError("Unresolved interruption cannot be trained as a draw")
    if not eligible and (not info.get("interruption_reason") or
                         info.get("safety_causal_attribution_available") is not False):
        raise ValueError("Explicit unresolved interruption evidence required")
    before, score, delta = [_points(info.get(k), k) for k in ("score_before", "score", "score_delta")]
    if any(score[s] != before[s] + delta[s] for s in SLOTS):
        raise ValueError("Score does not equal previous score plus point increments")
    events = info.get("timed_events")
    if not isinstance(events, list) or len(events) > 20:
        raise ValueError("Bounded native-tick score events required")
    counted = {s: 0 for s in SLOTS}
    last_tick = -1
    end_tick = info.get("tick")
    if isinstance(end_tick, bool) or not isinstance(end_tick, Integral) or end_tick < 1:
        raise ValueError("Native end tick required")
    reviews = (_validated_unresolved_reviews(info.get("unresolved_contact_events"), end_tick)
               if version == CONTACT_REVIEW_VERSION else {})
    for event in events:
        if not isinstance(event, dict) or set(event) != {"kind", "tick", "credited_slots", "source"}:
            raise ValueError("Exact physical scoring event fields required")
        tick, slots, source = event["tick"], event["credited_slots"], event["source"]
        if (isinstance(tick, bool) or not isinstance(tick, Integral)
                or not max(last_tick, end_tick-20) < tick <= end_tick):
            raise ValueError("Scoring event outside contiguous 20ms decision interval")
        last_tick = tick
        if not isinstance(slots, list) or not slots or slots != sorted(set(slots)) or any(s not in SLOTS for s in slots):
            raise ValueError("Each sword may be credited at most once per native tick")
        source_keys = {"hit_agents", "contact_verdicts", "non_scoring_foul_episode_ids"}
        if version in (THIRTY_SECOND_VERSION, CONTACT_REVIEW_VERSION):
            source_keys.add("settled_contact_ledger")
        if version == CONTACT_REVIEW_VERSION:
            source_keys.add("reviewed_unresolved_contact_ids")
        if not isinstance(source, dict) or set(source) != source_keys:
            raise ValueError("Exact source events required for a score")
        ignored = source["non_scoring_foul_episode_ids"]
        verdicts = source["contact_verdicts"]
        # Validate ALL raw physical evidence first. A malformed or ambiguous
        # verdict cannot hide behind an episode that was already charged.
        raw = settle_training_tick(tick, contacts=verdicts, hit_agents=source["hit_agents"])
        def episode(item):
            return str(item["contact_id"]).split(":point", 1)[0].split(":untracked_manifold", 1)[0]
        foul_ids = {episode(item) for item in verdicts if item["status"] in (
            "single_foul", "double_foul", "ambiguous_foul")}
        if not isinstance(ignored, list) or any(not isinstance(x, str) for x in ignored) \
                or ignored != sorted(set(ignored)) or not set(ignored).issubset(foul_ids):
            raise ValueError("Invalid non-scoring contact-episode evidence")
        if version in (THIRTY_SECOND_VERSION, CONTACT_REVIEW_VERSION):
            from .settled_contact_ledger import VERSION as LEDGER_VERSION, canonical_pair, canonical_component_pair
            ledger = source["settled_contact_ledger"]
            if not isinstance(ledger, dict) or set(ledger) != {"version", "release_dwell_ticks",
                    "geometric_active_component_pairs", "settled_component_pairs", "suppressed_contact_ids"} \
                    or ledger["version"] != LEDGER_VERSION or ledger["release_dwell_ticks"] != 20:
                raise ValueError("Explicit versioned physical-pair ledger evidence required")
            active = [canonical_component_pair(pair) for pair in ledger["geometric_active_component_pairs"]]
            if len(active) != len(set(active)):
                raise ValueError("Duplicate active geometry in physical-pair ledger")
            settled = {}
            for item in ledger["settled_component_pairs"]:
                if not isinstance(item, dict) or set(item) != {"component_pair", "absent_since_tick"}:
                    raise ValueError("Malformed settled geometry evidence")
                pair = canonical_component_pair(item["component_pair"])
                absent = item["absent_since_tick"]
                if pair in settled or (absent is not None and (isinstance(absent, bool)
                        or not isinstance(absent, Integral) or not 0 <= absent <= tick)):
                    raise ValueError("Malformed settled pair release clock")
                settled[pair] = absent
            suppressed = ledger["suppressed_contact_ids"]
            by_id = {item["contact_id"]: item for item in verdicts}
            if not isinstance(suppressed, list) or suppressed != sorted(set(suppressed)):
                raise ValueError("Canonical suppressed contact ID list required")
            for identity in suppressed:
                if identity not in by_id:
                    raise ValueError("Suppressed contact lacks same-tick raw evidence")
                item = by_id[identity]
                pair = canonical_component_pair(item.get("component_pair"))
                if pair not in active or pair not in settled or episode(item) not in ignored:
                    raise ValueError("Suppressed contact lacks settled active-pair evidence")
            for item in verdicts:
                canonical_pair(item.get("geom_pair"))
                if canonical_component_pair(item.get("component_pair")) not in active:
                    raise ValueError("Raw verdict lacks active geometric-pair evidence")
        reviewed_ids = []
        if version == CONTACT_REVIEW_VERSION:
            reviewed_ids = source["reviewed_unresolved_contact_ids"]
            if not isinstance(reviewed_ids, list) or any(not isinstance(x, str) for x in reviewed_ids) \
                    or reviewed_ids != sorted(set(reviewed_ids)):
                raise ValueError("Canonical exact reviewed contact IDs required")
            by_id = {item["contact_id"]: item for item in verdicts}
            for identity in reviewed_ids:
                item = by_id.get(identity)
                reviewed = reviews.get((tick, identity))
                if item is None or item.get("status") != "ambiguous_foul" or reviewed is None \
                        or not _same_value(item, reviewed) or episode(item) in ignored:
                    raise ValueError("Reviewed contact ID lacks exact same-tick ambiguous evidence")
        effective = [item for item in verdicts
                     if episode(item) not in ignored and item["contact_id"] not in reviewed_ids]
        result = settle_training_tick(tick, contacts=effective, hit_agents=source["hit_agents"])
        if event["kind"] == "target_hit":
            if result["status"] not in ("target_win", "double_touch") or not set(slots).issubset(source["hit_agents"]):
                raise ValueError("Hit credit contradicts shared physical referee")
        elif event["kind"] == "foul":
            allowed = {"a2" if s == "a1" else "a1" for s in result["responsible_owners"]}
            if result["status"] not in ("foul_win", "double_foul") or not set(slots).issubset(allowed):
                raise ValueError("Foul points require reliable source attribution")
        else:
            raise ValueError("Action names and unknown events cannot generate points")
        for slot in slots:
            counted[slot] += 1
    if counted != delta:
        raise ValueError("Point increments do not match physical scoring events")
    winner = None
    if status == "timed_complete" and score["a1"] != score["a2"]:
        winner = max(score, key=score.get)
    if any(info.get(k) != winner for k in ("winner", "match_winner")):
        raise ValueError("Winner does not match timed score or unresolved interruption")
    actual = _slot_values(rewards, "rewards")
    difference = delta["a1"]-delta["a2"]
    expected = {"a1": float(difference), "a2": float(-difference)}
    if actual != expected or _slot_values(info.get("match_reward"), "match_reward") != expected \
            or _slot_values(info.get("rl_reward"), "rl_reward") != expected \
            or _slot_values(info.get("safety_cost"), "safety_cost") != {s: 0. for s in SLOTS}:
        raise ValueError("Only score-difference increments, without terminal or safety bonus, are allowed")
    base = info.get("base_interaction_profile")
    if base is not None and not _same_value(base, _trusted_profile(version)["base_profile"]):
        raise ValueError("Timed base physics profile differs from bound source")
    reviewed = {"reward_contract", "match_reward", "rl_reward", "safety_cost",
        "timed_scoring_profile", "base_interaction_profile", "source_settlement"}
    _reject_nested_reward_channels(info, reviewed=reviewed)
    return {"match_reward": expected, "safety_cost": {s: 0. for s in SLOTS}}
