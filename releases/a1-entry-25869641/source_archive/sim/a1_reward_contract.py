"""Validate the existing shared referee rewards, without generating rewards.

This opt-in boundary check is independent of skill IDs, attack/defence labels,
curriculum roles and policy family.  It detects forged bonuses or inconsistent
settlement metadata; it does not prove that the upstream physical event really
happened, prevent strategic safety-stop exploitation, or certify a learned
policy.  The stateful environment remains responsible for one settlement per
round and for rejecting steps after termination.

The accepted statuses are those emitted by the shared training referee and
``A2Env``.  The only non-match component is the explicitly approved *candidate*
common mechanical safety cost of 0.25.  Accepting its format does not adopt the
candidate for final competition or change any physics/scoring rule.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import math
from numbers import Integral
from numbers import Real


CONTRACT_VERSION = "shared_physical_reward_contract_v1"
INTERACTION_CONTRACT_VERSION = "shared_physical_reward_contract_v2_interaction"
TIMED_CONTRACT_VERSION = "shared_timed_score_difference_reward_v1"
SUPPORTED_CONTRACT_VERSIONS = frozenset((CONTRACT_VERSION, INTERACTION_CONTRACT_VERSION,
                                         TIMED_CONTRACT_VERSION))
SLOTS = ("a1", "a2")
MECHANICAL_SAFETY_COST = .25
_STATUSES = frozenset(("ongoing", "timeout", "double_touch", "target_win",
                       "foul_win", "double_foul", "ambiguous_foul",
                       "mechanical_safety_stop"))
_REWARD_FIELDS = frozenset(("match_reward", "safety_cost", "rl_reward",
                            "reward_sum", "zero_sum_reward", "valid_for_reward"))


def _number(value, label):
    # In particular, bool is a Real in Python but is not a numeric reward.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number, not a boolean")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _slot_values(value, label):
    if not isinstance(value, Mapping) or set(value) != set(SLOTS):
        raise ValueError(f"{label} must contain exactly physical slots a1 and a2")
    return {slot: _number(value[slot], f"{label}.{slot}") for slot in SLOTS}


def _validate_reward_step(rewards, done, info, *, expected_cost_override=None,
                          extra_reward_fields=()):
    """Return detached ``match_reward``/``safety_cost`` after strict checks.

    ``info`` may carry unrelated action/contact diagnostics, but may not add an
    unrecognised reward, cost or bonus component.  If either split component
    is present, both must be present and equal the existing referee outcome.
    Mechanical stops always require that explicit split.  Invalid/unknown
    statuses are rejected rather than converted into zero-reward samples.

    This checks reported settlement consistency only: event attribution and
    the physical attack/parry evidence still require their independent audits.
    """
    if type(done) is not bool:
        raise ValueError("done must be an explicit boolean")
    if not isinstance(info, Mapping):
        raise ValueError("info must be a settlement mapping")
    status = info.get("status")
    if not isinstance(status, str) or status not in _STATUSES:
        raise ValueError("Unknown or invalid shared-referee status")
    actual = _slot_values(rewards, "rewards")

    # Reserve reward-bearing fields so a wrapper cannot quietly attach a new
    # shaping channel while claiming this contract.  Ordinary action names,
    # counts, contact tags and curriculum metadata are intentionally ignored.
    for key in info:
        if isinstance(key, str) and key not in _REWARD_FIELDS.union(extra_reward_fields) and \
                {"reward", "rewards", "cost", "costs", "bonus", "bonuses"}.intersection(key.lower().split("_")):
            raise ValueError(f"Unexpected reward component: {key}")
    for flag in ("invalid", "numerical_fault", "evidence_fault"):
        if flag in info and (type(info[flag]) is not bool or info[flag]):
            raise ValueError(f"{flag} cannot produce an accepted reward sample")
    if "valid_for_reward" in info and info["valid_for_reward"] is not True:
        raise ValueError("Settlement is not valid for reward")
    for field in ("numerical_faults", "evidence_errors"):
        if field in info and (not isinstance(info[field], (list, tuple)) or info[field]):
            raise ValueError(f"{field} must be an empty evidence collection")

    expected_done = status != "ongoing"
    if done != expected_done:
        raise ValueError("Termination contradicts shared-referee status")
    for flag in ("terminal", "done"):
        if flag in info and (type(info[flag]) is not bool or info[flag] != done):
            raise ValueError(f"{flag} contradicts done")

    winner_fields = [info[key] for key in ("winner", "match_winner") if key in info]
    if status in ("target_win", "foul_win"):
        if not winner_fields or any(value not in SLOTS for value in winner_fields) or \
                any(value != winner_fields[0] for value in winner_fields):
            raise ValueError("A win needs one consistent physical-slot winner")
        winner = winner_fields[0]
        expected_match = {slot: 1. if slot == winner else -1. for slot in SLOTS}
    else:
        if any(value is not None for value in winner_fields):
            raise ValueError("This shared-referee status has no match winner")
        value = -1. if status in ("double_foul", "ambiguous_foul") else 0.
        expected_match = {slot: value for slot in SLOTS}
    expected_cost = {slot: MECHANICAL_SAFETY_COST if status == "mechanical_safety_stop" else 0.
                     for slot in SLOTS}
    if expected_cost_override is not None:
        expected_cost = dict(expected_cost_override)
    expected_total = {slot: expected_match[slot] - expected_cost[slot] for slot in SLOTS}
    if actual != expected_total:
        raise ValueError("Returned rewards differ from the shared physical settlement")

    has_match, has_cost = "match_reward" in info, "safety_cost" in info
    if has_match != has_cost or (status == "mechanical_safety_stop" and not has_match):
        raise ValueError("Both explicit match_reward and safety_cost are required for a split")
    if has_match:
        match = _slot_values(info["match_reward"], "match_reward")
        cost = _slot_values(info["safety_cost"], "safety_cost")
        if match != expected_match or cost != expected_cost:
            raise ValueError("Unexpected match reward or safety cost component")
        if any(actual[slot] != match[slot] - cost[slot] for slot in SLOTS):
            raise ValueError("Returned reward must equal match reward minus safety cost")
    if "rl_reward" in info and _slot_values(info["rl_reward"], "rl_reward") != actual:
        raise ValueError("rl_reward contradicts returned rewards")
    if "reward_sum" in info and _number(info["reward_sum"], "reward_sum") != sum(actual.values()):
        raise ValueError("reward_sum contradicts returned rewards")
    if "zero_sum_reward" in info and (type(info["zero_sum_reward"]) is not bool or
                                      info["zero_sum_reward"] != (sum(actual.values()) == 0.)):
        raise ValueError("zero_sum_reward contradicts returned rewards")
    return {"match_reward": dict(expected_match), "safety_cost": dict(expected_cost)}


def _same_value(value, expected, depth=0):
    """Strict, bounded equality for known JSON-like settlement provenance."""
    if depth > 24 or type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same_value(value[key], item, depth+1) for key, item in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(value) == len(expected) and all(
            _same_value(left, right, depth+1) for left, right in zip(value, expected))
    if isinstance(expected, Real) and not isinstance(expected, bool):
        return math.isfinite(float(value)) and value == expected
    return value == expected


@lru_cache(maxsize=1)
def _trusted_event_policy():
    # Lazy: the v1 contract keeps its original dependency and I/O behavior.
    # These frozen identities are local source bindings, not caller-selected
    # versions. Environment/reset and the outer run closure still own source
    # integrity; metadata alone cannot prove a physical event really happened.
    from .shared_tick_mechanical_candidate import ROOT, load_shared_tick_candidate
    return load_shared_tick_candidate(ROOT/"config/shared_tick_mechanical_candidate_v1.json")


@lru_cache(maxsize=2)
def _trusted_training_profile(profile_version=None):
    from .interaction_training import (DEFAULT_PATH, RECOVERY_TRAINING_PATH,
        VERSION, RECOVERY_VERSION, load_interaction_profile)
    # Metadata chooses only between two locally bound, explicitly supported
    # definitions. It cannot supply an arbitrary path, profile or reward rule.
    if profile_version is None or profile_version == VERSION:
        path = DEFAULT_PATH
    elif profile_version == RECOVERY_VERSION:
        path = RECOVERY_TRAINING_PATH
    else:
        raise ValueError("Unsupported trusted interaction training profile")
    return load_interaction_profile(path).identity()


def _validate_research_metadata(info):
    fields = ("reward_contract", "interaction_profile", "research_training_authorized")
    if not any(key in info for key in fields):
        return False
    reported = info.get("interaction_profile")
    profile_version = reported.get("profile_version") if isinstance(reported, dict) else None
    if (not all(key in info for key in fields)
            or info["reward_contract"] != INTERACTION_CONTRACT_VERSION
            or info["research_training_authorized"] is not True
            or not isinstance(profile_version, str)
            or not _same_value(reported, _trusted_training_profile(profile_version))):
        raise ValueError("Interaction research reward metadata needs the exact trusted profile")
    if "final_competition_rule" in info and info["final_competition_rule"] is not False:
        raise ValueError("Research reward contract does not adopt final competition rules")
    return True


def _reject_nested_reward_channels(value, *, reviewed=(), depth=0, path=()):
    """Do not hide a new shaping field inside an unreviewed diagnostic map."""
    if depth > 24:
        raise ValueError("Unverifiable nested reward metadata depth")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if depth == 0 and key in reviewed:
                continue
            if path == ("interaction_validity",) and key == "changes_physics_or_reward":
                if item is not False:
                    raise ValueError("Interaction validity cannot change physics or rewards")
                continue
            if isinstance(key, str) and {"reward", "rewards", "cost", "costs", "bonus", "bonuses"}.intersection(
                    key.lower().split("_")):
                raise ValueError("Unexpected nested reward component: "+key)
            _reject_nested_reward_channels(item, depth=depth+1, path=(*path, key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_nested_reward_channels(item, depth=depth+1, path=(*path, "[]"))


def _validate_interaction_settlement(info, *, research):
    """Check the complete, causal candidate result, not a cost-shaped alias.

    This recomputes only pure settlement from reported same-tick events. It does
    not step/modify physics, infer blame from joint owners, or waive hard faults.
    Unknown fields inside the source/event/identity are rejected by exact
    comparison, while unrelated top-level action diagnostics remain harmless.
    """
    from .shared_tick_mechanical_candidate import VERSION
    from .training_contacts import TrainingEnvironmentError

    policy = _trusted_event_policy()
    if not _same_value(info.get("policy_identity"), policy.identity()):
        raise ValueError("Interaction settlement needs the exact trusted event-policy identity")
    tick = info.get("physics_tick")
    if isinstance(tick, bool) or not isinstance(tick, Integral) or tick < 1:
        raise ValueError("Interaction settlement needs a positive native physics tick")
    # Common preparation legitimately offsets match_tick. It must not offset
    # any native/referee alias, including an optional wrapper's native_tick.
    for key in ("tick", "native_tick"):
        if key in info and (isinstance(info[key], bool) or not isinstance(info[key], Integral)
                            or info[key] != tick):
            raise ValueError("Interaction settlement has inconsistent native event ticks")
    for key in ("original_faults", "contact_verdicts", "target_hits_this_tick"):
        if not isinstance(info.get(key), list):
            raise ValueError("Complete concrete interaction event collections are required")
    try:
        expected = policy.settle(info["original_faults"], finite_native=True, tick=tick,
            contact_verdicts=info["contact_verdicts"], hit_agents=info["target_hits_this_tick"],
            numerical_faults=info.get("numerical_faults"), evidence_errors=info.get("evidence_errors"))
    except (TrainingEnvironmentError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Interaction event evidence is not a valid shared settlement") from exc

    # A live instance explicitly records deployment without rewriting the
    # historical policy definition. No other candidate field may be omitted or
    # changed. In particular nested rewards and contact/tick IDs stay exact.
    overridden = {"live_runner_changed", "deployment"}
    for key, value in expected.items():
        if key not in overridden and (key not in info or not _same_value(info[key], value)):
            raise ValueError("Incomplete or inconsistent interaction settlement: "+key)
    if info.get("rule_version") != VERSION:
        raise ValueError("Unexpected interaction settlement version")
    live = info.get("live_runner_changed")
    deployment = info.get("deployment")
    if live is False:
        if deployment != expected["deployment"] or research:
            raise ValueError("Candidate definition cannot claim a live research deployment")
    elif live is True:
        from .interaction_candidate_env import VERSION as DIAGNOSTIC_VERSION
        research_version = (info["interaction_profile"]["profile_version"] if research else None)
        if (info.get("candidate_hooks_active") is not True
                or info.get("default_runners_changed") is not False
                or info.get("policy_definition_live_runner_changed") is not False
                or info.get("interaction_candidate_only") is not True
                or info.get("interaction_candidate_version") != (
                    research_version if research else DIAGNOSTIC_VERSION)
                or deployment != ("authorized_research_training_only" if research
                                  else "explicit_opt_in_diagnostic_only")):
            raise ValueError("Inconsistent explicit interaction deployment metadata")
    else:
        raise ValueError("Interaction deployment must retain an explicit Boolean live marker")
    return expected["safety_cost"]


def validate_reward_step(rewards, done, info, *, contract_version=CONTRACT_VERSION):
    """Validate one reported outcome under an explicitly selected contract.

    The default v1 remains unchanged. Opt-in v2 additionally accepts a trusted
    same-native-tick shared result plus the independent common .25 safety cost;
    it never selects its own version from ``info``. Ordinary sparse legacy
    settlements remain valid under v2 with no extra mechanical cost. If research
    deployment metadata is present, its full locally bound profile is mandatory.
    This is not event authentication, stateful once-only settlement, final rule
    adoption, action shaping, or a certificate of learned attack/defence quality.
    """
    if not isinstance(contract_version, str) or contract_version not in SUPPORTED_CONTRACT_VERSIONS:
        raise ValueError("Unsupported shared reward contract version")
    if contract_version == TIMED_CONTRACT_VERSION:
        from .timed_reward_contract import validate_timed_reward_step
        return validate_timed_reward_step(rewards, done, info)
    if contract_version == CONTRACT_VERSION:
        return _validate_reward_step(rewards, done, info)
    if not isinstance(info, Mapping):
        raise ValueError("info must be a settlement mapping")
    research = _validate_research_metadata(info)
    candidate_fields = ("source_settlement", "mechanical_event", "simultaneous_mechanical_event",
                        "match_result_status", "mechanical_safety_cost_attribution")
    has_candidate = any(key in info for key in candidate_fields)
    expected_cost = None
    allowed = {"reward_contract"} if research else set()
    if has_candidate:
        expected_cost = _validate_interaction_settlement(info, research=research)
        allowed.add("mechanical_safety_cost_attribution")
    elif info.get("status") == "mechanical_safety_stop":
        raise ValueError("Interaction mechanical cost requires complete trusted event provenance")
    reviewed = set(_REWARD_FIELDS).union(allowed)
    if research:
        reviewed.add("interaction_profile")  # Exact identity already checked.
    if has_candidate:
        reviewed.update(("policy_identity", "source_settlement", "mechanical_event"))
    _reject_nested_reward_channels(info, reviewed=reviewed)
    return _validate_reward_step(rewards, done, info, expected_cost_override=expected_cost,
                                 extra_reward_fields=allowed)
