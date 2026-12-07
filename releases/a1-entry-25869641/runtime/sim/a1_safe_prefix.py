"""Conservative learning boundary for an explicitly identified native cutoff.

The native simulator still stops at the original fault tick. The entire last
control interval is excluded; its observation, points and selected action are
diagnostics only. Returns bootstrap from the preceding trusted observation.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import torch


VERSION = "previous_control_observation_safety_prefix_v1"


def finish_sword_arm_prefix(*, env, learner, learner_slot, prior_obs, final_obs,
                           info, done, rows, pending, new_choice, evidence,
                           initial_time, reset_time, preparation_seconds, steps,
                           bootstrap_enabled):
    from .a1_graph_train import InvalidRound, _plain, _time, weights_sha, DISCOUNT_SECONDS
    from .sword_arm_safety_cutoff import CONTACT_VERSION, validate_cutoff_info

    guard = getattr(env, "sword_arm_safety_policy", None)
    try:
        if guard is None:
            raise ValueError("Safety cutoff requires the explicitly installed source-bound candidate")
        if "round_isolation" in info:
            from .round_isolation import validate_isolation_info
            validated_cutoff = validate_isolation_info(info, guard)
            if validated_cutoff["disposition"] != "keep_prefix":
                raise ValueError("Whole-round discard cannot retain a prefix")
        else:
            validated_cutoff = validate_cutoff_info(info, guard)
        if done is not True and not (isinstance(done, np.bool_) and bool(done)):
            raise ValueError("Native cutoff must terminate this episode")
        now, stopped = _time(prior_obs), _time(final_obs)
        elapsed = stopped - now
        if not 0. < elapsed <= .020000001 or abs(elapsed/.001-round(elapsed/.001)) > 1e-7:
            raise ValueError("Safety stop must be inside the current native control interval")
        if abs(float(info.get("match_time_s", info["time_s"]))-stopped) > 1e-8:
            raise ValueError("Native safety and returned observation clocks differ")
        native_tick = info["tick"]
        native_time = float(info["time_s"])
        if (type(native_tick) is not int or abs(native_time-native_tick*.001) > 1e-8
                or now < initial_time or initial_time < reset_time):
            raise ValueError("Invalid exact native or trusted-prefix clock")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise InvalidRound("Rejected safety-prefix evidence: " + str(exc)) from exc

    # The just-selected choice has no trusted outcome or elapsed time. Keep
    # its request for audit, but never count it as a PPO training sample.
    excluded_choice = None
    if new_choice:
        if pending is None or pending["start_s"] != now or not evidence["decisions"]:
            raise InvalidRound("Missing boundary choice to exclude")
        excluded_choice = evidence["decisions"].pop()
        if excluded_choice["time_s"] != now:
            raise InvalidRound("Boundary choice is not at the trusted cutoff")
        metrics = evidence["choice_metrics"]
        metrics["actual_choice_ticks"] -= 1
        metrics["chosen_wait_ticks" if pending["action"] == 0 else "chosen_nonzero_ticks"] -= 1
        for field, key in (("chosen_action_counts", str(pending["action"])),
                           ("node_choice_counts", str(prior_obs[learner_slot]["node_idx"]))):
            metrics[field][key] -= 1
            if metrics[field][key] == 0:
                del metrics[field][key]
        pending = None
    elif pending is not None:
        duration = now-pending["start_s"]
        if duration <= 0:
            raise InvalidRound("Trusted pending choice has no positive duration")
        pending["duration_s"] = duration
        rows.append(pending)

    terminal = copy.deepcopy(info)
    terminal.update(status="safety_aborted", original_candidate_status=info["status"],
                    terminal=True, invalid=False, valid_for_learning=False,
                    winner=None, match_winner=None,
                    safety_causal_attribution_available=False,
                    interruption_reason="identified_sword_arm_depth_cutoff")
    if validated_cutoff.get("version") == CONTACT_VERSION:
        terminal.update(interruption_reason="identified_sword_contact_depth_cutoff",
            contact_categories=sorted(set(validated_cutoff["classification"]["contact_categories"])))
    elif "round_isolation" in info:
        terminal.update(interruption_reason="identified_finite_physical_safety_cutoff",
            contact_categories=copy.deepcopy(validated_cutoff["classification"]["contact_categories"]))
    evidence.update(status="complete", steps=steps, duration_s=stopped-initial_time,
                    match_sim_seconds=stopped-reset_time,
                    charged_physical_seconds=preparation_seconds+stopped-reset_time,
                    termination=_plain(terminal), last_info=_plain(terminal),
                    decision_count=len(evidence["decisions"]), complete_match=False,
                    valid_prefix_duration_s=now-initial_time,
                    excluded_control_seconds=elapsed,
                    excluded_boundary_choice=_plain(excluded_choice),
                    excluded_control_interval=dict(start_s=now, end_s=stopped,
                        observations_used_for_learning=False, rewards_used_for_learning=False,
                        scoring_used_for_learning=False),
                    prefix_boundary_version=VERSION,
                    prefix_boundary="previous_control_observation")
    if not bootstrap_enabled or not rows:
        evidence.update(learning_eligible=False,
                        learning_mode="safety_truncated_no_choice" if bootstrap_enabled
                                      else "safety_excluded_full_match_mode",
                        excluded_real_decisions=len(rows),
                        learning_exclusion_reason="no_trusted_choice_before_cutoff" if not rows
                                                 else "prefix_bootstrap_not_enabled")
        return []
    if len(rows) != evidence["decision_count"]:
        raise InvalidRound("Trusted prefix choice/row count differs")
    try:
        features, _, _ = learner.encoder.encode(prior_obs[learner_slot])
        with torch.no_grad():
            _, value = learner(features)
        if not isinstance(value, torch.Tensor) or value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError("Finite scalar trusted-boundary critic required")
        future = float(value.item())
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise InvalidRound("Invalid trusted-prefix bootstrap: " + str(exc)) from exc
    evidence.update(learning_eligible=True, learning_mode="safety_truncated_bootstrap",
                    bootstrap_value=future, bootstrap_time_s=now,
                    bootstrap_native_tick=native_tick-int(round(elapsed/.001)),
                    bootstrap_native_time_s=native_time-elapsed,
                    bootstrap_features=features.tolist(),
                    bootstrap_feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                    bootstrap_policy_weights_sha256=weights_sha(learner),
                    bootstrap_encoder=learner.encoder.metadata(),
                    bootstrap_own_ready=bool(prior_obs[learner_slot]["ready"]),
                    bootstrap_discount_seconds=DISCOUNT_SECONDS,
                    bootstrap_source="frozen_rollout_critic_on_previous_trusted_control_observation",
                    bootstrap_is_observed_future=False,
                    bootstrap_approximation_risk="Value extrapolation; safety cutoff is not a rewarded outcome")
    for row in reversed(rows):
        if row["duration_s"] <= 0 or row["start_s"]+row["duration_s"] > now+1e-8:
            raise InvalidRound("A PPO row reaches the excluded native interval")
        future = row["discounted_reward"]+math.exp(-row["duration_s"]/DISCOUNT_SECONDS)*future
        row["return"] = future
    return rows


def finish_isolated_round_discard(*, env, prior_obs, info, done, rows, pending,
                                  evidence, initial_time, reset_time,
                                  preparation_seconds, steps):
    """Discard every sample in one confirmed local failure; never call a critic."""
    from .a1_graph_train import InvalidRound, _plain, _time
    from .round_isolation import validate_isolation_info, DISCARD_STATUS
    try:
        guard=getattr(env,"round_isolation_policy",None)
        if guard is None or done is not True:
            raise ValueError("Explicit terminal round-isolation policy required")
        record=validate_isolation_info(info,guard)
        if record["disposition"]!="discard_episode":
            raise ValueError("Only confirmed whole-round discard is accepted here")
        frame=record["evidence"]
        stopped=(frame["native_tick"]-frame["competitive_origin_tick"])*.001
        now=_time(prior_obs)
        if not 0<=stopped-now<=.020000001 or now<initial_time or initial_time<reset_time:
            raise ValueError("Discarded native interval is not the current control interval")
    except (ValueError,TypeError,KeyError,AttributeError) as exc:
        raise InvalidRound("Rejected whole-round isolation evidence: "+str(exc)) from exc
    terminal=copy.deepcopy(info)
    terminal.update(status=DISCARD_STATUS,original_candidate_status=info["status"],
        terminal=True,invalid=False,valid_for_learning=False,winner=None,match_winner=None,
        match_time_s=stopped,requires_environment_rebuild=True,
        interruption_reason=record["classification"]["reason"])
    evidence.update(status="complete",steps=steps,duration_s=stopped-initial_time,
        match_sim_seconds=stopped-reset_time,
        charged_physical_seconds=preparation_seconds+stopped-reset_time,
        termination=_plain(terminal),last_info=_plain(terminal),complete_match=False,
        learning_eligible=False,learning_mode=DISCARD_STATUS,
        requires_environment_rebuild=True,decision_count=len(evidence["decisions"]),
        excluded_real_decisions=len(evidence["decisions"]),
        discarded_learning_rows=len(rows)+(pending is not None),
        bootstrap_safety_truncation=False,learning_exclusion_reason="whole_round_untrusted_native_or_contact_evidence",
        valid_prefix_duration_s=0.,all_round_observations_excluded_from_learning=True)
    return []
