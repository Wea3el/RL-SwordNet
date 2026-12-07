"""Complete-round PPO runner for the new A1 graph.

This is not a claim of trained attack/defence or a long-training scheduler.
Single CPU worker, independent frozen historical opponents (or an explicitly
versioned mixed-opponent exposure pilot), physical rewards only, and fail-fast
rejection of the whole pending batch on invalid evidence.
Resume is exact only at a completed optimizer-update boundary. Long budgets
require explicit opt-in; that is infrastructure support, not physics admission.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib.metadata import version as package_version
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Callable

import numpy as np
import torch

from .a1_graph_policy import ENCODER_VERSION, GraphEncoder, GraphPolicy
from .a1_encoder_factory import build_encoder


TRAINER_VERSION = "a1_graph_complete_round_selfplay_ppo_v7"
CHECKPOINT_VERSION = "a1_graph_update_boundary_v7"
DISCOUNT_SECONDS = 120.
SLOTS = ("a1", "a2")


class InvalidRound(RuntimeError):
    """A numerical/evidence failure is not a policy loss or replacement round."""


class TrainingInterrupted(RuntimeError):
    """An operational stop is neither a completed match nor invalid physics."""


class _UnresolvedContactAudit:
    """Bounded v3 evidence only: never changes actions, rewards, or stopping.

    Counts and the stream digest include every validated event. Distinct IDs
    and components are exact only while their explicit storage caps hold;
    overflow is reported as a lower bound, never silently called complete.
    """
    MAX_IDS = 128
    MAX_COMPONENTS = 128
    MAX_REPRESENTATIVES = 8
    MAX_REPRESENTATIVE_BYTES = 8192
    MAX_VISIBLE_ID_CHARS = 256

    def __init__(self):
        self._ids, self._components = {}, {}
        self._digest = hashlib.sha256()
        self.summary = dict(version="bounded_unresolved_contact_episode_audit_v1",
            event_count=0, native_intervals=0, first_tick=None, last_tick=None,
            last_interval_end_tick=None, awarded_points_total=0,
            all_awarded_points_zero=True, unique_contact_ids_lower_bound=0,
            unique_contact_ids_complete=True, unique_component_pairs_lower_bound=0,
            unique_component_pairs_complete=True, untracked_id_occurrences=0,
            untracked_component_occurrences=0, contact_ids=[], component_pairs=[],
            first_representatives=[], last_representatives=[],
            event_stream_sha256=self._digest.hexdigest(),
            limits=dict(contact_ids=self.MAX_IDS, component_pairs=self.MAX_COMPONENTS,
                first_representatives=self.MAX_REPRESENTATIVES,
                last_representatives=self.MAX_REPRESENTATIVES,
                representative_json_bytes=self.MAX_REPRESENTATIVE_BYTES),
            raw_list_not_retained=True, affects_reward_or_termination=False)

    @staticmethod
    def _record(table, key, rows, value, tick, cap):
        if key in table:
            row = table[key]
            row["event_count"] += 1
            row["last_tick"] = tick
            return True
        if len(table) >= cap:
            return False
        row = dict(value, event_count=1, first_tick=tick, last_tick=tick)
        table[key] = row
        rows.append(row)
        return True

    def add(self, events, end_tick):
        from .timed_reward_contract import _validated_unresolved_reviews
        from .settled_contact_ledger import canonical_component_pair
        if isinstance(end_tick, (bool, np.bool_)) or not isinstance(end_tick, (int, np.integer)) or end_tick < 1:
            raise ValueError("Positive native audit interval end tick required")
        # Validate the full incoming interval even after storage is saturated.
        # A later malformed event must not disappear behind the summary caps.
        _validated_unresolved_reviews(events, end_tick)
        previous = self.summary["last_interval_end_tick"]
        if previous is not None and end_tick <= previous:
            raise ValueError("Unresolved-contact audit interval did not advance")
        if previous is not None and any(event["tick"] <= previous for event in events):
            raise ValueError("Unresolved-contact audit event was reused across native intervals")
        self.summary["native_intervals"] += 1
        self.summary["last_interval_end_tick"] = int(end_tick)
        for event in events:
            raw = json.dumps(_plain(event), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            digest = hashlib.sha256(raw).hexdigest()
            self._digest.update(raw); self._digest.update(b"\n")
            tick, identity = int(event["tick"]), event["contact_id"]
            component = canonical_component_pair(event["source_verdict"]["component_pair"])
            self.summary["event_count"] += 1
            if self.summary["first_tick"] is None:
                self.summary["first_tick"] = tick
            self.summary["last_tick"] = tick
            identity_sha = hashlib.sha256(identity.encode()).hexdigest()
            visible = dict(contact_id=identity[:self.MAX_VISIBLE_ID_CHARS],
                contact_id_sha256=identity_sha,
                contact_id_truncated=len(identity) > self.MAX_VISIBLE_ID_CHARS)
            if not self._record(self._ids, identity_sha, self.summary["contact_ids"],
                                visible, tick, self.MAX_IDS):
                self.summary["unique_contact_ids_complete"] = False
                self.summary["untracked_id_occurrences"] += 1
            if not self._record(self._components, component, self.summary["component_pairs"],
                                dict(component_pair=_plain(component)), tick, self.MAX_COMPONENTS):
                self.summary["unique_component_pairs_complete"] = False
                self.summary["untracked_component_occurrences"] += 1
            representative = dict(tick=tick, **visible, event_sha256=digest,
                                  full_event_preserved=len(raw) <= self.MAX_REPRESENTATIVE_BYTES)
            if representative["full_event_preserved"]:
                representative["event"] = _plain(event)
            else:
                representative["component_pair"] = _plain(component)
                representative["note"] = "Oversized event represented by complete canonical SHA256 only"
            first, last = self.summary["first_representatives"], self.summary["last_representatives"]
            if len(first) < self.MAX_REPRESENTATIVES:
                first.append(representative)
            last.append(representative)
            if len(last) > self.MAX_REPRESENTATIVES:
                del last[0]
        self.summary["unique_contact_ids_lower_bound"] = len(self._ids) + int(not self.summary["unique_contact_ids_complete"])
        self.summary["unique_component_pairs_lower_bound"] = len(self._components) + int(not self.summary["unique_component_pairs_complete"])
        self.summary["event_stream_sha256"] = self._digest.hexdigest()


class StopRequest:
    def __init__(self):
        self.reason = None

    def signal(self, signum, frame):
        # Never raise asynchronously inside an optimizer or atomic file write.
        self.reason = signal.Signals(signum).name

    def check(self):
        if self.reason is not None:
            raise TrainingInterrupted(self.reason)


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _json_atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(_plain(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def _torch_atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("wb") as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def _digest(value):
    raw = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def weights_sha(policy):
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        digest.update(name.encode()); digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _copy_weights(policy):
    return {name: tensor.detach().cpu().clone() for name, tensor in policy.state_dict().items()}


def _snapshot(policy):
    return dict(id=weights_sha(policy), state_dict=_copy_weights(policy))


def _source_identity():
    base = Path(__file__).resolve().parents[1]
    # Conservative source/config closure, including transitive local imports.
    # An unrelated simulator edit can reject a resume; never silently omit a
    # dependency merely to make a checkpoint appear compatible.
    paths = set((base / "sim").glob("**/*.py"))
    paths.update((base / "plan1_skills").glob("**/*.py"))
    paths.update(base / "motion_skills/plan1" / name
                 for name in ("manifest.json", "SOURCES.md", "README.md"))
    paths.update((base / "config").glob("**/*.json"))
    paths.update((base / "assets/a1_pose_bank_v1").glob("**/*"))
    paths.update(base.glob("requirements*.txt"))
    return {str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths) if path.is_file()}


def _archive_sources(folder, identity):
    base = Path(__file__).resolve().parents[1]
    archive = folder / "source_archive"
    archive.mkdir()
    for name, expected in identity.items():
        raw = (base / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise InvalidRound(f"Source changed before archival: {name}")
        target = archive / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    _json_atomic(archive / "manifest.json", identity)


def _env_identity(env):
    value = getattr(env, "contract_identity", None)
    if value is None:
        value = getattr(env, "identity", None)
    if callable(value):
        value = value()
    if not isinstance(value, dict) or not value:
        raise ValueError("Environment must expose an explicit nonempty contract identity")
    return _plain(value)


def _build_encoder(env, obs):
    return build_encoder(env, obs)


def _invalid_info(info):
    if not isinstance(info, dict):
        return True
    if info.get("invalid") or info.get("numerical_fault") or info.get("evidence_fault"):
        return True
    return info.get("status") in ("invalid", "numerical_fault", "evidence_fault", "invalid_round")


def _reward_components(rewards, done, info):
    """Validate optional safety costs independently from match rewards.

    A mechanical safety stop is a completed training sample, never a match
    winner or a reason to manufacture score. Legacy environments without an
    explicit split retain their exact match-reward interpretation.
    """
    mechanical = info.get("status") == "mechanical_safety_stop"
    has_split = "match_reward" in info or "safety_cost" in info
    if mechanical and (not done or info.get("winner") is not None
                       or info.get("match_winner") is not None or not has_split):
        raise InvalidRound("Mechanical stop must terminate without a winner and with explicit reward components")
    if not has_split:
        return dict(rewards), {s: 0. for s in SLOTS}
    match, cost = info.get("match_reward"), info.get("safety_cost")
    if not isinstance(match, dict) or not isinstance(cost, dict) \
            or set(match) != set(SLOTS) or set(cost) != set(SLOTS):
        raise InvalidRound("Reward components must explicitly name both physical slots")
    for slot in SLOTS:
        if not math.isfinite(float(match[slot])) or not math.isfinite(float(cost[slot])) \
                or float(cost[slot]) < 0.:
            raise InvalidRound("Invalid match reward or safety cost")
        if not math.isclose(float(rewards[slot]), float(match[slot])-float(cost[slot]),
                            rel_tol=0., abs_tol=1e-12):
            raise InvalidRound("Training reward does not equal match reward minus safety cost")
    if mechanical and (any(float(match[s]) != 0. for s in SLOTS)
                       or float(cost["a1"]) <= 0.
                       or float(cost["a1"]) != float(cost["a2"])):
        raise InvalidRound("Mechanical stop must have zero match reward and equal positive safety cost")
    return {s: float(match[s]) for s in SLOTS}, {s: float(cost[s]) for s in SLOTS}


def _time(obs):
    a, b = float(obs["a1"]["time_s"]), float(obs["a2"]["time_s"])
    if not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > 1e-9:
        raise InvalidRound("Nonfinite or inconsistent public observation clock")
    return a


def _record_opponent_diagnostics(opponent, evidence, *, primary=None):
    """Optional debug snapshot, never reward, timing or compatibility input.

    Snapshot I/O/formatting failures cannot invalidate an otherwise trusted
    terminal result. Real physics/evidence exceptions (including wrapped ones)
    and controlled interruptions still propagate. During an existing act()
    failure, retain that primary and attach any snapshot failure separately.
    """
    from .a1_common_preparation import CommonPreparationError
    from .a1_defence_curriculum import DefencePreludeError, DefencePreludeInterrupted
    from .a1_failure_details import add_secondary, attach_failure, describe_failure
    from .training_contacts import TrainingEnvironmentError
    try:
        diagnostics = getattr(opponent, "diagnostics", None)
        if callable(diagnostics):
            snapshot = _plain(diagnostics())
            # Fail here, rather than later poisoning mandatory round storage.
            json.dumps(snapshot, allow_nan=False)
            evidence["reference_diagnostics"] = snapshot
    except BaseException as exc:
        critical = (InvalidRound, TrainingInterrupted, TrainingEnvironmentError,
                    CommonPreparationError, DefencePreludeError, DefencePreludeInterrupted)
        pending, seen, critical_failure = [exc], set(), False
        while pending and len(seen) < 16:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if current is primary:
                continue  # Already classified; not new snapshot evidence.
            if (isinstance(current, (*critical, TimeoutError))
                    or hasattr(current, "details") or hasattr(current, "record")
                    or not isinstance(current, (OSError, TypeError, ValueError,
                                                OverflowError, RecursionError))):
                critical_failure = True
                break
            pending.extend(value for value in (current.__cause__, current.__context__)
                           if value is not None and id(value) not in seen)
        critical_failure = critical_failure or bool(pending)
        diagnostic = dict(
            status="optional_debug_snapshot_unavailable",
            used_for_reward_timing_or_compatibility=False,
            failure_details=describe_failure(exc))
        if primary is not None:
            if critical_failure:
                add_secondary(primary, exc, stage="optional_reference_diagnostics")
            else:
                # An optional formatter must not turn a proven I/O stop into
                # hard-invalid physics merely by failing to print that stop.
                details = describe_failure(primary)
                details.setdefault("optional_diagnostics_failures", []).append(diagnostic)
                attach_failure(primary, details)
            evidence["reference_diagnostics_error"] = diagnostic
            return
        if critical_failure:
            raise  # A wrapped or uninspectable hard fault remains a hard fault.
        evidence["reference_diagnostics_error"] = diagnostic


def collect_round(env, learner, opponent, learner_slot, generators, *, deadline,
                  evidence, clock=time.monotonic, stop_request=None, persist_evidence=None,
                  reset_kwargs=None, strict_reward_contract=False, round_setup=None,
                  reward_contract_version=None, bootstrap_safety_truncation=False):
    """Collect decision-to-decision durations; busy ticks never become actions.

    There need not be a decision at t=0: the actual-ready gate may warm up.
    Only the learner's own choice states enter its PPO batch. The opponent is
    frozen for this entire round, not updated after individual decisions.
    """
    if learner_slot not in SLOTS:
        raise ValueError("Unknown physical slot")
    from .a1_reward_contract import TIMED_CONTRACT_VERSION
    if type(bootstrap_safety_truncation) is not bool:
        raise ValueError("Safety-prefix bootstrapping must be an explicit Boolean")
    if bootstrap_safety_truncation and (not strict_reward_contract or
                                      reward_contract_version != TIMED_CONTRACT_VERSION):
        raise ValueError("Safety-prefix bootstrapping requires the explicit strict timed reward contract")
    if reward_contract_version is not None:
        from .a1_reward_contract import SUPPORTED_CONTRACT_VERSIONS
        if not strict_reward_contract or not isinstance(reward_contract_version, str) \
                or reward_contract_version not in SUPPORTED_CONTRACT_VERSIONS:
            raise ValueError("An explicit supported reward contract requires strict validation")
    opponent_slot = SLOTS[1 - SLOTS.index(learner_slot)]
    obs = env.reset(**(reset_kwargs or {}))
    reset_time = _time(obs)
    preparation = getattr(env, "last_preparation", None)
    preparation_seconds = (float(preparation["charged_physical_seconds"])
                           if isinstance(preparation, dict) else 0.)
    if not math.isfinite(preparation_seconds) or preparation_seconds < 0:
        raise InvalidRound("Invalid common preparation interaction cost")
    evidence.update(reset_observation_time_s=reset_time,
                    common_preparation_sim_seconds=preparation_seconds)
    if preparation is not None:
        evidence["common_preparation"] = _plain(preparation)
    if round_setup is not None:
        obs = round_setup(env=env, obs=obs, opponent=opponent,
                          learner_slot=learner_slot, evidence=evidence,
                          deadline=deadline, stop_request=stop_request,
                          persist_evidence=persist_evidence)
    setup_time = _time(obs) - reset_time
    if setup_time < 0:
        raise InvalidRound("Round setup cannot rewind the simulation clock")
    rows, pending, steps = [], None, 0
    evidence.update(status="running", learner_slot=learner_slot,
                    opponent_slot=opponent_slot, decisions=[], cumulative_reward=0.,
                    setup_sim_seconds=setup_time,
                    charged_physical_seconds=preparation_seconds + setup_time,
                    cumulative_match_reward=0., cumulative_safety_cost=0.,
                    match_reward_by_slot={s: 0. for s in SLOTS},
                    safety_cost_by_slot={s: 0. for s in SLOTS},
                    choice_metrics=dict(actual_choice_ticks=0, chosen_wait_ticks=0,
                                        chosen_nonzero_ticks=0, forced_continue_ticks=0,
                                        chosen_action_counts={}, node_choice_counts={}),
                    action_requests=[], action_trace_format="sparse_nonzero_requests_zero_is_implicit")
    timed = reward_contract_version == TIMED_CONTRACT_VERSION
    unresolved_audit = None
    if timed:
        from .timed_scoring import CONTACT_REVIEW_VERSION
        evidence.update(scoring_events=[], score_timeline=[], uncontrolled_prefix_reward=0.,
                        bootstrap_safety_truncation=bootstrap_safety_truncation)
    if persist_evidence:
        persist_evidence(evidence)
    initial_time = _time(obs)
    while True:
        if clock() >= deadline:
            raise TrainingInterrupted("wall_clock_budget")
        if stop_request:
            stop_request.check()
        now = _time(obs)
        own = learner.act(obs[learner_slot], generator=generators["learner_" + learner_slot])
        try:
            other = opponent.act(obs[opponent_slot], generator=generators["opponent_" + opponent_slot])
        except Exception as exc:
            _record_opponent_diagnostics(opponent, evidence, primary=exc)
            raise
        choice_metrics = evidence["choice_metrics"]
        if own.choice:
            choice_metrics["actual_choice_ticks"] += 1
            choice_metrics["chosen_wait_ticks" if own.action == 0 else "chosen_nonzero_ticks"] += 1
            action_key, node_key = str(own.action), str(obs[learner_slot]["node_idx"])
            choice_metrics["chosen_action_counts"][action_key] = choice_metrics["chosen_action_counts"].get(action_key, 0) + 1
            choice_metrics["node_choice_counts"][node_key] = choice_metrics["node_choice_counts"].get(node_key, 0) + 1
            if pending is not None:
                pending["duration_s"] = now - pending["start_s"]
                if pending["duration_s"] <= 0:
                    raise InvalidRound("Nonpositive decision duration")
                rows.append(pending)
            pending = dict(features=own.features.tolist(), mask=own.mask.tolist(),
                           action=own.action, old_log_prob=own.log_prob,
                           old_value=own.value, start_s=now, discounted_reward=0.,
                           discounted_match_reward=0., discounted_safety_cost=0.)
            evidence["decisions"].append(dict(time_s=now, action=own.action,
                                              mask=own.mask.tolist()))
        else:
            choice_metrics["forced_continue_ticks"] += 1
        actions = {learner_slot: own.action, opponent_slot: other.action}
        if any(actions.values()):
            evidence["action_requests"].append(dict(time_s=now, actions=dict(actions)))
        # The candidate cutoff may bootstrap from this exact pre-step state.
        # Do not rely on a wrapped/native environment never reusing arrays.
        prior_obs = copy.deepcopy(obs) if getattr(env, "sword_arm_safety_policy", None) is not None else obs
        obs, rewards, done, info = env.step(actions)
        steps += 1
        evidence.update(steps=steps, last_time_s=now)
        if getattr(env,"round_isolation_policy",None) is not None and isinstance(info,dict) and (
                info.get("status") in ("sword_arm_safety_cutoff","isolated_round_discard","safety_aborted")
                or "round_isolation" in info):
            # A guard may leave a rejected native safety result unchanged.
            # The new candidate must not fall through to the old final-state
            # bootstrap path when the complete isolation record is absent.
            from .round_isolation import validate_isolation_info
            try:
                isolation_record=validate_isolation_info(info,env.round_isolation_policy)
                expected_status=("sword_arm_safety_cutoff" if isolation_record["disposition"]=="keep_prefix"
                                 else "isolated_round_discard")
                if info.get("status")!=expected_status:
                    raise ValueError("Unconverted native safety result cannot use an isolation fallback")
            except (ValueError,TypeError,KeyError,AttributeError) as exc:
                raise InvalidRound("Rejected isolation result before legacy fallback: "+str(exc)) from exc
        if isinstance(info,dict) and info.get("status")=="isolated_round_discard":
            if not timed or not strict_reward_contract or getattr(env,"round_isolation_policy",None) is None:
                raise InvalidRound("Whole-round discard requires the explicit timed isolation candidate")
            from .a1_safe_prefix import finish_isolated_round_discard
            discarded=finish_isolated_round_discard(env=env,prior_obs=prior_obs,info=info,done=done,
                rows=rows,pending=pending,evidence=evidence,initial_time=initial_time,
                reset_time=reset_time,preparation_seconds=preparation_seconds,steps=steps)
            _record_opponent_diagnostics(opponent,evidence)
            return discarded
        if isinstance(info, dict) and info.get("status") == "sword_arm_safety_cutoff":
            if not timed or not strict_reward_contract:
                raise InvalidRound("Explicit trusted-prefix cutoff requires the timed reward contract")
            from .a1_safe_prefix import finish_sword_arm_prefix
            prefix_rows = finish_sword_arm_prefix(env=env, learner=learner, learner_slot=learner_slot,
                prior_obs=prior_obs, final_obs=obs, info=info, done=done,
                rows=rows, pending=pending, new_choice=own.choice, evidence=evidence,
                initial_time=initial_time, reset_time=reset_time,
                preparation_seconds=preparation_seconds, steps=steps,
                bootstrap_enabled=bootstrap_safety_truncation)
            _record_opponent_diagnostics(opponent, evidence)
            return prefix_rows
        # Validate this step before any fallible diagnostic write. Otherwise an
        # EDQUOT on step 50 could hide an already returned physical invalidity.
        if _invalid_info(info):
            evidence["last_info"] = _plain(info)
            raise InvalidRound("Environment rejected round numerical/evidence validity")
        next_time = _time(obs)
        if next_time <= now:
            raise InvalidRound("Simulation clock did not advance")
        evidence["charged_physical_seconds"] = preparation_seconds + next_time - reset_time
        if not isinstance(done, (bool, np.bool_)):
            raise InvalidRound("Environment must return one Boolean round termination")
        if set(rewards) != set(SLOTS) or any(not math.isfinite(float(rewards[s])) for s in SLOTS):
            raise InvalidRound("Invalid physical reward dictionary")
        if strict_reward_contract:
            from .a1_reward_contract import CONTRACT_VERSION, validate_reward_step
            try:
                validate_reward_step(rewards, done, info,
                    contract_version=reward_contract_version or CONTRACT_VERSION)
            except ValueError as exc:
                evidence["last_info"] = _plain(info)
                raise InvalidRound("Shared-referee reward contract rejected step: " + str(exc)) from exc
        if isinstance(info.get("recovery_diagnostics"), dict):
            # Optional, bounded, last-so-far evidence. It does not enter the
            # policy features, reward, decision timing, or any stopping gate.
            try:
                evidence["recovery_diagnostics"] = _plain(info["recovery_diagnostics"])
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                evidence["recovery_diagnostics_error"] = f"{type(exc).__name__}: {exc}"
        if timed:
            if info.get("timed_scoring_version") == CONTACT_REVIEW_VERSION:
                if unresolved_audit is None:
                    unresolved_audit = _UnresolvedContactAudit()
                    evidence["unresolved_contact_audit"] = unresolved_audit.summary
                try:
                    unresolved_audit.add(info.get("unresolved_contact_events"), info.get("tick"))
                except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                    evidence["last_info"] = _plain(info)
                    raise InvalidRound("Malformed unresolved-contact audit evidence: " + str(exc)) from exc
            evidence["scoring_events"].extend(_plain(info.get("timed_events", [])))
            if info.get("timed_events") or done:
                evidence["score_timeline"].append(dict(time_s=next_time, score=_plain(info["score"])))
        match_reward, safety_cost = _reward_components(rewards, done, info)
        reward = float(rewards[learner_slot])
        evidence["cumulative_reward"] += reward
        evidence["cumulative_match_reward"] += match_reward[learner_slot]
        evidence["cumulative_safety_cost"] += safety_cost[learner_slot]
        for slot in SLOTS:
            evidence["match_reward_by_slot"][slot] += match_reward[slot]
            evidence["safety_cost_by_slot"][slot] += safety_cost[slot]
        if pending is not None:
            discount = math.exp(-(next_time - pending["start_s"]) / DISCOUNT_SECONDS)
            pending["discounted_reward"] += discount * reward
            pending["discounted_match_reward"] += discount * match_reward[learner_slot]
            pending["discounted_safety_cost"] += discount * safety_cost[learner_slot]
        elif timed:
            # No fake action is assigned credit for an outcome before its first
            # real choice. The physical score is retained in the match record.
            evidence["uncontrolled_prefix_reward"] += reward
        elif reward != 0:
            raise InvalidRound("Physical settlement occurred before any actual learner decision")
        if done:
            _record_opponent_diagnostics(opponent, evidence)
            evidence.update(status="complete", steps=steps, duration_s=next_time-initial_time,
                            match_sim_seconds=next_time-reset_time,
                            termination=_plain(info), decision_count=len(evidence["decisions"]))
            if pending is not None:
                pending["duration_s"] = next_time - pending["start_s"]
                rows.append(pending)
            future = 0.
            if timed and info.get("valid_for_learning") is False:
                if info.get("status") != "safety_aborted":
                    raise InvalidRound("Only a validated safety interruption may use a truncated prefix")
                evidence["complete_match"] = False
                if not bootstrap_safety_truncation or not rows:
                    evidence.update(learning_eligible=False,
                        learning_mode=("safety_truncated_no_choice" if bootstrap_safety_truncation
                                       else "safety_excluded_full_match_mode"),
                        learning_exclusion_reason=("no_real_choice_before_safety_cutoff" if not rows
                            else info.get("interruption_reason", "unresolved_safety_interruption")),
                        excluded_real_decisions=len(rows))
                    return []  # No invented action, terminal value, draw, or winner.
                native_tick, native_time = info.get("tick"), info.get("time_s")
                if (isinstance(native_tick, (bool, np.bool_))
                        or not isinstance(native_tick, (int, np.integer)) or native_tick < 1
                        or isinstance(native_time, (bool, np.bool_))
                        or not isinstance(native_time, (int, float, np.integer, np.floating))
                        or not math.isfinite(float(native_time))
                        or abs(float(native_time)-int(native_tick)*.001) > 1e-8):
                    raise InvalidRound("Safety-prefix bootstrap requires a finite exact native cutoff")
                observed_cutoff = info.get("match_time_s", native_time)
                if (isinstance(observed_cutoff, (bool, np.bool_))
                        or not isinstance(observed_cutoff, (int, float, np.integer, np.floating))
                        or not math.isfinite(float(observed_cutoff))
                        or abs(float(observed_cutoff)-next_time) > 1e-8):
                    raise InvalidRound("Safety-prefix public and native cutoff clocks disagree")
                try:
                    features, _, _ = learner.encoder.encode(obs[learner_slot])
                    # Only evaluate V at the final finite observed cutoff. No act(),
                    # action distribution, extra native step, or RNG draw.
                    with torch.no_grad():
                        _, value = learner(features)
                    if not isinstance(value, torch.Tensor) or value.numel() != 1 \
                            or not torch.isfinite(value).all():
                        raise ValueError("Finite scalar cutoff critic value required")
                    future = float(value.item())
                except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                    raise InvalidRound("Invalid safety-prefix bootstrap state/value: " + str(exc)) from exc
                evidence.update(learning_eligible=True, learning_mode="safety_truncated_bootstrap",
                    bootstrap_value=future, bootstrap_time_s=next_time,
                    bootstrap_native_tick=int(native_tick), bootstrap_native_time_s=float(native_time),
                    bootstrap_features=features.tolist(),
                    bootstrap_feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                    bootstrap_feature_max_abs=float(np.max(np.abs(features))),
                    bootstrap_policy_weights_sha256=weights_sha(learner),
                    bootstrap_encoder=learner.encoder.metadata(),
                    bootstrap_own_ready=bool(obs[learner_slot]["ready"]),
                    bootstrap_discount_seconds=DISCOUNT_SECONDS,
                    bootstrap_source="frozen_rollout_critic_on_final_finite_observation",
                    bootstrap_is_observed_future=False,
                    bootstrap_approximation_risk="Critic extrapolation at a busy or out-of-distribution cutoff; not a proven counterfactual continuation",
                    valid_prefix_duration_s=next_time-initial_time)
            elif timed:
                evidence.update(learning_eligible=True, learning_mode="complete_match", complete_match=True)
            if not rows:
                if (timed and getattr(env,"round_isolation_policy",None) is not None
                        and info.get("status")=="timed_complete"):
                    evidence.update(learning_eligible=False,learning_mode="complete_match_no_choice",
                        complete_match=True,learning_exclusion_reason="no_actual_learner_choice")
                    return []
                raise InvalidRound("Complete round had no learner decisions; no fabricated PPO sample")
            for row in reversed(rows):
                if row["duration_s"] <= 0:
                    raise InvalidRound("Nonpositive final decision duration")
                future = row["discounted_reward"] + math.exp(-row["duration_s"] / DISCOUNT_SECONDS) * future
                row["return"] = future
            return rows
        if persist_evidence and steps % 50 == 0:
            persist_evidence(evidence)


def ppo_update(policy, optimizer, rows, *, epochs=2, clip=.2, value_coefficient=.5,
               entropy_coefficient=.001):
    """One small full-batch PPO update, using only completed valid rounds."""
    if not rows:
        raise ValueError("A PPO batch must contain actual decisions")
    features = torch.tensor([r["features"] for r in rows], dtype=torch.float32)
    masks = torch.tensor([r["mask"] for r in rows], dtype=torch.bool)
    actions = torch.tensor([r["action"] for r in rows], dtype=torch.long)
    old_log = torch.tensor([r["old_log_prob"] for r in rows], dtype=torch.float32)
    returns = torch.tensor([r["return"] for r in rows], dtype=torch.float32)
    old_values = torch.tensor([r["old_value"] for r in rows], dtype=torch.float32)
    if not torch.isfinite(torch.cat((features.flatten(), old_log, returns, old_values))).all():
        raise InvalidRound("Nonfinite PPO batch")
    advantage = returns - old_values
    if len(rows) > 1 and advantage.std(unbiased=False) > 1e-8:
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    losses = []
    policy.train()
    for _ in range(epochs):
        log_prob, entropy, values = policy.evaluate(features, actions, masks)
        ratio = (log_prob - old_log).exp()
        objective = torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)
        loss = -objective.mean() + value_coefficient * (values - returns).square().mean() - entropy_coefficient * entropy.mean()
        if not torch.isfinite(loss):
            raise InvalidRound("Nonfinite PPO loss")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
        if not torch.isfinite(norm):
            raise InvalidRound("Nonfinite PPO gradient")
        optimizer.step()
        if not all(torch.isfinite(p).all() for p in policy.parameters()):
            raise InvalidRound("Nonfinite PPO parameter")
        losses.append(float(loss.detach()))
    policy.eval()
    return dict(decisions=len(rows), epochs=epochs, losses=losses,
                mean_return=float(returns.mean()), reward_source="environment_physical_settlement_only")


def _validate(updates, episodes_per_update, episode_s, seed, max_wall_seconds, long_run=False):
    if type(long_run) is not bool:
        raise ValueError("long_run must be Boolean")
    if type(updates) is not int or not 1 <= updates <= (1_000_000 if long_run else 8):
        raise ValueError("updates outside the explicit run-mode budget")
    if type(episodes_per_update) is not int or episodes_per_update not in (2, 4, 6, 8):
        raise ValueError("episodes-per-update must be an even integer in 2..8")
    if not long_run and updates * episodes_per_update > 32:
        raise ValueError("At most32 complete episodes per bounded run")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer in 0..2**31-1")
    if not math.isfinite(episode_s) or not .2 <= episode_s <= 120:
        raise ValueError("episode-s must be finite in .2..120")
    if not math.isfinite(max_wall_seconds) or not 1 <= max_wall_seconds <= (30*86400 if long_run else 3600):
        raise ValueError("max-wall-seconds must be finite within the explicit run-mode budget")


def run_training(scene, package, run, *, updates=1, episodes_per_update=2, episode_s=30.,
                 seed=0, resume=None, max_wall_seconds=600., env_factory: Callable | None=None,
                 long_run=False, stop_request=None, contact_profile=None, attack_patch=None,
                 action_subset=None, mechanical_stop_policy=None, curriculum=None,
                 strict_reward_contract=False):
    _validate(updates, episodes_per_update, episode_s, seed, max_wall_seconds, long_run)
    if type(strict_reward_contract) is not bool:
        raise ValueError("strict_reward_contract must be an explicit Boolean")
    if strict_reward_contract:
        from .a1_reward_contract import CONTRACT_VERSION
        reward_contract = CONTRACT_VERSION
    else:
        reward_contract = None
    stop_request = stop_request or StopRequest()
    selected_profile = None
    if contact_profile is not None:
        from .contact_profile import ContactProfile, load_contact_profile
        selected_profile = (contact_profile if isinstance(contact_profile, ContactProfile)
                            else load_contact_profile(contact_profile))
    selected_patch = None
    if attack_patch is not None:
        from .a1_attack_patch import AttackPatch, load_attack_patch
        selected_patch = (attack_patch if isinstance(attack_patch, AttackPatch)
                          else load_attack_patch(attack_patch, package=package))
        selected_patch.validate()
    selected_subset = None
    if action_subset is not None:
        from .a1_action_subset import ActionSubset, load_action_subset
        selected_subset = (action_subset if isinstance(action_subset, ActionSubset)
                           else load_action_subset(action_subset, package=package))
        selected_subset.validate()
    selected_mechanical_policy = None
    if mechanical_stop_policy is not None:
        from .mechanical_stop import MechanicalStopPolicy, load_mechanical_stop_policy
        selected_mechanical_policy = (mechanical_stop_policy
            if isinstance(mechanical_stop_policy, MechanicalStopPolicy)
            else load_mechanical_stop_policy(mechanical_stop_policy))
        selected_mechanical_policy.validate_source()
    selected_curriculum = None
    if curriculum is not None:
        from .a1_opponents import Curriculum, CurriculumSchedule, load_curriculum
        selected_curriculum = curriculum if isinstance(curriculum, Curriculum) else load_curriculum(curriculum)
        selected_curriculum.validate_source()
        selected_curriculum.validate_budget(0, updates * episodes_per_update,
                                            episode_s, episodes_per_update, max_wall_seconds)
    folder = Path(run).resolve()
    scene, package = Path(scene).resolve(), Path(package).resolve()
    # Output must never mutate source/assets, including on an invalid run.
    if folder == scene or folder == package or folder.is_relative_to(package) or folder.is_relative_to(scene):
        raise ValueError("Run output must be outside immutable scene/package input directories")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "episodes").mkdir()
    torch.set_num_threads(1); torch.manual_seed(seed)
    deadline = time.monotonic() + max_wall_seconds
    if env_factory is None:
        if selected_subset is not None:
            from .a1_action_subset import SubsetA1GraphEnv
            env_factory = SubsetA1GraphEnv
        elif selected_patch is None:
            from .a1_graph_env import A1GraphEnv
            env_factory = A1GraphEnv
        else:
            from .a1_attack_patch import PatchedA1GraphEnv
            env_factory = PatchedA1GraphEnv
    env = None
    summary = dict(trainer_version=TRAINER_VERSION, status="running", completed_updates=0,
                   completed_episodes=0, updates=[], learned_attack_or_defence_demonstrated=False,
                   scope="bounded technical graph-PPO integration; not capability admission",
                   reward_interpretation=dict(
                       source="environment outcomes only; no action-name reward",
                       training_reward="match_reward minus separately recorded safety_cost",
                       mechanical_safety_stop="completed sample; no match winner or match points"),
                   config=dict(updates_requested=updates, episodes_per_update=episodes_per_update,
                               episode_s=episode_s, seed=seed, max_wall_seconds=max_wall_seconds,
                               cpu_workers=1, cpu_threads=1, gpu_used=False, long_run=long_run,
                               strict_reward_contract=reward_contract,
                               contact_profile=None if selected_profile is None else selected_profile.name,
                               attack_patch_sha256=None if selected_patch is None else selected_patch.source_sha256,
                               action_subset_sha256=None if selected_subset is None else selected_subset.source_sha256,
                               mechanical_stop_policy_sha256=(None if selected_mechanical_policy is None
                                                              else selected_mechanical_policy.source_sha256),
                               mechanical_stop_policy=(None if selected_mechanical_policy is None
                                                       else _plain(selected_mechanical_policy.identity())),
                               curriculum_sha256=None if selected_curriculum is None else selected_curriculum.source_sha256,
                               curriculum=None if selected_curriculum is None else _plain(selected_curriculum.identity()),
                               long_run_is_not_physics_admission=True, resume=str(resume) if resume else None))
    _json_atomic(folder / "summary.json", summary)
    active_evidence = None
    saved_boundary = None
    try:
        env_kwargs = dict(package=package, episode_s=episode_s)
        if selected_profile is not None:
            env_kwargs['contact_profile'] = selected_profile
        if selected_patch is not None:
            env_kwargs['attack_patch'] = selected_patch
        if selected_subset is not None:
            env_kwargs['action_subset'] = selected_subset
        if selected_mechanical_policy is not None:
            env_kwargs['mechanical_stop_policy'] = selected_mechanical_policy
        env = env_factory(scene, **env_kwargs)
        if selected_curriculum is not None:
            selected_curriculum.validate_environment(env)
        first = env.reset()
        encoder = _build_encoder(env, first)
        policy = GraphPolicy(encoder, decision_dt=float(getattr(env, "decision_dt", .02))).cpu().eval()
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        generators = {name: torch.Generator().manual_seed(seed + offset) for name, offset in
                      (("learner_a1", 101), ("learner_a2", 102), ("opponent_a1", 201), ("opponent_a2", 202), ("pool", 303))}
        if selected_curriculum is not None:
            generators["curriculum"] = torch.Generator().manual_seed(seed + 404)
        curriculum_schedule = None if selected_curriculum is None else CurriculumSchedule(selected_curriculum)
        compatibility = dict(trainer=TRAINER_VERSION, checkpoint=CHECKPOINT_VERSION,
                             environment=_env_identity(env), policy=policy.metadata(),
                             source_sha256=_source_identity(),
                             runtime_versions=dict(torch=str(torch.__version__), numpy=str(np.__version__),
                                                   mujoco=package_version("mujoco"),
                                                   scipy=package_version("scipy"), python=sys.version),
                             schedule=dict(episodes_per_update=episodes_per_update, episode_s=episode_s, seed=seed),
                             candidate_profile_sha256=None if selected_profile is None else selected_profile.source_sha256,
                             attack_patch_sha256=None if selected_patch is None else selected_patch.source_sha256,
                             action_subset_sha256=None if selected_subset is None else selected_subset.source_sha256,
                             mechanical_stop_policy_sha256=(None if selected_mechanical_policy is None
                                                            else selected_mechanical_policy.source_sha256),
                             mechanical_stop_policy=(None if selected_mechanical_policy is None
                                                     else _plain(selected_mechanical_policy.identity())),
                             curriculum_sha256=None if selected_curriculum is None else selected_curriculum.source_sha256,
                             curriculum=None if selected_curriculum is None else _plain(selected_curriculum.identity()),
                             discount="exp(-elapsed_physical_seconds/120)", reward="env_physical_only",
                             strict_reward_contract=reward_contract)
        compatibility_hash = _digest(compatibility)
        _archive_sources(folder, compatibility["source_sha256"])
        if selected_profile is not None:
            with (folder / 'source_archive' / 'selected_contact_profile.json').open('xb') as stream:
                stream.write(selected_profile.source_bytes)
        if selected_patch is not None:
            with (folder / 'source_archive' / 'selected_attack_patch.json').open('xb') as stream:
                stream.write(selected_patch.source_bytes)
        if selected_subset is not None:
            with (folder / 'source_archive' / 'selected_action_subset.json').open('xb') as stream:
                stream.write(selected_subset.source_bytes)
        if selected_mechanical_policy is not None:
            selected_mechanical_policy.validate_source()
            with (folder / 'source_archive' / 'selected_mechanical_stop_policy.json').open('xb') as stream:
                stream.write(selected_mechanical_policy.source_bytes)
        completed_updates, completed_episodes, pool = 0, 0, [_snapshot(policy)]
        if selected_curriculum is not None:
            with (folder / 'source_archive' / 'selected_curriculum.json').open('xb') as stream:
                stream.write(selected_curriculum.source_bytes)
        if resume:
            previous = torch.load(Path(resume), map_location="cpu", weights_only=True)
            if previous.get("checkpoint_version") != CHECKPOINT_VERSION or previous.get("compatibility") != compatibility \
                    or previous.get("compatibility_sha256") != compatibility_hash:
                raise ValueError("Checkpoint version/environment/package/action/feature/source/schedule identity mismatch")
            policy.load_state_dict(previous["policy_state"]); optimizer.load_state_dict(previous["optimizer_state"])
            if weights_sha(policy) != previous["weights_sha256"]:
                raise ValueError("Checkpoint policy weight digest mismatch")
            completed_updates, completed_episodes = previous["completed_updates"], previous["completed_episodes"]
            if type(completed_updates) is not int or type(completed_episodes) is not int or completed_episodes != completed_updates * episodes_per_update:
                raise ValueError("Checkpoint is not a complete update/round boundary")
            pool = previous["snapshot_pool"]
            if not isinstance(pool, list) or not 1 <= len(pool) <= 4:
                raise ValueError("Invalid frozen snapshot pool")
            for snapshot in pool:
                checker = copy.deepcopy(policy); checker.load_state_dict(snapshot["state_dict"])
                if weights_sha(checker) != snapshot["id"]:
                    raise ValueError("Frozen opponent snapshot digest mismatch")
            if set(previous["generator_states"]) != set(generators):
                raise ValueError("Checkpoint RNG streams are incompatible")
            for name, generator in generators.items():
                generator.set_state(previous["generator_states"][name])
            torch.set_rng_state(previous["torch_rng_state"])
            if curriculum_schedule is not None:
                curriculum_schedule.load_state_dict(previous.get("curriculum_state"), completed_episodes)
            elif previous.get("curriculum_state") is not None:
                raise ValueError("Unexpected curriculum state in pure selfplay checkpoint")
        if selected_curriculum is not None:
            selected_curriculum.validate_budget(completed_episodes, updates * episodes_per_update,
                                                episode_s, episodes_per_update, max_wall_seconds)
        if not long_run and completed_episodes + updates * episodes_per_update > 32:
            raise ValueError("Resume would exceed the bounded lifetime ceiling of32 episodes")
        summary.update(completed_updates=completed_updates, completed_episodes=completed_episodes,
                       compatibility=compatibility, compatibility_sha256=compatibility_hash,
                       resumed_from_completed_updates=completed_updates)
        _json_atomic(folder / "compatibility.json", compatibility)

        def checkpoint(path):
            _torch_atomic(path, dict(checkpoint_version=CHECKPOINT_VERSION, trainer_version=TRAINER_VERSION,
                        status="technical_candidate_not_validated_fencer", resume_scope="completed_update_boundary_only",
                        compatibility=compatibility, compatibility_sha256=compatibility_hash,
                        policy_state=_copy_weights(policy), optimizer_state=copy.deepcopy(optimizer.state_dict()),
                        weights_sha256=weights_sha(policy), snapshot_pool=copy.deepcopy(pool),
                        completed_updates=completed_updates, completed_episodes=completed_episodes,
                        generator_states={name: generator.get_state() for name, generator in generators.items()},
                        curriculum_state=None if curriculum_schedule is None else curriculum_schedule.state_dict(),
                        torch_rng_state=torch.get_rng_state()))

        checkpoint(folder / "initial.pt")
        saved_boundary = (completed_updates, completed_episodes, str(folder / "initial.pt"))
        summary["checkpoint"] = saved_boundary[2]
        _json_atomic(folder / "summary.json", summary)
        for _ in range(updates):
            stop_request.check()
            if time.monotonic() >= deadline:
                raise TrainingInterrupted("wall_clock_budget")
            rows, batch_episodes = [], []
            batch_termination_counts = {}
            batch_reward_components = dict(match_reward=0., safety_cost=0., training_reward=0.)
            opponent_type_counts = {}
            if selected_mechanical_policy is not None:
                selected_mechanical_policy.validate_source()
            if selected_curriculum is not None:
                selected_curriculum.validate_source()
            before = weights_sha(policy)
            for offset in range(episodes_per_update):
                idx = completed_episodes + offset
                assignment = (dict(opponent_type="selfplay", learner_slot=SLOTS[idx % 2],
                                   reference_name=None, goal=None, start_delay_s=0.)
                              if curriculum_schedule is None else curriculum_schedule.next(generators["curriculum"]))
                slot, kind = assignment["learner_slot"], assignment["opponent_type"]
                snapshot = None
                if kind == "selfplay":
                    pick = int(torch.randint(len(pool), (1,), generator=generators["pool"]))
                    snapshot = pool[pick]
                    opponent = copy.deepcopy(policy).eval(); opponent.load_state_dict(snapshot["state_dict"])
                    for parameter in opponent.parameters():
                        parameter.requires_grad_(False)
                    opponent_id = snapshot["id"]
                else:
                    from .a1_opponents import ReferenceOpponent, PassiveOpponent
                    opponent = (PassiveOpponent() if kind == "passive" else ReferenceOpponent(
                        selected_curriculum.references[assignment["reference_name"]],
                        env.node_names, env.action_names, catalog=env.catalog,
                        start_delay_s=assignment["start_delay_s"]))
                    opponent_id = _digest(opponent.identity())
                opponent_type_counts[kind] = opponent_type_counts.get(kind, 0) + 1
                active_evidence = dict(round_index=idx, update_index=completed_updates + 1,
                                       opponent_id=opponent_id, opponent_type=kind,
                                       opponent_assignment=copy.deepcopy(assignment), learner_weights_sha256=before,
                                       strict_reward_contract=reward_contract,
                                       compatibility_sha256=compatibility_hash)
                round_path = folder / "episodes" / f"round_{idx:04d}.json"
                try:
                    current_rows = collect_round(env, policy, opponent, slot, generators,
                                                 deadline=deadline, evidence=active_evidence,
                                                 stop_request=stop_request,
                                                 reset_kwargs={"goal": assignment["goal"]} if assignment["goal"] is not None else None,
                                                 strict_reward_contract=strict_reward_contract,
                                                 persist_evidence=lambda value: _json_atomic(round_path, value))
                except (TrainingInterrupted, KeyboardInterrupt) as exc:
                    active_evidence.update(status="interrupted_pending_batch_discarded",
                                           stop_reason=str(exc) or type(exc).__name__)
                    _json_atomic(round_path, active_evidence)
                    raise
                except Exception as exc:
                    active_evidence.update(status="invalid_pending_batch_discarded", error=f"{type(exc).__name__}: {exc}")
                    _json_atomic(round_path, active_evidence)
                    raise
                actual_opponent_id = weights_sha(opponent) if snapshot is not None else _digest(opponent.identity())
                if weights_sha(policy) != before or actual_opponent_id != opponent_id:
                    raise InvalidRound("Policy or frozen opponent mutated during pending batch")
                active_evidence["transitions"] = current_rows
                _json_atomic(round_path, active_evidence)
                rows.extend(current_rows); batch_episodes.append(str(round_path.relative_to(folder)))
                terminal = active_evidence['termination']['status']
                batch_termination_counts[terminal] = batch_termination_counts.get(terminal, 0) + 1
                batch_reward_components['match_reward'] += active_evidence['cumulative_match_reward']
                batch_reward_components['safety_cost'] += active_evidence['cumulative_safety_cost']
                batch_reward_components['training_reward'] += active_evidence['cumulative_reward']
            if _env_identity(env) != compatibility["environment"] or _source_identity() != compatibility["source_sha256"]:
                raise InvalidRound("Environment/source identity changed during pending batch")
            if selected_mechanical_policy is not None:
                selected_mechanical_policy.validate_source()
            if selected_curriculum is not None:
                selected_curriculum.validate_source()
                selected_curriculum.validate_environment(env)
            if time.monotonic() >= deadline:
                raise TrainingInterrupted("wall_clock_budget")
            stop_request.check()
            # No checkpoint can be written for a partial/nonfinite optimizer update.
            metrics = ppo_update(policy, optimizer, rows)
            completed_updates += 1; completed_episodes += episodes_per_update
            new = _snapshot(policy)
            if all(old["id"] != new["id"] for old in pool):
                pool.append(new); pool = pool[-4:]
            checkpoint(folder / "checkpoint.pt")
            saved_boundary = (completed_updates, completed_episodes, str(folder / "checkpoint.pt"))
            summary["updates"].append(dict(index=completed_updates, metrics=metrics,
                                          episodes=batch_episodes, before_weights_sha256=before,
                                          after_weights_sha256=weights_sha(policy),
                                          termination_counts=batch_termination_counts,
                                          opponent_type_counts=opponent_type_counts,
                                          learner_undiscounted_reward_components=batch_reward_components))
            summary.update(completed_updates=completed_updates, completed_episodes=completed_episodes,
                           checkpoint=str(folder / "checkpoint.pt"))
            _json_atomic(folder / "summary.json", summary)
        summary["status"] = "completed_requested_budget" if long_run else "completed_technical_smoke"
        _json_atomic(folder / "summary.json", summary)
        return summary
    except (TrainingInterrupted, KeyboardInterrupt) as exc:
        if saved_boundary is not None:
            summary.update(completed_updates=saved_boundary[0], completed_episodes=saved_boundary[1],
                           checkpoint=saved_boundary[2])
            summary["updates"] = [u for u in summary["updates"] if u["index"] <= saved_boundary[0]]
        summary.update(status="interrupted_pending_batch_discarded", stop_reason=str(exc) or type(exc).__name__,
                       discarded_pending_batch=True, numerical_failure=False, automatic_retry=False,
                       resume_scope="previous_completed_update_only")
        # Never save partially collected data or a partially interrupted update.
        _json_atomic(folder / "summary.json", summary)
        return summary
    except Exception as exc:
        summary.update(status="failed_pending_batch_discarded", error=f"{type(exc).__name__}: {exc}",
                       discarded_pending_batch=True, automatic_retry=False)
        _json_atomic(folder / "summary.json", summary)
        raise
    finally:
        if env is not None and callable(getattr(env, "close", None)):
            env.close()


def main(argv=None):
    from .a1_release import DEFAULT_PACKAGE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--package", default=DEFAULT_PACKAGE, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--updates", default=1, type=int, help="Additional bounded updates (not lifetime target)")
    parser.add_argument("--episodes-per-update", default=2, type=int)
    parser.add_argument("--episode-s", default=30., type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-wall-seconds", default=600., type=float)
    parser.add_argument("--long-run", action="store_true", help="Explicit finite long-budget mode; does not admit unvalidated physics")
    parser.add_argument("--contact-profile", type=Path, help="Explicit candidate JSON; omission preserves baseline contact physics")
    parser.add_argument("--attack-patch", type=Path, help="Explicit validated candidate JSON; omission preserves the frozen baseline action graph")
    parser.add_argument("--action-subset", type=Path, help="Explicit active-subgraph candidate; omission permits the full baseline action set")
    parser.add_argument("--mechanical-stop-policy", type=Path,
                        help="Explicit shared mechanical-stop candidate; omission retains strict invalid-round handling")
    parser.add_argument("--curriculum", type=Path,
                        help="Explicit bounded opponent-exposure pilot; omission preserves pure historical selfplay")
    parser.add_argument("--strict-reward-contract", action="store_true",
                        help="Reject rewards outside the existing shared-referee outcomes; adds no reward or capability guarantee")
    args = parser.parse_args(argv)
    request = StopRequest()
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for sig in old_handlers:
            signal.signal(sig, request.signal)
        result = run_training(args.scene, args.package, args.run, updates=args.updates,
                              episodes_per_update=args.episodes_per_update, episode_s=args.episode_s,
                              seed=args.seed, resume=args.resume, max_wall_seconds=args.max_wall_seconds,
                              long_run=args.long_run, stop_request=request, contact_profile=args.contact_profile,
                              attack_patch=args.attack_patch, action_subset=args.action_subset,
                              mechanical_stop_policy=args.mechanical_stop_policy, curriculum=args.curriculum,
                              strict_reward_contract=args.strict_reward_contract)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    print(json.dumps({k: result.get(k) for k in ("status", "completed_updates", "completed_episodes", "checkpoint", "stop_reason")}, indent=2))


if __name__ == "__main__":
    main()
