"""Opt-in complete-A1 coordinator: eight complete rounds per PPO update.

The legacy formal trainer is unchanged. This candidate keeps one frozen actor
across four two-worker waves, applies actual-time curriculum feedback between
waves, and commits learning only after all eight rounds and the optimizer finish.
Readiness, shared physics and actual capability are separate evidence layers.
"""
from __future__ import annotations

import argparse
import copy
import errno
from importlib.metadata import version
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from .a1_graph_policy import GraphPolicy
from .a1_exploration_profile import load_exploration_profile
from .a1_failure_details import (ProvenStorageFailure, UnconfirmedWorkerInterruption, add_secondary, bounded,
    describe_failure, operational_report, unconfirmed_report, failure_disposition)
from .a1_graph_train import (_archive_sources, _build_encoder, _copy_weights,
    _digest, _env_identity, _json_atomic, _snapshot, _source_identity, _torch_atomic,
    InvalidRound, StopRequest, TrainingInterrupted, ppo_update, weights_sha)
from .a1_parallel_rollout import (PARALLEL_VERSION, RNG_VERSION, ParallelRolloutPool,
    RolloutWorkerConfig, RoundJob, _native_clock, _resolve, make_round_generators,
    ISOLATION_FACTORY, _isolation_policy_identity)
from .a1_reward_contract import CONTRACT_VERSION
from .training_progress import publish_progress


VERSION = "a1_complete_eight_round_coordinator_candidate_v1"
CHECKPOINT_VERSION = "a1_complete_eight_round_update_boundary_v1"
ROOT = Path(__file__).resolve().parents[1]
MILESTONES = (300., 900., 1800., 3600., 10800., 21600.)
RECOVERY_VERSION = "a1_complete_eight_round_attempt_accounting_v1"
TIMED_VERSION = "a1_timed_complete_match_coordinator_candidate_v2_prefix_bootstrap"
TIMED_CHECKPOINT_VERSION = "a1_timed_complete_match_update_boundary_v2_prefix_bootstrap"
TIMED_RECOVERY_VERSION = "a1_timed_complete_match_attempt_accounting_v2_prefix_bootstrap"
ISOLATION_CHECKPOINT_VERSION = "a1_timed_isolation_sampling_boundary_v3"
ISOLATION_RECOVERY_VERSION = "a1_timed_isolation_attempt_accounting_v3"
ISOLATION_STATE_VERSION = "a1_timed_isolation_sampling_ledger_v1"
_DIRECTORY_SYNC_UNSUPPORTED = set()


def _best_effort_error_notice(value):
    """A broken diagnostic stream must not replace a stored primary failure."""
    try:
        print(json.dumps(bounded(value)), file=sys.stderr, flush=True)
    except Exception:
        return False
    return True


def _state_versions(state):
    """Select only a known, internally consistent boundary family."""
    if state.get("trainer_version") == TIMED_VERSION:
        if state.get("checkpoint_version") == ISOLATION_CHECKPOINT_VERSION:
            return TIMED_VERSION, ISOLATION_CHECKPOINT_VERSION, ISOLATION_RECOVERY_VERSION
        if state.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION:
            raise ValueError("Timed checkpoint/trainer versions disagree")
        return TIMED_VERSION, TIMED_CHECKPOINT_VERSION, TIMED_RECOVERY_VERSION
    if state.get("trainer_version") != VERSION or state.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unknown complete coordinator boundary family")
    return VERSION, CHECKPOINT_VERSION, RECOVERY_VERSION


def _validate_timed_batch_history(state):
    """Validate variable full-match update boundaries, never infer n*8."""
    if state.get("checkpoint_version") == ISOLATION_CHECKPOINT_VERSION:
        return _validate_isolation_history(state)
    history = state.get("batch_history")
    schedule = state.get("compatibility", {}).get("schedule", {})
    lo, hi = schedule.get("min_complete_matches"), schedule.get("max_complete_matches")
    target = schedule.get("min_choice_samples")
    if type(lo) is not int or type(hi) is not int or not 2 <= lo <= hi <= 8 or lo % 2 or hi % 2 \
            or type(target) is not int or target < 1 or not isinstance(history, list) \
            or len(history) != state.get("completed_updates"):
        raise ValueError("Invalid timed complete-match batch history")
    total = 0
    for index, row in enumerate(history, 1):
        if not isinstance(row, dict) or set(row) != {"update_index", "first_round", "sampled_episodes",
                "completed_full_matches", "truncated_prefixes", "excluded_safety_episodes",
                "learning_episodes", "choice_samples", "choice_target_reached"}:
            raise ValueError("Invalid timed batch history fields")
        n, full, prefixes, excluded, learned, choices = (row[k] for k in
            ("sampled_episodes", "completed_full_matches", "truncated_prefixes", "excluded_safety_episodes",
             "learning_episodes", "choice_samples"))
        if type(row["update_index"]) is not int or type(row["first_round"]) is not int or \
                row["update_index"] != index or row["first_round"] != total or \
                any(type(v) is not int for v in (n, full, prefixes, learned, excluded, choices)) or \
                not lo <= n <= hi or n % 2 or min(full, prefixes, excluded) < 0 or learned < 1 or \
                learned != full + prefixes or learned + excluded != n or \
                choices < 1 or type(row["choice_target_reached"]) is not bool or \
                row["choice_target_reached"] != (choices >= target):
            raise ValueError("Timed batch history does not describe complete eligible matches")
        # A below-target update is allowed only at the declared maximum bound.
        if choices < target and n != hi:
            raise ValueError("Timed batch stopped before target or bounded maximum")
        total += n
    if total != state.get("completed_episodes"):
        raise ValueError("Timed batch history/episode boundary mismatch")
    return history


def _new_isolation_state():
    return dict(version=ISOLATION_STATE_VERSION, sampling_history=[], consecutive_empty_batches=0,
                worker_rebuild_counters={str(i): dict(consecutive=0, total=0) for i in range(2)})


def _isolation_limit(state):
    if state["consecutive_empty_batches"] >= 3:
        return "three_consecutive_empty_sampling_batches"
    if any(v["consecutive"] >= 3 for v in state["worker_rebuild_counters"].values()):
        return "three_consecutive_discard_rebuilds_on_a_worker"
    return None


def _append_isolation_batch(state, results, *, updated, update_index):
    """Account sampling separately from optimization, in dispatched order."""
    rounds = []
    for result in results:
        key = str(result.worker_index)
        if key not in state["worker_rebuild_counters"]:
            raise InvalidRound("Isolation result has an unknown worker")
        old = state["worker_rebuild_counters"][key]
        if old["consecutive"] >= 3:
            raise InvalidRound("A fourth round was sampled after a worker experiment limit")
        discard = result.evidence.get("learning_mode") == "isolated_round_discard"
        expected = dict(consecutive=old["consecutive"]+1 if discard else 0,
                        total=old["total"]+int(discard))
        if result.evidence.get("isolation_worker_state") != expected:
            raise InvalidRound("Worker rebuild counters do not continue the durable sampling ledger")
        state["worker_rebuild_counters"][key] = expected
        rounds.append(dict(round_index=result.round_index, worker_index=result.worker_index,
                           learning_mode=result.evidence.get("learning_mode"), choice_samples=len(result.rows),
                           worker_state=copy.deepcopy(expected)))
    choices = sum(row["choice_samples"] for row in rounds)
    if updated != (choices > 0):
        raise InvalidRound("Isolation ledger cannot invent or omit a real PPO update")
    state["consecutive_empty_batches"] = 0 if updated else state["consecutive_empty_batches"]+1
    state["sampling_history"].append(dict(batch_index=len(state["sampling_history"])+1,
        first_round=results[0].round_index, sampled_episodes=len(results), optimizer_updated=updated,
        update_index=update_index, choice_samples=choices, rounds=rounds))


def _validate_isolation_history(boundary):
    """Verify skipped batches and persisted worker limits without counting fake updates."""
    value = boundary.get("isolation_state")
    if not isinstance(value,dict) or set(value) != set(_new_isolation_state()) \
            or value.get("version") != ISOLATION_STATE_VERSION or not isinstance(value.get("sampling_history"),list):
        raise ValueError("Missing versioned isolation sampling ledger")
    saved_counters=value["worker_rebuild_counters"]
    if (not isinstance(saved_counters,dict) or set(saved_counters)!={"0","1"} or any(
            not isinstance(v,dict) or set(v)!={"consecutive","total"} or
            any(type(n) is not int or n<0 for n in v.values()) for v in saved_counters.values())):
        raise ValueError("Persisted isolation counters must be exact nonnegative integers")
    replay = _new_isolation_state()
    episodes = updates = 0
    real_batches = []
    schedule = boundary.get("compatibility",{}).get("schedule",{})
    lo, hi, target = (schedule.get(k) for k in ("min_complete_matches","max_complete_matches","min_choice_samples"))
    if any(type(v) is not int for v in (lo,hi,target)) or not 2 <= lo <= hi <= 8 or lo%2 or hi%2 or target<1:
        raise ValueError("Invalid isolation sampling bounds")
    modes = {"complete_match", "safety_truncated_bootstrap", "safety_truncated_no_choice",
             "isolated_round_discard", "complete_match_no_choice"}
    for number,row in enumerate(value["sampling_history"],1):
        if _isolation_limit(replay) is not None or not isinstance(row,dict) or set(row) != {
                "batch_index","first_round","sampled_episodes","optimizer_updated","update_index","choice_samples","rounds"}:
            raise ValueError("Invalid or post-limit isolation batch")
        n=row["sampled_episodes"]
        if any(type(row[k]) is not int for k in ("batch_index","first_round","update_index","choice_samples")) \
                or row["batch_index"]!=number or row["first_round"]!=episodes or type(n) is not int \
                or not 2<=n<=hi or n%2 or type(row["optimizer_updated"]) is not bool \
                or not isinstance(row["rounds"],list) or len(row["rounds"])!=n:
            raise ValueError("Isolation batch IDs or sampled round count differ")
        results=[]
        for offset,item in enumerate(row["rounds"]):
            if not isinstance(item,dict) or set(item)!={"round_index","worker_index","learning_mode","choice_samples","worker_state"} \
                    or item["round_index"]!=episodes+offset or type(item["worker_index"]) is not int \
                    or item["worker_index"] != offset%2 or item["learning_mode"] not in modes \
                    or type(item["choice_samples"]) is not int or item["choice_samples"]<0 \
                    or (item["learning_mode"] in ("complete_match","safety_truncated_bootstrap")) != (item["choice_samples"]>0):
                raise ValueError("Isolation round provenance or learning eligibility differs")
            if (not isinstance(item["worker_state"],dict) or set(item["worker_state"])!={"consecutive","total"}
                    or any(type(v) is not int or v<0 for v in item["worker_state"].values())):
                raise ValueError("Isolation counters must be exact nonnegative integers")
            results.append(SimpleNamespace(round_index=item["round_index"],worker_index=item["worker_index"],
                rows=[None]*item["choice_samples"],evidence=dict(learning_mode=item["learning_mode"],
                    isolation_worker_state=item["worker_state"])))
        updates+=int(row["optimizer_updated"])
        try:
            _append_isolation_batch(replay,results,updated=row["optimizer_updated"],update_index=updates)
        except InvalidRound as exc:
            raise ValueError(str(exc)) from exc
        if replay["sampling_history"][-1] != row or row["update_index"] != updates:
            raise ValueError("Isolation update accounting differs")
        limit = _isolation_limit(replay)
        if n<lo and limit is None or row["choice_samples"]<target and n!=hi and limit is None:
            raise ValueError("Isolation batch ended before target, maximum, or explicit experiment limit")
        if row["optimizer_updated"]:
            real_batches.append(row)
        episodes+=n
    if type(value["consecutive_empty_batches"]) is not int or replay!=value \
            or type(boundary.get("completed_episodes")) is not int or type(boundary.get("completed_updates")) is not int \
            or episodes!=boundary.get("completed_episodes") or updates!=boundary.get("completed_updates"):
        raise ValueError("Isolation persisted counters or episode/update boundary differ")
    history=boundary.get("batch_history")
    if not isinstance(history,list) or len(history)!=updates:
        raise ValueError("Isolation optimizer history differs")
    for recorded,sampled in zip(history,real_batches):
        modes0=[r["learning_mode"] for r in sampled["rounds"]]
        learned=sum(m in ("complete_match","safety_truncated_bootstrap") for m in modes0)
        expected=dict(update_index=sampled["update_index"],first_round=sampled["first_round"],
            sampled_episodes=sampled["sampled_episodes"],completed_full_matches=modes0.count("complete_match"),
            truncated_prefixes=modes0.count("safety_truncated_bootstrap"),learning_episodes=learned,
            excluded_safety_episodes=len(modes0)-learned,choice_samples=sampled["choice_samples"],
            choice_target_reached=sampled["choice_samples"]>=target)
        if recorded!=expected:
            raise ValueError("Isolation optimizer rows do not match sampled-round evidence")
    return history


def _timed_learning_results(results, *, allow_isolation=False):
    """Keep valid full matches and explicit bootstrapped safety prefixes.

    A truncation remains unresolved, never a scored draw. No score, action or
    favourable outcome can determine whether its rows are retained.
    """
    eligible = []
    for result in results:
        if allow_isolation and result.evidence.get("learning_mode") in ("isolated_round_discard","complete_match_no_choice"):
            if result.rows or result.evidence.get("learning_eligible") is not False:
                raise InvalidRound("Nonlearning isolation round retained samples")
            continue
        excluded = result.evidence.get("termination", {}).get("status") == "safety_aborted"
        flag = result.evidence.get("learning_eligible")
        if type(flag) is not bool:
            raise InvalidRound("Timed learning eligibility must be explicit")
        if excluded and result.evidence.get("termination", {}).get("valid_for_learning") is not False:
            raise InvalidRound("Unresolved safety cannot become a valid scored match")
        prefix = excluded and flag is True
        if prefix:
            value = result.evidence.get("bootstrap_value")
            if result.evidence.get("learning_mode") != "safety_truncated_bootstrap" or \
                    result.evidence.get("complete_match") is not False or \
                    result.evidence.get("termination", {}).get("valid_for_learning") is not False or \
                    type(value) not in (int, float) or not math.isfinite(value):
                raise InvalidRound("Unresolved safety prefix requires finite explicit bootstrap provenance")
        elif not excluded and flag is not True:
            raise InvalidRound("A complete scored match cannot be excluded by its outcome")
        elif not excluded and (result.evidence.get("learning_mode") != "complete_match" or
                              result.evidence.get("complete_match") is not True):
            raise InvalidRound("Full scored matches require explicit complete-match provenance")
        if flag:
            if not result.rows:
                raise InvalidRound("Eligible complete timed match has no real choice samples")
            eligible.append(result)
    return eligible


def _runtime_identity():
    """Exact interpreter/library identity bound by the reviewed native preflight."""
    return dict(torch=str(torch.__version__), numpy=str(np.__version__), python=sys.version,
                mujoco=version("mujoco"), scipy=version("scipy"))


def _validate_receipt_runtime(receipt, runtime=None):
    if receipt is None:
        return
    reviewed = receipt["content"].get("training_review")
    expected = _runtime_identity() if runtime is None else runtime
    if not isinstance(reviewed, dict) or reviewed.get("runtime") != expected:
        raise ValueError("Readiness runtime differs from the current interpreter/library identity")


def _finite(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite in {low}..{high}")
    return float(value)


def _round_seed(seed, index):
    return int.from_bytes(hashlib.sha256(f"{RNG_VERSION}:{seed}:{index}".encode()).digest()[:8],
                          "big") % (2 ** 63 - 203)


def _empty_budget():
    return dict(measured_physical_seconds=0., unknown_attempt_reserved_seconds=0.,
                charged_budget_seconds=0., completed_learning_physical_seconds=0.,
                preparation_and_initialization_physical_seconds=0., aborted_attempts=0)


def _charge(budget, measured, reservation=0., *, learning=False, preparation=False):
    if measured is None:
        reservation = _finite(reservation, "Unknown-attempt reserve", 0., 1000.)
        budget["unknown_attempt_reserved_seconds"] += reservation
    else:
        measured = _finite(measured, "Measured native seconds", 0., 100000.)
        budget["measured_physical_seconds"] += measured
        if learning:
            budget["completed_learning_physical_seconds"] += measured
        if preparation:
            budget["preparation_and_initialization_physical_seconds"] += measured
    budget["charged_budget_seconds"] = (budget["measured_physical_seconds"]
                                        + budget["unknown_attempt_reserved_seconds"])


def _result_seconds(evidence):
    if not isinstance(evidence, dict):
        raise ValueError("Round accounting evidence must be an object")
    accounting = evidence.get("physical_accounting", {})
    if not isinstance(accounting, dict):
        raise ValueError("Round physical accounting must be an object")
    if accounting.get("exact") is True:
        return _finite(accounting["measured_physical_seconds"], "Measured round time", 0., 1000.)
    if "environment_rebuild" in evidence:
        return None  # An unacknowledged rebuild cannot hide initialization cost.
    if evidence.get("status") == "complete":
        # Kept for synthetic integrations and explicit old worker diagnostics.
        termination = evidence.get("termination", {})
        if not isinstance(termination, dict):
            raise ValueError("Complete round termination evidence must be an object")
        return (float(evidence["duration_s"]) + float(evidence.get("setup_sim_seconds", 0.))
                + float(termination.get("preparation_charged_physical_seconds", 0.)))
    return None


def _hard_round_evidence(evidence):
    """A sibling's already recorded hard fault wins over the first OS report."""
    if not isinstance(evidence, dict):
        return True
    if evidence.get("status") == "invalid_pending_batch_discarded":
        return True
    details = evidence.get("failure_details")
    if details is not None and not operational_report(details) and not unconfirmed_report(details):
        return True
    for name in ("last_info", "termination"):
        info = evidence.get(name)
        if isinstance(info, dict) and (info.get("status") in
                ("invalid", "numerical_fault", "evidence_fault", "invalid_round") or
                any(info.get(key) for key in ("invalid", "numerical_fault", "evidence_fault"))):
            return True
    return False


def _attempt_id(folder, kind, index=0):
    return _digest(dict(folder=str(Path(folder).resolve()), kind=kind, index=index))


def _read_recovery_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("Missing, linked or oversized recovery evidence: " + str(path))
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate recovery key: " + key)
            result[key] = value
        return result
    value = json.loads(path.read_text(), object_pairs_hook=unique,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite recovery value")))
    if not isinstance(value, dict):
        raise ValueError("Recovery evidence must be an object")
    return value


def _same_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() \
            and all(_same_state(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) \
            and all(_same_state(a, b) for a, b in zip(left, right))
    return left == right


def _save_boundary(path, state):
    """Commit a new checkpoint before promoting it as the rollback boundary."""
    try:
        _torch_atomic(path, state)
    except RuntimeError as exc:
        # PyTorch can report a real write failure as RuntimeError. Only its
        # confirmed writer signatures in this exact storage call are eligible;
        # an arbitrary serialization/internal error remains hard.
        if operational_report(describe_failure(exc, stage="checkpoint_write")):
            raise ProvenStorageFailure(exc, stage="checkpoint_write") from exc
        raise
    # File contents are fsynced by _torch_atomic; persist the rename too.
    parent = Path(path).parent
    device = parent.stat().st_dev
    if device in _DIRECTORY_SYNC_UNSUPPORTED:
        return dict(file_fsync=True, atomic_replace=True, directory_fsync=False,
                    scope="directory fsync unsupported; no power-loss durability claim")
    descriptor = os.open(parent, os.O_RDONLY)
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            _DIRECTORY_SYNC_UNSUPPORTED.add(device)
            print("Checkpoint directory fsync is unsupported on this filesystem; "
                  "file fsync + atomic replacement retained, no power-loss guarantee.",
                  file=sys.stderr, flush=True)
            return dict(file_fsync=True, atomic_replace=True, directory_fsync=False,
                        scope="directory fsync unsupported; no power-loss durability claim")
    finally:
        os.close(descriptor)
    return dict(file_fsync=True, atomic_replace=True, directory_fsync=True,
                scope="OS fsync completed; external filesystem/power-loss guarantees not assumed")


def _validate_batch_journal(event, previous, folder, *, accounted=False):
    """Validate every planned ID; an undispatched wave cannot have run evidence."""
    expected_id = _attempt_id(folder, "batch", event.get("update_index"))
    _, _, recovery_version = _state_versions(previous)
    if event.get("recovery_version") != recovery_version or event.get("attempt_id") != expected_id \
            or event.get("compatibility_sha256") != previous["compatibility_sha256"]:
        raise ValueError("Complete-batch recovery journal identity/version mismatch")
    indices, waves = event.get("round_indices"), event.get("waves")
    count = (previous.get("compatibility", {}).get("schedule", {}).get("max_complete_matches")
             if recovery_version in (TIMED_RECOVERY_VERSION, ISOLATION_RECOVERY_VERSION) else 8)
    if type(count) is not int or not 2 <= count <= 8 or count % 2 or \
            not isinstance(indices, list) or len(indices) != count or \
            any(type(i) is not int or i < 0 for i in indices) or indices != list(range(indices[0], indices[0] + count)) \
            or not isinstance(waves, list) or len(waves) != count // 2:
        raise ValueError("Exact declared maximum planned rounds and paired waves required")
    next_batch = (len(previous["isolation_state"]["sampling_history"])+1
                  if recovery_version == ISOLATION_RECOVERY_VERSION else previous["completed_updates"]+1)
    if not accounted and (event["update_index"] != next_batch \
            or indices[0] != previous["completed_episodes"] \
            or event.get("actor_sha256") != previous["weights_sha256"] \
            or event.get("state_boundary_sha256") != previous["weights_sha256"]):
        raise ValueError("Pending complete batch differs from selected durable boundary")
    seen_unfinished = False
    for offset, wave in enumerate(waves):
        if not isinstance(wave, dict) or wave.get("wave_index") != offset \
                or wave.get("round_indices") != indices[offset*2:offset*2+2] \
                or wave.get("status") not in ("not_dispatched", "pending", "complete"):
            raise ValueError("Invalid planned wave identity/status")
        if seen_unfinished and wave["status"] != "not_dispatched":
            raise ValueError("Only the next wave may be pending; later waves must be undispatched")
        if wave["status"] != "complete":
            seen_unfinished = True
    return event


def _dispatched_indices(event):
    return [i for wave in event["waves"] if wave["status"] != "not_dispatched"
            for i in wave["round_indices"]]


def _confirmed_resume_round(evidence, event):
    """Only a terminal complete record or proven operational ack is reusable.

    Accounting an attempt does not prove its safety. A missing/partial record
    can reserve cost, but must never independently authorize resumed training.
    """
    if not isinstance(evidence, dict):
        raise ValueError("Unconfirmed round record requires manual evidence review")
    details = evidence.get("failure_details")
    if evidence.get("status") == "unconfirmed_pending_batch_discarded" or unconfirmed_report(details):
        raise ValueError("Unconfirmed worker record cannot authorize resume")
    if _hard_round_evidence(evidence):
        raise ValueError("Hard invalid round cannot become operational resume")
    status = evidence.get("status")
    if status == "complete":
        terminal = evidence.get("termination")
        if not isinstance(terminal, dict) or terminal.get("status") in (None, "ongoing", "running") \
                or evidence.get("error") or details is not None:
            raise ValueError("Complete resume record lacks trusted terminal evidence")
    elif status != "interrupted_pending_batch_discarded" or not operational_report(details):
        raise ValueError("Missing or still-running round requires manual evidence review before resume")
    if evidence.get("learner_weights_sha256") != event.get("actor_sha256"):
        raise ValueError("Resume round actor differs from the dispatched batch")
    if evidence.get("physical_accounting", {}).get("exact") is not True or _result_seconds(evidence) is None:
        raise ValueError("Unconfirmed round accounting cannot authorize resume")


def _confirmed_resume_startup(event, previous):
    if event.get("workers") != 2 or event.get("status") != "complete":
        raise ValueError("Pending or unconfirmed worker startup requires manual evidence review")
    metadata = event.get("worker_metadata")
    if not isinstance(metadata, list) or len(metadata) != 2:
        raise ValueError("Missing complete worker-startup acknowledgements")
    for index, item in enumerate(metadata):
        if not isinstance(item, dict) or item.get("kind") != "ready" or item.get("worker_index") != index \
                or type(item.get("pid")) is not int or item["pid"] < 1 \
                or item.get("environment_identity") != previous.get("compatibility", {}).get("environment"):
            raise ValueError("Worker-startup acknowledgement identity mismatch")
        _finite(item.get("initialization_physical_seconds"), "Confirmed startup cost", 0., 2.)


def _reconcile_attempts(previous, checkpoint):
    """Recover whole eight-round attempts, charging only waves possibly started."""
    checkpoint = Path(checkpoint).resolve()
    _, checkpoint_version, recovery_version = _state_versions(previous)
    ledger = previous.get("attempt_ledger")
    if not isinstance(ledger, dict) or ledger.get("version") != recovery_version \
            or not isinstance(ledger.get("accounted_ids"), list) \
            or any(not isinstance(v, str) for v in ledger["accounted_ids"]) \
            or len(set(ledger["accounted_ids"])) != len(ledger["accounted_ids"]):
        raise ValueError("Complete checkpoint lacks an exact attempt ledger")
    owner = ledger.get("owner_run")
    if not isinstance(owner, str) or not Path(owner).is_absolute():
        raise ValueError("Complete checkpoint lacks canonical owner")
    folder = Path(owner).resolve(strict=True)
    if not folder.is_dir() or not checkpoint.is_relative_to(folder):
        raise ValueError("Copied checkpoint cannot bypass canonical attempt evidence")
    for name in ("startup_boundary.pt", "initial.pt", "checkpoint.pt", "interrupted.pt", "failed_boundary.pt", "quarantined_boundary.pt"):
        path = folder / name
        if not path.exists() or path == checkpoint:
            continue
        other = torch.load(path, map_location="cpu", weights_only=True)
        if other.get("checkpoint_version") != checkpoint_version \
                or other.get("compatibility_sha256") != previous["compatibility_sha256"]:
            raise ValueError("Conflicting complete-boundary identity")
        if other.get("status") == "hard_fault_boundary_do_not_resume":
            raise ValueError("Hard source fault cannot be bypassed by an older checkpoint")
        if other.get("status") == "unconfirmed_worker_boundary_do_not_resume":
            raise ValueError("Unconfirmed worker evidence requires review before selecting any older checkpoint")
        if other["completed_updates"] > previous["completed_updates"] or (
                other["completed_updates"] == previous["completed_updates"] and
                other["physical_budget"]["charged_budget_seconds"] >
                previous["physical_budget"]["charged_budget_seconds"] + 1e-8):
            raise ValueError("Select latest durable/accounted complete boundary")
    summary_path = folder / "summary.json"
    if summary_path.exists():
        previous_summary = _read_recovery_json(summary_path)
        if previous_summary.get("status", "").startswith("failed_"):
            raise ValueError("Hard source attempt requires review")
        if previous_summary.get("status") == "stopped_for_unattributed_safety_review":
            raise ValueError("Unattributed safety-only batch requires explicit review, not blind exact resume")
        if previous_summary.get("status") == "stopped_for_unconfirmed_worker_review":
            raise ValueError("Unconfirmed worker evidence requires review, not blind exact resume")
    state = copy.deepcopy(previous)
    accounted, recovered = set(ledger["accounted_ids"]), []
    startup_path = folder / "startup_attempt.json"
    if not startup_path.exists():
        raise ValueError("Missing worker-startup journal requires manual evidence review")
    if not (folder / "pending_batch.json").exists() and (
            previous.get("completed_updates", 0) > 0 or
            any(value != _attempt_id(folder, "worker_startup") for value in accounted) or
            any((folder / "episodes").glob("round_*.json"))):
        raise ValueError("Missing batch journal requires manual evidence review")
    for name, kind in (("startup_attempt.json", "worker_startup"), ("pending_batch.json", "batch")):
        path = folder / name
        if not path.exists():
            continue
        event = _read_recovery_json(path)
        index = 0 if kind == "worker_startup" else event.get("update_index")
        attempt = _attempt_id(folder, kind, index)
        if event.get("recovery_version") != recovery_version or event.get("attempt_id") != attempt \
                or event.get("compatibility_sha256") != previous["compatibility_sha256"]:
            raise ValueError("Complete recovery journal identity mismatch")
        dispatched = []
        if kind == "batch":
            _validate_batch_journal(event, previous, folder, accounted=attempt in accounted)
            dispatched = _dispatched_indices(event)
            for round_index in event["round_indices"]:
                evidence_path = folder / "episodes" / f"round_{round_index:06d}.json"
                if evidence_path.exists():
                    if round_index not in dispatched:
                        raise ValueError("Undispatched wave unexpectedly has native evidence")
                    evidence = _read_recovery_json(evidence_path)
                    if evidence.get("round_index") != round_index or evidence.get("update_index") != index \
                            or evidence.get("compatibility_sha256") != previous["compatibility_sha256"]:
                        raise ValueError("Recovery round evidence identity mismatch")
                    _confirmed_resume_round(evidence, event)
                    if recovery_version == ISOLATION_RECOVERY_VERSION and evidence.get("learning_mode") == "isolated_round_discard":
                        committed = previous["isolation_state"]["sampling_history"]
                        if not any(row["batch_index"]==index and any(
                                r["round_index"]==round_index and r["learning_mode"]=="isolated_round_discard"
                                for r in row["rounds"]) for row in committed):
                            raise ValueError("Uncommitted discard/rebuild counters require manual review before resume")
                        from .a1_parallel_rollout import _validated_isolation_discard, _valid_learning_rows
                        c=previous["compatibility"]
                        cfg=RolloutWorkerConfig("",{},c["policy"],c["environment"],expected_source_identity=c["source_sha256"])
                        _validated_isolation_discard(evidence,cfg)
                        job=SimpleNamespace(strict_reward_contract=True,reward_contract_version=c["reward_contract"])
                        if not _valid_learning_rows(SimpleNamespace(rows=[],evidence=evidence),job,cfg):
                            raise ValueError("Saved discard lacks verified fresh-environment evidence")
                elif round_index in dispatched:
                    raise ValueError("Dispatched round has no confirmed evidence; manual review required")
        else:
            _confirmed_resume_startup(event, previous)
        if attempt in accounted:
            continue
        before = state["physical_budget"]["charged_budget_seconds"]
        if kind == "worker_startup":
            metadata = event["worker_metadata"]
            for i in range(2):
                measured = metadata[i].get("initialization_physical_seconds") if metadata else None
                _charge(state["physical_budget"], measured, 2., preparation=True)
        else:
            for round_index in dispatched:
                evidence_path = folder / "episodes" / f"round_{round_index:06d}.json"
                measured = _result_seconds(_read_recovery_json(evidence_path)) if evidence_path.exists() else None
                horizon = previous.get("compatibility", {}).get("schedule", {}).get("episode_s", 60.)
                _charge(state["physical_budget"], measured, horizon + 2.)
                state["physical_budget"]["aborted_attempts"] += 1
        accounted.add(attempt)
        recovered.append(dict(attempt_id=attempt, kind=kind, dispatched_round_indices=dispatched,
            charged_budget_seconds=state["physical_budget"]["charged_budget_seconds"] - before,
            discarded_learning_rows=True))
    state["attempt_ledger"] = dict(version=recovery_version, owner_run=str(folder), accounted_ids=sorted(accounted))
    return state, recovered


def _load_receipt(path, sha):
    if path is None and sha is None:
        return None
    if path is None or not isinstance(sha, str) or len(sha) != 64:
        raise ValueError("Readiness receipt path and SHA256 must be provided together")
    if Path(path).stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Readiness receipt exceeds the bounded schema")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Readiness receipt SHA256 mismatch")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate readiness key: " + key)
            result[key] = value
        return result
    receipt = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(receipt, dict):
        raise ValueError("Readiness receipt must be a JSON object")
    return dict(path=str(Path(path).resolve()), sha256=sha, content=receipt)


def _interaction_release_binding(profile, encoder, environment):
    """Bind the actual native graph schema, not a launcher assertion.

    Legacy implicit v1 releases keep their existing receipt format. Recovery
    releases require the new binding through train, preflight and evaluation.
    """
    if profile is None or not getattr(profile, "uses_explicit_recovery", False):
        return None
    profile.validate_source()
    selected = profile.identity()
    metadata = encoder.metadata()
    action_names, node_names = environment.get("action_names"), environment.get("node_names")
    if not isinstance(action_names, list) or not isinstance(node_names, list) \
            or len(action_names) != metadata["action_count"] or len(node_names) != metadata["node_count"]:
        raise ValueError("Actual recovery environment names differ from its policy schema")
    return dict(version="explicit_interaction_release_binding_v1", profile=selected,
        policies=copy.deepcopy(selected["configuration"]["policies"]), encoder=metadata,
        action_names=copy.deepcopy(action_names), node_names=copy.deepcopy(node_names),
        package_manifest_sha256=environment.get("package_manifest_sha256"))


def _validate_receipt(receipt, source, paths, seed, workers, target, stop_target=None, *,
                      runtime=None, interaction_release_binding=None, compatibility=None):
    if receipt is None:
        return
    content = receipt["content"]
    gates = ("eight_round_same_policy", "complete_boundary_resume", "physical_opportunities",
             "reward_contract", "curriculum_time_accounting")
    if content.get("schema_version") != 2 or content.get("status") != "complete_training_preflight_passed" \
            or content.get("trainer_version") != VERSION or content.get("checkpoint_version") != CHECKPOINT_VERSION \
            or any(content.get("gates", {}).get(key) is not True for key in gates):
        raise ValueError("New complete-training readiness required; old receipt is not compatible")
    if content.get("runtime") != (_runtime_identity() if runtime is None else runtime):
        raise ValueError("Complete readiness runtime mismatch")
    if compatibility is None or content.get("compatibility_sha256") != _digest(compatibility) \
            or content.get("source_identity_sha256") != _digest(source):
        raise ValueError("Complete readiness source/compatibility mismatch")
    observed = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in paths.items()}
    if content.get("files_sha256") != observed:
        raise ValueError("Complete readiness selected input mismatch")
    if seed not in content.get("seed_ids", []) or content.get("workers_per_seed") != workers \
            or content.get("target_sim_seconds_per_seed") != target:
        raise ValueError("Complete readiness resources or target mismatch")
    requested = target if stop_target is None else stop_target
    if requested not in content.get("allowed_stop_at_sim_seconds", []):
        raise ValueError("Stage extension lacks explicit readiness authorization")
    if content.get("interaction_release_binding") != interaction_release_binding:
        raise ValueError("Complete readiness interaction binding mismatch")


def _release(env):
    if env is not None and callable(getattr(env, "close", None)):
        env.close()


def _restore(state, policy, optimizer, scheduler, generators):
    if type(state["completed_episodes"]) is not int or type(state["completed_updates"]) is not int \
            or min(state["completed_episodes"], state["completed_updates"]) < 0:
        raise ValueError("Formal checkpoint needs nonnegative integer counters")
    budget = state["physical_budget"]
    if not isinstance(budget, dict) or set(budget) != set(_empty_budget()):
        raise ValueError("Formal checkpoint physical-budget schema mismatch")
    for key, value in budget.items():
        _finite(value, key, 0., 1e9)
    if type(budget["aborted_attempts"]) is not int \
            or abs(budget["charged_budget_seconds"] - budget["measured_physical_seconds"]
                   - budget["unknown_attempt_reserved_seconds"]) > 1e-8 \
            or budget["completed_learning_physical_seconds"] > budget["measured_physical_seconds"] + 1e-8:
        raise ValueError("Formal checkpoint budget is inconsistent")
    policy.load_state_dict(state["policy_state"])
    # CPU Adam loading may alias moment tensors.  The rollback boundary must
    # remain immutable even if a later optimizer step fails halfway through.
    optimizer.load_state_dict(copy.deepcopy(state["optimizer_state"]))
    if weights_sha(policy) != state["weights_sha256"]:
        raise ValueError("Formal checkpoint policy digest mismatch")
    if set(state["coordinator_generator_states"]) != set(generators):
        raise ValueError("Formal coordinator RNG streams differ")
    for name, generator in generators.items():
        generator.set_state(state["coordinator_generator_states"][name])
    torch.set_rng_state(state["torch_rng_state"])
    scheduler.load_state_dict(state["curriculum_state"], state["completed_episodes"])
    if _state_versions(state)[0] == TIMED_VERSION:
        _validate_timed_batch_history(state)
    elif state["completed_episodes"] != state["completed_updates"] * 8:
        raise ValueError("Complete-A1 checkpoint must be an eight-round update boundary")
    pool = copy.deepcopy(state["snapshot_pool"])
    if not 1 <= len(pool) <= 4:
        raise ValueError("Formal opponent history must contain one to four snapshots")
    checker = copy.deepcopy(policy)
    for snapshot in pool:
        checker.load_state_dict(snapshot["state_dict"])
        if weights_sha(checker) != snapshot["id"]:
            raise ValueError("Formal frozen-opponent digest mismatch")
    return pool


def run_complete_training(scene, package, run, *, curriculum, contact_profile=None,
        attack_patch=None, action_subset=None, mechanical_stop_policy=None,
        exploration_profile=None, interaction_profile=None, timed_profile=None, shared_limit_profile=None,
        min_choice_samples=512, min_complete_matches=2, max_complete_matches=8,
        seed=0, workers=2, target_sim_seconds=21600., stop_at_sim_seconds=None,
        max_wall_seconds=21000., max_rounds=20000, max_updates=10000, resume=None,
        stop_request=None, env_factory="sim.a1_common_preparation:make_graph_env",
        schedule_factory=None, pool_factory=ParallelRolloutPool, max_updates_this_run=None,
        readiness_receipt=None, readiness_sha256=None, native_preflight=False,
        evidence_registry=None, warm_start_state=None, warm_start_provenance=None, warm_start_checkpoint=None,
        update_fn=None, clock=time.monotonic):
    """Complete-match PPO boundaries; legacy mode keeps exactly eight rounds.

    ``max_updates_this_run`` is an operational boundary stop for staged checks;
    it never changes the global curriculum or opponent selection. Test factories
    may be injected through this Python API, not through the native CLI. An
    explicit exploration profile changes the fixed global policy prior only;
    omission preserves GraphPolicy's legacy 0.5/s prior. The explicit timed
    candidate collects paired episodes until its real-choice target or bounded
    maximum. A safety-aborted episode can supply an explicitly bootstrapped
    valid prefix; this is not a scored full match or a fabricated draw. The
    worker never resumes native physics mid-match, and this coordinator saves
    only complete optimizer boundaries. Choice counts are not rewards.
    """
    target = _finite(target_sim_seconds, "Campaign physical-time budget", .001, 21600.)
    stop_target = target if stop_at_sim_seconds is None else _finite(
        stop_at_sim_seconds, "Current segment stop", .001, target)
    # The physical learning budget remains independent of the Slurm wall limit.
    # A verified 24-hour allocation reduces avoidable job-boundary restarts.
    wall = _finite(max_wall_seconds, "Run wall limit", .01, 86400.)
    if type(seed) is not int or not 0 <= seed < 2 ** 63 - 404:
        raise ValueError("Bounded nonnegative integer seed required")
    if type(workers) is not int or workers != 2:
        raise ValueError("Complete coordinator requires exactly two reusable workers")
    timed = timed_profile is not None
    trainer_version, checkpoint_version, recovery_version = (
        (TIMED_VERSION, TIMED_CHECKPOINT_VERSION, TIMED_RECOVERY_VERSION) if timed else
        (VERSION, CHECKPOINT_VERSION, RECOVERY_VERSION))
    if any(type(v) is not int for v in (min_choice_samples, min_complete_matches, max_complete_matches)) \
            or not 1 <= min_choice_samples <= 100000 or not 2 <= min_complete_matches <= max_complete_matches <= 8 \
            or min_complete_matches % 2 or max_complete_matches % 2:
        raise ValueError("Bounded timed target and even complete-match limits required")
    if not timed and (min_choice_samples, min_complete_matches, max_complete_matches) != (512, 2, 8):
        raise ValueError("Variable match/choice batching requires an explicit timed profile")
    batch_cap = max_complete_matches if timed else 8
    if type(max_rounds) is not int or not batch_cap <= max_rounds <= 20000 or max_rounds % (2 if timed else 8) \
            or type(max_updates) is not int or not 1 <= max_updates <= 10000:
        raise ValueError("Finite paired-round/update campaign caps required")
    if max_updates_this_run is not None and (type(max_updates_this_run) is not int or max_updates_this_run < 1):
        raise ValueError("Optional per-run update cap must be a positive integer")
    if type(native_preflight) is not bool:
        raise ValueError("Native preflight must be an explicit Boolean")
    if shared_limit_profile is not None and not (timed and native_preflight):
        raise ValueError("Shared-limit candidate is restricted to explicit timed native preflight")
    idle_factory = "sim.a1_idle_recovery_training:make_graph_env"
    continuous_factory = "sim.a1_continuous_candidate:make_graph_env"
    contact_factory = "sim.a1_contact_candidate:make_graph_env"
    isolation_candidate = env_factory == ISOLATION_FACTORY
    if isolation_candidate:
        checkpoint_version, recovery_version = ISOLATION_CHECKPOINT_VERSION, ISOLATION_RECOVERY_VERSION
    idle_learning = env_factory == idle_factory
    continuous_candidate = env_factory in (continuous_factory, contact_factory, ISOLATION_FACTORY)
    if continuous_candidate and not timed:
        raise ValueError("Continuous candidate requires its explicit30s timed profile")
    if idle_learning and not (timed and native_preflight):
        raise ValueError("Idle recovery learning is restricted to an explicit bounded timed preflight")
    selected_interaction = selected_timed = None
    reward_version = CONTRACT_VERSION
    if timed:
        from .timed_training import FACTORY, load_timed_profile
        from .a1_reward_contract import TIMED_CONTRACT_VERSION
        if interaction_profile is not None:
            raise ValueError("Timed profile binds its own interaction policy; no separate override")
        if env_factory not in ("sim.a1_common_preparation:make_graph_env", FACTORY, idle_factory, continuous_factory, contact_factory, ISOLATION_FACTORY):
            raise ValueError("Timed profile cannot be combined with an unrelated factory")
        selected_timed = load_timed_profile(timed_profile)
        selected_timed.validate_source()
        from .timed_training import CONTACT_REVIEW_VERSION
        if selected_timed.version == CONTACT_REVIEW_VERSION and not (native_preflight or continuous_candidate):
            raise ValueError("Unresolved-contact continuation is bounded-candidate-only, not formal training")
        if continuous_candidate and selected_timed.version != CONTACT_REVIEW_VERSION:
            raise ValueError("Continuous candidate requires its exact shared contact-review profile")
        env_factory = env_factory if continuous_candidate else (idle_factory if idle_learning else FACTORY)
        reward_version = TIMED_CONTRACT_VERSION
    elif interaction_profile is not None:
        from .interaction_training import FACTORY, load_interaction_profile
        from .a1_reward_contract import INTERACTION_CONTRACT_VERSION
        if env_factory not in ("sim.a1_common_preparation:make_graph_env", FACTORY):
            raise ValueError("Research interaction profile cannot be combined with an unrelated factory")
        selected_interaction = load_interaction_profile(interaction_profile)
        selected_interaction.validate_source()
        env_factory, reward_version = FACTORY, INTERACTION_CONTRACT_VERSION
    elif env_factory == "sim.interaction_training:make_graph_env":
        raise ValueError("Research interaction factory requires an explicit selected profile")
    native_factory = env_factory in ("sim.a1_common_preparation:make_graph_env",
                                     "sim.interaction_training:make_graph_env",
                                     "sim.timed_training:make_graph_env", idle_factory, continuous_factory, contact_factory, ISOLATION_FACTORY)
    if native_preflight and (max_updates_this_run not in (1, 2) or wall > 1800. or workers != 2):
        raise ValueError("Native preflight requires exactly two workers, one or two eight-round updates, and <=1800s wall time")
    if not native_preflight and max_updates_this_run is not None \
            and native_factory and not continuous_candidate:
        raise ValueError("Native per-run update override is allowed only in bounded preflight")
    purpose = ("bounded_isolation_candidate" if isolation_candidate else
               "bounded_continuous_candidate" if continuous_candidate else
               "bounded_native_preflight" if native_preflight else "formal_research_campaign")
    receipt = _load_receipt(readiness_receipt, readiness_sha256)
    if continuous_candidate and receipt is not None:
        raise ValueError("Old formal receipts cannot admit the distinct continuous candidate")
    if receipt is None and not native_preflight and native_factory and not continuous_candidate:
        raise ValueError("Native formal training requires a verified readiness receipt")
    runtime = _runtime_identity()

    selected_exploration = (None if exploration_profile is None else
                            load_exploration_profile(exploration_profile))
    exploration_identity = None if selected_exploration is None else selected_exploration.identity()
    if schedule_factory is None:
        from .a1_complete_curriculum import CompleteCurriculumSchedule, load_complete_curriculum
        schedule_factory = CompleteCurriculumSchedule
        if timed:
            from .a1_timed_curriculum import load_timed_curriculum
            curriculum = load_timed_curriculum(curriculum, timed_profile=selected_timed,
                                               evidence_registry=evidence_registry)
        elif isinstance(curriculum, (str, Path)):
            curriculum = load_complete_curriculum(curriculum, evidence_registry=evidence_registry)
    if update_fn is None:
        from .a1_complete_update import ppo_minibatch_update
        update_fn = ppo_minibatch_update
    if (warm_start_state is None) != (warm_start_provenance is None) or (resume is not None and warm_start_state is not None):
        raise ValueError("Explicit warm-start state+provenance together; never combined with exact resume")
    if warm_start_checkpoint is not None and (resume is not None or warm_start_state is not None):
        raise ValueError("Parent initialization is distinct from exact resume or supplied initial weights")
    if resume is not None:
        header = torch.load(Path(resume), map_location="cpu", weights_only=True)
        if header.get("checkpoint_version") != checkpoint_version or header.get("trainer_version") != trainer_version:
            raise ValueError("Old checkpoint requires explicit weight migration, not exact resume")
        warm_start_provenance = copy.deepcopy(header.get("compatibility", {}).get("warm_start_provenance"))
    curriculum.validate_source()
    folder = Path(run).resolve()
    scene, package = Path(scene).resolve(), Path(package).resolve()
    if folder == scene or folder == package or folder.is_relative_to(scene) or folder.is_relative_to(package):
        raise ValueError("Run output must be separate from immutable scene/package inputs")
    if folder.exists():
        raise ValueError("Formal run output already exists; use a new attempt directory")
    folder.mkdir(parents=True)
    (folder / "episodes").mkdir()
    (folder / "updates").mkdir()
    (folder / "milestones").mkdir()
    stop_request = stop_request or StopRequest()
    started = clock()
    deadline = started + wall
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = worker_pool = None
    budget = _empty_budget()
    state = compatibility = policy = optimizer = scheduler = None
    durable_path = None
    accounted_attempts = set()
    startup_attempt_id = active_attempt_id = None
    active_jobs, active_accounted = [], False
    active_event, charged_rounds, launched_rounds = None, set(), set()
    starting_workers = False
    parent_initial_accounted = False
    completed_updates = completed_episodes = 0
    milestones, evaluation_requests, batch_history = [], [], []
    isolation_state = _new_isolation_state() if isolation_candidate else None
    summary = dict(trainer_version=trainer_version, status="initializing", seed=seed, workers=workers,
        execution_purpose=purpose,
        exploration_profile=exploration_identity,
        scope=("bounded native coordinator preflight; not formal training or fencing admission"
               if native_preflight else "bounded formal research campaign candidate; not validated fencing ability"),
        learned_attack_or_defence_demonstrated=False, reward_contract=reward_version,
        readiness_receipt=receipt, target_sim_seconds=target, stop_at_sim_seconds=stop_target,
        max_wall_seconds=wall, automatic_retry=False, output=str(folder),
        completed_updates=0, completed_episodes=0, physical_budget=copy.deepcopy(budget),
        checkpoint=None, independent_evaluation_completed=False)
    _json_atomic(folder / "summary.json", summary)

    def save_summary():
        summary.update(completed_updates=completed_updates, completed_episodes=completed_episodes,
                       physical_budget=copy.deepcopy(budget), elapsed_wall_seconds=clock()-started)
        if isolation_candidate:
            modes = [r["learning_mode"] for b in isolation_state["sampling_history"] for r in b["rounds"]]
            summary.update(isolation_state=copy.deepcopy(isolation_state),
                sampled_batches=len(isolation_state["sampling_history"]),
                discarded_episodes=modes.count("isolated_round_discard"),
                complete_no_choice_episodes=modes.count("complete_match_no_choice"),
                attempted_full_matches=sum(m in ("complete_match","complete_match_no_choice") for m in modes),
                completed_full_matches=sum(m in ("complete_match","complete_match_no_choice") for m in modes),
                learning_full_matches=modes.count("complete_match"),
                nonlearning_episodes=sum(m in ("isolated_round_discard","complete_match_no_choice","safety_truncated_no_choice") for m in modes),
                attempt_exposure_is_not_trusted_learning=True,
                environment_rebuilds=sum(v["total"] for v in isolation_state["worker_rebuild_counters"].values()))
        _json_atomic(folder / "summary.json", summary)

    def make_state(status="complete_update_boundary"):
        value = dict(checkpoint_version=checkpoint_version, trainer_version=trainer_version, status=status,
            compatibility=compatibility, compatibility_sha256=_digest(compatibility),
            policy_state=_copy_weights(policy), optimizer_state=copy.deepcopy(optimizer.state_dict()),
            weights_sha256=weights_sha(policy), snapshot_pool=copy.deepcopy(history),
            completed_updates=completed_updates, completed_episodes=completed_episodes,
            coordinator_generator_states={name: value.get_state().clone() for name, value in generators.items()},
            torch_rng_state=torch.get_rng_state().clone(), curriculum_state=scheduler.state_dict(),
            physical_budget=copy.deepcopy(budget), milestones=copy.deepcopy(milestones),
            evaluation_requests=copy.deepcopy(evaluation_requests),
            last_completed_worker_streams=copy.deepcopy(last_streams),
            attempt_ledger=dict(version=recovery_version, owner_run=str(folder),
                                accounted_ids=sorted(accounted_attempts)),
            resume_scope="complete optimizer/update boundary; independent per-round streams are deterministic",
            readiness_receipt_sha256=None if receipt is None else receipt["sha256"],
            warm_start_provenance=copy.deepcopy(warm_start_provenance))
        if timed:
            value["batch_history"] = copy.deepcopy(batch_history)
        if isolation_candidate:
            value["isolation_state"] = copy.deepcopy(isolation_state)
        return value

    def commit_boundary(path, candidate):
        nonlocal state, durable_path
        try:
            durability = _save_boundary(path, candidate)
        except OSError:
            # A failure after atomic replacement must not undo a committed PPO
            # update. A failure before replacement keeps the old boundary.
            try:
                written = torch.load(path, map_location="cpu", weights_only=True)
                if _same_state(written, candidate):
                    state, durable_path = candidate, Path(path)
                    summary["checkpoint_durability"] = dict(file_fsync=True, atomic_replace=True,
                        directory_fsync=False, scope="checkpoint verified after write exception; directory sync unconfirmed")
            except (OSError, ValueError, RuntimeError, EOFError):
                pass
            raise
        state, durable_path = candidate, Path(path)
        summary["checkpoint_durability"] = durability

    try:
        episode_s = selected_timed.episode_s if selected_timed is not None else 60.
        env_kwargs = dict(package=str(package), episode_s=episode_s, common_preparation=True)
        if selected_timed is not None:
            env_kwargs["timed_profile"] = str(selected_timed.source_path)
            summary["timed_profile"] = selected_timed.identity()
        if shared_limit_profile is not None:
            env_kwargs["shared_limit_profile"] = str(Path(shared_limit_profile).resolve())
        if selected_interaction is not None:
            env_kwargs["interaction_profile"] = str(selected_interaction.source_path)
            summary["interaction_profile"] = selected_interaction.identity()
        for name, value in (("contact_profile", contact_profile), ("attack_patch", attack_patch),
                            ("action_subset", action_subset), ("mechanical_stop_policy", mechanical_stop_policy)):
            if value is not None:
                env_kwargs[name] = str(Path(value).resolve())
        env = _resolve(env_factory)(str(scene), **env_kwargs)
        curriculum.validate_environment(env)
        obs = env.reset()
        parent_initial = getattr(env, "last_preparation", {}) or {}
        _charge(budget, parent_initial.get("charged_physical_seconds", 0.), preparation=True)
        parent_initial_accounted = True
        identity = _env_identity(env)
        if isolation_candidate:
            cfg = RolloutWorkerConfig(str(scene), env_kwargs, {}, identity)
            if _isolation_policy_identity(cfg) is None or env.isolation_limits != {
                    "max_consecutive_empty_batches":3,"max_consecutive_rebuilds":3}:
                raise InvalidRound("Source-bound isolation profile is required")
            env.round_isolation_policy.validate_source()
        descriptor_env = SimpleNamespace(node_names=tuple(env.node_names), action_names=tuple(env.action_names),
                                         catalog=copy.deepcopy(env.catalog), decision_dt=env.decision_dt,
                                         identity=lambda: copy.deepcopy(identity))
        if timed:
            descriptor_env.legacy_opportunity_identity = copy.deepcopy(env.legacy_opportunity_identity)
        policy_kwargs = {} if selected_exploration is None else dict(
            departure_hazard=selected_exploration.departure_hazard_per_second)
        policy = GraphPolicy(_build_encoder(env, obs), decision_dt=env.decision_dt,
                             **policy_kwargs).cpu().eval()
        if warm_start_checkpoint is not None:
            if timed:
                from .a1_timed_checkpoint import initialize_timed_policy_from_complete
                warm_start_state, warm_start_provenance = initialize_timed_policy_from_complete(warm_start_checkpoint, env)
            else:
                from .a1_complete_checkpoint import initialize_policy_from_parent
                warm_start_state, warm_start_provenance = initialize_policy_from_parent(warm_start_checkpoint, env)
        if warm_start_state is not None:
            if not isinstance(warm_start_provenance, dict):
                raise ValueError("Warm-start provenance must be an explicit object")
            parent_metadata = warm_start_provenance.get("parent_policy_metadata")
            if parent_metadata is not None and parent_metadata != policy.metadata():
                raise ValueError("Warm-start policy/exploration metadata differs from new campaign")
            expected_weights = policy.state_dict()
            if not isinstance(warm_start_state, dict) or set(warm_start_state) != set(expected_weights) or any(
                    not isinstance(value, torch.Tensor) or value.shape != expected_weights[key].shape
                    or value.dtype != expected_weights[key].dtype or not torch.isfinite(value).all()
                    for key, value in warm_start_state.items()):
                raise ValueError("Warm-start weights must be finite and match the exact policy tensor schema")
            policy.load_state_dict(warm_start_state, strict=True)
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        scheduler = schedule_factory(curriculum)
        generators = dict(curriculum=torch.Generator().manual_seed(seed+404),
                          pool=torch.Generator().manual_seed(seed+303),
                          minibatch=torch.Generator().manual_seed(seed+505))
        compatibility = dict(trainer=trainer_version, checkpoint=checkpoint_version,
            execution_purpose=purpose,
            environment=identity, env_factory=env_factory, env_kwargs=copy.deepcopy(env_kwargs),
            policy=policy.metadata(), source_sha256=_source_identity(), curriculum=curriculum.identity(),
            exploration_profile=exploration_identity,
            reward_contract=reward_version, parallel_version=PARALLEL_VERSION,
            rng_version=RNG_VERSION, schedule=dict(seed=seed, episodes_per_update=8, waves_per_update=4, episodes_per_wave=2, episode_s=episode_s,
                round_seed_derivation="sha256(rng_version:seed:round_index) modulo (2**63-203)",
                target_sim_seconds=target, max_rounds=max_rounds, max_updates=max_updates,
                opponent_pool_size=4),
            optimizer=dict(type="Adam", learning_rate=.0003, epochs=2, clip=.2,
                           value_coefficient=.5, entropy_coefficient=.001, minibatch_size=256),
            warm_start_provenance=copy.deepcopy(warm_start_provenance),
            runtime=runtime)
        if timed:
            compatibility["timed_profile"] = selected_timed.identity()
            compatibility["schedule"].update(batch_mode="bounded_timed_episode_real_choices_v2_prefix_bootstrap",
                episodes_per_update=None, waves_per_update=None,
                min_complete_matches=min_complete_matches, max_complete_matches=max_complete_matches,
                min_choice_samples=min_choice_samples,
                insufficient_choices="update_at_maximum_with_reported_shortfall",
                batch_bounds_apply_to="sampled episodes including safety-truncated prefixes, not completed full matches",
                bootstrap_safety_truncation=True,
                truncation_mode="safety_truncated_bootstrap",
                safety_aborted="charge_valid_prefix_with_frozen_critic_bootstrap_no_terminal_reward",
                no_valid_prefix_rows="bounded_stop_for_review_without_optimizer_step")
            if isolation_candidate:
                compatibility["schedule"].update(batch_mode="bounded_isolation_sampling_v3",
                    no_valid_prefix_rows="persist_empty_sampling_boundary_then_bounded_new_sampling",
                    experiment_limits=copy.deepcopy(env.isolation_limits),
                    sampling_index="independent_of_optimizer_updates",
                    rebuild_initialization="separate_physical_cost_not_curriculum_learning")
        if selected_interaction is not None:
            compatibility["interaction_profile"] = selected_interaction.identity()
            if identity.get("interaction_profile") != compatibility["interaction_profile"] \
                    or identity.get("reward_contract") != reward_version:
                raise ValueError("Research environment/profile/reward identity mismatch")
            release_binding = _interaction_release_binding(selected_interaction, policy.encoder, identity)
            if release_binding is not None:
                compatibility["interaction_release_binding"] = release_binding
                summary["interaction_release_binding"] = release_binding
        if receipt is not None:
            if timed:
                from .a1_timed_readiness import selected_files, validate_receipt
                if selected_exploration is None:
                    raise ValueError("Timed stage-one receipt requires its explicit exploration profile")
                selected_paths = selected_files(scene, curriculum.source_path,
                    selected_exploration.source_path, selected_timed.source_path)
                validate_receipt(receipt, compatibility=compatibility,
                    source=compatibility["source_sha256"], paths=selected_paths, runtime=runtime,
                    seed=seed, workers=workers, target=target, stop_target=stop_target)
            else:
                selected_paths = dict(
                scene_mjb=scene / "scene.mjb", scene_meta_json=scene / "scene_meta.json",
                curriculum=curriculum.source_path, contact_profile=contact_profile,
                attack_patch=attack_patch, action_subset=action_subset,
                mechanical_stop_policy=mechanical_stop_policy,
                launch_script=ROOT / "tools/a1_complete_train.sbatch")
                if selected_exploration is not None:
                    selected_paths["exploration_profile"] = selected_exploration.source_path
                if selected_interaction is not None:
                    selected_paths["interaction_profile"] = selected_interaction.source_path
                _validate_receipt(receipt, compatibility["source_sha256"], selected_paths, seed, workers, target, stop_target,
                    runtime=runtime, interaction_release_binding=compatibility.get("interaction_release_binding"),
                    compatibility=compatibility)
            (folder / "readiness_receipt.json").write_bytes(Path(receipt["path"]).read_bytes())
        history, last_streams = [_snapshot(policy)], []
        if resume is not None:
            previous = torch.load(Path(resume), map_location="cpu", weights_only=True)
            if previous.get("checkpoint_version") != checkpoint_version \
                    or previous.get("compatibility") != compatibility \
                    or previous.get("compatibility_sha256") != _digest(compatibility):
                raise ValueError("Formal checkpoint source/environment/curriculum/exploration/schedule mismatch")
            if previous.get("status") not in ("complete_update_boundary", "operational_interruption_boundary"):
                raise ValueError("Hard-fault checkpoint cannot be resumed automatically")
            previous, recovered = _reconcile_attempts(previous, resume)
            summary["recovered_abandoned_attempts"] = recovered
            accounted_attempts = set(previous["attempt_ledger"]["accounted_ids"])
            history = _restore(previous, policy, optimizer, scheduler, generators)
            state, durable_path = previous, Path(resume)
            completed_updates, completed_episodes = previous["completed_updates"], previous["completed_episodes"]
            batch_history = copy.deepcopy(previous.get("batch_history", []))
            if isolation_candidate:
                isolation_state = copy.deepcopy(previous["isolation_state"])
            initialization_budget = copy.deepcopy(budget)
            budget = copy.deepcopy(previous["physical_budget"])
            _charge(budget, initialization_budget["measured_physical_seconds"], preparation=True)
            milestones = copy.deepcopy(previous["milestones"])
            evaluation_requests = copy.deepcopy(previous["evaluation_requests"])
            last_streams = copy.deepcopy(previous.get("last_completed_worker_streams", []))
        _archive_sources(folder, compatibility["source_sha256"])
        _json_atomic(folder / "compatibility.json", compatibility)
        config = RolloutWorkerConfig(str(scene), env_kwargs, policy.metadata(), identity,
            env_factory=env_factory, expected_source_identity=compatibility["source_sha256"],
            isolation_rebuild_counters={} if isolation_state is None else copy.deepcopy(isolation_state["worker_rebuild_counters"]))
        commit_boundary(folder / "startup_boundary.pt", make_state())
        _release(env)
        env = None
        del obs
        import gc
        gc.collect()
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                ctypes.CDLL(None).malloc_trim(0)
            except (AttributeError, OSError):
                pass
        stop_request.check()
        if clock() >= deadline:
            raise TrainingInterrupted("initialization_wall_budget")
        startup_attempt_id = _attempt_id(folder, "worker_startup")
        startup_event = dict(recovery_version=recovery_version, attempt_id=startup_attempt_id,
            compatibility_sha256=_digest(compatibility), workers=workers, status="pending")
        _json_atomic(folder / "startup_attempt.json", startup_event)
        starting_workers = True
        worker_pool = pool_factory(config, workers=workers, max_workers=2,
                                   startup_timeout=min(300., deadline-clock()),
                                   stop_request=stop_request)
        _json_atomic(folder / "startup_attempt.json", dict(startup_event, status="complete",
            worker_metadata=copy.deepcopy(worker_pool.worker_metadata)))
        for metadata in worker_pool.worker_metadata:
            consumed = metadata.get("initialization_physical_seconds")
            _charge(budget, consumed, 2., preparation=True)
        starting_workers = False
        accounted_attempts.add(startup_attempt_id)
        summary["worker_startup"] = copy.deepcopy(worker_pool.worker_metadata)
        commit_boundary(folder / "initial.pt", make_state())
        summary.update(status="training", checkpoint=str(folder / "initial.pt"))
        save_summary()
        run_start_updates = completed_updates
        while budget["charged_budget_seconds"] < stop_target \
                and completed_updates < max_updates and completed_episodes + batch_cap <= max_rounds \
                and (not isolation_candidate or _isolation_limit(isolation_state) is None):
            stop_request.check()
            if clock() >= deadline:
                raise TrainingInterrupted("wall_clock_budget")
            if max_updates_this_run is not None and completed_updates-run_start_updates >= max_updates_this_run:
                break
            curriculum.validate_source()
            if selected_exploration is not None:
                selected_exploration.validate_source()
            if selected_interaction is not None:
                selected_interaction.validate_source()
            if selected_timed is not None:
                selected_timed.validate_source()
                curriculum.validate_timed_budget(completed_episodes, batch_cap, episode_s, min_choice_samples, wall)
            else:
                curriculum.validate_budget(completed_episodes, 8, 60., 8, wall)
            if _source_identity() != compatibility["source_sha256"]:
                raise InvalidRound("Source changed after campaign snapshot")
            before = weights_sha(policy)
            frozen_weights = _copy_weights(policy)
            frozen_history = copy.deepcopy(history)
            active_jobs, charged_rounds, launched_rounds, active_accounted = [], set(), set(), False
            batch_index = len(isolation_state["sampling_history"])+1 if isolation_candidate else completed_updates+1
            active_attempt_id = _attempt_id(folder, "batch", batch_index)
            planned = list(range(completed_episodes, completed_episodes + batch_cap))
            active_event = dict(recovery_version=recovery_version, attempt_id=active_attempt_id,
                compatibility_sha256=_digest(compatibility), update_index=batch_index,
                round_indices=planned, actor_sha256=before, state_boundary_sha256=state["weights_sha256"],
                waves=[dict(wave_index=i, round_indices=planned[2*i:2*i+2], status="not_dispatched")
                       for i in range(batch_cap // 2)])
            # All potentially dispatched IDs exist before the first worker action.
            _json_atomic(folder / "pending_batch.json", active_event)
            results = []
            for wave_index in range(batch_cap // 2):
                stop_request.check()
                if clock() >= deadline:
                    raise TrainingInterrupted("wall_budget_between_complete_waves")
                assignments = scheduler.reserve_pair(generators["curriculum"])
                if len(assignments) != 2 or {a["learner_slot"] for a in assignments} != {"a1", "a2"}:
                    raise InvalidRound("Complete curriculum must reserve a matched two-slot pair")
                selected_snapshot = None
                if assignments[0]["opponent_type"] == "selfplay":
                    snap = frozen_history[int(torch.randint(len(frozen_history), (1,), generator=generators["pool"]))]
                    selected_snapshot = dict(kind="selfplay", state_dict=snap["state_dict"], identity_sha256=snap["id"])
                pair_jobs = []
                for offset, assignment in enumerate(assignments):
                    index = planned[2*wave_index+offset]
                    descriptor = copy.deepcopy(curriculum.describe_assignment(
                        assignment, descriptor_env, selfplay_opponent=selected_snapshot))
                    expected_keys = {"learner_slot", "opponent", "reset_kwargs", "setup_spec",
                                     "evidence_base", "strict_reward_contract", "reward_contract_version"}
                    if set(descriptor) != expected_keys or descriptor["learner_slot"] != assignment["learner_slot"]:
                        raise InvalidRound("Unexpected complete-curriculum worker descriptor")
                    if timed and (descriptor["strict_reward_contract"] is not True or
                                  descriptor["reward_contract_version"] != reward_version):
                        raise InvalidRound("Timed curriculum must explicitly select the timed reward contract")
                    evidence_base = dict(descriptor.pop("evidence_base"), compatibility_sha256=_digest(compatibility),
                        attempt_output=str(folder), reward_contract=reward_version)
                    round_seed = _round_seed(seed, index)
                    pair_jobs.append(RoundJob(round_index=index, update_index=batch_index,
                        learner_state=copy.deepcopy(frozen_weights), learner_weights_sha256=before,
                        generator_states=make_round_generators(round_seed), deadline=deadline, rng_seed=round_seed,
                        evidence_base=evidence_base,
                        evidence_path=str(folder / "episodes" / f"round_{index:06d}.json"),
                        bootstrap_safety_truncation=timed, **descriptor))
                active_jobs.extend(pair_jobs)
                wave = active_event["waves"][wave_index]
                wave.update(status="pending", assignments=copy.deepcopy(assignments))
                _json_atomic(folder / "pending_batch.json", active_event)
                # This in-memory distinction is knowable on a caught write
                # failure. A sudden crash after the durable pending journal
                # remains conservatively unknown during later reconciliation.
                launched_rounds.update(job.round_index for job in pair_jobs)
                pair_results = worker_pool.collect(pair_jobs, stop_request=stop_request)
                if [r.round_index for r in pair_results] != [j.round_index for j in pair_jobs] or \
                        any(r.update_index != batch_index or r.evidence.get("status") != "complete"
                            for r in pair_results):
                    raise InvalidRound("Only complete ordered wave results may enter the eight-round batch")
                measured_results = [_result_seconds(result.evidence) for result in pair_results]
                if any(value is None for value in measured_results):
                    raise InvalidRound("Completed wave lacks measured physical cost")
                for result, measured in zip(pair_results, measured_results):
                    _charge(budget, measured)
                    if isolation_candidate:
                        # Already included in measured; classify without double charging.
                        budget["preparation_and_initialization_physical_seconds"] += _finite(
                            result.evidence.get("physical_accounting",{}).get("rebuild_initialization_physical_seconds",0.),
                            "Verified rebuild initialization",0.,2.)
                    charged_rounds.add(result.round_index)
                # Changes the next wave's opportunity, never this batch's actor.
                scheduler.record_pair(assignments, [r.evidence for r in pair_results])
                results.extend(pair_results)
                wave.update(status="complete", measured_physical_seconds=measured_results)
                _json_atomic(folder / "pending_batch.json", active_event)
                if weights_sha(policy) != before:
                    raise InvalidRound("Learner changed between frozen collection waves")
                if timed:
                    eligible = _timed_learning_results(results, allow_isolation=isolation_candidate)
                    sample_count = sum(len(r.rows) for r in eligible)
                    active_event["sampled_episodes"] = len(results)
                    active_event["eligible_choice_samples"] = sample_count
                    active_event["excluded_safety_round_indices"] = [r.round_index for r in results
                        if r.evidence.get("learning_eligible") is False]
                    active_event["truncated_prefix_round_indices"] = [r.round_index for r in results
                        if r.evidence.get("learning_mode") == "safety_truncated_bootstrap"]
                    _json_atomic(folder / "pending_batch.json", active_event)
                    if isolation_candidate and any(r.evidence.get("isolation_experiment_limit_reached") is True
                                                   for r in pair_results):
                        break  # Commit this known batch before stopping; never dispatch a fourth.
                    if len(results) >= min_complete_matches and sample_count >= min_choice_samples:
                        break
            active_accounted = True
            accounted_attempts.add(active_attempt_id)
            if weights_sha(policy) != before:
                raise InvalidRound("Learner changed during rollout collection")
            stop_request.check()
            if clock() >= deadline:
                raise TrainingInterrupted("wall_budget_before_optimizer")
            learning_results = _timed_learning_results(results, allow_isolation=isolation_candidate) if timed else results
            rows = [row for result in learning_results for row in result.rows]
            if isolation_candidate and not rows:
                completed_episodes += len(results)
                _append_isolation_batch(isolation_state,results,updated=False,update_index=completed_updates)
                _validate_isolation_history(make_state())
                last_streams = [dict(round_index=r.round_index,generator_states=r.generator_states,
                                    runtime_rng_state=r.runtime_rng_state) for r in results]
                commit_boundary(folder / "checkpoint.pt",make_state())
                _json_atomic(folder / "updates" / f"sampling_{batch_index:06d}.json",dict(
                    sampling_batch=copy.deepcopy(isolation_state["sampling_history"][-1]),
                    optimizer_updated=False,before_weights_sha256=before,after_weights_sha256=weights_sha(policy),
                    physical_budget=budget,terminals=[r.evidence["termination"] for r in results]))
                active_jobs=[]
                summary["checkpoint"]=str(folder / "checkpoint.pt")
                save_summary()
                continue
            if timed and not rows:
                summary["unattributed_safety_review"] = dict(
                    round_indices=[r.round_index for r in results], charged_matches=len(results),
                    reason="No full-match or valid bootstrapped prefix supplied real choices; no optimizer step or fabricated draw",
                    automatic_retry=False)
                raise TrainingInterrupted("unattributed_safety_only_batch_review")
            metrics = update_fn(policy, optimizer, rows,
                generator=generators["minibatch"], epochs=2, minibatch_size=256)
            curriculum.validate_source()
            if selected_exploration is not None:
                selected_exploration.validate_source()
            if selected_interaction is not None:
                selected_interaction.validate_source()
            if selected_timed is not None:
                selected_timed.validate_source()
            if _source_identity() != compatibility["source_sha256"]:
                raise InvalidRound("Source changed during optimizer update")
            completed_updates += 1
            completed_episodes += len(results)
            budget["completed_learning_physical_seconds"] += sum(
                _finite(result.evidence.get("valid_prefix_duration_s", result.evidence["duration_s"]),
                        "Trusted post-setup learning interaction", 0., episode_s)
                for result in learning_results)
            if timed:
                prefix_count = sum(r.evidence.get("learning_mode") == "safety_truncated_bootstrap"
                                   for r in learning_results)
                batch_history.append(dict(update_index=completed_updates, first_round=results[0].round_index,
                    sampled_episodes=len(results), completed_full_matches=len(learning_results)-prefix_count,
                    truncated_prefixes=prefix_count, learning_episodes=len(learning_results),
                    excluded_safety_episodes=len(results)-len(learning_results), choice_samples=len(rows),
                    choice_target_reached=len(rows) >= min_choice_samples))
                summary["timed_batch_history"] = copy.deepcopy(batch_history)
                summary["completed_full_matches"] = sum(r["completed_full_matches"] for r in batch_history)
                summary["truncated_prefixes"] = sum(r["truncated_prefixes"] for r in batch_history)
                summary["excluded_safety_episodes"] = sum(r["excluded_safety_episodes"] for r in batch_history)
                summary["actual_choice_samples"] = sum(r["choice_samples"] for r in batch_history)
            if isolation_candidate:
                _append_isolation_batch(isolation_state,results,updated=True,update_index=completed_updates)
                _validate_isolation_history(make_state())
            newest = _snapshot(policy)
            if all(row["id"] != newest["id"] for row in history):
                history.append(newest)
                history = history[-4:]
            last_streams = [dict(round_index=result.round_index, generator_states=result.generator_states,
                                runtime_rng_state=result.runtime_rng_state) for result in results]
            for milestone in MILESTONES:
                if milestone <= target and milestone not in milestones \
                        and budget["measured_physical_seconds"] >= milestone:
                    milestones.append(milestone)
                    evaluation_requests.append(dict(milestone_sim_seconds=milestone,
                        actual_measured_physical_seconds=budget["measured_physical_seconds"],
                        status="pending_independent_nonlearning_evaluation", common_environment=identity,
                        curriculum_identity=curriculum.identity(),
                        checkpoint=str(folder / "milestones" / f"milestone_{int(milestone):08d}.pt")))
            commit_boundary(folder / "checkpoint.pt", make_state())
            for request in evaluation_requests:
                checkpoint = Path(request["checkpoint"])
                if checkpoint.parent == folder / "milestones" and not checkpoint.exists():
                    _save_boundary(checkpoint, state)
            _json_atomic(folder / "eval_requests.json", evaluation_requests)
            _json_atomic(folder / "updates" / f"update_{completed_updates:06d}.json", dict(
                update_index=completed_updates, round_indices=[r.round_index for r in results],
                before_weights_sha256=before, after_weights_sha256=weights_sha(policy), metrics=metrics,
                physical_budget=budget, terminals=[r.evidence["termination"] for r in results],
                **({"timed_batch": copy.deepcopy(batch_history[-1])} if timed else {})))
            active_jobs = []
            summary["checkpoint"] = str(folder / "checkpoint.pt")
            save_summary()
            if timed:
                # Expose collection quality after each durable update rather
                # than making the user wait hours for the final summary.
                # This is informational, never another automatic stop gate.
                try:
                    publish_progress(summary, results)
                except Exception:
                    # Optional diagnostics remain non-gating even if an
                    # unexpected formatter implementation itself is broken.
                    summary["progress_log_unavailable"] = True
        isolation_limit = _isolation_limit(isolation_state) if isolation_candidate else None
        summary["status"] = ("stopped_at_isolation_experiment_limit" if isolation_limit is not None else
                             "stopped_at_charged_physical_budget" if budget["charged_budget_seconds"] >= stop_target
                             else "stopped_at_explicit_update_or_round_cap")
        if isolation_limit is not None:
            summary["isolation_experiment_limit_reason"] = isolation_limit
            summary["automatic_retry"] = False
        summary["requested_measured_milestone_reached"] = budget["measured_physical_seconds"] >= stop_target
        if native_preflight and isolation_limit is None:
            summary["termination_reason"] = summary["status"]
            summary["status"] = "completed_bounded_native_preflight"
        save_summary()
        return summary
    except BaseException as exc:
        failure_details = describe_failure(exc)
        operational = operational_report(failure_details)
        if getattr(exc, "failure", None) is not None:
            summary["worker_failure"] = bounded(exc.failure)
        summary["failure_details"] = failure_details
        if env is not None and not parent_initial_accounted:
            preparation = getattr(env, "last_preparation", None)
            confirmed = isinstance(preparation, dict) and preparation.get("native_start_tick") == 0 \
                and preparation.get("native_start_time_s") == 0.
            measured = _native_clock(env) if confirmed else None
            _charge(budget, measured, 2., preparation=True)
            budget["aborted_attempts"] += 1
        if starting_workers:
            metadata = [] if worker_pool is None else worker_pool.worker_metadata
            for index in range(workers):
                measured = metadata[index].get("initialization_physical_seconds") if index < len(metadata) else None
                _charge(budget, measured, 2., preparation=True)
            accounted_attempts.add(startup_attempt_id)
            # Even a proven OS error does not establish what a partially
            # initialized worker did. Cost reservation is not a stop ack.
            # Keep the original cause, but quarantine this incomplete startup
            # instead of advertising a resume that reconciliation must reject.
            add_secondary(exc, UnconfirmedWorkerInterruption(
                "Worker startup did not commit all verified acknowledgements"),
                stage="worker_startup_evidence_review")
        if active_jobs and (state is None or active_event is None or active_attempt_id not in
                            state.get("attempt_ledger",{}).get("accounted_ids",[])):
            for job in active_jobs:
                if job.round_index not in launched_rounds:
                    continue
                path = Path(job.evidence_path)
                try:
                    evidence = json.loads(path.read_text()) if path.exists() else {}
                    if isolation_candidate and evidence.get("learning_mode") == "isolated_round_discard":
                        add_secondary(exc,UnconfirmedWorkerInterruption(
                            "Discard/rebuild sampling counters were not committed; manual review required"),
                            stage="uncommitted_isolation_ledger")
                    if _hard_round_evidence(evidence):
                        sibling_error = InvalidRound("Pending sibling record contains hard-invalid evidence")
                        sibling_error.record = bounded(dict(path=str(path), evidence=evidence))
                        add_secondary(exc, sibling_error, stage="pending_batch_evidence_review")
                    measured = _result_seconds(evidence)
                except (ValueError, OSError, KeyError, TypeError) as evidence_error:
                    add_secondary(exc, evidence_error, stage="pending_batch_evidence_read")
                    measured = None
                if job.round_index not in charged_rounds:
                    _charge(budget, measured, episode_s + 2.)
                    charged_rounds.add(job.round_index)
                budget["aborted_attempts"] += 1
            if active_attempt_id is not None:
                accounted_attempts.add(active_attempt_id)
        failure_details = describe_failure(exc)
        operational = operational_report(failure_details)
        summary["failure_details"] = failure_details
        disposition = failure_disposition(failure_details, has_durable_state=state is not None)
        summary["last_durable_checkpoint"] = None if durable_path is None else str(durable_path)
        if state is not None:
            # Rollback algorithm state only; failed/interrupted native work is
            # still charged. No selective replay and no partial PPO checkpoint.
            attempted_budget = copy.deepcopy(budget)
            attempted_budget["completed_learning_physical_seconds"] = state["physical_budget"]["completed_learning_physical_seconds"]
            history = _restore(state, policy, optimizer, scheduler, generators)
            completed_updates, completed_episodes = state["completed_updates"], state["completed_episodes"]
            batch_history = copy.deepcopy(state.get("batch_history", []))
            if isolation_candidate:
                isolation_state=copy.deepcopy(state["isolation_state"])
            if timed:
                summary["timed_batch_history"] = copy.deepcopy(batch_history)
                summary["completed_full_matches"] = sum(r["completed_full_matches"] for r in batch_history)
                summary["truncated_prefixes"] = sum(r["truncated_prefixes"] for r in batch_history)
                summary["excluded_safety_episodes"] = sum(r["excluded_safety_episodes"] for r in batch_history)
                summary["actual_choice_samples"] = sum(r["choice_samples"] for r in batch_history)
            milestones = copy.deepcopy(state["milestones"])
            evaluation_requests = copy.deepcopy(state["evaluation_requests"])
            last_streams = copy.deepcopy(state["last_completed_worker_streams"])
            budget = attempted_budget
            failed_state = make_state(disposition["boundary_status"])
            target_path = folder / disposition["boundary_filename"]
            try:
                summary["checkpoint_durability"] = _save_boundary(target_path, failed_state)
                summary["checkpoint"] = str(target_path)
            except BaseException as save_error:
                summary["checkpoint"] = None if durable_path is None else str(durable_path)
                summary["checkpoint_save_error"] = f"{type(save_error).__name__}: {save_error}"
                summary["failure_details"] = add_secondary(exc, save_error,
                    stage="failure_boundary_write")
        failure_details = describe_failure(exc)
        operational = operational_report(failure_details)
        disposition = failure_disposition(failure_details, has_durable_state=state is not None)
        if state is not None and failed_state["status"] != disposition["boundary_status"]:
            # A newly discovered hard or unconfirmed secondary cannot leave
            # only a seemingly resumable boundary. The summary also gates it.
            try:
                review_path = folder / disposition["boundary_filename"]
                _save_boundary(review_path, make_state(disposition["boundary_status"]))
                summary["checkpoint"] = str(review_path)
            except BaseException as marker_error:
                summary["hard_marker_write_error"] = describe_failure(marker_error)
                summary["manual_review_required_before_any_resume"] = True
        summary.update(status=disposition["status"],
                       error=f"{type(exc).__name__}: {failure_details['error']}", automatic_retry=False,
                       failure_classification=failure_details["classification"],
                       manual_operational_resume_allowed=disposition["manual_operational_resume_allowed"],
                       manual_review_required_before_any_resume=disposition["manual_review_required_before_any_resume"])
        if operational and timed and isinstance(exc, TrainingInterrupted) \
                and str(exc) == "unattributed_safety_only_batch_review":
            summary.update(status="stopped_for_unattributed_safety_review", manual_operational_resume_allowed=False,
                           manual_review_required_before_any_resume=True)
        try:
            save_summary()
        except BaseException as save_error:
            summary["summary_save_error"] = f"{type(save_error).__name__}: {save_error}"
            summary["failure_details"] = add_secondary(exc, save_error, stage="failure_summary_write")
            operational = operational_report(summary["failure_details"])
            disposition = failure_disposition(summary["failure_details"], has_durable_state=state is not None)
            if not operational:
                summary.update(status=disposition["status"],
                               failure_classification=summary["failure_details"]["classification"],
                               manual_operational_resume_allowed=False,
                               manual_review_required_before_any_resume=disposition["manual_review_required_before_any_resume"])
                if state is not None:
                    try:
                        review_path = folder / disposition["boundary_filename"]
                        _save_boundary(review_path, make_state(disposition["boundary_status"]))
                        summary["checkpoint"] = str(review_path)
                    except BaseException as marker_error:
                        summary["hard_marker_write_error"] = describe_failure(marker_error)
                        summary["manual_review_required_before_any_resume"] = True
            _best_effort_error_notice(dict(status=summary["status"], error=summary["error"],
                checkpoint=summary["checkpoint"], summary_save_error=summary["summary_save_error"]))
        if not operational and not unconfirmed_report(summary["failure_details"]):
            raise
        return summary
    finally:
        # Cleanup is diagnostic after the primary stop/commit decision. Never
        # replace that decision with a later close()/transport exception.
        for name, operation in (("worker_pool", lambda: worker_pool.close(cancel=True)
                                if worker_pool is not None else None),
                               ("parent_environment", lambda: _release(env))):
            try:
                operation()
            except BaseException as cleanup_error:
                summary.setdefault("cleanup_failures", []).append(dict(
                    resource=name, failure_details=describe_failure(cleanup_error)))
        if summary.get("cleanup_failures"):
            try:
                save_summary()
            except BaseException as save_error:
                _best_effort_error_notice(dict(cleanup_failures=summary["cleanup_failures"],
                    cleanup_summary_save_error=describe_failure(save_error)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--package", type=Path, default=ROOT / "assets/a1_pose_bank_v1")
    parser.add_argument("--curriculum", type=Path, default=ROOT / "config/a1_complete_curriculum_v1_candidate.json")
    parser.add_argument("--exploration-profile", type=Path,
                        help="Explicit global departure-prior candidate; omitted preserves legacy 0.5/s")
    parser.add_argument("--interaction-profile", type=Path,
                        help="Explicit authorized common research interaction rules; omitted preserves v1")
    parser.add_argument("--timed-profile", type=Path,
                        help="Opt-in versioned timed-score candidate; profile binds the episode horizon and interaction policy")
    parser.add_argument("--min-choice-samples", type=int, default=512)
    parser.add_argument("--min-complete-matches", type=int, default=2)
    parser.add_argument("--max-complete-matches", type=int, default=8)
    for name, filename in (("contact-profile", "contact_candidate_10ms.json"),
                           ("attack-patch", "a1_lite_motion_patch_v2_candidate.json"),
                           ("action-subset", "a1_lite_subset_v1.json"),
                           ("mechanical-stop-policy", "mechanical_stop_candidate_v1.json")):
        parser.add_argument("--"+name, type=Path, default=ROOT / "config" / filename)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=(2,), default=2)
    parser.add_argument("--target-sim-seconds", type=float, default=21600.)
    parser.add_argument("--stop-at-sim-seconds", type=float)
    parser.add_argument("--max-wall-seconds", type=float, default=21000.)
    parser.add_argument("--max-rounds", type=int, default=20000)
    parser.add_argument("--max-updates", type=int, default=10000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evidence-registry", type=Path)
    parser.add_argument("--warm-start", dest="warm_start_checkpoint", type=Path,
                        help="Explicit parent weights only; fresh optimizer/RNG/curriculum, not exact resume")
    parser.add_argument("--readiness-receipt", type=Path)
    parser.add_argument("--readiness-sha256")
    parser.add_argument("--native-preflight", action="store_true")
    parser.add_argument("--max-updates-this-run", type=int)
    args = parser.parse_args(argv)
    if args.max_updates_this_run is not None and not args.native_preflight:
        parser.error("--max-updates-this-run is only allowed with --native-preflight")
    # This executable is CPU-only; module import itself has no GL side effects.
    os.environ["MUJOCO_GL"] = "disable"
    os.environ.pop("PYOPENGL_PLATFORM", None)
    stop = StopRequest()
    old_handlers = {signum: signal.signal(signum, stop.signal) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = run_complete_training(**vars(args), stop_request=stop)
        print(json.dumps({key: result[key] for key in
                          ("status", "completed_updates", "completed_episodes", "physical_budget", "checkpoint")}, indent=2))
        return 0 if result["status"].startswith("stopped_at_") or result["status"] == "completed_bounded_native_preflight" else 2
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
