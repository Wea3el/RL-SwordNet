"""Bounded A1-Lite coordinator: complete paired rounds, one central PPO update.

This is an executable research-campaign candidate, not a fencing certification.
Formal CLI runs require the separately audited readiness receipt. The explicitly
bounded native-preflight mode is separate and cannot resume as formal training.
Native worker parity,
curriculum validity and a valid receipt do not guarantee learning convergence.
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
from .a1_failure_details import (ProvenStorageFailure, add_secondary, bounded,
    describe_failure, operational_report)
from .a1_graph_train import (_archive_sources, _build_encoder, _copy_weights,
    _digest, _env_identity, _json_atomic, _snapshot, _source_identity, _torch_atomic,
    InvalidRound, StopRequest, TrainingInterrupted, ppo_update, weights_sha)
from .a1_parallel_rollout import (PARALLEL_VERSION, RNG_VERSION, ParallelRolloutPool,
    RolloutWorkerConfig, RoundJob, _native_clock, _resolve, make_round_generators)
from .a1_reward_contract import CONTRACT_VERSION


VERSION = "a1_paired_formal_coordinator_candidate_v1"
CHECKPOINT_VERSION = "a1_formal_complete_update_boundary_v1"
ROOT = Path(__file__).resolve().parents[1]
MILESTONES = (3600., 10800., 21600.)
RECOVERY_VERSION = "a1_attempt_accounting_v1"
_DIRECTORY_SYNC_UNSUPPORTED = set()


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
    if details is not None and not operational_report(details):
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


def _reconcile_attempts(previous, checkpoint):
    """Charge abandoned whole batches once; never salvage their PPO rows."""
    checkpoint = Path(checkpoint).resolve()
    ledger = previous.get("attempt_ledger")
    if not isinstance(ledger, dict) or ledger.get("version") != RECOVERY_VERSION \
            or not isinstance(ledger.get("accounted_ids"), list) \
            or any(not isinstance(value, str) for value in ledger["accounted_ids"]) \
            or len(set(ledger["accounted_ids"])) != len(ledger["accounted_ids"]):
        raise ValueError("Checkpoint lacks a valid attempt-accounting ledger")
    owner = ledger.get("owner_run")
    if not isinstance(owner, str) or not Path(owner).is_absolute():
        raise ValueError("Checkpoint lacks a canonical source-attempt root")
    folder = Path(owner).resolve(strict=True)
    if not folder.is_dir() or not checkpoint.is_relative_to(folder):
        raise ValueError("Copied checkpoint cannot bypass its canonical source-attempt journals")
    for name in ("startup_boundary.pt", "initial.pt", "checkpoint.pt", "interrupted.pt", "failed_boundary.pt"):
        candidate = folder / name
        if not candidate.exists() or candidate == checkpoint:
            continue
        other = torch.load(candidate, map_location="cpu", weights_only=True)
        if other.get("compatibility_sha256") != previous["compatibility_sha256"]:
            raise ValueError("Conflicting recovery boundary identity")
        if other.get("status") == "hard_fault_boundary_do_not_resume":
            raise ValueError("Hard-fault source attempt cannot be bypassed with an older checkpoint")
        if other["completed_updates"] > previous["completed_updates"] \
                or (other["completed_updates"] == previous["completed_updates"]
                    and other["physical_budget"]["charged_budget_seconds"] >
                    previous["physical_budget"]["charged_budget_seconds"] + 1e-8):
            raise ValueError("Resume requires the latest durable/accounted boundary, not a stale checkpoint")
    summary_path = folder / "summary.json"
    if summary_path.exists() and _read_recovery_json(summary_path).get("status", "").startswith("failed_"):
        raise ValueError("Hard-fault source attempt requires review before any resume")
    state = copy.deepcopy(previous)
    accounted = set(ledger["accounted_ids"])
    recovered = []
    for name, kind in (("startup_attempt.json", "worker_startup"), ("pending_batch.json", "batch")):
        path = folder / name
        if not path.exists():
            continue
        event = _read_recovery_json(path)
        index = 0 if kind == "worker_startup" else event.get("update_index")
        expected = _attempt_id(folder, kind, index)
        if event.get("recovery_version") != RECOVERY_VERSION or event.get("attempt_id") != expected \
                or event.get("compatibility_sha256") != previous["compatibility_sha256"]:
            raise ValueError("Recovery journal identity/version mismatch")
        if kind == "batch":
            indices = event.get("round_indices")
            if not isinstance(indices, list) or len(indices) != 2 \
                    or any(type(value) is not int or value < 0 for value in indices):
                raise ValueError("Invalid pending round identities")
            # Inspect even accounted attempts: a late sibling fault must never
            # be bypassed just because its physical seconds were charged once.
            for round_index in indices:
                evidence_path = folder / "episodes" / f"round_{round_index:06d}.json"
                if evidence_path.exists() and _hard_round_evidence(_read_recovery_json(evidence_path)):
                    raise ValueError("Invalid physical/evidence round requires review, not crash recovery")
        if expected in accounted:
            continue
        before = state["physical_budget"]["charged_budget_seconds"]
        if kind == "worker_startup":
            if type(event.get("workers")) is not int or event["workers"] not in (1, 2) \
                    or event.get("status") not in ("pending", "complete"):
                raise ValueError("Invalid worker-startup recovery journal")
            metadata = event.get("worker_metadata", [])
            if event["status"] == "complete" and len(metadata) != event["workers"]:
                raise ValueError("Incomplete worker-startup accounting evidence")
            for index in range(event["workers"]):
                measured = metadata[index].get("initialization_physical_seconds") if metadata else None
                _charge(state["physical_budget"], measured, 2., preparation=True)
        else:
            indices = event.get("round_indices")
            if event.get("actor_sha256") != previous["weights_sha256"] \
                    or event.get("state_boundary_sha256") != previous["weights_sha256"]:
                raise ValueError("Pending actor digest does not match the selected complete boundary")
            if type(index) is not int or index != previous["completed_updates"] + 1 \
                    or indices != [previous["completed_episodes"], previous["completed_episodes"] + 1]:
                raise ValueError("Pending batch does not follow the selected complete PPO boundary")
            for round_index in indices:
                evidence_path = folder / "episodes" / f"round_{round_index:06d}.json"
                measured = None
                if evidence_path.exists():
                    evidence = _read_recovery_json(evidence_path)
                    if _hard_round_evidence(evidence):
                        raise ValueError("Invalid physical/evidence round requires review, not crash recovery")
                    if evidence.get("round_index") != round_index or evidence.get("update_index") != index \
                            or evidence.get("compatibility_sha256") != previous["compatibility_sha256"]:
                        raise ValueError("Pending episode identity does not match recovery journal")
                    measured = _result_seconds(evidence)
                _charge(state["physical_budget"], measured, 62.)
                state["physical_budget"]["aborted_attempts"] += 1
        accounted.add(expected)
        recovered.append(dict(attempt_id=expected, kind=kind,
            charged_budget_seconds=state["physical_budget"]["charged_budget_seconds"] - before))
    state["attempt_ledger"] = dict(version=RECOVERY_VERSION, owner_run=str(folder),
                                   accounted_ids=sorted(accounted))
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


def _validate_receipt(receipt, source, paths, seed, workers, target, stop_target=None, *, runtime=None,
                      interaction_release_binding=None):
    if receipt is None:
        return
    content = receipt["content"]
    gates = ("physical_defence_opportunity", "common_preparation", "shared_input_semantics",
             "parallel_resume", "reward_contract", "executable_curriculum", "live_hpc_resources",
             "common_safety_candidate_authorized_for_campaign")
    if type(content.get("schema_version")) is not int or content["schema_version"] != 1 \
            or content.get("status") != "formal_training_preflight_passed" \
            or any(content.get("gates", {}).get(key) is not True for key in gates):
        raise ValueError("Required formal readiness/authority gates are missing or false")
    _validate_receipt_runtime(receipt, runtime)
    if interaction_release_binding is not None and (
            content.get("interaction_release_binding") != interaction_release_binding or
            content["training_review"].get("interaction_release_binding") != interaction_release_binding):
        raise ValueError("Readiness recovery profile or actual graph-schema binding mismatch")
    if content.get("source_identity_sha256") != _digest(source):
        raise ValueError("Readiness source identity mismatch")
    observed = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        observed[name] = digest.hexdigest()
    if content.get("files_sha256") != observed:
        raise ValueError("Readiness selected-file identity mismatch")
    seeds = content.get("seed_ids")
    if not isinstance(seeds, list) or not seeds \
            or any(type(value) is not int or value not in (0, 1, 2) for value in seeds) \
            or len(set(seeds)) != len(seeds) or seed not in seeds \
            or content.get("workers_per_seed") != workers \
            or type(content.get("workers_per_seed")) is not int \
            or content.get("target_sim_seconds_per_seed") != target:
        raise ValueError("Readiness campaign resources or budget mismatch")
    allowed_stops = content.get("allowed_stop_at_sim_seconds")
    requested_stop = target if stop_target is None else stop_target
    if not isinstance(allowed_stops, list) or not allowed_stops \
            or any(type(value) is not int or value not in (3600, 10800, 21600)
                   or value > target for value in allowed_stops) \
            or len(set(allowed_stops)) != len(allowed_stops) \
            or requested_stop not in allowed_stops:
        raise ValueError("Requested stage extension is not authorized by the readiness receipt")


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
    optimizer.load_state_dict(state["optimizer_state"])
    if weights_sha(policy) != state["weights_sha256"]:
        raise ValueError("Formal checkpoint policy digest mismatch")
    if set(state["coordinator_generator_states"]) != set(generators):
        raise ValueError("Formal coordinator RNG streams differ")
    for name, generator in generators.items():
        generator.set_state(state["coordinator_generator_states"][name])
    torch.set_rng_state(state["torch_rng_state"])
    scheduler.load_state_dict(state["curriculum_state"], state["completed_episodes"])
    if state["completed_episodes"] != state["completed_updates"] * 2:
        raise ValueError("Formal checkpoint must be a complete paired update boundary")
    pool = copy.deepcopy(state["snapshot_pool"])
    if not 1 <= len(pool) <= 4:
        raise ValueError("Formal opponent history must contain one to four snapshots")
    checker = copy.deepcopy(policy)
    for snapshot in pool:
        checker.load_state_dict(snapshot["state_dict"])
        if weights_sha(checker) != snapshot["id"]:
            raise ValueError("Formal frozen-opponent digest mismatch")
    return pool


def run_formal_training(scene, package, run, *, curriculum, contact_profile=None,
        attack_patch=None, action_subset=None, mechanical_stop_policy=None,
        exploration_profile=None, interaction_profile=None,
        seed=0, workers=2, target_sim_seconds=21600., stop_at_sim_seconds=None,
        max_wall_seconds=21000., max_rounds=20000, max_updates=10000, resume=None,
        stop_request=None, env_factory="sim.a1_common_preparation:make_graph_env",
        schedule_factory=None, pool_factory=ParallelRolloutPool, max_updates_this_run=None,
        readiness_receipt=None, readiness_sha256=None, native_preflight=False):
    """All checkpoints bind the new independent-round schedule, never old v7.

    ``max_updates_this_run`` is an operational boundary stop for staged checks;
    it never changes the global curriculum or opponent selection. Test factories
    may be injected through this Python API, not through the native CLI. An
    explicit exploration profile changes the fixed global policy prior only;
    omission preserves GraphPolicy's legacy 0.5/s prior.
    """
    target = _finite(target_sim_seconds, "Campaign physical-time budget", .001, 21600.)
    stop_target = target if stop_at_sim_seconds is None else _finite(
        stop_at_sim_seconds, "Current segment stop", .001, target)
    # The physical learning budget remains independent of the Slurm wall limit.
    # A verified 24-hour allocation reduces avoidable job-boundary restarts.
    wall = _finite(max_wall_seconds, "Run wall limit", .01, 86400.)
    if type(seed) is not int or not 0 <= seed < 2 ** 63 - 404:
        raise ValueError("Bounded nonnegative integer seed required")
    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("This paired coordinator admits one or two workers only")
    if type(max_rounds) is not int or not 2 <= max_rounds <= 20000 or max_rounds % 2 \
            or type(max_updates) is not int or not 1 <= max_updates <= 10000:
        raise ValueError("Finite paired-round/update campaign caps required")
    if max_updates_this_run is not None and (type(max_updates_this_run) is not int or max_updates_this_run < 1):
        raise ValueError("Optional per-run update cap must be a positive integer")
    if type(native_preflight) is not bool:
        raise ValueError("Native preflight must be an explicit Boolean")
    selected_interaction = None
    reward_version = CONTRACT_VERSION
    if interaction_profile is not None:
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
                                     "sim.interaction_training:make_graph_env")
    if native_preflight and (max_updates_this_run not in (1, 2) or wall > 900. or workers != 2):
        raise ValueError("Native preflight requires exactly two workers, one or two updates, and <=900s wall time")
    if not native_preflight and max_updates_this_run is not None \
            and native_factory:
        raise ValueError("Native per-run update override is allowed only in bounded preflight")
    purpose = "bounded_native_preflight" if native_preflight else "formal_research_campaign"
    receipt = _load_receipt(readiness_receipt, readiness_sha256)
    if receipt is None and not native_preflight and native_factory:
        raise ValueError("Native formal training requires a verified readiness receipt")
    runtime = _runtime_identity()
    _validate_receipt_runtime(receipt, runtime)
    selected_exploration = (None if exploration_profile is None else
                            load_exploration_profile(exploration_profile))
    exploration_identity = None if selected_exploration is None else selected_exploration.identity()
    if schedule_factory is None:
        from .a1_formal_curriculum import FormalCurriculumSchedule, load_formal_curriculum
        schedule_factory = FormalCurriculumSchedule
        if isinstance(curriculum, (str, Path)):
            curriculum = load_formal_curriculum(curriculum)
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
    started = time.monotonic()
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
    starting_workers = False
    parent_initial_accounted = False
    completed_updates = completed_episodes = 0
    milestones, evaluation_requests = [], []
    summary = dict(trainer_version=VERSION, status="initializing", seed=seed, workers=workers,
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
                       physical_budget=copy.deepcopy(budget), elapsed_wall_seconds=time.monotonic()-started)
        _json_atomic(folder / "summary.json", summary)

    def make_state(status="complete_update_boundary"):
        return dict(checkpoint_version=CHECKPOINT_VERSION, trainer_version=VERSION, status=status,
            compatibility=compatibility, compatibility_sha256=_digest(compatibility),
            policy_state=_copy_weights(policy), optimizer_state=copy.deepcopy(optimizer.state_dict()),
            weights_sha256=weights_sha(policy), snapshot_pool=copy.deepcopy(history),
            completed_updates=completed_updates, completed_episodes=completed_episodes,
            coordinator_generator_states={name: value.get_state().clone() for name, value in generators.items()},
            torch_rng_state=torch.get_rng_state().clone(), curriculum_state=scheduler.state_dict(),
            physical_budget=copy.deepcopy(budget), milestones=copy.deepcopy(milestones),
            evaluation_requests=copy.deepcopy(evaluation_requests),
            last_completed_worker_streams=copy.deepcopy(last_streams),
            attempt_ledger=dict(version=RECOVERY_VERSION, owner_run=str(folder),
                                accounted_ids=sorted(accounted_attempts)),
            resume_scope="complete optimizer/update boundary; independent per-round streams are deterministic",
            readiness_receipt_sha256=None if receipt is None else receipt["sha256"])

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
        env_kwargs = dict(package=str(package), episode_s=60., common_preparation=True)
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
        descriptor_env = SimpleNamespace(node_names=tuple(env.node_names), action_names=tuple(env.action_names),
                                         catalog=copy.deepcopy(env.catalog))
        policy_kwargs = {} if selected_exploration is None else dict(
            departure_hazard=selected_exploration.departure_hazard_per_second)
        policy = GraphPolicy(_build_encoder(env, obs), decision_dt=env.decision_dt,
                             **policy_kwargs).cpu().eval()
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        scheduler = schedule_factory(curriculum)
        generators = dict(curriculum=torch.Generator().manual_seed(seed+404),
                          pool=torch.Generator().manual_seed(seed+303))
        compatibility = dict(trainer=VERSION, checkpoint=CHECKPOINT_VERSION,
            execution_purpose=purpose,
            environment=identity, env_factory=env_factory, env_kwargs=copy.deepcopy(env_kwargs),
            policy=policy.metadata(), source_sha256=_source_identity(), curriculum=curriculum.identity(),
            exploration_profile=exploration_identity,
            reward_contract=reward_version, parallel_version=PARALLEL_VERSION,
            rng_version=RNG_VERSION, schedule=dict(seed=seed, episodes_per_update=2, episode_s=60.,
                round_seed_derivation="sha256(rng_version:seed:round_index) modulo (2**63-203)",
                target_sim_seconds=target, max_rounds=max_rounds, max_updates=max_updates,
                opponent_pool_size=4),
            optimizer=dict(type="Adam", learning_rate=.0003, epochs=2, clip=.2,
                           value_coefficient=.5, entropy_coefficient=.001),
            runtime=runtime)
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
            selected_paths = dict(
                scene_mjb=scene / "scene.mjb", scene_meta_json=scene / "scene_meta.json",
                curriculum=curriculum.source_path, contact_profile=contact_profile,
                attack_patch=attack_patch, action_subset=action_subset,
                mechanical_stop_policy=mechanical_stop_policy,
                launch_script=ROOT / "tools/a1_formal_train.sbatch")
            if selected_exploration is not None:
                selected_paths["exploration_profile"] = selected_exploration.source_path
            if selected_interaction is not None:
                selected_paths["interaction_profile"] = selected_interaction.source_path
            _validate_receipt(receipt, compatibility["source_sha256"], selected_paths, seed, workers, target, stop_target,
                runtime=runtime, interaction_release_binding=compatibility.get("interaction_release_binding"))
            (folder / "readiness_receipt.json").write_bytes(Path(receipt["path"]).read_bytes())
        history, last_streams = [_snapshot(policy)], []
        if resume is not None:
            previous = torch.load(Path(resume), map_location="cpu", weights_only=True)
            if previous.get("checkpoint_version") != CHECKPOINT_VERSION \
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
            initialization_budget = copy.deepcopy(budget)
            budget = copy.deepcopy(previous["physical_budget"])
            _charge(budget, initialization_budget["measured_physical_seconds"], preparation=True)
            milestones = copy.deepcopy(previous["milestones"])
            evaluation_requests = copy.deepcopy(previous["evaluation_requests"])
            last_streams = copy.deepcopy(previous.get("last_completed_worker_streams", []))
        _archive_sources(folder, compatibility["source_sha256"])
        _json_atomic(folder / "compatibility.json", compatibility)
        config = RolloutWorkerConfig(str(scene), env_kwargs, policy.metadata(), identity,
            env_factory=env_factory, expected_source_identity=compatibility["source_sha256"])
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
        if time.monotonic() >= deadline:
            raise TrainingInterrupted("initialization_wall_budget")
        startup_attempt_id = _attempt_id(folder, "worker_startup")
        startup_event = dict(recovery_version=RECOVERY_VERSION, attempt_id=startup_attempt_id,
            compatibility_sha256=_digest(compatibility), workers=workers, status="pending")
        _json_atomic(folder / "startup_attempt.json", startup_event)
        starting_workers = True
        worker_pool = pool_factory(config, workers=workers, max_workers=2,
                                   startup_timeout=min(300., deadline-time.monotonic()),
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
                and completed_updates < max_updates and completed_episodes + 2 <= max_rounds:
            stop_request.check()
            if time.monotonic() >= deadline:
                raise TrainingInterrupted("wall_clock_budget")
            if max_updates_this_run is not None and completed_updates-run_start_updates >= max_updates_this_run:
                break
            curriculum.validate_source()
            if selected_exploration is not None:
                selected_exploration.validate_source()
            if selected_interaction is not None:
                selected_interaction.validate_source()
            curriculum.validate_budget(completed_episodes, 2, 60., 2, wall)
            if _source_identity() != compatibility["source_sha256"]:
                raise InvalidRound("Source changed after campaign snapshot")
            before = weights_sha(policy)
            active_jobs, active_accounted = [], False
            for offset in range(2):
                index = completed_episodes + offset
                assignment = scheduler.next(generators["curriculum"])
                snapshot = None
                if assignment["opponent_type"] == "selfplay":
                    snapshot = history[int(torch.randint(len(history), (1,), generator=generators["pool"]))]
                descriptor = curriculum.describe_assignment(assignment, descriptor_env, snapshot=snapshot)
                round_seed = _round_seed(seed, index)
                evidence_base = dict(descriptor["evidence_base"], compatibility_sha256=_digest(compatibility),
                    attempt_output=str(folder), reward_contract=reward_version)
                active_jobs.append(RoundJob(index, completed_updates+1, assignment["learner_slot"],
                    _copy_weights(policy), before, descriptor["opponent"], make_round_generators(round_seed),
                    deadline, round_seed, evidence_base=evidence_base,
                    evidence_path=str(folder / "episodes" / f"round_{index:06d}.json"),
                    reset_kwargs=descriptor["reset_kwargs"], setup_spec=descriptor["setup_spec"],
                    strict_reward_contract=True, reward_contract_version=reward_version))
            active_attempt_id = _attempt_id(folder, "batch", completed_updates+1)
            _json_atomic(folder / "pending_batch.json", dict(recovery_version=RECOVERY_VERSION,
                attempt_id=active_attempt_id, compatibility_sha256=_digest(compatibility),
                update_index=completed_updates+1,
                round_indices=[job.round_index for job in active_jobs],
                actor_sha256=before, state_boundary_sha256=state["weights_sha256"]))
            results = worker_pool.collect(active_jobs, stop_request=stop_request)
            measured_results = [_result_seconds(result.evidence) for result in results]
            for measured in measured_results:
                _charge(budget, measured, 62.)
            active_accounted = True
            if active_attempt_id is not None:
                accounted_attempts.add(active_attempt_id)
            if weights_sha(policy) != before:
                raise InvalidRound("Learner changed during rollout collection")
            stop_request.check()
            if time.monotonic() >= deadline:
                raise TrainingInterrupted("wall_budget_before_optimizer")
            metrics = ppo_update(policy, optimizer, [row for result in results for row in result.rows])
            curriculum.validate_source()
            if selected_exploration is not None:
                selected_exploration.validate_source()
            if selected_interaction is not None:
                selected_interaction.validate_source()
            if _source_identity() != compatibility["source_sha256"]:
                raise InvalidRound("Source changed during optimizer update")
            completed_updates += 1
            completed_episodes += 2
            budget["completed_learning_physical_seconds"] += sum(
                _result_seconds(result.evidence) for result in results)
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
                physical_budget=budget, terminals=[r.evidence["termination"] for r in results]))
            active_jobs = []
            summary["checkpoint"] = str(folder / "checkpoint.pt")
            save_summary()
        summary["status"] = ("stopped_at_charged_physical_budget" if budget["charged_budget_seconds"] >= stop_target
                             else "stopped_at_explicit_update_or_round_cap")
        summary["requested_measured_milestone_reached"] = budget["measured_physical_seconds"] >= stop_target
        if native_preflight:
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
        if active_jobs and not active_accounted:
            for job in active_jobs:
                path = Path(job.evidence_path)
                try:
                    evidence = json.loads(path.read_text()) if path.exists() else {}
                    if _hard_round_evidence(evidence):
                        sibling_error = InvalidRound("Pending sibling record contains hard-invalid evidence")
                        sibling_error.record = bounded(dict(path=str(path), evidence=evidence))
                        add_secondary(exc, sibling_error, stage="pending_batch_evidence_review")
                    measured = _result_seconds(evidence)
                except (ValueError, OSError, KeyError, TypeError) as evidence_error:
                    add_secondary(exc, evidence_error, stage="pending_batch_evidence_read")
                    measured = None
                _charge(budget, measured, 62.)
                budget["aborted_attempts"] += 1
            if active_attempt_id is not None:
                accounted_attempts.add(active_attempt_id)
        failure_details = describe_failure(exc)
        operational = operational_report(failure_details)
        summary["failure_details"] = failure_details
        if state is not None:
            # Rollback algorithm state only; failed/interrupted native work is
            # still charged. No selective replay and no partial PPO checkpoint.
            attempted_budget = copy.deepcopy(budget)
            attempted_budget["completed_learning_physical_seconds"] = state["physical_budget"]["completed_learning_physical_seconds"]
            history = _restore(state, policy, optimizer, scheduler, generators)
            completed_updates, completed_episodes = state["completed_updates"], state["completed_episodes"]
            milestones = copy.deepcopy(state["milestones"])
            evaluation_requests = copy.deepcopy(state["evaluation_requests"])
            last_streams = copy.deepcopy(state["last_completed_worker_streams"])
            budget = attempted_budget
            failed_state = make_state("operational_interruption_boundary" if operational else "hard_fault_boundary_do_not_resume")
            target_path = folder / ("interrupted.pt" if operational else "failed_boundary.pt")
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
        if state is not None and not operational \
                and failed_state["status"] == "operational_interruption_boundary":
            # A newly discovered hard secondary cannot leave only a seemingly
            # resumable boundary. The summary is also a recovery hard gate.
            try:
                hard_path = folder / "failed_boundary.pt"
                _save_boundary(hard_path, make_state("hard_fault_boundary_do_not_resume"))
                summary["checkpoint"] = str(hard_path)
            except BaseException as marker_error:
                summary["hard_marker_write_error"] = describe_failure(marker_error)
                summary["manual_review_required_before_any_resume"] = True
        summary.update(status="interrupted_pending_batch_discarded" if operational else "failed_pending_batch_discarded",
                       error=f"{type(exc).__name__}: {failure_details['error']}", automatic_retry=False,
                       failure_classification=failure_details["classification"],
                       manual_operational_resume_allowed=operational and state is not None)
        try:
            save_summary()
        except BaseException as save_error:
            summary["summary_save_error"] = f"{type(save_error).__name__}: {save_error}"
            summary["failure_details"] = add_secondary(exc, save_error, stage="failure_summary_write")
            operational = operational_report(summary["failure_details"])
            if not operational:
                summary.update(status="failed_pending_batch_discarded", failure_classification="hard_invalidity",
                               manual_operational_resume_allowed=False)
                if state is not None:
                    try:
                        hard_path = folder / "failed_boundary.pt"
                        _save_boundary(hard_path, make_state("hard_fault_boundary_do_not_resume"))
                        summary["checkpoint"] = str(hard_path)
                    except BaseException as marker_error:
                        summary["hard_marker_write_error"] = describe_failure(marker_error)
                        summary["manual_review_required_before_any_resume"] = True
            print(json.dumps(dict(status=summary["status"], error=summary["error"],
                checkpoint=summary["checkpoint"], summary_save_error=summary["summary_save_error"])),
                file=sys.stderr, flush=True)
        if not operational:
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
                print(json.dumps(bounded(dict(cleanup_failures=summary["cleanup_failures"],
                    cleanup_summary_save_error=describe_failure(save_error)))), file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--package", type=Path, default=ROOT / "assets/a1_pose_bank_v1")
    parser.add_argument("--curriculum", type=Path, default=ROOT / "config/a1_formal_curriculum_v2_candidate.json")
    parser.add_argument("--exploration-profile", type=Path,
                        help="Explicit global departure-prior candidate; omitted preserves legacy 0.5/s")
    parser.add_argument("--interaction-profile", type=Path,
                        help="Explicit authorized common research interaction rules; omitted preserves v1")
    for name, filename in (("contact-profile", "contact_candidate_10ms.json"),
                           ("attack-patch", "a1_lite_motion_patch_v2_candidate.json"),
                           ("action-subset", "a1_lite_subset_v1.json"),
                           ("mechanical-stop-policy", "mechanical_stop_candidate_v1.json")):
        parser.add_argument("--"+name, type=Path, default=ROOT / "config" / filename)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--target-sim-seconds", type=float, default=21600.)
    parser.add_argument("--stop-at-sim-seconds", type=float)
    parser.add_argument("--max-wall-seconds", type=float, default=21000.)
    parser.add_argument("--max-rounds", type=int, default=20000)
    parser.add_argument("--max-updates", type=int, default=10000)
    parser.add_argument("--resume", type=Path)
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
        result = run_formal_training(**vars(args), stop_request=stop)
        print(json.dumps({key: result[key] for key in
                          ("status", "completed_updates", "completed_episodes", "physical_budget", "checkpoint")}, indent=2))
        return 0 if result["status"].startswith("stopped_at_") or result["status"] == "completed_bounded_native_preflight" else 2
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
