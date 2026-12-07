"""Frozen entry candidate weights -> an explicit new runtime/stage.

This is not an exact-resume adapter. The package lock selects one complete
parent checkpoint, source archive, and final cost record. Only policy tensors
are copied. The old cost is returned separately and grants no new budget.
Runtime admission belongs to the package controller, not this weight loader.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
VERSION = "a1_entry_cross_runtime_weights_only_v1"
LOCK_NAME = "a1_entry_runtime_migration_lock_v1"
DEFAULT_LOCK = ROOT / "config/a1_entry_migration_lock_v1.json"
ADDED_SOURCES = frozenset((
    "sim/a1_entry_migration.py", "sim/a1_entry_cluster_run.py",
    "config/a1_entry_migration_lock_v1.json",
))
PARENT_FIELDS = frozenset((
    "checkpoint_sha256", "source_identity_sha256", "archive_manifest_sha256",
    "weights_sha256", "completed_updates", "completed_episodes",
    "summary_sha256", "physical_budget",
))
BUDGET_FIELDS = frozenset((
    "aborted_attempts", "charged_budget_seconds", "measured_physical_seconds",
    "completed_learning_physical_seconds", "preparation_and_initialization_physical_seconds",
    "unknown_attempt_reserved_seconds",
))
NORMAL_SUMMARIES = frozenset((
    "stopped_at_charged_physical_budget", "stopped_at_explicit_update_or_round_cap",
))
RECOVERY_VERSION = "a1_entry_interrupted_source_accounting_v1"
HANDOFF_VERSION = "a1_entry_shutdown_handoff_v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _json(raw):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate migration JSON key: " + key)
            value[key] = item
        return value
    return json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite migration JSON")))


def _number(value, name, *, maximum=1e9):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise ValueError("Finite nonnegative migration value required: " + name)
    return value


def _hash(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Exact SHA256 required: " + name)


def _validate_budget(budget):
    if not isinstance(budget, dict) or set(budget) != BUDGET_FIELDS:
        raise ValueError("Complete source physical-budget record required")
    for name, value in budget.items():
        _number(value, name)
    if type(budget["aborted_attempts"]) is not int:
        raise ValueError("Source aborted-attempt count must be an integer")
    measured = budget["measured_physical_seconds"]
    if (abs(budget["charged_budget_seconds"] - measured - budget["unknown_attempt_reserved_seconds"]) > 1e-7
            or budget["completed_learning_physical_seconds"] > measured + 1e-7
            or budget["preparation_and_initialization_physical_seconds"] > measured + 1e-7):
        raise ValueError("Source physical-budget arithmetic is inconsistent")
    return budget


def validate_lock(lock):
    """Validate the frozen schema without inventing any parent SHA or budget."""
    keys = {"schema_version", "name", "parent", "campaign_target_sim_seconds", "extra_preparation_seconds"}
    if (not isinstance(lock, dict) or set(lock) not in (keys, keys | {"source_recovery"})
            or type(lock["schema_version"]) is not int
            or lock["schema_version"] != 1 or lock["name"] != LOCK_NAME
            or not isinstance(lock["parent"], dict) or set(lock["parent"]) != PARENT_FIELDS):
        raise ValueError("Exact entry migration-lock schema required")
    parent = lock["parent"]
    for name in PARENT_FIELDS - {"completed_updates", "completed_episodes", "physical_budget"}:
        _hash(parent[name], name)
    for name in ("completed_updates", "completed_episodes"):
        if type(parent[name]) is not int or parent[name] <= 0:
            raise ValueError("Positive frozen parent counter required: " + name)
    if parent["completed_episodes"] % 2:
        raise ValueError("Frozen source must end at a paired episode boundary")
    _validate_budget(parent["physical_budget"])
    _number(lock["campaign_target_sim_seconds"], "source campaign target", maximum=21600)
    if lock["campaign_target_sim_seconds"] <= 0:
        raise ValueError("Positive source campaign target required")
    _number(lock["extra_preparation_seconds"], "separate source preparation")
    if "source_recovery" in lock:
        recovery = lock["source_recovery"]
        if not isinstance(recovery, dict) or set(recovery) != {"accounting_sha256"}:
            raise ValueError("Exact interrupted-source accounting lock required")
        _hash(recovery["accounting_sha256"], "recovery accounting")
    return lock


def load_lock(path=DEFAULT_LOCK):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Regular frozen migration-lock file required")
    return validate_lock(_json(path.read_bytes()))


def _verify_source_difference(previous, current, lock):
    from .a1_entry_parent import _validate_map
    _validate_map(previous)
    _validate_map(current)
    if _digest(previous) != lock["parent"]["source_identity_sha256"]:
        raise ValueError("Parent source does not match the frozen migration lock")
    changed = sorted(name for name, digest in previous.items() if current.get(name) != digest)
    if changed:
        raise ValueError("Migration changed or removed an existing source file: " + repr(changed))
    added = set(current) - set(previous)
    if added != ADDED_SOURCES:
        raise ValueError("Migration additions differ from the three-file whitelist: " + repr(sorted(added)))
    return sorted(added)


def _validate_parent_record(data, identity, summary, lock, *, trainer_version,
                            checkpoint_version, factory, recovery_accounting=None):
    parent = lock["parent"]
    if (data.get("trainer_version") != trainer_version
            or data.get("checkpoint_version") != checkpoint_version
            or identity.get("trainer") != trainer_version
            or identity.get("checkpoint") != checkpoint_version
            or identity.get("env_factory") != factory
            or identity.get("execution_purpose") != "bounded_isolation_candidate"
            or data.get("weights_sha256") != parent["weights_sha256"]
            or data.get("completed_updates") != parent["completed_updates"]
            or data.get("completed_episodes") != parent["completed_episodes"]):
        raise ValueError("Checkpoint is not the exact locked entry-candidate boundary")
    if not isinstance(summary, dict):
        raise ValueError("Frozen final source summary required")
    normal = (data.get("status") == "complete_update_boundary"
              and summary.get("status") in NORMAL_SUMMARIES)
    controlled = (data.get("status") == "operational_interruption_boundary"
                  and summary.get("status") == "interrupted_pending_batch_discarded"
                  and summary.get("failure_classification") == "operational_interruption"
                  and summary.get("manual_operational_resume_allowed") is True
                  and summary.get("manual_review_required_before_any_resume") is False)
    explicitly_accounted_interruption = (
        "source_recovery" in lock and isinstance(recovery_accounting, dict)
        and recovery_accounting.get("version") == RECOVERY_VERSION
        and recovery_accounting.get("source_summary_status") == "training"
        and recovery_accounting.get("source_exact_resume_allowed") is False
        and recovery_accounting.get("pending_samples_used_for_learning") is False
        and data.get("status") == "complete_update_boundary"
        and summary.get("status") == "training")
    if not (normal or controlled or explicitly_accounted_interruption) or summary.get("checkpoint_save_error"):
        raise ValueError("Source has no complete or confirmed controlled-interruption boundary")
    if "source_recovery" in lock and not explicitly_accounted_interruption:
        raise ValueError("Interrupted-source lock requires its validated, unaltered running summary")
    if (summary.get("completed_updates") != parent["completed_updates"]
            or summary.get("completed_episodes") != parent["completed_episodes"]
            or data.get("physical_budget") != parent["physical_budget"]
            or summary.get("physical_budget") != parent["physical_budget"]):
        raise ValueError("Final source summary, weights boundary, and locked cost do not agree")
    if (identity.get("schedule", {}).get("target_sim_seconds") != lock["campaign_target_sim_seconds"]
            or summary.get("target_sim_seconds") != lock["campaign_target_sim_seconds"]):
        raise ValueError("Source campaign target differs from its locked historical record")


def budget_carry(lock, recovery_accounting=None):
    """Historical accounting only; no new allowance or negative subtraction."""
    validate_lock(lock)
    budget = copy.deepcopy(lock["parent"]["physical_budget"])
    accounted_budget = budget
    if "source_recovery" in lock:
        if (not isinstance(recovery_accounting, dict)
                or recovery_accounting.get("version") != RECOVERY_VERSION
                or recovery_accounting.get("physical_budget_at_checkpoint") != budget
                or recovery_accounting.get("checkpoint_sha256") != lock["parent"]["checkpoint_sha256"]
                or recovery_accounting.get("summary_sha256") != lock["parent"]["summary_sha256"]):
            raise ValueError("Interrupted-source carry requires its verified accounting record")
        accounted_budget = copy.deepcopy(_validate_budget(recovery_accounting["physical_budget_after_accounting"]))
    elif recovery_accounting is not None:
        raise ValueError("Unlocked interrupted-source accounting cannot affect the budget")
    result = dict(version="a1_entry_source_budget_carry_v1",
        source_checkpoint_sha256=lock["parent"]["checkpoint_sha256"],
        source_summary_sha256=lock["parent"]["summary_sha256"],
        source_phase_target_sim_seconds=lock["campaign_target_sim_seconds"],
        source_physical_budget=budget,
        extra_preparation_seconds=lock["extra_preparation_seconds"],
        cumulative_charged_before_new_phase_seconds=(
            accounted_budget["charged_budget_seconds"] + lock["extra_preparation_seconds"]),
        new_phase_budget_authorized=False,
        new_phase_budget_must_be_explicit=True,
        old_cost_reset=False,
        source_overshoot_is_preserved=(accounted_budget["charged_budget_seconds"] > lock["campaign_target_sim_seconds"]))
    if recovery_accounting is not None:
        result.update(source_recovery_accounting_sha256=lock["source_recovery"]["accounting_sha256"],
            accounted_source_physical_budget=accounted_budget,
            additional_measured_lower_bound_seconds=recovery_accounting["additional_measured_lower_bound_seconds"],
            additional_unknown_reserved_seconds=recovery_accounting["additional_unknown_reserved_seconds"],
            additional_charged_seconds=recovery_accounting["additional_charged_seconds"],
            source_summary_status="training", source_exact_resume_allowed=False,
            pending_samples_used_for_learning=False,
            measured_elapsed_is_lower_bound_not_exact_final=True)
    return result


def checkpoint_header(data):
    """Extract only recovery inputs; safe to JSON-print after loading a checkpoint."""
    if not isinstance(data, dict) or not isinstance(data.get("compatibility"), dict):
        raise ValueError("Checkpoint data and compatibility object required")
    identity = data["compatibility"]
    history = data.get("isolation_state", {}).get("sampling_history")
    if not isinstance(history, list):
        raise ValueError("Exact isolation sampling history required")
    keys = ("status", "trainer_version", "checkpoint_version", "weights_sha256",
            "compatibility_sha256", "completed_updates", "completed_episodes", "physical_budget",
            "attempt_ledger")
    result = {key: copy.deepcopy(data.get(key)) for key in keys}
    result.update(schedule=copy.deepcopy(identity.get("schedule")),
        sampling_history_length=len(history), decision_dt=identity.get("policy", {}).get("decision_dt"),
        rng_version=identity.get("rng_version"), parallel_version=identity.get("parallel_version"))
    return result


def _ticks(value, name):
    _number(value, name)
    result = round(value * 1000)
    if abs(value - result / 1000) > 1e-7:
        raise ValueError("Interrupted-source clock is not on the 1ms grid: " + name)
    return result


def _evidence_file(root, name):
    if "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("Only a flat recovery-evidence filename is admitted")
    root, path = Path(root), Path(root) / name
    if root.is_symlink() or not root.is_dir() or path.is_symlink() or not path.is_file():
        raise ValueError("Regular recovery evidence required: " + name)
    if path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("Recovery evidence is oversized: " + name)
    return path


def build_recovery_accounting(header, summary, evidence_root, *, checkpoint_sha256,
                              summary_sha256):
    """Recompute conservative interrupted-source cost from unchanged raw files.

    No status in the accounting sidecar is trusted. This bounded v1 case admits
    one pending paired wave of running heartbeats, not terminal records or
    unacknowledged rebuilds. Nothing here resumes or learns from those rows.
    """
    _hash(checkpoint_sha256, "interrupted checkpoint")
    _hash(summary_sha256, "interrupted summary")
    if (not isinstance(header, dict) or header.get("status") != "complete_update_boundary"
            or not isinstance(summary, dict) or summary.get("status") != "training"
            or summary.get("error") or summary.get("failure_details") or summary.get("checkpoint_save_error")):
        raise ValueError("Only original running summary plus last complete checkpoint can use interrupted accounting")
    budget = _validate_budget(header.get("physical_budget"))
    for key in ("completed_updates", "completed_episodes"):
        if type(header.get(key)) is not int or header[key] <= 0 or summary.get(key) != header[key]:
            raise ValueError("Interrupted summary/checkpoint counters differ")
    if summary.get("physical_budget") != budget:
        raise ValueError("Original summary/checkpoint cost differs")
    for key in ("weights_sha256", "compatibility_sha256"):
        _hash(header.get(key), key)
    schedule, ledger = header.get("schedule"), header.get("attempt_ledger")
    if (not isinstance(schedule, dict) or not isinstance(ledger, dict)
            or ledger.get("version") != "a1_timed_isolation_attempt_accounting_v3"
            or header.get("checkpoint_version") != "a1_timed_isolation_sampling_boundary_v3"):
        raise ValueError("Original isolation schedule and attempt ledger required")
    owner, accounted = ledger.get("owner_run"), ledger.get("accounted_ids")
    if (not isinstance(owner, str) or not Path(owner).is_absolute()
            or str(Path(owner)) != owner or ".." in Path(owner).parts
            or not isinstance(accounted, list) or any(not isinstance(v, str) for v in accounted)
            or len(set(accounted)) != len(accounted)):
        raise ValueError("Invalid original attempt ownership/accounting")
    expected_startup = _digest(dict(folder=owner, kind="worker_startup", index=0))
    if expected_startup not in accounted:
        raise ValueError("Worker-startup cost is not committed in the selected checkpoint")
    horizon_ticks = _ticks(schedule.get("episode_s"), "episode horizon")
    decision_ticks = _ticks(header.get("decision_dt"), "decision interval")
    if horizon_ticks != 30000 or decision_ticks != 20:
        raise ValueError("This interrupted-source convention is bound to the existing 30s/20ms course")
    count = schedule.get("max_complete_matches")
    if type(count) is not int or not 2 <= count <= 8 or count % 2:
        raise ValueError("Original finite even batch cap required")
    pending_path = _evidence_file(evidence_root, "pending_batch.json")
    pending = _json(pending_path.read_bytes())
    next_batch = header.get("sampling_history_length")
    if type(next_batch) is not int or next_batch < 0:
        raise ValueError("Original sampling boundary required")
    next_batch += 1
    attempt_id = _digest(dict(folder=owner, kind="batch", index=next_batch))
    if (pending.get("attempt_id") != attempt_id or attempt_id in accounted
            or pending.get("update_index") != next_batch
            or pending.get("recovery_version") != ledger["version"]
            or pending.get("compatibility_sha256") != header["compatibility_sha256"]
            or pending.get("actor_sha256") != header["weights_sha256"]
            or pending.get("state_boundary_sha256") != header["weights_sha256"]
            or pending.get("round_indices") != list(range(header["completed_episodes"], header["completed_episodes"] + count))):
        raise ValueError("Pending sampling attempt differs from the last complete checkpoint")
    waves = pending.get("waves")
    if not isinstance(waves, list) or len(waves) != count // 2:
        raise ValueError("All planned paired waves must be present")
    for index, wave in enumerate(waves):
        if (not isinstance(wave, dict) or wave.get("wave_index") != index
                or wave.get("round_indices") != pending["round_indices"][index * 2:index * 2 + 2]
                or wave.get("status") != ("pending" if index == 0 else "not_dispatched")):
            raise ValueError("Only the first pending pair with later undispatched waves is supported")
    assignments = waves[0].get("assignments")
    if (not isinstance(assignments, list) or len(assignments) != 2
            or {a.get("learner_slot") for a in assignments} != {"a1", "a2"}):
        raise ValueError("Exact two-slot pending assignments required")
    dispatched, undispatched = pending["round_indices"][:2], pending["round_indices"][2:]
    expected_files = {"pending_batch.json", "shutdown_handoff.json"} | {
        f"round_{index:06d}.json" for index in dispatched}
    files = set()
    for path in Path(evidence_root).iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Only regular declared files may be in recovery evidence")
        files.add(path.name)
    if files != expected_files:
        raise ValueError("Missing or undeclared recovery evidence (including any undispatched round)")
    file_hashes = {name: _sha(_evidence_file(evidence_root, name)) for name in sorted(files)}
    handoff = _json(_evidence_file(evidence_root, "shutdown_handoff.json").read_bytes())
    if (not isinstance(handoff, dict) or handoff.get("version") != HANDOFF_VERSION
            or type(handoff.get("source_session_id")) is not int or handoff["source_session_id"] <= 0
            or type(handoff.get("process_exit_code")) is not int or not 1 <= handoff["process_exit_code"] <= 255
            or handoff.get("native_terminal_acknowledgement") is not False
            or handoff.get("no_training_restarted") is not True
            or handoff.get("checkpoint_sha256") != checkpoint_sha256
            or handoff.get("summary_sha256") != summary_sha256
            or handoff.get("pending_batch_sha256") != file_hashes["pending_batch.json"]):
        raise ValueError("Explicit shutdown handoff must bind the original files without claiming a native terminal")
    rows = []
    measured_ticks = reserved_ticks = 0
    for worker, (round_index, assignment) in enumerate(zip(dispatched, assignments)):
        name = f"round_{round_index:06d}.json"
        heartbeat = _json(_evidence_file(evidence_root, name).read_bytes())
        collection = heartbeat.get("parallel_collection", {})
        seed = schedule.get("seed")
        if type(seed) is not int or seed < 0 or not isinstance(header.get("rng_version"), str):
            raise ValueError("Original per-round random-stream identity required")
        expected_seed = int.from_bytes(hashlib.sha256(
            f"{header['rng_version']}:{seed}:{round_index}".encode()).digest()[:8], "big") % (2 ** 63 - 203)
        if (heartbeat.get("status") != "running" or heartbeat.get("round_index") != round_index
                or heartbeat.get("update_index") != next_batch or heartbeat.get("attempt_output") != owner
                or heartbeat.get("compatibility_sha256") != header["compatibility_sha256"]
                or heartbeat.get("learner_weights_sha256") != header["weights_sha256"]
                or heartbeat.get("complete_curriculum_assignment") != assignment
                or heartbeat.get("learner_slot") != assignment["learner_slot"]
                or collection.get("worker_index") != worker
                or collection.get("round_seed") != expected_seed
                or collection.get("rng_version") != header["rng_version"]
                or collection.get("version") != header.get("parallel_version")
                or heartbeat.get("error") or heartbeat.get("failure_details")
                or heartbeat.get("termination") or heartbeat.get("last_info")
                or heartbeat.get("physical_accounting") or heartbeat.get("environment_rebuild")):
            raise ValueError("Heartbeat is not the unchanged running record for this dispatched round")
        steps = heartbeat.get("steps")
        if type(steps) is not int or steps <= 0:
            raise ValueError("Running heartbeat must record completed native control steps")
        prep = _ticks(heartbeat.get("common_preparation_sim_seconds"), "heartbeat preparation")
        setup = _ticks(heartbeat.get("setup_sim_seconds"), "heartbeat setup")
        reset = _ticks(heartbeat.get("reset_observation_time_s"), "heartbeat reset observation")
        observed = _ticks(heartbeat.get("charged_physical_seconds"), "heartbeat measured lower bound")
        last = _ticks(heartbeat.get("last_time_s"), "heartbeat previous observation")
        if (setup != 0 or reset != 0 or observed != prep + steps * decision_ticks
                or last != (steps - 1) * decision_ticks
                or steps * decision_ticks >= horizon_ticks):
            raise ValueError("Heartbeat clock/step/preparation lower bound does not reconcile")
        cap = horizon_ticks + 2000
        if observed > cap:
            raise ValueError("Observed heartbeat exceeds the original per-round reservation cap")
        measured_ticks += observed
        reserved_ticks += cap - observed
        rows.append(dict(round_index=round_index, evidence_file=name, status="running_no_terminal_ack",
            observed_physical_seconds_lower_bound=observed / 1000,
            conservative_charged_seconds=cap / 1000, unknown_reserved_seconds=(cap - observed) / 1000,
            learned=False))
    added_measured, added_reserve = measured_ticks / 1000, reserved_ticks / 1000
    added_charged = (measured_ticks + reserved_ticks) / 1000
    after = copy.deepcopy(budget)
    after["measured_physical_seconds"] += added_measured
    after["unknown_attempt_reserved_seconds"] += added_reserve
    after["charged_budget_seconds"] = after["measured_physical_seconds"] + after["unknown_attempt_reserved_seconds"]
    after["aborted_attempts"] += len(dispatched)
    _validate_budget(after)
    return dict(schema_version=1, version=RECOVERY_VERSION,
        status="interrupted_source_accounted_for_weights_only",
        checkpoint_sha256=checkpoint_sha256, summary_sha256=summary_sha256,
        source_summary_status="training", checkpoint_status="complete_update_boundary",
        files_sha256=file_hashes, pending_attempt_id=attempt_id, pending_update_index=next_batch,
        dispatched_round_indices=dispatched, undispatched_round_indices=undispatched,
        discarded_learning_round_indices=dispatched, per_round=rows,
        additional_measured_lower_bound_seconds=added_measured,
        additional_unknown_reserved_seconds=added_reserve, additional_charged_seconds=added_charged,
        physical_budget_at_checkpoint=copy.deepcopy(budget), physical_budget_after_accounting=after,
        original_per_round_charge_rule="episode_s_plus_2_seconds",
        measured_elapsed_is_lower_bound_not_exact_final=True,
        source_marked_complete=False, source_controlled_stop_claimed=False,
        source_exact_resume_allowed=False, pending_samples_used_for_learning=False,
        process_exit_claim_is_external_not_native_terminal_evidence=True)


def load_recovery_accounting(parent_dir, header, summary, lock):
    if "source_recovery" not in lock:
        return None
    path = Path(parent_dir) / "recovery_accounting.json"
    if path.is_symlink() or not path.is_file() or _sha(path) != lock["source_recovery"]["accounting_sha256"]:
        raise ValueError("Interrupted-source accounting bytes differ from the package lock")
    expected = build_recovery_accounting(header, summary, Path(parent_dir) / "recovery_evidence",
        checkpoint_sha256=lock["parent"]["checkpoint_sha256"], summary_sha256=lock["parent"]["summary_sha256"])
    if _json(path.read_bytes()) != expected:
        raise ValueError("Interrupted-source sidecar does not match recomputed evidence and conservative charges")
    return expected


def initialize_from_local_candidate(path, env, *, lock_path=None, summary_path=None):
    """Return ``(weight_copies, provenance, cost_carry)``; never optimizer state.

    Runtime allowlisting is separately enforced by the package controller.
    This helper permits no environment change, except verified path locations.
    """
    lock_path = DEFAULT_LOCK if lock_path is None else Path(lock_path)
    lock = load_lock(lock_path)
    lock_sha = _sha(lock_path)
    path = Path(path)
    summary_path = path.parent / "summary.json" if summary_path is None else Path(summary_path)
    expected = lock["parent"]
    if path.is_symlink() or not path.is_file() or _sha(path) != expected["checkpoint_sha256"]:
        raise ValueError("Parent checkpoint bytes differ from the frozen migration lock")
    if (summary_path.is_symlink() or not summary_path.is_file()
            or _sha(summary_path) != expected["summary_sha256"]):
        raise ValueError("Final source-summary bytes differ from the frozen migration lock")
    path = path.resolve()
    summary = _json(summary_path.read_bytes())

    from .a1_complete_checkpoint import _read
    from .a1_complete_train import ISOLATION_CHECKPOINT_VERSION, TIMED_VERSION, _validate_timed_batch_history, _runtime_identity
    from .a1_continuous_checkpoint import _policy
    from .a1_entry_parent import _source_manifest, _verify_parent_archive, _verify_environment, _verify_import_origins
    from .a1_graph_train import _copy_weights, _env_identity, _plain, _source_identity, weights_sha
    from .a1_isolation_candidate import FACTORY, IsolationCandidateEnv

    _verify_import_origins(ROOT)
    if not isinstance(env, IsolationCandidateEnv):
        raise ValueError("The unchanged isolation candidate environment is required")
    data, identity, provenance = _read(path)
    if provenance["checkpoint_sha256"] != expected["checkpoint_sha256"]:
        raise ValueError("Parent changed while being read")
    recovery = load_recovery_accounting(path.parent, checkpoint_header(data), summary, lock)
    _validate_parent_record(data, identity, summary, lock, trainer_version=TIMED_VERSION,
                            checkpoint_version=ISOLATION_CHECKPOINT_VERSION, factory=FACTORY,
                            recovery_accounting=recovery)
    previous = identity.get("source_sha256")
    current_source = _source_manifest(ROOT)
    added = _verify_source_difference(previous, current_source, lock)
    if current_source.get("config/a1_entry_migration_lock_v1.json") != lock_sha:
        raise ValueError("Selected migration lock is not the source-bound package lock")
    if _source_identity() != current_source:
        raise ValueError("Active trainer source differs from the migration source closure")
    archive_manifest = path.parent / "source_archive/manifest.json"
    if archive_manifest.is_symlink() or _sha(archive_manifest) != expected["archive_manifest_sha256"]:
        raise ValueError("Parent archive-manifest bytes differ from the frozen migration lock")
    _verify_parent_archive(path, previous)
    _validate_timed_batch_history(data)
    current_env = _env_identity(env)
    proof = _verify_environment(identity["environment"], current_env,
        _plain(env.legacy_opportunity_identity), previous, current_source, ROOT)
    # _policy dispatches through encoder_from_metadata/build_encoder, including
    # the existing idle-recovery observation semantics; dimensions alone never
    # select a legacy encoder or reinterpret a feature column.
    policy = _policy(data, identity, env)
    if policy.metadata() != identity.get("policy") or weights_sha(policy) != expected["weights_sha256"]:
        raise ValueError("Frozen candidate policy metadata or weights changed")
    state = _copy_weights(policy)
    carry = budget_carry(lock, recovery)
    if (_env_identity(env) != current_env or _source_manifest(ROOT) != current_source
            or _source_identity() != current_source or _sha(lock_path) != lock_sha
            or _sha(path) != expected["checkpoint_sha256"]
            or _sha(summary_path) != expected["summary_sha256"]
            or _sha(archive_manifest) != expected["archive_manifest_sha256"]):
        raise ValueError("Migration inputs, source, or live environment changed during loading")
    _verify_import_origins(ROOT)
    if load_recovery_accounting(path.parent, checkpoint_header(data), summary, lock) != recovery:
        raise ValueError("Interrupted-source evidence changed during weight loading")
    provenance.update(migration_version=VERSION, migration_lock_sha256=lock_sha,
        parent_policy_metadata=copy.deepcopy(policy.metadata()),
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=expected["weights_sha256"], migrated_weights_sha256=weights_sha(policy),
        parent_source_identity_sha256=expected["source_identity_sha256"],
        target_source_identity_sha256=_digest(current_source), newly_added_sources=added,
        parent_completed_updates=data["completed_updates"], parent_completed_episodes=data["completed_episodes"],
        parent_environment=copy.deepcopy(identity["environment"]), target_environment=current_env,
        environment_transition=proof, environment_and_encoder_unchanged=True,
        parent_runtime=copy.deepcopy(identity.get("runtime")), target_runtime=_runtime_identity(),
        runtime_allowlist_enforced_by="package_controller_not_this_weight_loader",
        source_is_exact_resume=False, optimizer_restored=False, scheduler_restored=False,
        random_state_restored=False, opponent_history_restored=False,
        native_physics_state_restored=False, old_cost_preserved_in_separate_carry=True,
        budget_carry=copy.deepcopy(carry), new_budget_authorized_by_migration=False,
        encoder_columns_unchanged=True, checkpoint_modified=False, live_environment_modified=False,
        capability_certified=False, continuous_A2_trainer_admitted=False)
    return state, provenance, carry
