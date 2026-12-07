"""Explicit new-runtime phase after a pinned weights-only migration.

The old local learning cost is retained separately.  A new phase has no default
budget and is not an exact continuation of the old optimizer/random streams.
Within this new source/runtime, subsequent resumes are exact and keep journals.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .a1_complete_train import run_complete_training
from .a1_entry_migration import initialize_from_local_candidate
from .a1_entry_timing import EntryTimingSchedule, load_entry_curriculum
from .a1_graph_train import _digest, _json_atomic, _source_identity
from .a1_isolation_candidate import FACTORY, make_graph_env
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "config/a1_entry_migration_lock_v1.json"
VERSION = "a1_entry_cluster_weight_migration_phase_v1"


def _budget(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("An explicit numerical new-phase budget is required")
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 21600:
        raise ValueError("New-phase budget must be in (0, 21600] physical seconds")
    return value


def _validate_provenance(provenance, lock_sha):
    if (not isinstance(provenance, dict)
            or provenance.get("entry_cluster_stage_version") != VERSION
            or provenance.get("migration_lock_sha256") != lock_sha
            or provenance.get("cross_runtime_exact_resume") is not False):
        raise ValueError("Resume does not belong to this pinned migration phase")
    carry = provenance.get("carry", {})
    old = carry.get("cumulative_charged_before_new_phase_seconds")
    preparation = provenance.get("new_phase_migration_preparation_seconds")
    if any(isinstance(v, bool) or not isinstance(v, (float, int))
           or not math.isfinite(v) or v < 0 for v in (old, preparation)):
        raise ValueError("Invalid retained historical physical cost")
    return copy.deepcopy(carry), float(preparation)


def train(scene, output, *, budget_seconds, parent=None, resume=None,
          seed=20261207, max_wall_seconds=19800., stop_request=None,
          max_updates_this_run=None, verification=False):
    if (parent is None) == (resume is None):
        raise ValueError("Exactly one parent migration or same-phase resume required")
    budget_seconds = _budget(budget_seconds)
    if type(verification) is not bool:
        raise ValueError("Explicit Boolean verification mode required")
    if max_updates_this_run is not None and not verification:
        raise ValueError("Per-run update cap is only for isolated delivery verification")
    if verification and max_updates_this_run != 1:
        raise ValueError("Delivery verification is exactly one real update per segment")
    folder = Path(output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source = _source_identity()
    lock_sha = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    report = dict(version=VERSION, status="initializing", automatic_submission=False,
                  budget_seconds=budget_seconds, seed=seed,
                  training_factory=FACTORY,
                  source_identity_sha256=_digest(source), migration_lock_sha256=lock_sha,
                  initialization="weights_only_new_phase" if parent else "same_phase_exact_resume",
                  parent=None if parent is None else str(parent),
                  resume=None if resume is None else str(resume),
                  cross_runtime_exact_resume=False, verification_only=verification,
                  capability_certified=False)
    _json_atomic(folder / "stage_report.json", report)
    state = provenance = None
    try:
        if parent is not None:
            env = make_graph_env(scene)
            try:
                env.reset()
                state, migration, carry = initialize_from_local_candidate(parent, env)
                preparation = float(env.last_preparation["charged_physical_seconds"])
            finally:
                env.close()
            provenance = dict(entry_cluster_stage_version=VERSION,
                              migration_lock_sha256=lock_sha,
                              cross_runtime_exact_resume=False,
                              migration=migration, carry=copy.deepcopy(carry),
                              new_phase_migration_preparation_seconds=preparation)
        else:
            previous = torch.load(Path(resume), map_location="cpu", weights_only=True)
            provenance = copy.deepcopy(previous.get("compatibility", {}).get("warm_start_provenance"))
            carry, preparation = _validate_provenance(provenance, lock_sha)
        carry, preparation = _validate_provenance(provenance, lock_sha)
        report.update(retained_history=carry, migration_preparation_seconds=preparation,
                      warm_start_provenance=copy.deepcopy(provenance))
        _json_atomic(folder / "stage_report.json", report)
        remaining_wall = max_wall_seconds - (time.monotonic() - started)
        if remaining_wall <= 0:
            raise TimeoutError("Wall budget exhausted before sampling")
        course = load_entry_curriculum(timed_profile=load_timed_profile(CONTACT_REVIEW_PATH))
        summary = run_complete_training(
            scene, ROOT / "assets/a1_pose_bank_v1", folder / "train",
            curriculum=course, schedule_factory=EntryTimingSchedule,
            timed_profile=CONTACT_REVIEW_PATH, env_factory=FACTORY,
            seed=seed, workers=2, min_choice_samples=512,
            min_complete_matches=2, max_complete_matches=2 if verification else 8,
            target_sim_seconds=budget_seconds, stop_at_sim_seconds=budget_seconds,
            max_rounds=20000, max_updates=10000,
            max_updates_this_run=max_updates_this_run,
            max_wall_seconds=remaining_wall, resume=resume, stop_request=stop_request,
            warm_start_state=state, warm_start_provenance=provenance if parent else None)
        if _source_identity() != source:
            raise ValueError("Source changed during new-runtime phase")
        charged = summary["physical_budget"]["charged_budget_seconds"]
        normal = summary["status"] in (
            "stopped_at_charged_physical_budget", "stopped_at_explicit_update_or_round_cap")
        report.update(
            status="candidate_segment_finished" if normal else "candidate_segment_requires_review",
            training_summary=summary, elapsed_wall_seconds=time.monotonic() - started,
            phase_charged_physical_seconds=charged,
            cumulative_charged_physical_seconds=(
                carry["cumulative_charged_before_new_phase_seconds"] + preparation + charged))
        _json_atomic(folder / "stage_report.json", report)
        return report
    except BaseException as exc:
        report.update(status="failed_no_automatic_retry", error=type(exc).__name__ + ": " + str(exc),
                      elapsed_wall_seconds=time.monotonic() - started)
        _json_atomic(folder / "stage_report.json", report)
        raise
