"""Bounded entry/timing fine-tuning using the unchanged native A1/A2 game."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from .a1_complete_train import run_complete_training, _validate_timed_batch_history, _same_state
from .a1_entry_parent import initialize_from_isolation_parent
from .a1_entry_timing import EntryTimingSchedule, load_entry_curriculum
from .a1_graph_train import _copy_weights, _digest, _json_atomic, _source_identity, weights_sha
from .a1_isolation_candidate import FACTORY, make_graph_env
from .a1_isolation_checkpoint import load_frozen_policy
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "a1_entry_timing_bounded_finetune_v1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(scene, output, *, parent=None, resume=None, seed=20261207,
          target_sim_seconds=3600., stop_at_sim_seconds=360.,
          max_updates_this_run=8, max_wall_seconds=1800.):
    """Fresh phase from strict parent weights, or exact resume of this phase."""
    if (parent is None) == (resume is None):
        raise ValueError("Exactly one explicit parent or candidate resume is required")
    folder = Path(output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source = _source_identity()
    course = load_entry_curriculum(timed_profile=load_timed_profile(CONTACT_REVIEW_PATH))
    report = dict(version=VERSION, status="initializing", scope="bounded candidate, not a capability certificate",
                  source_identity_sha256=_digest(source), curriculum=course.identity(),
                  no_automatic_cluster_submission=True, parent=str(parent) if parent else None,
                  resume=str(resume) if resume else None, model_actions_rules_observations_unchanged=True)
    _json_atomic(folder / "stage_report.json", report)
    state = provenance = None
    migration_physics_s = 0.
    try:
        if parent is not None:
            env = make_graph_env(scene)
            try:
                env.reset()
                state, provenance = initialize_from_isolation_parent(parent, env)
                migration_physics_s = float(env.last_preparation["charged_physical_seconds"])
            finally:
                env.close()
            report["weight_only_migration"] = provenance
            report["migration_initialization_physical_seconds"] = migration_physics_s
            _json_atomic(folder / "stage_report.json", report)
        remaining = max_wall_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Wall budget exhausted before native sampling")
        summary = run_complete_training(scene, ROOT / "assets/a1_pose_bank_v1", folder / "train",
            curriculum=course, schedule_factory=EntryTimingSchedule,
            timed_profile=CONTACT_REVIEW_PATH, env_factory=FACTORY,
            seed=seed, workers=2, min_choice_samples=512,
            min_complete_matches=2, max_complete_matches=8,
            target_sim_seconds=target_sim_seconds, stop_at_sim_seconds=stop_at_sim_seconds,
            max_rounds=20000, max_updates=10000, max_updates_this_run=max_updates_this_run,
            max_wall_seconds=remaining, resume=resume,
            warm_start_state=state, warm_start_provenance=provenance)
        if _source_identity() != source:
            raise ValueError("Candidate source changed during the bounded run")
        if summary.get("status") not in {
                "stopped_at_charged_physical_budget", "stopped_at_explicit_update_or_round_cap",
                "completed_bounded_native_preflight"}:
            raise RuntimeError("Candidate did not reach a normal bounded boundary: " + str(summary.get("status")))
        report.update(status="bounded_segment_finished", training_summary=summary,
                      elapsed_wall_seconds=time.monotonic() - started,
                      total_charged_physical_seconds_including_migration=(
                          summary["physical_budget"]["charged_budget_seconds"] + migration_physics_s))
        _json_atomic(folder / "stage_report.json", report)
        return report
    except BaseException as exc:
        report.update(status="failed_no_automatic_retry", error=type(exc).__name__ + ": " + str(exc),
                      elapsed_wall_seconds=time.monotonic() - started)
        _json_atomic(folder / "stage_report.json", report)
        raise


def verify_checkpoint(scene, checkpoint, output):
    """No rollout: test exact candidate ledger and optimizer/RNG restoration."""
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    before = _sha(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _validate_timed_batch_history(state)
    course = load_entry_curriculum(timed_profile=load_timed_profile(CONTACT_REVIEW_PATH))
    if state["compatibility"]["curriculum"] != course.identity():
        raise ValueError("Checkpoint is not this exact entry/timing candidate")
    scheduler = EntryTimingSchedule(course)
    scheduler.load_state_dict(state["curriculum_state"], state["completed_episodes"])
    if scheduler.state_dict() != state["curriculum_state"]:
        raise ValueError("Candidate curriculum ledger did not restore exactly")
    env = make_graph_env(scene)
    try:
        env.reset()
        policy, provenance = load_frozen_policy(checkpoint, env)
        optimizer = torch.optim.Adam(policy.parameters(), lr=.0003)
        optimizer.load_state_dict(copy.deepcopy(state["optimizer_state"]))
        if not _same_state(optimizer.state_dict(), state["optimizer_state"]):
            raise ValueError("Optimizer state did not restore exactly")
        # Validate restoration without consuming saved random streams.
        for value in state["coordinator_generator_states"].values():
            if not torch.equal(torch.Generator().set_state(value.clone()).get_state(), value):
                raise ValueError("Coordinator RNG did not restore exactly")
        if weights_sha(policy) != state["weights_sha256"]:
            raise ValueError("Checkpoint weights did not restore exactly")
        result = dict(status="candidate_checkpoint_restoration_verified", checkpoint=str(checkpoint),
            checkpoint_sha256=before, weights_sha256=state["weights_sha256"],
            completed_updates=state["completed_updates"], completed_episodes=state["completed_episodes"],
            curriculum_ledger_exact=True, optimizer_state_loaded=True, generator_states_loadable=True,
            checkpoint_unchanged=_sha(checkpoint) == before, policy_provenance=provenance,
            scope="restore validation, not a new native rollout or proof of learned improvement")
    finally:
        env.close()
    _json_atomic(output, result)
    return result


def evaluate_left(scene, checkpoint, output, *, slot, seed=271828, max_wall_seconds=240.):
    """One predeclared left-target diagnostic, no parameter scan or updates."""
    from .a1_parallel_rollout import make_round_generators
    if slot not in ("a1", "a2"):
        raise ValueError("Explicit physical slot required")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    before = _sha(checkpoint)
    started = time.monotonic()
    env = make_graph_env(scene)
    report = dict(status="initializing", slot=slot, seed=seed, checkpoint_sha256=before,
                  scope="one fixed local diagnostic; not a skill-rate estimate", policy_updated=False)
    try:
        obs = env.reset(goal="left")
        report["initial_state_sha256"] = hashlib.sha256(
            env.physics.scene.data.qpos.tobytes() + env.physics.scene.data.qvel.tobytes()).hexdigest()
        policy, provenance = load_frozen_policy(checkpoint, env)
        report["policy_provenance"] = provenance
        weight_hash = weights_sha(policy)
        gen = torch.Generator().set_state(make_round_generators(seed)["learner_" + slot])
        actions, events = [], []
        opportunities25 = 0
        other = "a2" if slot == "a1" else "a1"
        while True:
            if time.monotonic() - started > max_wall_seconds:
                raise TimeoutError("Fixed diagnostic wall limit reached")
            own = policy.act(obs[slot], generator=gen)
            opportunities25 += int(own.choice and own.mask[25])
            if own.action:
                actions.append(dict(time_s=float(obs[slot]["time_s"]), action=own.action))
            obs, rewards, done, info = env.step({slot: own.action, other: 0})
            events.extend(copy.deepcopy(info.get("timed_events", [])))
            if done:
                break
        if weights_sha(policy) != weight_hash or _sha(checkpoint) != before:
            raise ValueError("Frozen evaluation modified its checkpoint or weights")
        report.update(status="completed", actions=actions, scoring_events=events,
            action25_opportunities=opportunities25,
            termination={k: info.get(k) for k in ("status", "score", "winner", "match_time_s", "fault")},
            elapsed_wall_seconds=time.monotonic() - started, checkpoint_unchanged=True)
    except BaseException as exc:
        report.update(status="failed_no_automatic_retry", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        env.close()
        _json_atomic(output, report)
    return report
