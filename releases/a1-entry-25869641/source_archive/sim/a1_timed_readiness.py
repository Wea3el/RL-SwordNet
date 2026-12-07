"""Explicit, stage-one-only admission for the timed valid-prefix candidate.

This is a technical launch receipt, not a fencing capability certificate or a
change to the candidate's final-comparison status. Legacy receipts are rejected.
"""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import sys

VERSION = "a1_timed_30s_prefix_stage1_readiness_v2"
STATUS = "timed_prefix_training_preflight_passed"
ROOT = Path(__file__).resolve().parents[1]
GATES = ("two_native_updates", "exact_boundary_resume", "finite_prefix_accounting",
         "frozen_policy_load", "shared_nonzero_a2_interface")
STAGE = dict(seed=0, workers=2, target_sim_seconds=21600., stop_at_sim_seconds=3600.,
             min_choice_samples=512, min_complete_matches=2, max_complete_matches=8)


def selected_files(scene, curriculum, exploration_profile, timed_profile):
    return dict(scene_mjb=Path(scene)/"scene.mjb", scene_meta_json=Path(scene)/"scene_meta.json",
        curriculum=Path(curriculum), exploration_profile=Path(exploration_profile),
        timed_profile=Path(timed_profile), train_entrypoint=ROOT/"tools/a1_timed_train.py",
        preflight_entrypoint=ROOT/"tools/a1_timed_preflight.py",
        train_launcher=ROOT/"tools/a1_timed_train.sbatch")


def file_hashes(paths):
    return {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in paths.items()}


def executable_identity():
    # Never resolve a venv symlink: its lexical invocation path selects the venv.
    return os.path.abspath(sys.executable)


def formal_compatibility(preflight):
    """Project the bounded cap-two proof to the explicit cap-eight stage."""
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION
    out = copy.deepcopy(preflight)
    schedule = out.get("schedule", {})
    if out.get("trainer") != TIMED_VERSION or out.get("checkpoint") != TIMED_CHECKPOINT_VERSION \
            or out.get("execution_purpose") != "bounded_native_preflight" \
            or schedule.get("max_complete_matches") != 2:
        raise ValueError("Only the timed cap-two native proof can authorize stage one")
    out["execution_purpose"] = "formal_research_campaign"
    schedule["max_complete_matches"] = STAGE["max_complete_matches"]
    validate_stage(out)
    return out


def validate_stage(compatibility):
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION
    from .a1_graph_policy import TIMED_PUBLIC_VERSION
    from .a1_reward_contract import TIMED_CONTRACT_VERSION
    schedule, encoder = compatibility.get("schedule", {}), compatibility.get("policy", {}).get("encoder", {})
    if compatibility.get("trainer") != TIMED_VERSION \
            or compatibility.get("checkpoint") != TIMED_CHECKPOINT_VERSION \
            or compatibility.get("execution_purpose") != "formal_research_campaign" \
            or compatibility.get("reward_contract") != TIMED_CONTRACT_VERSION \
            or compatibility.get("env_factory") != "sim.timed_training:make_graph_env" \
            or schedule.get("seed") != STAGE["seed"] \
            or schedule.get("target_sim_seconds") != STAGE["target_sim_seconds"] \
            or schedule.get("episode_s") != 30. \
            or any(schedule.get(k) != STAGE[k] for k in
                   ("min_choice_samples", "min_complete_matches", "max_complete_matches")) \
            or schedule.get("bootstrap_safety_truncation") is not True \
            or encoder.get("public_size") != 89 or encoder.get("feature_size") != 181 \
            or encoder.get("action_count") != 36 \
            or encoder.get("public_observation_version") != TIMED_PUBLIC_VERSION:
        raise ValueError("Timed stage-one configuration or shared interface differs")


def validate_receipt(receipt, *, compatibility, source, paths, runtime, seed, workers, target, stop_target):
    from .a1_graph_train import _digest
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION
    content = receipt["content"]
    if content.get("schema_version") != 1 or content.get("readiness_version") != VERSION \
            or content.get("status") != STATUS \
            or content.get("trainer_version") != TIMED_VERSION \
            or content.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION \
            or set(content.get("gates", {})) != set(GATES) \
            or any(content["gates"][key] is not True for key in GATES):
        raise ValueError("A new timed-prefix stage-one readiness receipt is required")
    validate_stage(compatibility)
    if (seed, workers, target, stop_target) != (STAGE["seed"], STAGE["workers"],
            STAGE["target_sim_seconds"], STAGE["stop_at_sim_seconds"]):
        raise ValueError("Timed readiness permits only seed0/two-workers/3600-of-21600 stage one")
    if content.get("stage") != STAGE or content.get("learned_capability_certified") is not False \
            or content.get("formal_comparison_authorized") is not False:
        raise ValueError("Timed receipt scope or stage differs")
    if content.get("runtime") != runtime or content.get("python_entrypoint") != executable_identity():
        raise ValueError("Timed readiness runtime or exact venv entrypoint mismatch")
    if content.get("source_identity_sha256") != _digest(source) \
            or content.get("compatibility_sha256") != _digest(compatibility) \
            or content.get("compatibility") != compatibility \
            or content.get("warm_start_provenance") != compatibility.get("warm_start_provenance"):
        raise ValueError("Timed readiness source, parent, or compatibility mismatch")
    if content.get("files_sha256") != file_hashes(paths):
        raise ValueError("Timed readiness scene or selected entrypoint/input mismatch")
