"""Verified weights-only entry; exact loading belongs only to the new source.

Only the explicitly reviewed collector/accounting/worker changes may differ
from known idle-parent archives. This is not a general compatibility override.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from .a1_complete_checkpoint import _read
from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
from .a1_encoder_factory import build_encoder, encoder_from_metadata
from .a1_graph_policy import GraphPolicy
from .a1_graph_train import _copy_weights, _digest, _env_identity, _plain, _source_identity, weights_sha
from .a1_stalemate_checkpoint import _relocated_environment
from .a1_timed_checkpoint import _check_archive
from .a1_continuous_candidate import FACTORY, ContinuousCandidateEnv


VERSION = "idle_to_complete_continuous_candidate_weights_only_v1"
KNOWN_PARENT_MANIFESTS = frozenset((
    "08c8360b2de9c07ca63d0537b4f36e0faf4fb6164d935077bcf248f03f6fb235",  # v12
    "c1efa205bf155af27603682a149e1a4c54ae8f6c1837b8368a5ba4a3ac13cf96",  # v10
))
# Exact reviewed collector/accounting/worker revisions; never a path-only
# whitelist. Any further edit requires a new explicit migration binding.
REVIEWED_SOURCE_CHANGES = {
    "sim/a1_complete_train.py": (
        "8a37f6052cd076a851c7c0af334ddd57b592ee2a48b41a199f7c205cf75d9cdd", "f68af313dd6e885b5e6f4b39360e702ba40117c15aed13ca996f639cc3dcd009"),
    "sim/a1_graph_train.py": (
        "02fbb6ef4cd0d7db5c8055b396cd4cb36cdbe07a9eecac50aeca73d6fea34213", "ce5e67495b9089c69a30437939cb52f8ee782be57df401bc2346112b58993bdb"),
    "sim/a1_parallel_rollout.py": (
        "3395be079228b40c431eb49250e3aa83000cc6eeca7f9cb62659da5514ac7c30", "69a10ebfc0511908c50e6baedd068a06c1e873cd1057523c6c5e2b2bd4098a0d"),
}


def _source_transition(previous, current):
    if not isinstance(previous, dict) or _digest(previous) not in KNOWN_PARENT_MANIFESTS:
        raise ValueError("Only explicitly reviewed v10/v12 parent source manifests may migrate")
    changes = []
    for name, old in previous.items():
        new = current.get(name)
        if old == new:
            continue
        if REVIEWED_SOURCE_CHANGES.get(name) != (old, new):
            raise ValueError("Unreviewed existing-source change: "+name)
        changes.append(dict(path=name, previous_sha256=old, current_sha256=new))
    return changes


def _policy(data, identity, env):
    metadata = identity.get("policy")
    if not isinstance(metadata, dict):
        raise ValueError("Complete policy metadata required")
    encoder = encoder_from_metadata(metadata["encoder"])
    expected = build_encoder(env, {s: env.observe(s) for s in env.graph_slots})
    if encoder.metadata() != expected.metadata():
        raise ValueError("Continuous migration may not reinterpret encoder columns")
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
            decision_dt=metadata["decision_dt"], departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Continuous policy metadata differs")
    policy.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(policy) != data.get("weights_sha256") or any(
            not torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("Parent policy weights are changed or nonfinite")
    return policy


def initialize_from_verified_idle_parent(path, env):
    """Copy verified weights; no optimizer, random state, history or old cost."""
    if not isinstance(env, ContinuousCandidateEnv):
        raise ValueError("Explicit continuous candidate environment required")
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != "sim.a1_idle_recovery_training:make_graph_env"):
        raise ValueError("Known idle timed parent boundary required")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    previous, current = identity.get("source_sha256"), _source_identity()
    changes = _source_transition(previous, current)
    # Checkpoint compatibility is produced by _env_identity(), whose canonical
    # representation converts tuples to lists. The stored pre-extension
    # snapshot is a raw identity (joint_margin_rad is a tuple); use the same
    # representation before the unchanged strict relocation/value comparison.
    baseline = _plain(env.parent_idle_environment_identity)
    relocations = _relocated_environment(identity.get("environment", {}), baseline,
        previous, current, Path(__file__).resolve().parents[1])
    target = _env_identity(env)
    if target.get("factory") != FACTORY or not target.get("sword_arm_safety_policy"):
        raise ValueError("Target candidate action/safety identity is incomplete")
    policy = _policy(data, identity, env)
    provenance.update(migration_version=VERSION, parent_policy_metadata=copy.deepcopy(policy.metadata()),
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=data["weights_sha256"], migrated_weights_sha256=weights_sha(policy),
        parent_source_identity_sha256=_digest(previous), target_source_identity_sha256=_digest(current),
        reviewed_existing_source_changes=changes, newly_added_sources=sorted(set(current)-set(previous)),
        verified_source_path_relocations=relocations,
        environment_sequence_representation="same _plain normalization as coordinator _env_identity; values remain strict",
        parent_environment=copy.deepcopy(identity["environment"]), target_environment=target,
        environment_changes_explicit=True, encoder_columns_unchanged=True,
        parent_completed_updates=data["completed_updates"], parent_completed_episodes=data["completed_episodes"],
        parent_physical_budget=copy.deepcopy(data["physical_budget"]), source_is_exact_resume=False,
        optimizer_restored=False, scheduler_restored=False, random_state_restored=False,
        opponent_history_restored=False, current_campaign_budget_inherits_parent=False,
        capability_certified=False)
    return _copy_weights(policy), provenance


def load_frozen_policy(path, env):
    """Load only the exact new source/environment, never an old parent alias."""
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("execution_purpose") != "bounded_continuous_candidate"
            or identity.get("environment") != _env_identity(env)
            or identity.get("source_sha256") != _source_identity()):
        raise ValueError("Frozen continuous policy requires exact new source and environment")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    policy = _policy(data, identity, env)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    provenance.update(loader_version=VERSION, weights_sha256=weights_sha(policy),
        optimizer_restored=False, exact_environment_checked=True, capability_certified=False)
    return policy, provenance
