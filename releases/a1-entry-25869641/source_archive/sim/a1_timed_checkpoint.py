"""Explicit old-complete to timed policy-only migration; never exact resume.

Six public inputs are inserted after the old 83 public features. Their weights
start at zero; graph-state columns move intact. Optimizer, RNG, opponent pool,
curriculum state and charged budget are deliberately not inherited.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath

import torch

from .a1_complete_checkpoint import _read, _counts
from .a1_graph_policy import GraphEncoder, GraphPolicy, TIMED_PUBLIC_VERSION
from .a1_graph_train import _copy_weights, _digest, _env_identity, weights_sha

VERSION = "complete_to_timed_score_weights_only_v1"
HORIZON_MIGRATION_VERSION = "timed_60s_to_30s_weights_only_v1"


def _check_archive(path, identity):
    root = Path(path).resolve().parent / "source_archive"
    manifest = identity.get("source_sha256")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Parent checkpoint must bind its original source archive")
    for name, digest in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Unsafe parent source path")
        target = root.joinpath(*relative.parts)
        if target.is_symlink() or not target.is_file() or \
                hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError("Parent source archive missing or modified: " + name)


def initialize_timed_policy_from_complete(path, env):
    from .a1_complete_train import VERSION as OLD_VERSION, CHECKPOINT_VERSION as OLD_CHECKPOINT
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION
    from .timed_training import load_timed_profile
    data, identity, provenance = _read(path)
    if (data.get("trainer_version"), data.get("checkpoint_version")) == (TIMED_VERSION, TIMED_CHECKPOINT_VERSION):
        return _initialize_thirty_second_policy(path, env, data, identity, provenance)
    if data.get("trainer_version") != OLD_VERSION or data.get("checkpoint_version") != OLD_CHECKPOINT \
            or identity.get("trainer") != OLD_VERSION or identity.get("checkpoint") != OLD_CHECKPOINT:
        raise ValueError("Only the archived complete-A1 first-hit parent can migrate")
    _counts(data, 8)
    _check_archive(path, identity)
    current = _env_identity(env)
    if current.get("timed_scoring_profile") != load_timed_profile().identity():
        raise ValueError("Explicit source-bound timed target environment required")
    parent_environment = identity["environment"]
    original = env.legacy_opportunity_identity
    # These are data/physics/action identities, not implementation hashes. A
    # different old scoring engine is intentional; a changed action or model
    # cannot be hidden as an input-layer migration.
    immutable = ("action_names", "node_names", "package_manifest_sha256", "runtime_config",
        "control", "scoring", "action_subset", "attack_patch", "contact_candidate", "recovery_profile")
    for key in immutable:
        if key not in parent_environment or parent_environment[key] != original.get(key):
            raise ValueError("Parent physical/action prerequisite differs: " + key)
    old_meta = identity.get("policy")
    old_encoder = GraphEncoder.from_metadata(old_meta["encoder"])
    if old_encoder.public_size != 83 or old_encoder.size != 175 or old_encoder.action_count != 36:
        raise ValueError("Known complete-A1 83-public/175-feature/36-action parent required")
    new_encoder = GraphEncoder(89, old_encoder.node_count, old_encoder.action_count,
        observation_version=old_encoder.observation_version, public_observation_version=TIMED_PUBLIC_VERSION)
    kwargs = dict(hidden_size=old_meta["hidden_size"], decision_dt=old_meta["decision_dt"],
                  departure_hazard=old_meta["initial_departure_hazard"])
    with torch.random.fork_rng(devices=[]):
        old = GraphPolicy(old_encoder, **kwargs).cpu().eval()
        new = GraphPolicy(new_encoder, **kwargs).cpu().eval()
    if old.metadata() != old_meta:
        raise ValueError("Parent policy semantics differ from known complete format")
    old.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(old) != data.get("weights_sha256") or any(
            not torch.isfinite(v).all() for v in old.state_dict().values()):
        raise ValueError("Parent weights are altered or nonfinite")
    migrated = expand_public_input_weights(_copy_weights(old), _copy_weights(new))
    new.load_state_dict(migrated, strict=True)
    provenance.update(migration_version=VERSION, parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=weights_sha(old), migrated_weights_sha256=weights_sha(new),
        parent_policy_metadata=copy.deepcopy(new.metadata()), original_parent_policy_metadata=copy.deepcopy(old_meta),
        parent_completed_updates=data["completed_updates"], parent_completed_episodes=data["completed_episodes"],
        parent_physical_budget=copy.deepcopy(data["physical_budget"]),
        shared_physics_and_actions_checked=list(immutable),
        scoring_and_observation_changed=True, source_is_exact_resume=False,
        optimizer_restored=False, scheduler_restored=False, random_state_restored=False,
        opponent_history_restored=False, current_campaign_budget_inherits_parent=False,
        new_columns="six zero-weight score/rearm inputs at columns83..88",
        capability_certified=False)
    return migrated, provenance


def _initialize_thirty_second_policy(path, env, data, identity, provenance):
    """Explicit horizon migration; no optimizer/history/RNG/budget inheritance."""
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
    from .timed_training import LEGACY_PATH, load_timed_profile
    if identity.get("trainer") != TIMED_VERSION or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION:
        raise ValueError("Timed parent coordinator/checkpoint identity mismatch")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    legacy = load_timed_profile(LEGACY_PATH)
    parent_env = identity.get("environment", {})
    parent_profile = parent_env.get("timed_scoring_profile", {})
    if (identity.get("schedule", {}).get("episode_s") != 60.
            or parent_profile.get("configuration") != json.loads(legacy.source_bytes)
            or parent_profile.get("source_sha256") != legacy.source_sha256
            or env.profile.episode_s != 30.):
        raise ValueError("Only an explicit verified 60-second timed parent can migrate to 30 seconds")
    current = _env_identity(env)
    immutable = ("action_names", "node_names", "package_manifest_sha256", "runtime_config",
                 "control", "scoring", "action_subset", "attack_patch", "contact_candidate", "recovery_profile")
    for key in immutable:
        if key not in parent_env or parent_env[key] != current.get(key):
            raise ValueError("Timed parent physical/action prerequisite differs: " + key)
    metadata = identity.get("policy")
    encoder = GraphEncoder.from_metadata(metadata["encoder"])
    expected = GraphEncoder(int(env.public_size), int(env.node_count), int(env.action_count),
        observation_version=env.graph_observation_version, public_observation_version=env.public_observation_version)
    if encoder != expected:
        raise ValueError("Horizon migration cannot change the public/graph feature layout")
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"], decision_dt=metadata["decision_dt"],
                             departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Horizon parent policy metadata mismatch")
    policy.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(policy) != data.get("weights_sha256") or any(not torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError("Nonfinite or altered horizon parent policy weights")
    provenance.update(migration_version=HORIZON_MIGRATION_VERSION,
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=weights_sha(policy), migrated_weights_sha256=weights_sha(policy),
        parent_policy_metadata=copy.deepcopy(metadata),
        parent_completed_updates=data["completed_updates"], parent_completed_episodes=data["completed_episodes"],
        parent_physical_budget=copy.deepcopy(data["physical_budget"]),
        parent_horizon_s=60., target_horizon_s=30., shared_physics_and_actions_checked=list(immutable),
        parent_timed_profile_source_sha256=parent_profile["source_sha256"],
        target_timed_profile_source_sha256=env.profile.source_sha256,
        contact_event_deduplication_changed=True,
        target_contact_event_deduplication=json.loads(env.profile.source_bytes)["foul_event_deduplication"],
        shared_reference_filter_changed=current.get("shared_limit_control") is not None,
        target_shared_reference_filter=copy.deepcopy(current.get("shared_limit_control")),
        unresolved_ordinary_contact_policy=json.loads(env.profile.source_bytes).get(
            "unresolved_ordinary_contact", "safety_abort"),
        normalized_remaining_time="same fractional field, new 30-second mapping; not exact resume",
        source_is_exact_resume=False, optimizer_restored=False, scheduler_restored=False,
        random_state_restored=False, opponent_history_restored=False, current_campaign_budget_inherits_parent=False,
        capability_certified=False)
    return _copy_weights(policy), provenance


def expand_public_input_weights(old, new):
    if set(old) != set(new):
        raise ValueError("Policy parameter keys changed beyond public-input extension")
    result = {}
    for name, target in new.items():
        source = old[name]
        if not torch.isfinite(source).all():
            raise ValueError("Nonfinite migration input")
        if name == "body.0.weight":
            if source.ndim != 2 or target.shape != (source.shape[0], source.shape[1]+6) or source.shape[1] != 175:
                raise ValueError("Exactly six inserted public columns required")
            value = torch.zeros_like(target)
            value[:, :83] = source[:, :83]
            value[:, 89:] = source[:, 83:]
            result[name] = value
        else:
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError("Unexpected non-input policy change")
            result[name] = source.clone()
    return result


def load_frozen_timed_policy(path, env):
    from .a1_complete_train import (TIMED_VERSION, TIMED_CHECKPOINT_VERSION,
                                   _validate_timed_batch_history)
    from .a1_graph_train import _source_identity
    data, identity, provenance = _read(path)
    if data.get("trainer_version") != TIMED_VERSION or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION \
            or identity.get("trainer") != TIMED_VERSION or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION \
            or identity.get("environment") != _env_identity(env) \
            or identity.get("source_sha256") != _source_identity():
        raise ValueError("Frozen timed policy requires exact new source/environment identity")
    _validate_timed_batch_history(data)
    metadata = identity["policy"]
    encoder = GraphEncoder.from_metadata(metadata["encoder"])
    expected_encoder = GraphEncoder(int(env.public_size), int(env.node_count), int(env.action_count),
        observation_version=env.graph_observation_version,
        public_observation_version=env.public_observation_version)
    if encoder != expected_encoder:
        raise ValueError("Frozen policy encoder differs from the exact timed interface")
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
            decision_dt=metadata["decision_dt"], departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Timed policy metadata mismatch")
    policy.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(policy) != data["weights_sha256"] or any(
            not torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError("Nonfinite or altered timed policy weights")
    for value in policy.parameters():
        value.requires_grad_(False)
    provenance.update(weights_sha256=weights_sha(policy), optimizer_restored=False,
        checkpoint_boundary=data["status"], capability_certified=False)
    return policy, provenance
