"""Frozen complete-A1 loading and explicit policy-only parent migration.

Loading a parent is not exact resume: only verified finite weights are copied.
Old optimizer, history, schedules, RNG and budget never enter the new campaign;
the inherited cost is retained as separate provenance. Shared environment and
policy interfaces must still match. No function here submits or runs training.
"""
from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path

import torch

from .a1_graph_policy import ENCODER_VERSION, GraphEncoder, GraphPolicy
from .a1_graph_train import _copy_weights, _digest, _env_identity, _source_identity, weights_sha
from .a1_parallel_rollout import PARALLEL_VERSION, RNG_VERSION
from .a1_reward_contract import INTERACTION_CONTRACT_VERSION


LOADER_VERSION = "a1_complete_frozen_loader_v1"
MIGRATION_VERSION = "a1_complete_explicit_parent_policy_only_v1"
BOUNDARIES = {"complete_update_boundary", "operational_interruption_boundary"}


def _read(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    try:
        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Unreadable weights-only A1 checkpoint") from exc
    if not isinstance(data, dict) or data.get("status") not in BOUNDARIES:
        raise ValueError("A complete valid optimizer boundary is required")
    identity = data.get("compatibility")
    if not isinstance(identity, dict) or data.get("compatibility_sha256") != _digest(identity):
        raise ValueError("Checkpoint compatibility checksum mismatch")
    return data, identity, dict(checkpoint_path=str(path),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest())


def _counts(data, batch_size):
    updates, episodes = data.get("completed_updates"), data.get("completed_episodes")
    if type(updates) is not int or updates < 0 or type(episodes) is not int or episodes != updates * batch_size:
        raise ValueError("Checkpoint is not a complete declared batch boundary")


def _policy(data, identity, env, expected_policy_metadata=None):
    current = _env_identity(env)
    if identity.get("environment") != current:
        raise ValueError("Shared physical/observation environment differs from checkpoint")
    if identity.get("reward_contract") != INTERACTION_CONTRACT_VERSION or \
            current.get("reward_contract") != INTERACTION_CONTRACT_VERSION:
        raise ValueError("The unchanged shared interaction reward contract is required")
    metadata = identity.get("policy")
    if not isinstance(metadata, dict) or (expected_policy_metadata is not None and
                                         metadata != expected_policy_metadata):
        raise ValueError("Checkpoint policy metadata mismatch")
    try:
        current_encoder = GraphEncoder(int(env.public_size), int(env.node_count), int(env.action_count),
            observation_version=getattr(env, "graph_observation_version", ENCODER_VERSION) or ENCODER_VERSION)
        encoder = GraphEncoder.from_metadata(metadata["encoder"])
        if encoder.metadata() != current_encoder.metadata():
            raise ValueError("Current graph interfaces differ from the checkpoint")
        with torch.random.fork_rng(devices=[]):
            policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
                decision_dt=float(env.decision_dt), departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
        if policy.metadata() != metadata:
            raise ValueError("Current policy implementation metadata differs")
        weights = data.get("policy_state")
        if not isinstance(weights, dict) or not weights or any(not isinstance(t, torch.Tensor)
                or not torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Finite policy tensor weights are required")
        policy.load_state_dict(weights, strict=True)
        if weights_sha(policy) != data.get("weights_sha256"):
            raise ValueError("Checkpoint policy weights checksum mismatch")
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("Malformed or incompatible policy") from exc
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def load_frozen_complete_policy(path, env, *, expected_source_identity=None,
                                expected_policy_metadata=None):
    from .a1_complete_train import CHECKPOINT_VERSION, VERSION
    data, identity, provenance = _read(path)
    if data.get("checkpoint_version") != CHECKPOINT_VERSION or data.get("trainer_version") != VERSION \
            or identity.get("trainer") != VERSION or identity.get("checkpoint") != CHECKPOINT_VERSION:
        raise ValueError("Only the complete-A1 coordinator checkpoint is supported")
    _counts(data, 8)
    if identity.get("schedule", {}).get("episodes_per_update") != 8 or \
            identity.get("parallel_version") != PARALLEL_VERSION or identity.get("rng_version") != RNG_VERSION:
        raise ValueError("Complete-A1 batch or parallel contract mismatch")
    current_source = _source_identity()
    if expected_source_identity is not None and expected_source_identity != current_source:
        raise ValueError("Caller source assertion differs from current code")
    if identity.get("source_sha256") != current_source:
        raise ValueError("Frozen complete-A1 evaluation source differs from training")
    policy = _policy(data, identity, env, expected_policy_metadata)
    provenance.update(loader_version=LOADER_VERSION, weights_sha256=weights_sha(policy),
        completed_updates=data["completed_updates"], completed_episodes=data["completed_episodes"],
        compatibility=copy.deepcopy(identity), checkpoint_boundary=data["status"],
        optimizer_restored=False, evaluation_performed=False, capability_certified=False)
    return policy, provenance


def initialize_policy_from_parent(path, env):
    """Verify the known parent format; return weights plus explicit provenance."""
    from .a1_formal_train import CHECKPOINT_VERSION, VERSION
    data, identity, file_identity = _read(path)
    if data.get("checkpoint_version") != CHECKPOINT_VERSION or data.get("trainer_version") != VERSION \
            or identity.get("trainer") != VERSION or identity.get("checkpoint") != CHECKPOINT_VERSION:
        raise ValueError("Policy migration requires the known parent formal format")
    _counts(data, 2)
    policy = _policy(data, identity, env)
    cost = data.get("physical_budget")
    required_costs = ("measured_physical_seconds", "charged_budget_seconds", "completed_learning_physical_seconds")
    if not isinstance(cost, dict) or any(type(cost.get(k)) not in (int, float)
            or not torch.isfinite(torch.tensor(cost[k], dtype=torch.float64)) or cost[k] < 0 for k in required_costs):
        raise ValueError("Explicit finite parent training cost is required")
    provenance = dict(file_identity, migration_version=MIGRATION_VERSION,
        weights_sha256=weights_sha(policy), parent_compatibility_sha256=data["compatibility_sha256"],
        parent_policy_metadata=copy.deepcopy(policy.metadata()),
        parent_completed_updates=data["completed_updates"], parent_completed_episodes=data["completed_episodes"],
        parent_physical_budget=copy.deepcopy(cost), shared_environment_unchanged=True,
        source_is_exact_resume=False, optimizer_restored=False, scheduler_restored=False,
        opponent_history_restored=False, random_state_restored=False, capability_certified=False)
    return _copy_weights(policy), provenance
