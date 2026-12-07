"""Strict frozen-policy loader for the new paired formal coordinator only.

This is not a training resume, migration or capability evaluator.  It preserves
the old evaluator's version boundary and requires the current execution source,
environment and policy contract to match the saved formal checkpoint.  A future
evaluation runner must separately handle common-preparation match/native clocks,
full-window parry diagnostics and video recording.
"""
from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path

import torch

from .a1_formal_train import CHECKPOINT_VERSION, VERSION as TRAINER_VERSION
from .a1_graph_policy import ENCODER_VERSION, GraphEncoder, GraphPolicy
from .a1_graph_train import _digest, _env_identity, _source_identity, weights_sha
from .a1_parallel_rollout import PARALLEL_VERSION, RNG_VERSION
from .a1_reward_contract import CONTRACT_VERSION, INTERACTION_CONTRACT_VERSION, SUPPORTED_CONTRACT_VERSIONS


LOADER_VERSION = "a1_formal_frozen_policy_loader_v1"
_BOUNDARIES = frozenset(("complete_update_boundary", "operational_interruption_boundary"))


def load_frozen_formal_policy(path, env, *, expected_source_identity=None,
                              expected_policy_metadata=None):
    """Return a frozen CPU ``(policy, provenance)`` or raise ``ValueError``.

    Optional expected identities add caller assertions; they never override
    the current source/environment equality checks.  Input bytes are read once
    and deserialized with weights_only, so the returned checksum identifies the
    exact bytes that supplied the policy.  Optimizer/opponent-pool states are
    not restored or used for inference, and global torch RNG is preserved.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    try:
        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Unreadable weights-only formal checkpoint") from exc
    if not isinstance(data, dict) or data.get("checkpoint_version") != CHECKPOINT_VERSION or \
            data.get("trainer_version") != TRAINER_VERSION:
        raise ValueError("Only the new paired formal coordinator checkpoint is supported")
    if data.get("status") not in _BOUNDARIES:
        raise ValueError("Frozen evaluation requires a valid complete-update boundary")
    updates, episodes = data.get("completed_updates"), data.get("completed_episodes")
    if type(updates) is not int or updates < 0 or type(episodes) is not int or episodes != 2 * updates:
        raise ValueError("Checkpoint is not a complete paired-update boundary")
    identity = data.get("compatibility")
    if not isinstance(identity, dict) or data.get("compatibility_sha256") != _digest(identity):
        raise ValueError("Formal compatibility checksum mismatch")
    current_environment = _env_identity(env)
    reward_version = current_environment.get("reward_contract", CONTRACT_VERSION)
    if not isinstance(reward_version, str) or reward_version not in SUPPORTED_CONTRACT_VERSIONS:
        raise ValueError("Current environment reward contract is unsupported")
    if reward_version == INTERACTION_CONTRACT_VERSION and (
            identity.get("env_factory") != "sim.interaction_training:make_graph_env" or
            not current_environment.get("interaction_profile") or
            identity.get("interaction_profile") != current_environment["interaction_profile"]):
        raise ValueError("Research checkpoint needs the exact selected shared-interaction profile")
    if identity.get("trainer") != TRAINER_VERSION or identity.get("checkpoint") != CHECKPOINT_VERSION or \
            identity.get("reward_contract") != reward_version or identity.get("parallel_version") != PARALLEL_VERSION or \
            identity.get("rng_version") != RNG_VERSION:
        raise ValueError("Formal trainer/reward/parallel contract mismatch")
    current_source = _source_identity()
    if expected_source_identity is not None and expected_source_identity != current_source:
        raise ValueError("Caller source assertion differs from the current execution source")
    if identity.get("source_sha256") != current_source:
        raise ValueError("Frozen evaluation source differs from formal training source")
    if identity.get("environment") != current_environment:
        raise ValueError("Frozen evaluation environment differs from formal training environment")
    metadata = identity.get("policy")
    if not isinstance(metadata, dict) or \
            (expected_policy_metadata is not None and expected_policy_metadata != metadata):
        raise ValueError("Formal policy metadata mismatch")

    try:
        # The current environment, not a checkpoint assertion, supplies the
        # public/graph/action dimensions.  Fork RNG avoids consuming eval seeds.
        encoder = GraphEncoder.from_metadata(metadata["encoder"])
        current_encoder = GraphEncoder(int(env.public_size), int(env.node_count), int(env.action_count),
            observation_version=getattr(env, "graph_observation_version", ENCODER_VERSION) or ENCODER_VERSION)
        if encoder.metadata() != current_encoder.metadata():
            raise ValueError("Current graph observation contract differs from the frozen encoder")
        with torch.random.fork_rng(devices=[]):
            policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
                                 decision_dt=float(env.decision_dt),
                                 departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
        if policy.metadata() != metadata:
            raise ValueError("Current graph encoding/architecture differs from the frozen policy")
        state = data.get("policy_state")
        if not isinstance(state, dict) or any(not isinstance(t, torch.Tensor) or
                not torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Policy weights must be finite tensors")
        policy.load_state_dict(state, strict=True)
        actual_hash = weights_sha(policy)
        if actual_hash != data.get("weights_sha256"):
            raise ValueError("Formal checkpoint policy-weight checksum mismatch")
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("Malformed or incompatible formal policy state") from exc
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy, dict(loader_version=LOADER_VERSION, checkpoint_path=str(path),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(), weights_sha256=actual_hash,
        completed_updates=updates, completed_episodes=episodes,
        untrained_initial_policy=updates == 0, compatibility=copy.deepcopy(identity),
        checkpoint_boundary=data["status"], recorded_runtime=copy.deepcopy(identity.get("runtime")),
        optimizer_restored=False, capability_evaluation_performed=False,
        scope="frozen loading only; match/native clocks and full-window evaluation require a separate runner")
