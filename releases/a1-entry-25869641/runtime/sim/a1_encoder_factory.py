"""Explicit graph encoder dispatch, without semantic or checkpoint migration.

Feature dimensions alone never select an encoder. New idle-recovery semantics
require their declared observation version and complete versioned metadata.
Legacy environments and metadata keep the original GraphEncoder path.
"""
from __future__ import annotations

from .a1_graph_policy import ENCODER_VERSION, RECOVERY_OBSERVATION_VERSION, GraphEncoder


IDLE_RECOVERY_OBSERVATION_VERSION = "own_graph_explicit_idle_recovery_v3"
_LEGACY_OBSERVATION_VERSIONS = (ENCODER_VERSION, RECOVERY_OBSERVATION_VERSION)


def _idle_module():
    # Import only for an explicit opt-in. Legacy encoder construction must not
    # pull the native diagnostic candidate or depend on its optional assets.
    from . import coordinated_idle_recovery_candidate as candidate
    if candidate.OBSERVATION_VERSION != IDLE_RECOVERY_OBSERVATION_VERSION:
        raise ValueError("Idle encoder dispatch and implementation versions differ")
    return candidate


def build_encoder(env, observations):
    """Build and validate the exact encoder declared by an environment.

    This selects no environment, enables no candidate by default, and performs
    no old-to-new feature reinterpretation. The v7 helper binds the eligible
    idle node from the actual graph and validates its graph-controlled slots.
    """
    version = getattr(env, "graph_observation_version", ENCODER_VERSION) or ENCODER_VERSION
    if version == IDLE_RECOVERY_OBSERVATION_VERSION:
        return _idle_module().build_encoder(env, observations)
    if version not in _LEGACY_OBSERVATION_VERSIONS:
        raise ValueError("Unsupported explicit graph observation version")
    # Keep the original construction and both-slot validation unchanged.
    action_count = int(getattr(env, "action_count", len(observations["a1"]["mask"])))
    node_count = getattr(env, "node_count", None)
    if node_count is None:
        raise ValueError("Environment must expose node_count")
    extra = {}
    public_version = getattr(env, "public_observation_version", None)
    if public_version is not None:
        extra["public_observation_version"] = public_version
    encoder = GraphEncoder(len(observations["a1"]["public"]), int(node_count), action_count,
                           observation_version=version, **extra)
    for slot in ("a1", "a2"):
        encoder.encode(observations[slot])
    return encoder


def encoder_from_metadata(metadata):
    """Reconstruct a worker/checkpoint encoder with exact metadata validation.

    Unknown versions, a v7 payload relabelled as legacy, or a legacy payload
    relabelled as v7 are rejected. This is reconstruction, not authorization
    for cross-version exact resume; callers must still compare full metadata
    and environment/source/checkpoint identities before restoring state.
    """
    if not isinstance(metadata, dict):
        raise ValueError("Explicit encoder metadata required")
    version = metadata.get("observation_version", ENCODER_VERSION)
    if version == IDLE_RECOVERY_OBSERVATION_VERSION:
        return _idle_module().IdleRecoveryGraphEncoder.from_metadata(metadata)
    if version not in _LEGACY_OBSERVATION_VERSIONS:
        raise ValueError("Unsupported explicit encoder metadata version")
    return GraphEncoder.from_metadata(metadata)
