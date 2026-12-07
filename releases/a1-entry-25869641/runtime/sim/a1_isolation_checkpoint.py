"""One pinned v22 four-update policy-only transition to isolated rounds.

The parent's full source archive, environment, policy and bytes are verified.
The changed failure semantics never inherit old optimizer, schedule, RNG,
opponent history or physical budget. New exact resumes use their own format.
"""
from __future__ import annotations

import copy
from pathlib import Path

from .a1_complete_checkpoint import _read
from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
from .a1_continuous_checkpoint import _policy
from .a1_isolation_candidate import FACTORY, IsolationCandidateEnv
from .a1_graph_train import _copy_weights, _digest, _env_identity, _source_identity, weights_sha
from .a1_stalemate_checkpoint import _relocated_environment
from .a1_timed_checkpoint import _check_archive


ROOT = Path(__file__).resolve().parents[1]
VERSION = "four_update_contact_to_isolation_weights_only_v1"
PARENT_FACTORY = "sim.a1_contact_candidate:make_graph_env"
PARENT_CHECKPOINT_SHA256 = "866aea949982f19e23dcc840e8c2abe37391b4a87fae19464e73acafbb489d10"
PARENT_SOURCE_SHA256 = "22760ebdfca4c824f3793234e26bb6346ec407365592a355cc1edf131e7c1171"
PARENT_ENVIRONMENT_SHA256 = "cc5441f1b38eeff966d976be35b4aa40994ffa4143e1bc9700a8e872490bcebb"
PARENT_POLICY_SHA256 = "7902e2ae1e97979f4bdd0c990059b6404b2dd213dcb311ff16d5e58581cdbd9e"
PARENT_WEIGHTS_SHA256 = "9c9912c4eabc0bb4759c05ab8aadd6024c06ae2e95e597b89dea08f2b113bdee"

# Set once after the independently implemented collector/worker/coordinator
# changes have been reviewed. Until then the migration fails closed. These are
# exact old/new hashes, not a filename-only compatibility exception.
MIGRATION_REVIEW_COMPLETE = True
REVIEWED_SOURCE_CHANGES = {
    "sim/a1_complete_train.py": (
        "b0bac4c3de01c30b6b6ba88d943891e0342494851ec6eb548f16788ed8895a86",
        "70b42b6241db5839eedc25dfe27d95d3fc22c2b559083e5a5acfa300d42657ce"),
    "sim/a1_graph_train.py": (
        "ce5e67495b9089c69a30437939cb52f8ee782be57df401bc2346112b58993bdb",
        "b872ec62c3be927295d9794b199e4cd92ec73e852ee2f7e88fd2c7dd56900906"),
    "sim/a1_parallel_rollout.py": (
        "69a10ebfc0511908c50e6baedd068a06c1e873cd1057523c6c5e2b2bd4098a0d",
        "0c9d99e93de76cc6ef0fff308d91cca5da1333918b0d41f291fb16553e94c18c"),
    "sim/a1_safe_prefix.py": (
        "d0ef5aebff66c221991ecf86ffaa1ba8532e76f133bece04b4d89016ea0cfb68",
        "e83616dc3e289449a6adc42e56545521a7687e2f485e153c5b68d4b0516f825d"),
}
ADDED_SOURCES = frozenset(("sim/a1_isolation_candidate.py", "sim/a1_isolation_checkpoint.py",
    "sim/round_isolation.py", "config/round_isolation_candidate_v1.json"))
ADDED_FIXED_SHA256 = {
    "sim/a1_isolation_candidate.py": "29a4de3ef44c249a4cea37629401d1ed2378f89aa1b867cc2279b34d95190530",
    "sim/round_isolation.py": "629a2d0e2afd7f3ad085c1dda65b176e9d258f0a9d58ba5a3c1cb00c751cbee3",
    "config/round_isolation_candidate_v1.json": "97e52630263816510cf34d86231325a004f1bf6c6d97397ff539b04b48b30204",
}


def _source_transition(previous, current):
    if not isinstance(previous, dict) or _digest(previous) != PARENT_SOURCE_SHA256:
        raise ValueError("Only the pinned complete v22 parent source may migrate")
    if MIGRATION_REVIEW_COMPLETE is not True or not REVIEWED_SOURCE_CHANGES:
        raise ValueError("Isolation migration source review is not frozen")
    changes = []
    for path, before in previous.items():
        after = current.get(path)
        if after == before:
            continue
        if REVIEWED_SOURCE_CHANGES.get(path) != (before, after):
            raise ValueError("Unreviewed isolation source change: " + path)
        changes.append(dict(path=path, previous_sha256=before, current_sha256=after))
    if {item["path"] for item in changes} != set(REVIEWED_SOURCE_CHANGES):
        raise ValueError("Every reviewed isolation revision must be active")
    if set(current) - set(previous) != ADDED_SOURCES:
        raise ValueError("Isolation migration has undeclared added source/config files")
    if any(current.get(path) != digest for path, digest in ADDED_FIXED_SHA256.items()):
        raise ValueError("Reviewed new isolation factory/guard/profile bytes differ")
    return changes


def _environment_transition(previous, current, previous_source, current_source, env):
    if not isinstance(previous, dict) or _digest(previous) != PARENT_ENVIRONMENT_SHA256:
        raise ValueError("Exact verified v22 environment required")
    if current.get("factory") != FACTORY or not isinstance(env, IsolationCandidateEnv):
        raise ValueError("Explicit isolated-round target factory required")
    old_guard = previous.get("sword_arm_safety_policy")
    new_guard = current.get("round_isolation_policy")
    if (not isinstance(old_guard, dict) or old_guard.get("version") != "sword_contact_depth_safety_cutoff_candidate_v2"
            or not isinstance(new_guard, dict) or new_guard != env.guard.identity()
            or new_guard != current.get("sword_arm_safety_policy")
            or new_guard.get("model_sha256") != old_guard.get("model_sha256")):
        raise ValueError("Only the installed source-bound isolation guard may replace the v22 guard")
    marker = current.get("fault_isolation_candidate")
    if (not isinstance(marker, dict) or marker.get("policy_identity") != new_guard
            or marker.get("operational_limits") != env.isolation_limits
            or marker.get("predecessor_factory") != PARENT_FACTORY
            or marker.get("predecessor_exact_resume") is not False
            or marker.get("physical_control_score_actions_and_clock_unchanged") is not True):
        raise ValueError("Explicit target isolation transition provenance required")
    normalized = copy.deepcopy(current)
    normalized.pop("round_isolation_policy")
    normalized.pop("fault_isolation_candidate")
    normalized["factory"] = PARENT_FACTORY
    normalized["sword_arm_safety_policy"] = copy.deepcopy(old_guard)
    # This is a comparison-only reconstruction of the pinned old identity,
    # never an active admission claim for the old guard or old checkpoint.
    normalized["contact_continuous_candidate"] = copy.deepcopy(previous["contact_continuous_candidate"])
    old_proof = previous["continuous_candidate"]["historical_topology_binding"]
    new_proof = normalized["continuous_candidate"]["historical_topology_binding"]
    if ({k:v for k,v in old_proof.items() if k != "identity_sha256"}
            != {k:v for k,v in new_proof.items() if k != "identity_sha256"}
            or new_proof.get("identity_sha256") != _digest(env.legacy_opportunity_identity)):
        raise ValueError("Isolation may not change historical reference topology or model")
    relocated_digest = dict(previous=old_proof["identity_sha256"], current=new_proof["identity_sha256"],
        scope="unchanged source-bound historical reference snapshot only")
    new_proof["identity_sha256"] = old_proof["identity_sha256"]
    paths = _relocated_environment(previous, normalized, previous_source, current_source, ROOT)
    return dict(source_path_relocations=paths, historical_topology_digest=relocated_digest,
        guard_before=copy.deepcopy(old_guard), guard_after=copy.deepcopy(new_guard))


def initialize_from_verified_contact_parent(path, env):
    data, identity, provenance = _read(path)
    if (provenance.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or data.get("status") != "complete_update_boundary"
            or data.get("completed_updates") != 4 or data.get("completed_episodes") != 8
            or data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != PARENT_FACTORY
            or _digest(identity.get("policy")) != PARENT_POLICY_SHA256
            or data.get("weights_sha256") != PARENT_WEIGHTS_SHA256):
        raise ValueError("Only the pinned complete four-update v22 checkpoint may initialize isolation")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    previous, current = identity.get("source_sha256"), _source_identity()
    changes = _source_transition(previous, current)
    target = _env_identity(env)
    transition = _environment_transition(identity.get("environment"), target, previous, current, env)
    policy = _policy(data, identity, env)
    provenance.update(migration_version=VERSION, parent_policy_metadata=copy.deepcopy(policy.metadata()),
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=data["weights_sha256"], migrated_weights_sha256=weights_sha(policy),
        parent_source_identity_sha256=_digest(previous), target_source_identity_sha256=_digest(current),
        reviewed_existing_source_changes=changes, newly_added_sources=sorted(ADDED_SOURCES),
        environment_transition=transition, parent_environment=copy.deepcopy(identity["environment"]),
        target_environment=target, parent_completed_updates=4, parent_completed_episodes=8,
        parent_physical_budget=copy.deepcopy(data["physical_budget"]), source_is_exact_resume=False,
        optimizer_restored=False, scheduler_restored=False, random_state_restored=False,
        opponent_history_restored=False, current_campaign_budget_inherits_parent=False,
        encoder_columns_unchanged=True, capability_certified=False,
        continuous_A2_trainer_admitted=False,
        truncation_selection_bias_and_early_stop_exploitation_resolved=False)
    return _copy_weights(policy), provenance


def load_frozen_policy(path, env):
    from .a1_complete_train import ISOLATION_CHECKPOINT_VERSION
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("execution_purpose") != "bounded_isolation_candidate"
            or identity.get("environment") != _env_identity(env)
            or identity.get("source_sha256") != _source_identity()):
        raise ValueError("Frozen isolation policy requires the exact new source/environment/checkpoint format")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    policy = _policy(data, identity, env)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    provenance.update(loader_version=VERSION, weights_sha256=weights_sha(policy),
        optimizer_restored=False, exact_environment_checked=True,
        completed_updates=data["completed_updates"], completed_episodes=data["completed_episodes"],
        isolation_state=copy.deepcopy(data["isolation_state"]), capability_certified=False,
        continuous_A2_trainer_admitted=False)
    return policy, provenance
