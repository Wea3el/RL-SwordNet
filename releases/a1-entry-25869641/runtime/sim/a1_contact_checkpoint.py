"""One reviewed weights-only transition to the arm-and-handle candidate.

The parent is a pinned, complete three-update local boundary, never the later
failed run.  Optimizer/RNG/history/budget are not carried across the rule change.
Exact resume and frozen loading require the complete new identity instead.
"""
from __future__ import annotations

import copy
from pathlib import Path

from .a1_complete_checkpoint import _read
from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
from .a1_continuous_checkpoint import _policy
from .a1_contact_candidate import FACTORY, GUARD_VERSION, ContactCandidateEnv
from .a1_graph_train import _copy_weights, _digest, _env_identity, _source_identity, weights_sha
from .a1_stalemate_checkpoint import _relocated_environment
from .a1_timed_checkpoint import _check_archive
from .sword_arm_safety_cutoff import _SPEC, _SOURCES, load_sword_contact_profile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "three_update_continuous_to_contact_weights_only_v1"
PARENT_FACTORY = "sim.a1_continuous_candidate:make_graph_env"
PARENT_CHECKPOINT_SHA256 = "6f50a49b5f889cfdaf68e00ecfb0905b5e175eae47acd5d237ac57e55dc5a2bd"
PARENT_SOURCE_SHA256 = "d373174cced72bc789e78b89d6efea98d2dc57102207327b3eb7fa4699a9e32f"
PARENT_ENVIRONMENT_SHA256 = "52488d0f0673466406dca3b9bdd3dc4785a0bdc5b73d0bffdba200ba0e105be1"
REVIEWED_SOURCE_CHANGES = {
    "sim/a1_complete_train.py": (
        "f68af313dd6e885b5e6f4b39360e702ba40117c15aed13ca996f639cc3dcd009",
        "b0bac4c3de01c30b6b6ba88d943891e0342494851ec6eb548f16788ed8895a86"),
    "sim/sword_arm_safety_cutoff.py": (
        "fe5b51ce4a53fdab0d92ab4cfaca8c88e2b8123bbe8e8ec1f8baf0e792d960a3",
        "9dc91cbe35f2e6b0a77708e93aa1fe35eb81f964e03a684f2c470e8d165fb644"),
    "sim/a1_safe_prefix.py": (
        "be1795783058ba0d588a6c318c94203853290ac617920d99a0e08dbe17f50103",
        "d0ef5aebff66c221991ecf86ffaa1ba8532e76f133bece04b4d89016ea0cfb68"),
}
ADDED_SOURCES = frozenset(("sim/a1_contact_candidate.py", "sim/a1_contact_checkpoint.py",
                         "config/sword_contact_safety_cutoff_candidate_v2.json"))
PROFILE_SHA256 = "2097aed1b9e6b481c659e0adc23d0d3e5f1867913eba5ffb5f7f35adf8422bd3"


def _source_transition(previous, current):
    if not isinstance(previous, dict) or _digest(previous) != PARENT_SOURCE_SHA256:
        raise ValueError("Only the exact verified three-update predecessor source may migrate")
    changes = []
    for path, before in previous.items():
        after = current.get(path)
        if after == before:
            continue
        if REVIEWED_SOURCE_CHANGES.get(path) != (before, after):
            raise ValueError("Unreviewed predecessor source change: " + path)
        changes.append(dict(path=path, previous_sha256=before, current_sha256=after))
    if {item["path"] for item in changes} != set(REVIEWED_SOURCE_CHANGES):
        raise ValueError("Both reviewed contact/trainer revisions must be active")
    if set(current) - set(previous) != ADDED_SOURCES:
        raise ValueError("Contact migration requires exactly its declared new source/config files")
    if current.get("config/sword_contact_safety_cutoff_candidate_v2.json") != PROFILE_SHA256:
        raise ValueError("Contact candidate profile bytes differ from the reviewed scope")
    return changes


def _environment_transition(previous, current, previous_source, current_source, env):
    """Compare every inherited value; only the explicit guard/factory may differ."""
    if not isinstance(previous, dict) or _digest(previous) != PARENT_ENVIRONMENT_SHA256:
        raise ValueError("Exact verified predecessor environment required")
    if current.get("factory") != FACTORY or not isinstance(env, ContactCandidateEnv):
        raise ValueError("Explicit arm-and-handle target factory required")
    profile = load_sword_contact_profile().identity()
    if profile["sha256"] != PROFILE_SHA256:
        raise ValueError("Reviewed contact profile bytes are required")
    old_guard, new_guard = previous.get("sword_arm_safety_policy"), current.get("sword_arm_safety_policy")
    if (not isinstance(old_guard, dict) or old_guard.get("version") != "sword_arm_depth_safety_cutoff_candidate_v1"
            or old_guard.get("specification") != _SPEC
            or old_guard.get("implementation_sha256") != {key: previous_source.get(key) for key in _SOURCES}
            or not isinstance(new_guard, dict) or new_guard != env.guard.identity()
            or new_guard.get("version") != GUARD_VERSION or new_guard.get("profile") != profile
            or new_guard.get("model_sha256") != old_guard.get("model_sha256")):
        raise ValueError("Only the declared source-bound contact guard transition is permitted")
    marker = current.get("contact_continuous_candidate")
    if (not isinstance(marker, dict) or marker.get("predecessor_factory") != PARENT_FACTORY
            or marker.get("predecessor_exact_resume") is not False
            or marker.get("physical_control_score_actions_and_clock_unchanged") is not True):
        raise ValueError("Explicit target transition provenance required")
    normalized = copy.deepcopy(current)
    normalized.pop("contact_continuous_candidate")
    normalized["factory"] = PARENT_FACTORY
    normalized["sword_arm_safety_policy"] = copy.deepcopy(old_guard)
    # The historical reference snapshot is generated by unchanged, pinned old
    # code. Its path-dependent digest may move with the four source-owned paths.
    # Model/catalog/all non-digest proof fields must still be identical.
    old_proof = previous["continuous_candidate"]["historical_topology_binding"]
    new_proof = normalized["continuous_candidate"]["historical_topology_binding"]
    if ({k:v for k,v in old_proof.items() if k != "identity_sha256"}
            != {k:v for k,v in new_proof.items() if k != "identity_sha256"}
            or new_proof.get("identity_sha256") != _digest(env.legacy_opportunity_identity)):
        raise ValueError("Historical reference topology/model proof changed")
    topology_digest_relocation = dict(previous=old_proof["identity_sha256"], current=new_proof["identity_sha256"],
        scope="unchanged source-bound historical reference snapshot; no old dynamic evidence inherited")
    new_proof["identity_sha256"] = old_proof["identity_sha256"]
    relocations = _relocated_environment(previous, normalized, previous_source, current_source, ROOT)
    return dict(source_path_relocations=relocations, historical_topology_digest=topology_digest_relocation,
                guard_before=copy.deepcopy(old_guard), guard_after=copy.deepcopy(new_guard))


def initialize_from_verified_continuous_parent(path, env):
    data, identity, provenance = _read(path)
    if (provenance.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or data.get("status") != "complete_update_boundary"
            or data.get("completed_updates") != 3 or data.get("completed_episodes") != 6
            or data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != PARENT_FACTORY):
        raise ValueError("Only the exact complete three-update local checkpoint may initialize this candidate")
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
        target_environment=target, parent_completed_updates=3, parent_completed_episodes=6,
        parent_physical_budget=copy.deepcopy(data["physical_budget"]), source_is_exact_resume=False,
        optimizer_restored=False, scheduler_restored=False, random_state_restored=False,
        opponent_history_restored=False, current_campaign_budget_inherits_parent=False,
        encoder_columns_unchanged=True, capability_certified=False)
    return _copy_weights(policy), provenance


def load_frozen_policy(path, env):
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("execution_purpose") != "bounded_continuous_candidate"
            or identity.get("environment") != _env_identity(env)
            or identity.get("source_sha256") != _source_identity()):
        raise ValueError("Frozen contact policy requires the exact new source/environment")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    policy = _policy(data, identity, env)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    provenance.update(loader_version=VERSION, weights_sha256=weights_sha(policy),
        optimizer_restored=False, exact_environment_checked=True, capability_certified=False)
    return policy, provenance
