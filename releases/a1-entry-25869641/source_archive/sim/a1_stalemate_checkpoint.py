"""Policy-only start of a new course in the exact verified idle environment.

Adding a course is not an exact continuation of the old optimization run.
The old source archive and every old source file must still match, and the
environment/encoder must be identical; only newly added modules are allowed.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch

from .a1_complete_checkpoint import _read
from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
from .a1_encoder_factory import build_encoder, encoder_from_metadata
from .a1_graph_policy import GraphPolicy
from .a1_graph_train import _copy_weights, _digest, _env_identity, _source_identity, weights_sha
from .a1_idle_recovery_training import FACTORY
from .a1_timed_checkpoint import _check_archive


VERSION = "same_idle_environment_new_course_weights_only_v1"


def _relocated_environment(previous, current, previous_source, current_source, source_root):
    """Permit only four source-owned file locations to move, never their bytes."""
    normalized = copy.deepcopy(previous)
    relocations = []
    paths = (
        (("active_physical_policy_binding", "files", "events_path", "path"),
         "config/shared_tick_mechanical_candidate_v1.json"),
        (("active_physical_policy_binding", "files", "manifold_path", "path"),
         "config/contact_manifold_candidate_v1.json"),
        (("active_physical_policy_binding", "files", "validity_path", "path"),
         "config/sampled_weapon_validity_candidate_v2.json"),
        (("training_environment_parameters", "shared_handoff_profile"),
         "config/shared_limit_handoff_candidate_v3.json"),
    )
    for keys, relative in paths:
        old_container, new_container = normalized, current
        for key in keys[:-1]:
            old_container = old_container.get(key, {})
            new_container = new_container.get(key, {})
        old, new = old_container.get(keys[-1]), new_container.get(keys[-1])
        if old == new:
            continue
        expected = previous_source.get(relative)
        target = Path(source_root)/relative
        if (not isinstance(old, str) or not isinstance(new, str)
                or not Path(old).is_absolute()
                or tuple(Path(old).parts[-2:]) != tuple(Path(relative).parts)
                or new != str(target)
                or not expected or current_source.get(relative) != expected
                or target.is_symlink() or not target.is_file()
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected):
            raise ValueError("Unverified environment source-file relocation: " + relative)
        old_container[keys[-1]] = new
        relocations.append(dict(field=".".join(keys), previous=old, current=new,
                                relative_source=relative, sha256=expected))
    if normalized != current:
        raise ValueError("Policy-only course start requires the exact verified idle environment")
    return relocations


def initialize_from_verified_idle_parent(path, env):
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY):
        raise ValueError("Policy-only course start requires the exact verified idle environment")
    _validate_timed_batch_history(data)
    _check_archive(path, identity)
    previous_source, current_source = identity.get("source_sha256"), _source_identity()
    if not isinstance(previous_source, dict) or not previous_source:
        raise ValueError("Parent source manifest is required")
    changed = [name for name, digest in previous_source.items() if current_source.get(name) != digest]
    if changed:
        raise ValueError("Policy-only course start cannot change existing sources: " + repr(changed))
    relocations = _relocated_environment(identity.get("environment", {}), _env_identity(env),
        previous_source, current_source, Path(__file__).resolve().parents[1])
    metadata = identity.get("policy")
    if not isinstance(metadata, dict):
        raise ValueError("Parent policy metadata required")
    encoder = encoder_from_metadata(metadata["encoder"])
    current_encoder = build_encoder(env, {slot: env.observe(slot) for slot in env.graph_slots})
    if encoder.metadata() != current_encoder.metadata():
        raise ValueError("Policy-only course start cannot reinterpret encoder columns")
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
            decision_dt=metadata["decision_dt"],
            departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Parent policy implementation metadata differs")
    policy.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(policy) != data.get("weights_sha256") or any(
            not torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("Parent policy contains changed or nonfinite weights")
    provenance.update(migration_version=VERSION, parent_policy_metadata=copy.deepcopy(metadata),
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=data["weights_sha256"], migrated_weights_sha256=weights_sha(policy),
        parent_source_identity_sha256=_digest(previous_source),
        target_source_identity_sha256=_digest(current_source),
        newly_added_sources=sorted(set(current_source)-set(previous_source)),
        verified_source_path_relocations=relocations,
        parent_completed_updates=data["completed_updates"],
        parent_completed_episodes=data["completed_episodes"],
        parent_physical_budget=copy.deepcopy(data["physical_budget"]),
        environment_and_encoder_unchanged=True, source_is_exact_resume=False,
        optimizer_restored=False, scheduler_restored=False,
        random_state_restored=False, opponent_history_restored=False,
        current_campaign_budget_inherits_parent=False, capability_certified=False)
    return _copy_weights(policy), provenance
