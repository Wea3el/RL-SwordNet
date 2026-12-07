"""Pinned isolation parent -> new-course weights only, never exact resume.

Only the four declared additions may differ from the archived source. The
environment and encoder remain identical apart from proven source-owned path
relocation. No optimizer, random stream, opponent pool, or budget is returned.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
VERSION = "isolation_348_to_entry_timing_weights_only_v1"
PARENT_CHECKPOINT_SHA256 = "32d39397c6a2b8fd828cc2d38973997b3b222cebffca992ceebb36701952175a"
PARENT_SOURCE_SHA256 = "3a4f46cadc9d4c96bfc166b0882f073dcf3b9877935cff50d71b17471dfa72c5"
PARENT_WEIGHTS_SHA256 = "4daa673a00ccd4dfa96258cae5807f2d99b6e248f162406df178decb616c2ced"
ADDED_SOURCES = frozenset((
    "sim/a1_entry_timing.py", "sim/a1_entry_parent.py", "sim/a1_entry_run.py",
    "config/a1_entry_timing_v1.json",
))
PATHS = (
    (("active_physical_policy_binding", "files", "events_path", "path"),
     "config/shared_tick_mechanical_candidate_v1.json"),
    (("active_physical_policy_binding", "files", "manifold_path", "path"),
     "config/contact_manifold_candidate_v1.json"),
    (("active_physical_policy_binding", "files", "validity_path", "path"),
     "config/sampled_weapon_validity_candidate_v2.json"),
    (("training_environment_parameters", "shared_handoff_profile"),
     "config/shared_limit_handoff_candidate_v3.json"),
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _safe_name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("Unsafe source-relative path")
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or any(part in (".", "..") for part in path.parts):
        raise ValueError("Unsafe source-relative path: " + name)
    return name


def _regular(root, name):
    _safe_name(name)
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Source archive must be a regular directory")
    cursor = root
    for part in PurePosixPath(name).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("Symlink is not an admitted source file: " + name)
    if not cursor.is_file():
        raise ValueError("Missing regular source file: " + name)
    return cursor


def _source_manifest(repo):
    """Same closure as the unchanged trainer, additionally rejecting links."""
    repo = Path(repo)
    paths = set((repo / "sim").glob("**/*.py"))
    paths.update((repo / "plan1_skills").glob("**/*.py"))
    paths.update(repo / "motion_skills/plan1" / name
                 for name in ("manifest.json", "SOURCES.md", "README.md"))
    paths.update((repo / "config").glob("**/*.json"))
    paths.update((repo / "assets/a1_pose_bank_v1").glob("**/*"))
    paths.update(repo.glob("requirements*.txt"))
    return {path.relative_to(repo).as_posix(): _sha(_regular(repo, path.relative_to(repo).as_posix()))
            for path in sorted(paths) if path.is_file() or path.is_symlink()}


def _validate_map(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Complete nonempty source manifest required")
    for name, digest in value.items():
        _safe_name(name)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid source SHA256: " + name)


def _verify_source_transition(previous, current):
    _validate_map(previous)
    _validate_map(current)
    if _digest(previous) != PARENT_SOURCE_SHA256:
        raise ValueError("Only the pinned 348-update isolation source may initialize this candidate")
    changed = sorted(name for name, digest in previous.items() if current.get(name) != digest)
    if changed:
        raise ValueError("Existing parent source changed or missing: " + repr(changed))
    added = set(current) - set(previous)
    if added != ADDED_SOURCES:
        raise ValueError("Candidate source additions differ from the four-file whitelist: " + repr(sorted(added)))
    return sorted(added)


def _verify_parent_archive(path, source):
    """Check manifest, every archived byte, links, and undeclared extra files."""
    _validate_map(source)
    root = Path(path).parent / "source_archive"
    manifest_path = _regular(root, "manifest.json")
    if json.loads(manifest_path.read_text()) != source:
        raise ValueError("Parent archive manifest differs from checkpoint source")
    expected = set(source) | {"manifest.json"}
    observed = set()
    for file in root.rglob("*"):
        if file.is_symlink():
            raise ValueError("Parent archive contains a symlink")
        if file.is_file():
            observed.add(file.relative_to(root).as_posix())
    if observed != expected:
        raise ValueError("Parent archive file inventory differs from its exact manifest")
    for name, digest in source.items():
        if _sha(_regular(root, name)) != digest:
            raise ValueError("Parent archive source bytes changed: " + name)


def _get(value, keys):
    for key in keys:
        value = value[key]
    return value


def _verify_environment(previous, current, historical, previous_source, current_source,
                        repo, *, _relocate=None):
    """Reuse the reviewed four-path + historical-snapshot proof, not a waiver."""
    if _relocate is None:
        from .a1_stalemate_checkpoint import _relocated_environment as _relocate
    old_proof = previous["continuous_candidate"]["historical_topology_binding"]
    new_proof = current["continuous_candidate"]["historical_topology_binding"]
    if _digest(historical) != new_proof["identity_sha256"]:
        raise ValueError("Current historical topology digest is not its actual snapshot")
    if ({key: value for key, value in old_proof.items() if key != "identity_sha256"}
            != {key: value for key, value in new_proof.items() if key != "identity_sha256"}):
        raise ValueError("Historical topology proof changed beyond its path-dependent digest")
    allowed = {_get(current, keys): _get(previous, keys) for keys, _ in PATHS}
    historical_relocations = []

    def reconstruct(value, keys=()):
        if isinstance(value, dict):
            return {key: reconstruct(item, keys + (key,)) for key, item in value.items()}
        if isinstance(value, list):
            return [reconstruct(item, keys + (index,)) for index, item in enumerate(value)]
        if isinstance(value, str) and value in allowed and allowed[value] != value:
            historical_relocations.append(dict(keys=list(keys), current=value, previous=allowed[value]))
            return allowed[value]
        return copy.deepcopy(value)

    reconstructed = reconstruct(historical)
    if _digest(reconstructed) != old_proof["identity_sha256"]:
        raise ValueError("Four path declarations do not reconstruct the pinned historical topology")
    comparison = copy.deepcopy(previous)
    comparison["continuous_candidate"]["historical_topology_binding"]["identity_sha256"] = new_proof["identity_sha256"]
    paths = _relocate(comparison, current, previous_source, current_source, Path(repo))
    return dict(source_path_relocations=paths,
        historical_topology_digest=dict(checkpoint=old_proof["identity_sha256"],
            local=new_proof["identity_sha256"], reconstructed_checkpoint=_digest(reconstructed),
            source_path_relocations=historical_relocations,
            scope="only complete strings naming four verified source-owned paths may relocate"),
        parent_environment_sha256=_digest(previous), candidate_environment_sha256=_digest(current),
        exact_all_other_environment_fields=True)


def _verify_import_origins(repo):
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in ("sim", "tools", "plan1_skills"):
            continue
        locations = ([module.__file__] if getattr(module, "__file__", None) else [])
        locations += list(getattr(module, "__path__", []))
        if any(not Path(location).resolve().is_relative_to(repo) for location in locations):
            raise ValueError("Project import escaped candidate payload: " + name)


def initialize_from_isolation_parent(path, env):
    """Return only copied verified policy tensors and explicit new-course provenance."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or _sha(path) != PARENT_CHECKPOINT_SHA256:
        raise ValueError("Exact pinned final 348-update isolation checkpoint required")
    path = path.resolve()
    from .a1_complete_checkpoint import _read
    from .a1_complete_train import ISOLATION_CHECKPOINT_VERSION, TIMED_VERSION, _validate_timed_batch_history
    from .a1_continuous_checkpoint import _policy
    from .a1_graph_train import _copy_weights, _env_identity, _plain, _source_identity, weights_sha
    from .a1_isolation_candidate import FACTORY, IsolationCandidateEnv

    _verify_import_origins(ROOT)
    data, identity, provenance = _read(path)
    if (provenance.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or data.get("status") != "complete_update_boundary"
            or data.get("completed_updates") != 348 or data.get("completed_episodes") != 790
            or data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("execution_purpose") != "bounded_isolation_candidate"
            or data.get("weights_sha256") != PARENT_WEIGHTS_SHA256
            or not isinstance(env, IsolationCandidateEnv)):
        raise ValueError("Pinned completed isolation parent and unchanged isolation environment required")
    previous, current_source = identity.get("source_sha256"), _source_manifest(ROOT)
    added = _verify_source_transition(previous, current_source)
    if _source_identity() != current_source:
        raise ValueError("Active trainer source differs from the verified candidate closure")
    _verify_parent_archive(path, previous)
    _validate_timed_batch_history(data)
    current = _env_identity(env)
    proof = _verify_environment(identity["environment"], current,
        _plain(env.legacy_opportunity_identity), previous, current_source, ROOT)
    policy = _policy(data, identity, env)
    if policy.metadata() != identity.get("policy") or weights_sha(policy) != PARENT_WEIGHTS_SHA256:
        raise ValueError("Parent policy metadata or copied weights changed")
    state = _copy_weights(policy)
    if (_env_identity(env) != current or _source_manifest(ROOT) != current_source
            or _source_identity() != current_source or _sha(path) != PARENT_CHECKPOINT_SHA256):
        raise ValueError("Source, environment, or parent changed during initialization")
    _verify_import_origins(ROOT)
    provenance.update(migration_version=VERSION,
        parent_policy_metadata=copy.deepcopy(policy.metadata()),
        parent_compatibility_sha256=data["compatibility_sha256"],
        parent_weights_sha256=PARENT_WEIGHTS_SHA256, migrated_weights_sha256=weights_sha(policy),
        parent_source_identity_sha256=PARENT_SOURCE_SHA256,
        target_source_identity_sha256=_digest(current_source), newly_added_sources=added,
        parent_environment=copy.deepcopy(identity["environment"]), target_environment=current,
        environment_transition=proof, environment_and_encoder_unchanged=True,
        parent_completed_updates=348, parent_completed_episodes=790,
        parent_physical_budget=copy.deepcopy(data["physical_budget"]),
        source_is_exact_resume=False, optimizer_restored=False, scheduler_restored=False,
        random_state_restored=False, opponent_history_restored=False,
        current_campaign_budget_inherits_parent=False, encoder_columns_unchanged=True,
        checkpoint_modified=False, live_environment_modified=False,
        capability_certified=False, continuous_A2_trainer_admitted=False)
    return state, provenance
