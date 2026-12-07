"""Pinned, inference-only A1 entry-25869641 peer release.

CLI: python -I -B peer.py {prepare-scene,verify,smoke,selfplay} [--output NEW_FILE]
API: env = make_graph_env(); obs = env.reset(); policy, proof = load_policy(env)

Both CLI players are copies of A1, never an A2 opponent. The original runtime
and checkpoint are immutable; four source-owned path relocations are proved in
comparison copies only. A mixed A1/A2 interface is not certified by this tool.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time


RELEASE_ID = "a1-entry-25869641"
MODEL_LABEL = "A1 entry-25869641"
VERSION = "a1_peer_inference_v1"
SOURCE_PIN = "f89134fb4153ec56e54314a572e106727816597f31fb245973ab580f163b5afd"
CHECKPOINT_PIN = "ce12b877c0f1a1b90563bc30e6c6f8bc4bc4cca847327d83379346931ae576a9"
WEIGHTS_PIN = "b03eb40e6e56c2672576fe03c7160eedb068d42524152967d81880258b1aceff"
SCENE_PIN = "0d15d650850306d089d1aac5c16acb3a453d38546dc4a949d9d45c4fe786b51d"
SCENE_BYTES = 518834912
MAX_COMPRESSED_BYTES = 210 * 1024 * 1024
MAX_SCENE_PARTS = 8
MAX_SCENE_PART_BYTES = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parent
SLOTS = ("a1", "a2")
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


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(
                          ValueError("Nonfinite JSON value: " + value)))


def _regular(root, name):
    """Resolve a manifest member without accepting links or traversal."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Invalid manifest member")
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(part in (".", "..") for part in name.split("/")):
        raise ValueError("Unsafe manifest member: " + name)
    target = root
    for part in relative.parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("Symlink in immutable release: " + name)
    if not target.is_file():
        raise ValueError("Missing release file: " + name)
    return target


def _tree_files(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an immutable directory: " + str(folder))
    result = set()
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink in immutable directory: " + str(path))
        if path.is_file():
            result.add(path.relative_to(folder).as_posix())
        elif not path.is_dir():
            raise ValueError("Nonregular release member: " + str(path))
    return result


def _source_manifest(repo):
    paths = set((repo / "sim").glob("**/*.py"))
    paths.update((repo / "plan1_skills").glob("**/*.py"))
    paths.update(repo / "motion_skills/plan1" / name
                 for name in ("manifest.json", "SOURCES.md", "README.md"))
    paths.update((repo / "config").glob("**/*.json"))
    paths.update(path for path in (repo / "assets/a1_pose_bank_v1").glob("**/*") if path.is_file())
    paths.update(repo.glob("requirements*.txt"))
    return {path.relative_to(repo).as_posix(): _sha(_regular(repo, path.relative_to(repo).as_posix()))
            for path in sorted(paths)}


def verify_release(release_root=None, *, require_scene=True):
    """Verify bytes only; this does not import a simulator or build a scene."""
    root = ROOT if release_root is None else Path(release_root).resolve()
    manifest_path = _regular(root, "release.json")
    manifest = _json(manifest_path)
    required = dict(schema_version=1, release_id=RELEASE_ID, model_label=MODEL_LABEL,
                    source_identity_sha256=SOURCE_PIN, checkpoint_sha256=CHECKPOINT_PIN,
                    weights_sha256=WEIGHTS_PIN, scene_mjb_sha256=SCENE_PIN)
    if not isinstance(manifest, dict) or any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("Release metadata does not match the pinned A1 release")
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Nonempty release file manifest required")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("Invalid release digest: " + str(name))
        if _sha(_regular(root, name)) != expected:
            raise ValueError("Release digest mismatch: " + name)
    members = set(hashes)
    for folder in ("runtime", "source_archive"):
        actual = {folder + "/" + name for name in _tree_files(root / folder)}
        declared = {name for name in members if name.startswith(folder + "/")}
        if actual != declared:
            raise ValueError("Unexpected or unlisted files in " + folder)
    mandatory = {"checkpoint.pt", "source_archive/manifest.json", "scene/scene.xml",
                 "scene/scene_meta.json", "scene/a1_graph_scene.json"}
    if not mandatory <= members:
        raise ValueError("Required checkpoint, source archive, or scene metadata is unlisted")
    source = _source_manifest(root / "runtime")
    if _digest(source) != SOURCE_PIN:
        raise ValueError("Runtime differs from the exact frozen training source")
    if _json(root / "source_archive/manifest.json") != source:
        raise ValueError("Archived source manifest differs from the frozen runtime")
    for name, expected in source.items():
        if _sha(_regular(root / "source_archive", name)) != expected:
            raise ValueError("Archived training source mismatch: " + name)
    if _sha(_regular(root, "checkpoint.pt")) != CHECKPOINT_PIN:
        raise ValueError("Wrong frozen checkpoint")
    scene = root / "scene/scene.mjb"
    scene_exists = scene.exists() or scene.is_symlink()
    if require_scene or scene_exists:
        scene = _regular(root, "scene/scene.mjb")
        if scene.stat().st_size != SCENE_BYTES or _sha(scene) != SCENE_PIN:
            raise ValueError("Compiled scene differs from the original training scene")
    return dict(status="verified" if scene_exists else "verified_without_compiled_scene",
                release_id=RELEASE_ID, model_label=MODEL_LABEL, version=VERSION,
                release_manifest_sha256=_sha(manifest_path), source_identity_sha256=SOURCE_PIN,
                checkpoint_sha256=CHECKPOINT_PIN, weights_sha256=WEIGHTS_PIN,
                scene_mjb_sha256=SCENE_PIN, compiled_scene_available=scene_exists,
                source_file_count=len(source), release_file_count=len(hashes),
                training_performed=False, mixed_A2_support_certified=False,
                capability_certified=False)


def _archive_spec(root):
    manifest = _json(_regular(root, "release.json"))
    archive = manifest.get("scene_archive")
    fields = {"format", "parts", "compressed_size", "compressed_sha256", "uncompressed_size", "uncompressed_sha256"}
    if not isinstance(archive, dict) or set(archive) != fields or archive["format"] != "gzip-parts-v1":
        raise ValueError("Exact gzip-parts-v1 scene archive metadata required")
    for name in ("compressed_size", "uncompressed_size"):
        if type(archive[name]) is not int or archive[name] <= 0:
            raise ValueError("Positive scene archive size required")
    if archive["uncompressed_size"] != SCENE_BYTES:
        raise ValueError("Scene archive must declare the exact pinned scene byte count")
    if archive["compressed_size"] > MAX_COMPRESSED_BYTES:
        raise ValueError("Compressed scene exceeds the fixed release size limit")
    for name in ("compressed_sha256", "uncompressed_sha256"):
        value = archive[name]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid scene archive digest")
    if archive["uncompressed_sha256"] != SCENE_PIN:
        raise ValueError("Scene archive does not declare the pinned original model")
    parts = archive["parts"]
    if not isinstance(parts, list) or not parts:
        raise ValueError("Nonempty ordered scene parts required")
    if len(parts) > MAX_SCENE_PARTS:
        raise ValueError("Too many scene archive parts")
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or set(part) != {"path", "sha256", "size"}:
            raise ValueError("Exact scene part fields required")
        if part["path"] != f"scene/scene.mjb.gz.part{index:03d}":
            raise ValueError("Scene parts must be ordered, contiguous, fixed relative names")
        if type(part["size"]) is not int or part["size"] <= 0:
            raise ValueError("Positive scene part size required")
        if part["size"] > MAX_SCENE_PART_BYTES:
            raise ValueError("Scene archive part exceeds the fixed size limit")
        if manifest["files_sha256"].get(part["path"]) != part["sha256"]:
            raise ValueError("Scene part digest differs from release file manifest")
        path = _regular(root, part["path"])
        if path.stat().st_size != part["size"] or _sha(path) != part["sha256"]:
            raise ValueError("Scene part size/digest mismatch")
    if sum(part["size"] for part in parts) != archive["compressed_size"]:
        raise ValueError("Scene part sizes do not add up to the compressed size")
    return archive


class _PartsReader(io.RawIOBase):
    """Stream verified ordered files; hash bytes again as gzip consumes them."""
    def __init__(self, root, archive):
        super().__init__()
        self.root, self.archive = root, archive
        self.index, self.handle, self.size = 0, None, 0
        self.digest = hashlib.sha256()
        self.part_digest, self.part_size = None, 0

    def readable(self):
        return True

    def readinto(self, buffer):
        view, written = memoryview(buffer), 0
        while written < len(view):
            if self.handle is None:
                if self.index == len(self.archive["parts"]):
                    break
                part = self.archive["parts"][self.index]
                self.handle = _regular(self.root, part["path"]).open("rb")
                self.part_digest, self.part_size = hashlib.sha256(), 0
            data = self.handle.read(len(view) - written)
            if not data:
                self.handle.close()
                self.handle = None
                part = self.archive["parts"][self.index]
                if self.part_size != part["size"] or self.part_digest.hexdigest() != part["sha256"]:
                    raise ValueError("Scene archive changed while reading a part")
                self.index += 1
                continue
            view[written:written + len(data)] = data
            written += len(data)
            self.size += len(data)
            self.part_size += len(data)
            self.digest.update(data)
            self.part_digest.update(data)
        return written

    def finish(self):
        if (self.index != len(self.archive["parts"]) or self.size != self.archive["compressed_size"]
                or self.digest.hexdigest() != self.archive["compressed_sha256"]):
            raise ValueError("Compressed scene stream size/digest mismatch")

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        super().close()


def prepare_scene(release_root=None):
    """Recreate only the pinned original MJB; never overwrite a different file."""
    root = ROOT if release_root is None else Path(release_root).resolve()
    verify_release(root, require_scene=False)
    archive = _archive_spec(root)
    target = root / "scene/scene.mjb"
    if target.exists():
        if target.stat().st_size != archive["uncompressed_size"]:
            raise ValueError("Existing scene has the wrong uncompressed size")
        result = verify_release(root)
        return dict(result, scene_preparation="existing_identical_scene_reused")
    fd, temporary_name = tempfile.mkstemp(prefix=".scene.mjb.", dir=root / "scene")
    temporary = Path(temporary_name)
    try:
        raw = _PartsReader(root, archive)
        size, digest = 0, hashlib.sha256()
        with os.fdopen(fd, "wb") as output, io.BufferedReader(raw) as compressed:
            with gzip.GzipFile(fileobj=compressed, mode="rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(block)
                    if size > archive["uncompressed_size"]:
                        raise ValueError("Expanded scene exceeds its declared size")
                    digest.update(block)
                    output.write(block)
            # Consume any bytes not requested by gzip, so every part is checked.
            while compressed.read(1024 * 1024):
                pass
            raw.finish()
            if size != archive["uncompressed_size"] or digest.hexdigest() != SCENE_PIN:
                raise ValueError("Expanded scene is not the original pinned model")
            output.flush()
            os.fsync(output.fileno())
        try:
            # Atomic, exclusive publication: unlike replace(), this cannot
            # overwrite a different file appearing during decompression.
            os.link(temporary, target)
        except FileExistsError:
            if _sha(_regular(root, "scene/scene.mjb")) != SCENE_PIN:
                raise ValueError("A different scene appeared; it was not overwritten")
        result = verify_release(root)
        return dict(result, scene_preparation="pinned_original_scene_restored")
    finally:
        temporary.unlink(missing_ok=True)


def _assert_project_modules(repo):
    for name, module in tuple(sys.modules.items()):
        if name in ("sim", "plan1_skills") or name.startswith(("sim.", "plan1_skills.")):
            location = getattr(module, "__file__", None)
            if not location or not Path(location).resolve().is_relative_to(repo):
                raise ValueError("Imported project module is outside the frozen runtime: " + name)
            for path in getattr(module, "__path__", ()):
                if not Path(path).resolve().is_relative_to(repo):
                    raise ValueError("Imported project package path is outside the frozen runtime: " + name)


def _activate_runtime(root):
    repo = root / "runtime"
    _assert_project_modules(repo)
    allowed_roots = (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
    retained = []
    for entry in sys.path:
        if entry and any(Path(entry).resolve().is_relative_to(base) for base in allowed_roots):
            retained.append(entry)
    sys.path[:] = [str(repo)] + [entry for entry in retained if Path(entry).resolve() != repo]
    sys.dont_write_bytecode = True
    return repo


def make_graph_env(release_root=None):
    """Construct the exact 30-second A1/A1 environment, without resetting it.

    A2's 85/89-dimensional policy mapping is intentionally not inferred here.
    Call env.reset(), then load_policy(env), before selecting either action.
    """
    root = ROOT if release_root is None else Path(release_root).resolve()
    verify_release(root)
    repo = _activate_runtime(root)
    from sim.a1_isolation_candidate import make_graph_env as factory
    _assert_project_modules(repo)
    env = factory(root / "scene")
    if env.physics.cfg.episode_s != 30. or tuple(env.graph_slots) != SLOTS:
        env.close()
        raise ValueError("Expected the frozen 30-second, two-graph-slot environment")
    return env


def _get(value, keys):
    for key in keys:
        value = value[key]
    return value


def _verify_environment(previous, current, historical, source, repo, *, relocator=None):
    """Permit only the four proven source-file moves and their derived digest."""
    if relocator is None:
        from sim.a1_stalemate_checkpoint import _relocated_environment
        relocator = _relocated_environment
    old_proof = previous["continuous_candidate"]["historical_topology_binding"]
    new_proof = current["continuous_candidate"]["historical_topology_binding"]
    if _digest(historical) != new_proof["identity_sha256"]:
        raise ValueError("Current historical topology digest is not its actual snapshot")
    if ({key: value for key, value in old_proof.items() if key != "identity_sha256"}
            != {key: value for key, value in new_proof.items() if key != "identity_sha256"}):
        raise ValueError("Historical topology changed beyond its path-dependent digest")
    allowed = {_get(current, keys): _get(previous, keys) for keys, _ in PATHS}
    moved = []

    def reconstruct(value, keys=()):
        if isinstance(value, dict):
            return {key: reconstruct(item, keys + (key,)) for key, item in value.items()}
        if isinstance(value, list):
            return [reconstruct(item, keys + (index,)) for index, item in enumerate(value)]
        if isinstance(value, str) and value in allowed and allowed[value] != value:
            moved.append(dict(keys=list(keys), current=value, previous=allowed[value]))
            return allowed[value]
        return copy.deepcopy(value)

    reconstructed = reconstruct(historical)
    if _digest(reconstructed) != old_proof["identity_sha256"]:
        raise ValueError("Four paths do not reconstruct the original historical topology")
    comparison = copy.deepcopy(previous)
    comparison["continuous_candidate"]["historical_topology_binding"]["identity_sha256"] = new_proof["identity_sha256"]
    changes = relocator(comparison, current, source, source, repo)
    return dict(source_path_relocations=changes,
                historical_topology_digest=dict(checkpoint=old_proof["identity_sha256"],
                    local=new_proof["identity_sha256"], reconstructed_checkpoint=_digest(reconstructed),
                    source_path_relocations=moved),
                checkpoint_environment_sha256=_digest(previous), local_environment_sha256=_digest(current),
                exact_all_other_environment_fields=True)


def load_policy(env, release_root=None):
    """Load immutable A1 weights for an already-reset exact graph environment."""
    root = ROOT if release_root is None else Path(release_root).resolve()
    receipt = verify_release(root)
    repo = _activate_runtime(root)
    from sim.a1_complete_checkpoint import _read
    from sim.a1_complete_train import ISOLATION_CHECKPOINT_VERSION, TIMED_VERSION, _validate_timed_batch_history
    from sim.a1_continuous_checkpoint import _policy
    from sim.a1_graph_train import _env_identity, _plain, _source_identity, weights_sha
    from sim.a1_isolation_candidate import FACTORY, IsolationCandidateEnv
    from sim.a1_timed_checkpoint import _check_archive
    _assert_project_modules(repo)
    data, identity, provenance = _read(root / "checkpoint.pt")
    source = _source_manifest(repo)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != ISOLATION_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("execution_purpose") != "bounded_isolation_candidate"
            or not isinstance(env, IsolationCandidateEnv)
            or tuple(env.graph_slots) != SLOTS):
        raise ValueError("Exact frozen A1 entry checkpoint and graph environment required")
    if identity.get("source_sha256") != source or _source_identity() != source:
        raise ValueError("Checkpoint and runtime source differ")
    _check_archive(root / "checkpoint.pt", identity)
    _validate_timed_batch_history(data)
    current = _env_identity(env)
    proof = _verify_environment(identity["environment"], current,
                                _plain(env.legacy_opportunity_identity), source, repo)
    policy = _policy(data, identity, env)
    if weights_sha(policy) != WEIGHTS_PIN or data.get("weights_sha256") != WEIGHTS_PIN:
        raise ValueError("Wrong A1 policy tensor fingerprint")
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    policy.eval()
    if _env_identity(env) != current or _source_identity() != source or _sha(root / "checkpoint.pt") != CHECKPOINT_PIN:
        raise ValueError("Frozen inputs changed during policy loading")
    provenance.update(receipt, loader_version=VERSION, evaluation_only=True,
        checkpoint_modified=False, live_environment_modified=False, optimizer_restored=False,
        completed_updates=data["completed_updates"], completed_episodes=data["completed_episodes"],
        checkpoint_boundary=data["status"], policy_metadata=policy.metadata(), portability_proof=proof,
        exact_resume=False, continuous_A2_trainer_admitted=False)
    return policy, provenance


def _match_summary(info, *, done, steps, mode):
    match_time = info.get("match_time_s")
    observed = info.get("score", info.get("score_at_invalid_stop"))
    valid_score = (isinstance(observed, dict) and set(observed) == set(SLOTS)
                   and all(type(value) is int and value >= 0 for value in observed.values()))
    complete = (done and info.get("status") == "timed_complete" and not info.get("invalid")
                and valid_score and isinstance(match_time, (float, int))
                and math.isclose(match_time, 30., abs_tol=1e-8))
    return dict(status="completed_30s" if complete else "smoke_completed" if mode == "smoke" and not done else
                    "bounded_stop" if not done else "aborted",
                terminal_status=info.get("status"), completed_30s=complete,
                native_decisions=steps, match_time_s=match_time,
                score=observed if complete else None, diagnostic_score_at_stop=None if complete else observed,
                winner=info.get("winner") if complete else None,
                fault=info.get("fault"), learning_mode=info.get("learning_mode"),
                no_abort_win_or_draw=not complete, A2_test=False)


def run_match(mode, *, release_root=None, steps=2, seed=25869641, max_wall_seconds=600., deterministic=False):
    """Smoke or A1 self-play only, without training or automatic retries."""
    if mode not in ("smoke", "selfplay"):
        raise ValueError("Expected smoke or selfplay")
    if type(steps) is not int or not 1 <= steps <= 1500:
        raise ValueError("Smoke steps must be an integer between 1 and 1500")
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative seed required")
    if isinstance(max_wall_seconds, bool) or not math.isfinite(max_wall_seconds) or not 0 < max_wall_seconds <= 3600.:
        raise ValueError("Wall limit must be positive and at most 3600 seconds")
    root = ROOT if release_root is None else Path(release_root).resolve()
    started = time.monotonic()
    receipt = verify_release(root)
    env = make_graph_env(root)
    summary = dict(receipt, mode=mode, seed=seed, deterministic=bool(deterministic),
        episode_s=30., labels={slot: MODEL_LABEL for slot in SLOTS},
        purpose="A1 versus A1 frozen-policy smoke" if mode == "smoke" else "A1 versus A1 frozen self-play",
        no_training=True, A2_test=False, automatic_retry=False,
        wall_limit_checked_between_native_steps=True)
    counts = {slot: Counter() for slot in SLOTS}
    choices = {slot: 0 for slot in SLOTS}
    info, done, count = {"status": "not_started"}, False, 0
    try:
        obs = env.reset()
        policy, proof = load_policy(env, root)
        import torch
        from sim.a1_graph_train import weights_sha
        torch.set_num_threads(1)
        generators = {slot: torch.Generator().manual_seed(seed * 2 + index) for index, slot in enumerate(SLOTS)}
        summary.update(policy_metadata=policy.metadata(), completed_training_updates=proof["completed_updates"],
                       completed_training_episodes=proof["completed_episodes"],
                       environment_sha256=proof["portability_proof"]["local_environment_sha256"],
                       portability_proof=proof["portability_proof"])
        limit = steps if mode == "smoke" else 1501
        while not done and count < limit:
            if time.monotonic() - started >= max_wall_seconds:
                info = dict(info, wall_limit_reached=True)
                break
            # Both policies consume the same pre-step snapshot; no future state.
            selected = {slot: policy.act(obs[slot], generator=generators[slot], deterministic=deterministic)
                        for slot in SLOTS}
            actions = {slot: decision.action for slot, decision in selected.items()}
            for slot in SLOTS:
                counts[slot][str(actions[slot])] += 1
                choices[slot] += int(selected[slot].choice)
            obs, _, done, info = env.step(actions)
            count += 1
        summary.update(_match_summary(info, done=done, steps=count, mode=mode),
                       wall_limit_reached=bool(info.get("wall_limit_reached")),
                       action_counts={slot: dict(value) for slot, value in counts.items()}, choice_counts=choices)
        if weights_sha(policy) != WEIGHTS_PIN:
            raise ValueError("Policy tensors changed during inference")
    finally:
        env.close()
    final_receipt = verify_release(root)
    if final_receipt != receipt:
        raise ValueError("Release inputs changed during inference")
    summary.update(elapsed_wall_seconds=time.monotonic() - started, immutable_inputs_verified_after_run=True)
    return summary


def _output_target(value):
    if value is None:
        return None
    path = Path(value).absolute()
    if path.exists() or path.is_symlink():
        raise ValueError("Output already exists; choose a new file")
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Outputs must be outside the immutable release")
    if not path.parent.is_dir():
        raise ValueError("Output parent directory must already exist")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-scene", "verify", "smoke", "selfplay"))
    parser.add_argument("--output", help="new JSON file outside the immutable release; stdout is always emitted")
    parser.add_argument("--steps", type=int, default=2, help="smoke native decisions (default 2; at most 1500)")
    parser.add_argument("--seed", type=int, default=25869641)
    parser.add_argument("--max-wall-seconds", type=float, default=600.)
    parser.add_argument("--deterministic", action="store_true", help="greedy actions; default samples the frozen policy")
    args = parser.parse_args(argv)
    try:
        if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
            raise ValueError("Run the selected Python as: python -I -B peer.py ...")
        output = _output_target(args.output)
        if args.command == "prepare-scene":
            result = prepare_scene()
        elif args.command == "verify":
            result = verify_release()
        else:
            result = run_match(args.command, steps=args.steps, seed=args.seed,
                               max_wall_seconds=args.max_wall_seconds, deterministic=args.deterministic)
        raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if output is not None:
            with output.open("x", encoding="utf-8") as stream:
                stream.write(raw)
        print(raw, end="", flush=True)
        return 0 if result["status"] in ("verified", "smoke_completed", "completed_30s") else 2
    except Exception as exc:
        print(json.dumps(dict(status="failed", version=VERSION, release_id=RELEASE_ID,
            model_label=MODEL_LABEL, A2_test=False, no_training=True,
            score=None, winner=None, source_identity_sha256=SOURCE_PIN,
            checkpoint_sha256=CHECKPOINT_PIN, weights_sha256=WEIGHTS_PIN,
            scene_mjb_sha256=SCENE_PIN,
            error=type(exc).__name__ + ": " + str(exc)), sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
