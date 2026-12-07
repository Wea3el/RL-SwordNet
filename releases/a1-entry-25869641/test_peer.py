"""Pure negative/portability tests; no simulator, training, or model execution.

Run with: python -I -B test_peer.py
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("peer_release_tested", Path(__file__).with_name("peer.py"))
peer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(peer)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source_files = {"sim/__init__.py": "", "sim/frozen.py": "VALUE = 1\n",
                        "config/physics.json": "{}\n", "assets/a1_pose_bank_v1/catalog.json": "{}\n",
                        "motion_skills/plan1/manifest.json": "{}\n",
                        "motion_skills/plan1/SOURCES.md": "notice\n", "motion_skills/plan1/README.md": "readme\n",
                        "requirements.txt": "example==1\n"}
        for name, text in source_files.items():
            for prefix in ("runtime", "source_archive"):
                path = self.root / prefix / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        self.source = peer._source_manifest(self.root / "runtime")
        (self.root / "source_archive/manifest.json").write_text(json.dumps(self.source))
        (self.root / "scene").mkdir()
        for name in ("scene.xml", "scene_meta.json", "a1_graph_scene.json"):
            (self.root / "scene" / name).write_text("{}")
        (self.root / "scene/scene.mjb").write_bytes(b"compiled fixture")
        (self.root / "checkpoint.pt").write_bytes(b"checkpoint fixture")
        self.source_pin = peer._digest(self.source)
        self.checkpoint_pin = peer._sha(self.root / "checkpoint.pt")
        self.scene_pin = peer._sha(self.root / "scene/scene.mjb")
        self.patch = patch.multiple(peer, SOURCE_PIN=self.source_pin, CHECKPOINT_PIN=self.checkpoint_pin,
                                    SCENE_PIN=self.scene_pin,
                                    SCENE_BYTES=(self.root / "scene/scene.mjb").stat().st_size)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.manifest = dict(schema_version=1, release_id=peer.RELEASE_ID, model_label=peer.MODEL_LABEL,
            source_identity_sha256=self.source_pin, checkpoint_sha256=self.checkpoint_pin,
            weights_sha256=peer.WEIGHTS_PIN, scene_mjb_sha256=self.scene_pin,
            files_sha256={path.relative_to(self.root).as_posix(): peer._sha(path)
                for path in self.root.rglob("*") if path.is_file() and path.name != "scene.mjb"})
        self.save_manifest()

    def save_manifest(self):
        (self.root / "release.json").write_text(json.dumps(self.manifest))

    def archive(self):
        raw = (self.root / "scene/scene.mjb").read_bytes()
        compressed = gzip.compress(raw, mtime=0)
        split = len(compressed) // 2
        parts = []
        for index, data in enumerate((compressed[:split], compressed[split:])):
            name = f"scene/scene.mjb.gz.part{index:03d}"
            path = self.root / name
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            parts.append(dict(path=name, sha256=digest, size=len(data)))
            self.manifest["files_sha256"][name] = digest
        self.manifest["scene_archive"] = dict(format="gzip-parts-v1", parts=parts,
            compressed_size=len(compressed), compressed_sha256=hashlib.sha256(compressed).hexdigest(),
            uncompressed_size=len(raw), uncompressed_sha256=self.scene_pin)
        self.save_manifest()
        return raw

    def test_complete_release_is_verified_without_importing_runtime(self):
        result = peer.verify_release(self.root)
        self.assertEqual(result["status"], "verified")
        self.assertTrue(result["compiled_scene_available"])
        self.assertFalse(result["mixed_A2_support_certified"])

    def test_manifest_traversal_and_absolute_paths_are_rejected(self):
        for name in ("../checkpoint.pt", "/tmp/checkpoint.pt", "runtime/../checkpoint.pt", "runtime\\sim.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                peer._regular(self.root, name)

    def test_linked_member_is_rejected(self):
        (self.root / "alias.pt").symlink_to(self.root / "checkpoint.pt")
        with self.assertRaises(ValueError):
            peer._regular(self.root, "alias.pt")

    def test_changed_checkpoint_is_rejected(self):
        (self.root / "checkpoint.pt").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            peer.verify_release(self.root)

    def test_unlisted_runtime_module_is_rejected(self):
        (self.root / "runtime/sim/injected.py").write_text("raise RuntimeError()")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            peer.verify_release(self.root)

    def test_relisted_source_edit_still_fails_hard_source_pin(self):
        path = self.root / "runtime/sim/frozen.py"
        path.write_text("VALUE = 2\n")
        self.manifest["files_sha256"]["runtime/sim/frozen.py"] = peer._sha(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "frozen training source"):
            peer.verify_release(self.root)

    def test_archive_cannot_change_even_if_outer_hash_is_updated(self):
        path = self.root / "source_archive/sim/frozen.py"
        path.write_text("VALUE = 2\n")
        self.manifest["files_sha256"]["source_archive/sim/frozen.py"] = peer._sha(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Archived training source mismatch"):
            peer.verify_release(self.root)

    def test_compiled_scene_is_separately_pinned(self):
        path = self.root / "scene/scene.mjb"
        path.write_bytes(b"different model")
        with self.assertRaisesRegex(ValueError, "original training scene"):
            peer.verify_release(self.root)

    def test_missing_scene_never_claims_native_readiness(self):
        (self.root / "scene/scene.mjb").unlink()
        with self.assertRaises(ValueError):
            peer.verify_release(self.root)
        result = peer.verify_release(self.root, require_scene=False)
        self.assertFalse(result["compiled_scene_available"])
        self.assertEqual(result["status"], "verified_without_compiled_scene")

    def test_foreign_project_import_is_rejected(self):
        foreign = types.ModuleType("sim.foreign")
        foreign.__file__ = "/tmp/another-workspace/sim/foreign.py"
        with patch.dict(sys.modules, {"sim.foreign": foreign}), self.assertRaisesRegex(ValueError, "outside"):
            peer._assert_project_modules(self.root / "runtime")

    def test_scene_parts_restore_only_the_pinned_bytes(self):
        expected = self.archive()
        (self.root / "scene/scene.mjb").unlink()
        result = peer.prepare_scene(self.root)
        self.assertEqual((self.root / "scene/scene.mjb").read_bytes(), expected)
        self.assertEqual(result["scene_preparation"], "pinned_original_scene_restored")
        self.assertEqual(list((self.root / "scene").glob(".scene.mjb.*")), [])
        again = peer.prepare_scene(self.root)
        self.assertEqual(again["scene_preparation"], "existing_identical_scene_reused")

    def test_different_existing_scene_is_never_overwritten(self):
        self.archive()
        path = self.root / "scene/scene.mjb"
        path.write_bytes(b"keep this different model")
        with self.assertRaises(ValueError):
            peer.prepare_scene(self.root)
        self.assertEqual(path.read_bytes(), b"keep this different model")

    def test_wrong_compressed_digest_publishes_no_scene(self):
        self.archive()
        (self.root / "scene/scene.mjb").unlink()
        self.manifest["scene_archive"]["compressed_sha256"] = "0" * 64
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Compressed scene stream"):
            peer.prepare_scene(self.root)
        self.assertFalse((self.root / "scene/scene.mjb").exists())
        self.assertEqual(list((self.root / "scene").glob(".scene.mjb.*")), [])

    def test_out_of_order_parts_are_rejected(self):
        self.archive()
        (self.root / "scene/scene.mjb").unlink()
        self.manifest["scene_archive"]["parts"].reverse()
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "ordered"):
            peer.prepare_scene(self.root)

    def test_inflated_uncompressed_size_is_rejected_before_temporary_file(self):
        self.archive()
        (self.root / "scene/scene.mjb").unlink()
        self.manifest["scene_archive"]["uncompressed_size"] = 10 ** 12
        self.save_manifest()
        with patch.object(peer.tempfile, "mkstemp") as create_temp:
            with self.assertRaisesRegex(ValueError, "exact pinned scene byte count"):
                peer.prepare_scene(self.root)
            create_temp.assert_not_called()

    def test_compressed_size_has_hard_limit(self):
        self.archive()
        self.manifest["scene_archive"]["compressed_size"] = peer.MAX_COMPRESSED_BYTES + 1
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Compressed scene exceeds"):
            peer._archive_spec(self.root)

    def test_parts_have_count_and_size_limits(self):
        self.archive()
        original = copy.deepcopy(self.manifest["scene_archive"])
        self.manifest["scene_archive"]["parts"] *= peer.MAX_SCENE_PARTS + 1
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Too many"):
            peer._archive_spec(self.root)
        self.manifest["scene_archive"] = original
        self.manifest["scene_archive"]["parts"][0]["size"] = peer.MAX_SCENE_PART_BYTES + 1
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "part exceeds"):
            peer._archive_spec(self.root)


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        self.old, self.current = {}, {}
        self.old_historical, self.historical = {"repeated_paths": []}, {"repeated_paths": []}
        for keys, name in peer.PATHS:
            for value, prefix, historical in ((self.old, "/training", self.old_historical),
                                               (self.current, "/release/runtime", self.historical)):
                current = value
                for key in keys[:-1]:
                    current = current.setdefault(key, {})
                current[keys[-1]] = prefix + "/" + name
                historical["repeated_paths"].append(prefix + "/" + name)
        for value, history in ((self.old, self.old_historical), (self.current, self.historical)):
            value["continuous_candidate"] = {"historical_topology_binding":
                {"identity_sha256": peer._digest(history), "unaltered": 7}}
            value["physics"] = {"timestep": .001}

    @staticmethod
    def relocate(old, new, previous_source, source, repo):
        comparison = copy.deepcopy(old)
        for keys, _ in peer.PATHS:
            current = comparison
            for key in keys[:-1]:
                current = current[key]
            current[keys[-1]] = peer._get(new, keys)
        if comparison != new:
            raise ValueError("Unexpected environment difference")
        return []

    def verify(self, old=None, current=None, historical=None):
        return peer._verify_environment(self.old if old is None else old,
            self.current if current is None else current,
            self.historical if historical is None else historical, {}, Path("/release/runtime"),
            relocator=self.relocate)

    def test_exact_four_path_relocation_does_not_mutate_identities(self):
        old, current = copy.deepcopy(self.old), copy.deepcopy(self.current)
        result = self.verify()
        self.assertTrue(result["exact_all_other_environment_fields"])
        self.assertEqual(self.old, old)
        self.assertEqual(self.current, current)

    def test_physics_change_is_not_a_path_relocation(self):
        current = copy.deepcopy(self.current)
        current["physics"]["timestep"] = .002
        with self.assertRaisesRegex(ValueError, "environment difference"):
            self.verify(current=current)

    def test_unproved_historical_digest_is_rejected(self):
        old = copy.deepcopy(self.old)
        old["continuous_candidate"]["historical_topology_binding"]["identity_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            self.verify(old=old)

    def test_arbitrary_historical_string_is_not_rewritten(self):
        historical = copy.deepcopy(self.historical)
        historical["extra"] = "/release/runtime/not-one-of-four.py"
        current = copy.deepcopy(self.current)
        current["continuous_candidate"]["historical_topology_binding"]["identity_sha256"] = peer._digest(historical)
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            self.verify(current=current, historical=historical)


class OutcomeTests(unittest.TestCase):
    def test_safety_abort_never_becomes_a_win(self):
        result = peer._match_summary({"status": "safety_aborted", "score": {"a1": 3, "a2": 0},
                                      "winner": "a1", "match_time_s": 5.},
                                     done=True, steps=250, mode="selfplay")
        self.assertEqual(result["status"], "aborted")
        self.assertIsNone(result["score"])
        self.assertIsNone(result["winner"])
        self.assertEqual(result["diagnostic_score_at_stop"], {"a1": 3, "a2": 0})

    def test_full_horizon_is_required_for_completed_match(self):
        for seconds in (1., 29.98):
            result = peer._match_summary({"status": "timed_complete", "match_time_s": seconds},
                                         done=True, steps=1, mode="selfplay")
            self.assertFalse(result["completed_30s"])
        result = peer._match_summary({"status": "timed_complete", "match_time_s": 30.,
                                      "score": {"a1": 0, "a2": 0}, "winner": None},
                                     done=True, steps=1500, mode="selfplay")
        self.assertTrue(result["completed_30s"])
        self.assertFalse(result["A2_test"])

    def test_smoke_does_not_claim_completed_match(self):
        result = peer._match_summary({"status": "ongoing", "match_time_s": .04},
                                     done=False, steps=2, mode="smoke")
        self.assertEqual(result["status"], "smoke_completed")
        self.assertFalse(result["completed_30s"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
