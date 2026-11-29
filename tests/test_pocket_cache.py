"""Downloaded cloning models remain ready across app and runtime updates."""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pocket_setup import CACHE_SNAPSHOTS, PocketSetup


class PocketCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.setup = PocketSetup(self.root, self.root / "data")
        self.cache = self.setup.data / ".cache/huggingface/hub"

    def downloads(self, language="en", *, cloning=True):
        name, weights_revision, tokenizer_revision = CACHE_SNAPSHOTS[language]
        repository = "models--kyutai--pocket-tts" + ("" if cloning else "-without-voice-cloning")
        weights = self.cache / repository / "snapshots" / weights_revision / "languages" / name / "model.safetensors"
        tokenizer = self.cache / "models--kyutai--pocket-tts-without-voice-cloning" / "snapshots" / tokenizer_revision / "languages" / name / "tokenizer.json"
        weights.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        header = json.dumps({"flow_lm.speaker_proj_weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        header += b" " * (-len(header) % 8)
        weights.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 4)
        tokenizer.write_text(json.dumps({"model": {"type": "Unigram", "vocab": [["word", 0.0]]}}))
        return weights, tokenizer

    def test_existing_download_is_discovered_without_a_setup_marker_or_network(self):
        self.downloads()
        with patch("subprocess.Popen", side_effect=AssertionError("must not start a worker")), patch("urllib.request.urlopen", side_effect=AssertionError("must not use network")):
            self.assertTrue(self.setup.status()["ready"])
        self.assertTrue(self.setup.marker("en").is_file())
        self.assertTrue(PocketSetup(self.root, self.setup.data).status()["ready"])

    def test_runtime_rebuild_cannot_delete_readiness(self):
        self.downloads()
        runtime = self.setup.data / "tts-envs/pocket"
        runtime.mkdir(parents=True)
        self.assertTrue(self.setup.status()["ready"])
        self.assertFalse(self.setup.marker("en").is_relative_to(runtime))
        shutil.rmtree(runtime)
        self.assertTrue(PocketSetup(self.root, self.setup.data).status()["ready"])

    def test_old_verified_marker_is_migrated_out_of_the_runtime(self):
        weights, tokenizer = self.downloads()
        legacy = self.setup.data / "tts-envs/pocket/.cloning-ready-en.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text(json.dumps({"setup_version": 1, "pocket_version": "4.0.1", "language": "en", "files": {str(path): path.stat().st_size for path in (weights, tokenizer)}}))
        self.assertTrue(self.setup.cached("en"))
        self.assertTrue(self.setup.marker("en").exists())
        shutil.rmtree(legacy.parent)
        self.assertTrue(PocketSetup(self.root, self.setup.data).cached("en"))

    def test_lost_or_corrupt_ui_receipt_does_not_require_another_login(self):
        self.downloads()
        self.assertTrue(self.setup.cached("en"))
        self.setup.marker("en").write_text("broken receipt")
        self.assertTrue(PocketSetup(self.root, self.setup.data).status()["ready"])
        self.setup.marker("en").unlink()
        self.assertTrue(PocketSetup(self.root, self.setup.data).status()["ready"])

    def test_model_removal_brings_setup_back(self):
        weights, _ = self.downloads()
        self.assertTrue(self.setup.cached("en"))
        weights.unlink()
        self.assertFalse(self.setup.status()["ready"])

    def test_partial_or_invalid_downloads_still_need_setup(self):
        for broken in ("weights", "tokenizer", "header", "json"):
            with self.subTest(broken=broken):
                weights, tokenizer = self.downloads()
                if broken == "weights":
                    weights.write_bytes(weights.read_bytes()[:-1])
                elif broken == "tokenizer":
                    tokenizer.unlink()
                elif broken == "header":
                    weights.write_bytes(b"not a model")
                else:
                    tokenizer.write_text("invalid JSON")
                self.assertFalse(self.setup.cached("en"))
                self.assertFalse(self.setup.marker("en").exists())

    def test_public_non_cloning_model_cannot_hide_the_banner(self):
        self.downloads(cloning=False)
        self.assertFalse(self.setup.cached("en"))

    def test_downloads_are_language_specific(self):
        self.downloads("en")
        self.assertTrue(self.setup.cached("en"))
        self.assertFalse(self.setup.cached("fr"))
        self.downloads("fr")
        self.assertTrue(self.setup.cached("fr"))

    def test_wrong_checkpoint_revision_is_not_accepted(self):
        weights, _ = self.downloads()
        old = weights.parents[2]
        old.rename(old.with_name("older-revision"))
        self.assertFalse(self.setup.cached("en"))

    def test_global_hugging_face_blobs_are_recognized(self):
        weights, _ = self.downloads()
        blob = self.cache / "blobs/aa/downloaded-model"
        blob.parent.mkdir(parents=True)
        weights.replace(blob)
        weights.symlink_to(blob)
        self.assertTrue(self.setup.cached("en"))

    def test_cache_symlinks_cannot_point_to_unrelated_files(self):
        weights, _ = self.downloads()
        other = self.root / "unrelated-model"
        weights.replace(other)
        weights.symlink_to(other)
        self.assertFalse(self.setup.cached("en"))

    def test_moved_data_folder_recovers_old_absolute_paths(self):
        self.downloads()
        self.assertTrue(self.setup.cached("en"))
        destination = self.root / "moved-data"
        self.setup.data.rename(destination)
        moved = PocketSetup(self.root, destination)
        self.assertTrue(moved.status()["ready"])
        record = json.loads(moved.marker("en").read_text())
        self.assertTrue(all(Path(name).is_relative_to(destination.resolve()) for name in record["files"]))

    def test_read_only_receipt_does_not_make_downloaded_model_unready(self):
        self.downloads()
        with patch.object(Path, "write_text", side_effect=PermissionError):
            self.assertTrue(self.setup.cached("en"))

    def test_manual_setup_check_cannot_restore_banner_for_an_existing_model(self):
        self.downloads()
        self.setup.thread = SimpleNamespace(is_alive=lambda: True)
        self.setup.state.update(stage="checking")
        state = self.setup.status()
        self.assertTrue(state["busy"])
        self.assertTrue(state["ready"])


if __name__ == "__main__":
    unittest.main()
