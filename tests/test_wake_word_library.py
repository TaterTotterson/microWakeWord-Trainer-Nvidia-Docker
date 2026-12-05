import json
import tempfile
import unittest
from pathlib import Path

from wake_word_library import active_word, activate_word, delete_word, list_words, record_run, save_profile, word_history


class WakeWordLibraryTests(unittest.TestCase):
    def test_delete_word_removes_owned_files_and_preserves_other_workspaces(self):
        for is_active in (True, False):
            with self.subTest(is_active=is_active), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                published = root / "trained_wake_words"
                word = root / "wake_word_library/words/test"
                keep = root / "wake_word_library/words/test_again"
                data_paths = ("personal_samples", "negative_samples", "captured_audio", "trim_history", "work")

                def write(relative, content=b"data"):
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                    return path

                for key, phrase in (("test", "Test"), ("test_again", "Test Again")):
                    save_profile(root, safe_word=key, phrase=phrase, language="en", english_accent="mixed", tts_mode="hybrid")
                owner, phrase = ("test", "Test") if is_active else ("test_again", "Test Again")
                activate_word(root, safe_word=owner, phrase=phrase, language="en", english_accent="mixed",
                              tts_mode="hybrid", workspace_paths=data_paths)
                target = root if is_active else word / "assets"
                retained = keep / "assets" if is_active else root

                for name in data_paths:
                    write((target / name / "example.wav").relative_to(root))
                    write((retained / name / "example.wav").relative_to(root), b"keep")
                removed = [
                    write("trained_wake_words/test.wake-bundle.json", b'{"wake_word":"Test"}'),
                    write("trained_wake_words/test.verifier.json"),
                    write("trained_wake_words/test.tflite"),
                    write("wake_word_library/words/test/runs/v1/artifacts/test.tflite"),
                    write("wake_word_library/words/test/deleted_runs/v0/snapshot/artifacts/test.tflite"),
                    write("output/2026-12-04-20-45-00-test-100-200/logs/training.log"),
                    write("output/completed/test.tflite"),
                    write("output/completed/test.json"),
                    write("openwakeword/output/test/model.onnx"),
                    write("nanowakeword/publish-staging/test/cnn/test.onnx"),
                    write("verifier_generated_negatives/seed/.generation_manifest.json",
                          b'{"signature":{"target_phrase":"Test"}}'),
                ]
                protected = [
                    write("trained_wake_words/test_again.tflite", b"keep"),
                    write("output/2026-12-04-20-45-00-test_again-100-200/logs/training.log", b"keep"),
                    write("unassigned_captured_audio/unknown.wav", b"keep"),
                    write("audioset_16k/shared.wav", b"keep"),
                    write("verifier_generated_negatives/english_continuations/.generation_manifest.json",
                          b'{"signature":{"target_phrase":""}}'),
                ]
                with self.assertRaisesRegex(ValueError, "exact wake phrase"):
                    delete_word(root, trained_dir=published, safe_word="test", confirmation="wrong", workspace_paths=data_paths)
                self.assertTrue(all(path.exists() for path in removed))

                self.assertEqual(delete_word(root, trained_dir=published, safe_word="test", confirmation="Test",
                                             workspace_paths=data_paths), is_active)
                self.assertFalse(word.exists())
                self.assertTrue(all(not path.exists() for path in removed))
                self.assertTrue(all(path.exists() for path in protected))
                self.assertTrue(all((retained / name / "example.wav").read_bytes() == b"keep" for name in data_paths))
                self.assertEqual(active_word(root), "" if is_active else "test_again")
                self.assertEqual([row["safe_word"] for row in list_words(root, trained_dir=published,
                                                                          workspace_paths=data_paths)], ["test_again"])

    def test_delete_word_rejects_symlinked_parent_before_touching_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "data"
            outside = base / "unrelated"
            (outside / "test").mkdir(parents=True)
            protected = outside / "test" / "sample.wav"
            protected.write_bytes(b"outside")
            save_profile(root, safe_word="test", phrase="Test", language="en", english_accent="mixed", tts_mode="hybrid")
            published = root / "trained_wake_words"
            published.mkdir()
            artifact = published / "test.tflite"
            artifact.write_bytes(b"model")
            (root / "openwakeword").mkdir()
            (root / "openwakeword/output").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinked parent"):
                delete_word(root, trained_dir=published, safe_word="test", confirmation="Test", workspace_paths=())
            self.assertEqual(protected.read_bytes(), b"outside")
            self.assertTrue(artifact.exists())

    def test_saved_word_activation_replaces_empty_working_scaffolding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            (data / "personal_samples").mkdir()
            saved = data / "wake_word_library" / "words" / "jarvis" / "assets"
            (saved / "personal_samples").mkdir(parents=True)
            (saved / "personal_samples" / "sample_0001.wav").write_bytes(b"saved-positive")
            (saved / "negative_samples").mkdir()
            (saved / "negative_samples" / "negative_0001.wav").write_bytes(b"saved-negative")

            result = activate_word(
                data,
                safe_word="jarvis",
                phrase="jarvis",
                language="en",
                english_accent="mixed",
                tts_mode="hybrid",
                workspace_paths=("personal_samples", "negative_samples"),
            )

            self.assertFalse(result["reused"])
            self.assertEqual((data / "personal_samples" / "sample_0001.wav").read_bytes(), b"saved-positive")
            self.assertEqual((data / "negative_samples" / "negative_0001.wav").read_bytes(), b"saved-negative")
            self.assertFalse((saved / "personal_samples").exists())
            self.assertFalse((saved / "negative_samples").exists())
            self.assertEqual(
                json.loads((data / "wake_word_library" / "active_word.json").read_text(encoding="utf-8"))["safe_word"],
                "jarvis",
            )

    def test_split_saved_word_data_merges_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            working = data / "personal_samples"
            working.mkdir()
            (working / "sample_0001.wav").write_bytes(b"working-positive")
            (working / "sample_0001.json").write_text('{"source":"working"}', encoding="utf-8")
            (working / "sample_0002.wav").write_bytes(b"same-positive")
            (working / "sample_0002.json").write_text('{"source":"same"}', encoding="utf-8")

            saved = data / "wake_word_library" / "words" / "jarvis" / "assets" / "personal_samples"
            saved.mkdir(parents=True)
            (saved / "sample_0001.wav").write_bytes(b"saved-positive")
            (saved / "sample_0001.json").write_text('{"source":"saved"}', encoding="utf-8")
            (saved / "sample_0002.wav").write_bytes(b"same-positive")
            (saved / "sample_0002.json").write_text('{"source":"same"}', encoding="utf-8")

            activate_word(
                data,
                safe_word="jarvis",
                phrase="jarvis",
                language="en",
                english_accent="mixed",
                tts_mode="hybrid",
                workspace_paths=("personal_samples",),
            )

            audio_paths = sorted(working.glob("*.wav"))
            self.assertEqual(len(audio_paths), 3)
            self.assertEqual(
                {path.read_bytes() for path in audio_paths},
                {b"working-positive", b"saved-positive", b"same-positive"},
            )
            recovered = working / "sample_0001.recovered-1.wav"
            self.assertEqual(recovered.read_bytes(), b"saved-positive")
            self.assertEqual(
                json.loads(recovered.with_suffix(".json").read_text(encoding="utf-8"))["source"],
                "saved",
            )
            self.assertFalse(saved.exists())

            before = {path.name: path.read_bytes() for path in working.iterdir() if path.is_file()}
            repeated = activate_word(
                data,
                safe_word="jarvis",
                phrase="jarvis",
                language="en",
                english_accent="mixed",
                tts_mode="hybrid",
                workspace_paths=("personal_samples",),
            )
            after = {path.name: path.read_bytes() for path in working.iterdir() if path.is_file()}
            self.assertTrue(repeated["reused"])
            self.assertEqual(after, before)

    def test_three_words_keep_independent_workspaces(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            trained = data / "trained_wake_words"
            (data / "personal_samples").mkdir()
            (data / "personal_samples" / "one.wav").write_bytes(b"one")

            def activate(safe_word: str) -> None:
                activate_word(
                    data,
                    safe_word=safe_word,
                    phrase=safe_word.replace("_", " "),
                    language="en",
                    english_accent="mixed",
                    tts_mode="hybrid",
                    workspace_paths=("personal_samples", "work"),
                )

            activate("word_one")
            activate("word_two")
            self.assertFalse((data / "personal_samples" / "one.wav").exists())
            (data / "personal_samples").mkdir()
            (data / "personal_samples" / "two.wav").write_bytes(b"two")
            activate("word_three")
            (data / "personal_samples").mkdir()
            (data / "personal_samples" / "three.wav").write_bytes(b"three")
            activate("word_one")

            self.assertEqual((data / "personal_samples" / "one.wav").read_bytes(), b"one")
            rows = list_words(data, trained_dir=trained, workspace_paths=("personal_samples", "work"))
            self.assertEqual({row["safe_word"] for row in rows}, {"word_one", "word_two", "word_three"})
            self.assertTrue(next(row for row in rows if row["safe_word"] == "word_one")["active"])

    def test_run_history_snapshots_published_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            trained = data / "trained_wake_words"
            trained.mkdir()
            (trained / "hey_tater.tflite").write_bytes(b"model-v1")
            (trained / "hey_tater.wake-bundle.json").write_text(json.dumps({"schema_version": 4, "wake_word": "hey tater"}), encoding="utf-8")
            summary = {"safe_word": "hey_tater", "wake_word": "hey tater", "completed_at": "2026-11-06T20:00:00+00:00", "overall": "Good", "models": []}
            record_run(data, trained_dir=trained, summary=summary, selected_models=["micro"], outcomes={"micro": 0})
            (trained / "hey_tater.tflite").write_bytes(b"model-v2")

            history = word_history(data, "hey_tater")
            self.assertEqual(len(history), 1)
            snapshot = data / "wake_word_library" / "words" / "hey_tater" / "runs" / history[0]["run_id"] / "artifacts" / "hey_tater.tflite"
            self.assertEqual(snapshot.read_bytes(), b"model-v1")


if __name__ == "__main__":
    unittest.main()
