from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

import mww_hard_negatives as mining

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scripts_macos" if (ROOT / "scripts_macos").is_dir() else "cli"
calibration = importlib.import_module(f"{PACKAGE}.calibrate_detector")


def report(recall=.99, faph=.2, near=.1, mode="validation"):
    return {"selected_metrics": {"recall": recall, "false_accepts_per_hour": faph, "near_miss_false_accept_rate": near}, "evaluation": {"positive_dataset": mode}}


class MiningTests(unittest.TestCase):
    def arguments(self, root):
        return mining.parser().parse_args(["refine", "--phrase", "hey tater", "--cache-dir", str(root / "cache"), "--training-config", str(root / "config.yaml"), "--source-dir", str(root / "sources")])

    def test_actual_wake_and_uncertain_spelling_cannot_become_negatives(self):
        for transcript in ("Hey Tater", "Hey Tator", "I said hey tater, turn it on", "hey later"):
            self.assertTrue(mining.possibly_wake(transcript, "hey_tater"), transcript)
        self.assertFalse(mining.possibly_wake("Please open the window", "hey tater"))

    def test_cache_tracks_phrase_sources_and_limits_but_not_base_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.arguments(Path(temporary))
            identity = mining.cache_identity(args, [])
            args.model = Path("newly-trained-model.tflite")
            self.assertEqual(identity, mining.cache_identity(args, []))
            args.phrase = "okay nabu"
            self.assertNotEqual(identity, mining.cache_identity(args, []))
            args.phrase = "hey tater"
            self.assertNotEqual(identity, mining.cache_identity(args, [{"path": "speech.wav", "mtime_ns": 1}]))
            args.max_hours = 1
            self.assertNotEqual(identity, mining.cache_identity(args, []))

    def test_cache_verifies_feature_contents_and_reuses_without_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.arguments(root)
            args.cache_dir.mkdir()
            path = args.cache_dir / "features.bin"
            path.write_bytes(b"verified features")
            identity = mining.cache_identity(args, [])
            manifest = {"status": "complete", "identity": identity, "accepted_clips": 16, "files": [{"path": path.name, "sha256": mining.digest(path)}]}
            mining.atomic_json(args.cache_dir / "manifest.json", manifest)
            with patch.object(mining, "mine", side_effect=AssertionError("Unexpected scan")) as scanner:
                mining.refine(args)
                scanner.assert_not_called()
            path.write_bytes(b"damaged features")
            self.assertIsNone(mining.cached_manifest(args, identity))

    def test_cached_provider_is_training_only_and_can_be_disabled(self):
        config = {"features": [{"features_dir": "positives", "truth": True}]}
        mining.attach_features(config, Path("/cache"), {"accepted_clips": 16})
        self.assertFalse(config["features"][-1]["truth"])
        self.assertEqual(Path(config["features"][-1]["features_dir"]).name, mining.FEATURE_NAME)
        mining.attach_features(config, Path("/cache"), None)
        self.assertEqual(config["features"], [{"features_dir": "positives", "truth": True}])

    def test_candidate_must_improve_false_wakes_and_preserve_recall(self):
        self.assertTrue(mining.improved(report(), report(faph=.1)))
        self.assertTrue(mining.improved(report(), report(near=.05)))
        self.assertFalse(mining.improved(report(), report()))
        self.assertFalse(mining.improved(report(), report(recall=.97, faph=0)))
        self.assertFalse(mining.improved(report(), report(faph=.3, near=0)))
        self.assertFalse(mining.improved(report(), report(faph=0, near=.2)))
        self.assertFalse(mining.improved(report(), report(faph=0, mode="testing")))

    def test_improved_average_cannot_hide_a_child_age_group_regression(self):
        baseline = {"young_child": {"recall": .98}, "adult": {"recall": .99}}
        self.assertFalse(mining.groups_preserved(baseline, {"young_child": {"recall": .90}, "adult": {"recall": 1}}))
        self.assertTrue(mining.groups_preserved(baseline, {"young_child": {"recall": .98}, "adult": {"recall": 1}}))

    def test_failed_refinement_keeps_the_exported_baseline_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.arguments(root)
            args.model = root / "trained_models/wakeword/tflite_stream_state_internal_quant/model.tflite"
            args.model.parent.mkdir(parents=True)
            args.model.write_bytes(b"baseline model")
            args.training_config.write_text(yaml.safe_dump({"train_dir": str(args.model.parent.parent), "features": []}))
            with patch.object(mining, "inventory", return_value=[{"path": "source.wav"}]), patch.object(mining, "cached_manifest", return_value=None), patch.object(mining, "mine", return_value={"accepted_clips": 16}), patch.object(mining, "calibrate", return_value=report()), patch.object(mining.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "train")):
                with self.assertRaises(subprocess.CalledProcessError):
                    mining.refine(args)
            self.assertEqual(args.model.read_bytes(), b"baseline model")

    def test_more_validation_examples_cannot_masquerade_as_an_improvement(self):
        before, after = report(), report(faph=0)
        before["evaluation"]["near_miss_tracks"] = 100
        after["evaluation"]["near_miss_tracks"] = 10
        self.assertFalse(mining.improved(before, after))

    def test_mining_does_not_stack_training_over_existing_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.arguments(Path(temporary))
            args.mine_only = True
            with patch.object(mining, "inventory", return_value=[{"path": "speech.wav"}]), patch.object(mining, "cached_manifest", return_value=None), patch.object(mining, "mine", return_value={"accepted_clips": 20}), patch.object(mining.subprocess, "run") as run:
                mining.refine(args)
                run.assert_not_called()

    def test_no_observed_validation_errors_skips_unnecessary_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.arguments(root)
            args.model = root / "trained_models/wakeword/tflite_stream_state_internal_quant/model.tflite"
            args.model.parent.mkdir(parents=True)
            args.model.write_bytes(b"baseline model")
            args.training_config.write_text(yaml.safe_dump({"train_dir": str(args.model.parent.parent), "features": []}))
            with patch.object(mining, "inventory", return_value=[{"path": "speech.wav"}]), patch.object(mining, "cached_manifest", return_value=None), patch.object(mining, "mine", return_value={"accepted_clips": 16}), patch.object(mining, "calibrate", return_value=report(faph=0, near=0)), patch.object(mining.subprocess, "run") as run:
                mining.refine(args)
                run.assert_not_called()
            self.assertEqual(args.model.read_bytes(), b"baseline model")

    def test_balances_large_and_small_background_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            large = Path(temporary).resolve() / "large"
            small = Path(temporary).resolve() / "small"
            for directory, total in ((large, 20), (small, 2)):
                directory.mkdir()
                for index in range(total):
                    (directory / f"{index}.wav").touch()

            inventory = mining.inventory([large, small, small])
            self.assertEqual(len(inventory), 22)
            self.assertEqual([Path(row["path"]).parent for row in inventory[:4]], [large, small, large, small])

    def test_scan_obeys_audio_candidate_and_per_file_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.arguments(root)
            args.source_dir[0].mkdir()
            for index in range(3):
                mining.write_wav(args.source_dir[0] / f"{index}.wav", np.sin(np.arange(320000) * (.02 + index * .003)) * 3000)
            args.max_hours = 20 / 3600
            args.max_candidates = 3
            fake = SimpleNamespace(stride=2, input_feature_slices=2, predict_spectrogram=lambda feature: np.full(len(feature) // 2, .95))
            resets = MagicMock()
            rows, stats = mining.scan(args, mining.inventory(args.source_dir), root / "staging", fake, resets, lambda pcm, **_: np.zeros((len(pcm) // 160, 40)))
            self.assertLessEqual(stats["scanned_hours"], args.max_hours)
            self.assertLessEqual(len(rows), 3)
            for source in {row["source"] for row in rows}:
                self.assertLessEqual(sum(row["source"] == source for row in rows), 2)
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(Path(row["path"]).is_file() for row in rows))
            self.assertGreater(resets.call_count, 0)

    def test_upstream_tuple_shape_configs_load_safely(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "saved.yaml"
            path.write_text(yaml.dump({"training_input_shape": (200, 40)}))
            self.assertEqual(mining.read_config(path)["training_input_shape"], [200, 40])

    def test_cuda_libraries_are_local_to_verification_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "lib/python3.12/site-packages/nvidia/cudnn/lib"
            library.mkdir(parents=True)
            with patch.dict("os.environ", {"LD_LIBRARY_PATH": "/training/libs"}):
                environment = mining.qa_environment(root / "bin/python")
                self.assertEqual(environment["LD_LIBRARY_PATH"], str(library) + ":/training/libs")

    def test_training_entrypoints_enable_both_steps_without_touching_tts(self):
        path = ROOT / ("train_microwakeword_macos.sh" if PACKAGE == "scripts_macos" else "cli/wake_word_sample_trainer")
        text = path.read_text()
        self.assertIn('mww_hard_negatives.py" prepare', text)
        self.assertIn('mww_hard_negatives.py" refine', text)
        self.assertIn('--include-near-misses --reuse-matching', text)


class NearMissCalibrationTests(unittest.TestCase):
    def test_missing_validation_cannot_borrow_the_testing_partition(self):
        handler = MagicMock()
        handler.get_data.return_value = ([], [], [])
        with self.assertRaises(RuntimeError):
            calibration._load_eval_sets(handler, {"batch_size": 2, "spectrogram_length": 100}, allow_testing=False)
        self.assertEqual([call.args[0] for call in handler.get_data.call_args_list], ["validation", "validation_ambient"])

    def test_near_misses_choose_a_better_threshold_within_recall_budget(self):
        rows = [dict(probability_cutoff=.95, sliding_window_size=5, recall=.99, false_accepts_per_hour=0, near_miss_false_accept_rate=.25),
                dict(probability_cutoff=.97, sliding_window_size=6, recall=.988, false_accepts_per_hour=.1, near_miss_false_accept_rate=0)]
        best, _ = calibration._select_best_candidate(rows, .25)
        self.assertEqual(best["probability_cutoff"], .97)

    def test_never_wake_threshold_cannot_win_on_zero_false_accepts(self):
        rows = [dict(probability_cutoff=.95, sliding_window_size=5, recall=.99, false_accepts_per_hour=.6),
                dict(probability_cutoff=1, sliding_window_size=6, recall=0, false_accepts_per_hour=0)]
        best, _ = calibration._select_best_candidate(rows, .25)
        self.assertEqual(best["recall"], .99)

    def test_near_miss_provider_reads_only_matching_held_out_split(self):
        positive, ambient, hard, mined = (MagicMock() for _ in range(4))
        hard.get_mode_size.return_value = 1
        hard.get_feature_generator.return_value = iter([np.zeros((100, 40))])
        config = {"spectrogram_length": 100, "features": [
            {"features_dir": "positive", "truth": True}, {"features_dir": "speech", "truth": False},
            {"features_dir": "/data/generated_negative_features", "truth": False},
            {"features_dir": "/data/mined_hard_negatives/mined_hard_negative_features", "truth": False}]}
        tracks, counts = calibration.load_near_misses(SimpleNamespace(feature_providers=[positive, ambient, hard, mined]), config, "validation", 512)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(counts, {"generated_negative_features": 1})
        self.assertEqual(hard.get_feature_generator.call_args.args[0], "validation")
        mined.get_feature_generator.assert_not_called()

if __name__ == "__main__":
    unittest.main()
