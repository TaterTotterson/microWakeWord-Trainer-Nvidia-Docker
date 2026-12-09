import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "cli"
    / "calibrate_detector.py"
)
SPEC = importlib.util.spec_from_file_location("calibrate_detector", SCRIPT_PATH)
calibrate_detector = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(calibrate_detector)


def candidate(cutoff, window, recall, false_accepts_per_hour):
    return {
        "probability_cutoff": cutoff,
        "sliding_window_size": window,
        "recall": recall,
        "false_accepts_per_hour": false_accepts_per_hour,
    }


class CalibrationSelectionTests(unittest.TestCase):
    def test_defaults_are_conservative(self):
        self.assertEqual(calibrate_detector.DEFAULT_WINDOW_SIZES, [3, 4, 5, 6, 7])
        self.assertEqual(calibrate_detector.DEFAULT_CUTOFF_MIN, 0.90)
        self.assertEqual(calibrate_detector.DEFAULT_RECALL_MARGIN, 0.005)

    def test_prefers_zero_false_accepts_within_recall_margin(self):
        candidates = [
            candidate(0.95, 5, 0.99894, 0.103408),
            candidate(0.95, 6, 0.99744, 0.0),
            candidate(0.95, 7, 0.99554, 0.0),
        ]

        best, selected_limit = calibrate_detector._select_best_candidate(
            candidates,
            target_faph=0.25,
            recall_margin=0.005,
        )

        self.assertEqual(best["sliding_window_size"], 6)
        self.assertEqual(best["false_accepts_per_hour"], 0.0)
        self.assertEqual(selected_limit, 0.25)

    def test_does_not_trade_away_recall_beyond_margin(self):
        candidates = [
            candidate(0.95, 5, 0.99, 0.1),
            candidate(0.99, 6, 0.90, 0.0),
        ]

        best, _ = calibrate_detector._select_best_candidate(
            candidates,
            target_faph=0.25,
            recall_margin=0.005,
        )

        self.assertEqual(best["sliding_window_size"], 5)

    def test_uses_strictest_available_false_accept_tier(self):
        candidates = [
            candidate(0.95, 5, 0.99, 0.6),
            candidate(0.99, 6, 0.99, 1.5),
        ]

        best, selected_limit = calibrate_detector._select_best_candidate(
            candidates,
            target_faph=0.25,
            recall_margin=0.005,
        )

        self.assertEqual(best["false_accepts_per_hour"], 0.6)
        self.assertEqual(selected_limit, 0.75)

    def test_matches_the_best_available_quality_tier(self):
        high_recall = candidate(0.93, 5, 0.969, 1.45)
        good = candidate(0.98, 5, 0.957, 0.52)
        excellent = candidate(0.99, 5, 0.952, 0.20)
        near_silent = candidate(1.0, 5, 0.02, 0.0)
        best, _ = calibrate_detector._select_best_candidate(
            [high_recall, good, near_silent], target_faph=0.25
        )
        self.assertEqual(best, good)
        best, _ = calibrate_detector._select_best_candidate(
            [high_recall, good, excellent, near_silent], target_faph=0.25
        )
        self.assertEqual(best, excellent)
        best, _ = calibrate_detector._select_best_candidate(
            [high_recall, good, excellent, near_silent],
            target_faph=0.25, prefer_quality_tiers=False,
        )
        self.assertEqual(best, high_recall)

    def test_rejects_negative_recall_margin(self):
        with self.assertRaises(ValueError):
            calibrate_detector._select_best_candidate(
                [candidate(0.95, 6, 0.99, 0.0)],
                target_faph=0.25,
                recall_margin=-0.001,
            )


class ResourceStateModel:
    """Simulate a stream whose RESOURCE memory survives reset_all_variables."""

    def __init__(self, model_path, stride=None):
        self.model_path = model_path
        self.stride = 2 if stride is None else stride
        self.memory = 0.0
        self.model = SimpleNamespace(reset_all_variables=lambda: None)

    def predict_spectrogram(self, features):
        predictions = []
        for value in features[:, 0]:
            self.memory = .5 * self.memory + float(value)
            predictions.append(self.memory)
        return predictions


class StreamingIsolationTests(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, {
            "microwakeword.inference": SimpleNamespace(Model=ResourceStateModel)
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_recording_scores_do_not_depend_on_order(self):
        model = calibrate_detector.StreamingModel("saved.tflite")
        speech, silence = np.ones((8, 40)), np.zeros((8, 40))
        forward = calibrate_detector._predict_tracks(model, [speech, silence], "test")
        reverse = calibrate_detector._predict_tracks(model, [silence, speech], "test")
        np.testing.assert_array_equal(forward[0], reverse[1])
        np.testing.assert_array_equal(forward[1], reverse[0])
        np.testing.assert_array_equal(forward[1], np.zeros(8))

    def test_chunks_in_one_recording_preserve_memory_until_reset(self):
        model = calibrate_detector.StreamingModel(Path("saved.tflite"), stride=3)
        model.predict_spectrogram(np.ones((8, 40)))
        continuation = model.predict_spectrogram(np.zeros((8, 40)))
        self.assertGreater(continuation[0], 0)
        calibrate_detector.reset_stream(model)
        np.testing.assert_array_equal(model.predict_spectrogram(np.zeros((8, 40))), np.zeros(8))
        self.assertEqual(model.model_path, "saved.tflite")
        self.assertEqual(model.stride, 3)

    def test_calibration_cache_changes_with_reset_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, model = root / "config.yaml", root / "model.tflite"
            config.write_text("features: []\n")
            model.write_bytes(b"model")
            args = calibrate_detector.parse_args(["--training-config", str(config), "--model", str(model)])
            corrected = calibrate_detector.calibration_identity(args)
            with patch.object(calibrate_detector, "STREAM_RESET_POLICY", "reset-all-variables"):
                self.assertNotEqual(corrected, calibrate_detector.calibration_identity(args))


if __name__ == "__main__":
    unittest.main()
