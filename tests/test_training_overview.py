import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training_overview import OverviewReader, build_overview


class TrainingOverviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = {"running": True, "exit_code": None, "safe_word": "hey_tater", "run_id": "first",
                      "selected_models": ["micro"], "log_lines": [],
                      "log_path": str(self.root / "recorder_training.log"),
                      "progress": {"stage": "worker", "label": "Checking speech", "current": 80, "total": 100}}
        self.log = "🎤 Generating 10 samples for 'hey tater' with hybrid TTS…\n===== Apple voice mix: 50% children =====\n"

    def snapshot(self, **updates):
        return build_overview(self.root, {**self.state, **updates}, log_text=self.log)

    def test_batch_percent_is_separate_from_accepted_samples_and_survives_refresh(self):
        final = self.root / ".wake_word_samples.build/final"
        final.mkdir(parents=True)
        for name in ("1.wav", "2.wav", "3.tmp.wav", ".hidden.wav", "metadata.jsonl"):
            (final / name).touch()
        raw = self.root / ".wake_word_samples.build/raw"
        raw.mkdir()
        (raw / "unchecked.wav").touch()
        first = self.snapshot()
        self.assertEqual(first["speech"]["accepted"], 2)
        self.assertEqual(first["speech"]["target"], 10)
        self.assertEqual(first["speech"]["percent"], 20)
        self.assertEqual([s["status"] for s in first["stages"]], ["complete", "running"] + ["pending"] * 6)
        self.assertEqual(self.snapshot(log_lines=[]), first)

    def test_completed_speech_remains_counted_after_staging_is_removed(self):
        self.log += "🧪 Building augmented feature sets…\n"
        result = self.snapshot()
        self.assertEqual(result["current_stage"], "features")
        self.assertEqual(result["speech"]["accepted"], 10)
        self.assertTrue(result["speech"]["complete"])

    def test_cached_corpus_count_and_selected_model_plan(self):
        corpus = self.root / "generated_samples"
        corpus.mkdir()
        (corpus / "1.wav").touch()
        self.log = "✅ Reusing generated samples for the same wake word and voice setup.\n"
        result = self.snapshot(selected_models=["open", "nano_gru"])
        self.assertEqual([s["stage"] for s in result["stages"]], ["setup", "speech", "open", "nano_gru", "results"])
        self.assertEqual(result["speech"]["accepted"], 1)
        self.assertEqual(result["speech"]["target"], 1)

    def test_failed_phase_does_not_mark_pending_work_complete(self):
        self.log += "🏋️ Starting model training and TFLite export…\n"
        result = self.snapshot(running=False, exit_code=1)
        self.assertEqual(result["current_stage"], "detector")
        self.assertEqual([s["status"] for s in result["stages"]], ["complete"] * 3 + ["failed"] + ["pending"] * 4)

    def test_companion_retry_skips_unrequested_speech_and_feature_work(self):
        self.log = "→ Retrying openWakeWord only; preserving completed MicroWakeWord\n===== openWakeWord second-stage model =====\n"
        result = self.snapshot(selected_models=["open"], retry_only=True)
        self.assertEqual([s["stage"] for s in result["stages"]], ["setup", "open", "results"])
        self.assertEqual(result["current_stage"], "open")
        self.assertIsNone(result["speech"])

    def test_run_header_is_not_treated_as_nano_work_and_negative_counts_do_not_replace_positive_target(self):
        self.log = "→ Selected models: MicroWakeWord, NanoWakeWord CNN\n" + self.log
        result = self.snapshot(selected_models=["micro", "nano_cnn"], log_lines=["CMD: negative --samples 400"])
        self.assertEqual(result["current_stage"], "speech")
        self.assertEqual(result["speech"]["target"], 10)
        self.assertEqual(result["stages"][-2]["status"], "pending")

    def test_success_and_idle_run(self):
        self.assertTrue(all(s["status"] == "complete" for s in self.snapshot(running=False, exit_code=0)["stages"]))
        self.assertEqual(build_overview(self.root, {"running": False, "exit_code": None}, log_text="")["stages"], [])

    def test_live_companion_banner_restores_context_for_generic_worker_updates(self):
        self.log += "📦 Packaging final model artifacts…\n"
        result = self.snapshot(selected_models=["micro", "open"], log_lines=["===== openWakeWord second-stage model ====="])
        self.assertEqual(result["current_stage"], "open")
        self.assertEqual(result["stages"][-2]["status"], "running")

    def test_hard_negative_tts_children_do_not_reset_positive_speech_progress(self):
        self.log += "🎭 Generating hard-negative TTS for: hey potato\n🎤 Generating 400 samples for 'hey potato' with hybrid TTS…\n✅ Generated 400 ensemble sample(s) in negatives\n"
        result = self.snapshot(progress={"stage": "tts", "label": "Generating wake-word speech · hey potato"})
        self.assertEqual(result["current_stage"], "features")
        self.assertEqual(result["speech"]["target"], 10)
        self.assertEqual(result["speech"]["accepted"], 10)
        self.assertTrue(result["speech"]["complete"])

    def test_completed_corpus_is_visible_during_shared_dataset_preparation_for_open_only(self):
        self.log += "✅ Generated 10 age-balanced samples: {}\n📚 Preparing augmentation datasets…\n"
        result = self.snapshot(selected_models=["open"])
        self.assertEqual(result["speech"]["accepted"], 10)
        self.assertTrue(result["speech"]["complete"])

    def test_cached_positive_target_is_not_replaced_by_a_negative_batch_target(self):
        corpus = self.root / "generated_samples"
        corpus.mkdir()
        for i in range(3):
            (corpus / f"{i}.wav").touch()
        self.log = "✅ Reusing generated samples for the same wake word and voice setup.\n🎭 Generating hard-negative TTS for: potato\nCMD: generator --samples 400\n"
        result = self.snapshot()
        self.assertEqual(result["speech"]["target"], 3)
        self.assertEqual(result["speech"]["accepted"], 3)

    def test_companion_negative_tts_does_not_regress_the_pipeline(self):
        self.log += "===== openWakeWord second-stage model =====\n"
        result = self.snapshot(selected_models=["micro", "open"], progress={"stage": "tts", "label": "Generating hard-negative speech"})
        self.assertEqual(result["current_stage"], "open")

    def test_english_verifier_is_listed_after_calibration_and_before_companions(self):
        result = self.snapshot(selected_models=["micro", "open"], language="en-US")
        keys = [stage["stage"] for stage in result["stages"]]
        self.assertEqual(keys[keys.index("calibration"):], ["calibration", "verifier", "open", "results"])
        self.assertEqual(result["stages"][keys.index("verifier")]["status"], "pending")

    def test_verifier_is_absent_for_non_english_training_and_boundary_runs(self):
        self.log += "→ Language: de\n"
        self.assertNotIn("verifier", [stage["stage"] for stage in self.snapshot()["stages"]])
        self.assertNotIn("verifier", [stage["stage"] for stage in self.snapshot(selected_models=["boundary"], language="en")["stages"]])

    def test_verifier_tts_and_replay_do_not_reset_the_pipeline(self):
        self.log += "📦 Packaging final model artifacts…\nTraining on-device wake verifier\n"
        self.log += "🎭 Generating hard-negative TTS for: hey tailor\n"
        self.log += "Room verifier replay: 75/300 sources\n"
        result = self.snapshot(progress={"stage": "tts", "label": "Generating sound-alikes"})
        self.assertEqual(result["current_stage"], "verifier")
        self.assertEqual(result["speech"]["target"], 10)

    def test_live_verifier_progress_can_advance_without_a_log_banner(self):
        result = self.snapshot(progress={"stage": "verifier", "label": "Replaying wake candidates"})
        self.assertEqual(result["current_stage"], "verifier")

    def test_failed_optional_verifier_is_visible_after_the_detector_was_saved(self):
        self.log += "Training on-device wake verifier\n⚠️ On-device verifier was not published. The trained wake detector is available.\n"
        result = self.snapshot(running=False, exit_code=0)
        statuses = {stage["stage"]: stage["status"] for stage in result["stages"]}
        self.assertEqual(statuses["detector"], "complete")
        self.assertEqual(statuses["verifier"], "failed")
        self.assertEqual(result["remaining"], 0)

    def test_reader_bounds_scans_and_new_run_bypasses_cache(self):
        reader = OverviewReader()
        with patch("training_overview.build_overview", return_value={"stages": []}) as build:
            reader.snapshot(self.root, self.state)
            reader.snapshot(self.root, self.state)
            self.assertEqual(build.call_count, 1)
            reader.snapshot(self.root, {**self.state, "run_id": "second"})
            self.assertEqual(build.call_count, 2)

    def test_appended_nvidia_log_does_not_complete_the_next_run(self):
        self.log = "===== Nvidia Docker Training Run =====\n✓ Training finished (exit_code=0)\n===== Nvidia Docker Training Run =====\n" + self.log
        result = self.snapshot()
        self.assertEqual(result["current_stage"], "speech")
        self.assertEqual(result["completed"], 1)

    def test_saved_log_offset_excludes_old_runs_and_stale_api_tail(self):
        previous = "✓ Training finished (exit_code=0)\n"
        path = Path(self.state["log_path"])
        path.write_text(previous + self.log)
        state = {**self.state, "log_offset": len(previous.encode()), "log_lines": [previous]}
        result = build_overview(self.root, state)
        self.assertEqual(result["current_stage"], "speech")
        self.assertEqual(result["completed"], 1)


if __name__ == "__main__":
    unittest.main()
