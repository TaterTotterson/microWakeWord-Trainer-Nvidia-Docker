from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from voice_mix import speaker_split

from room_verifier import (
    ACOUSTIC_ID, PROFILE_TYPE, KaldiPronunciations, Pronunciations,
    confusables, make_decoder, phone_table, phoneme_tokens, suggest_reject_phrases,
)
from train_room_verifier import (
    MIN_GENUINE_RECALL, REFIT_SELECTION, SCORER_SELECTION_RECALL, LinearScorer, Source, Window,
    anchor, background_crossings, background_scan_sources,
    calibration_point, decoder_options, ensure_room_piper_model, false_rejection_cutoff, fit,
    hard_room_rival_mask, hard_room_wake_weights, make_room, quality, room_piper_model, room_recall_cutoff, room_track,
    matched_room_differences, profile_selection_rank, refit_selection_rooms, reserve_refit_rooms,
    detector_and_verifier_room_quality, shared_room_quality, shared_room_rank,
    select_refit, select_rivals, sound_alike_groups, sound_alike_quality, sources,
    training_speech, verified_negatives,
)
from wake_bundle import load_bundle, publish_micro_wake_word, publish_wake_verifier


class RoomVerifierTrainingTests(unittest.TestCase):
    def test_candidates_compete_on_the_same_rooms_and_must_keep_genuine_wakes(self):
        labels = [True] * 30 + [False] * 30
        score_rows = [[.9, .9, .1] for _ in range(30)] + [[.9, .1, .1] for _ in range(30)]
        windows = [
            SimpleNamespace(source=SimpleNamespace(label=label))
            for label in labels
        ]
        selection = list(zip(windows, map(np.asarray, score_rows), strict=True))
        weights = np.eye(3)
        baseline, stronger, silent = [
            shared_room_quality(selection, (column, 0.0, 0.5))
            for column in weights
        ]
        self.assertGreater(shared_room_rank(stronger), shared_room_rank(baseline))
        self.assertGreater(shared_room_rank(stronger), shared_room_rank(silent))
        self.assertEqual(stronger["false_wakes_blocked"], 30)

    def test_pipeline_counts_include_room_examples_that_never_triggered(self):
        counts = {
            "test_room_base_genuine_clips": 50,
            "test_room_base_negative_clips": 40,
            "test_room_extra_genuine_clips": 5,
            "test_room_extra_negative_clips": 6,
        }
        events = {"genuine_wakes": 45, "genuine_wakes_kept": 43, "false_wakes": 9, "false_wakes_blocked": 7}
        result = detector_and_verifier_room_quality(counts, events, extra_rooms=False)
        self.assertEqual(result["genuine_clips"], 50)
        self.assertEqual(result["negative_clips"], 40)
        self.assertEqual(result["genuine_wakes_passed"], 43)
        self.assertEqual(result["false_wakes_passed"], 2)
        self.assertEqual(detector_and_verifier_room_quality(counts, events, extra_rooms=True)["negative_clips"], 46)

    def test_anchoring_uses_first_full_detector_window(self):
        self.assertEqual(anchor(np.array([0.1, 0.98, 0.98, 0.99, 0.999]), 2, 0.97, 2, 2),
                         (1280, True, 0.98))
        self.assertEqual(anchor(np.array([0.1, 0.7, 0.7]), 2, 0.97, 2, 2),
                         (1280, False, 0.7))
        self.assertFalse(anchor(np.array([0.96, 0.96, 1.0]), 3, 0.97, 2, 2)[1])

    def test_continuous_background_requires_a_new_crossing_and_cooldown(self):
        scores = np.full(150, 0.1)
        scores[4:14] = 0.98
        scores[20:24] = 0.98
        scores[80:84] = 0.98
        scores[145:148] = [0.96, 0.96, 1.0]
        self.assertEqual(list(background_crossings(scores, 3, 0.97, 2, 2)), [2560, 26880])
        self.assertEqual(list(background_crossings(scores[:2], 3, 0.97, 2, 2)), [])

    def test_background_chunks_and_previously_mined_recordings_share_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = next(f"room{i}" for i in range(100) if speaker_split(f"background:room{i}") == "test")
            for i in range(3):
                (root / f"{group}.s0_chunk{i}.48kHz.wav").touch()
            (root / "one.wav").touch()
            split = background_scan_sources([root, root], set())
            self.assertEqual(sum(len(items) for items in split.values()), 4)
            self.assertEqual(sum(source.identity == f"background:{group}" for source in split["test"]), 3)
            split = background_scan_sources([root], {f"background:{group}"})
            self.assertEqual(sum(source.identity == f"background:{group}" for source in split["train"]), 3)
            self.assertFalse(any(source.identity == f"background:{group}" for source in split["test"]))

    def test_phone_inventory_supports_pronunciation_variants(self):
        inventory = set(phone_table())
        self.assertEqual(phoneme_tokens("h ˈeɪ tˈeɪɾɚ", inventory), ("h", "eɪ", "t", "eɪ", "d", "ɚ"))
        self.assertEqual(phoneme_tokens("t͡ʃuːz", inventory), ("t͡ʃ", "u", "z"))
        self.assertEqual(phoneme_tokens("hˈeɪ nˈiːʲoʊ", inventory), ("h", "eɪ", "n", "i", "oʊ"))
        with self.assertRaises(ValueError):
            phoneme_tokens("ʀ", inventory)

    def test_bundled_kaldi_paths_match_the_firmware_and_support_user_phrases(self):
        pronunciation = KaldiPronunciations(["Hey Tater", "Hey Paper", "Hey Taylor", "Computer", "zyxwake"])
        self.assertEqual(pronunciation.tokens("Hey Paper"), ("h", "eɪ", "p", "eɪ", "p", "ɚ"))
        expected = [("h", "eɪ", "t", "eɪ", "t", "ɚ"),
                    ("h", "eɪ", "t", "eɪ", "d", "ɚ")]
        self.assertEqual(pronunciation.forms("Hey Tater"), expected)
        self.assertEqual(pronunciation.tokens("Computer"), ("k", "ə", "m", "p", "j", "u", "t", "ɚ"))
        with patch.object(Pronunciations, "tokens", return_value=("z", "i", "k", "s")) as fallback:
            self.assertEqual(pronunciation.tokens("zyxwake"), ("z", "i", "k", "s"))
            fallback.assert_called_once_with("zyxwake")

    def test_synthetic_only_validation_and_insufficient_evidence(self):
        examples = []
        for split in ("train", "validation", "test"):
            for label in (True, False):
                for i in range(40):
                    kind = "generated_wake" if label else "generated_negative"
                    source = Source(Path(f"{split}-{i}.wav"), label, split, kind, f"{split}-{i}", True)
                    example = np.array([float(label), (i % 4) * 0.1], dtype=np.float32)
                    examples.append((Window(
                        source, True, "room", np.empty(0),
                        background_group=f"{split}-background-{i % 4}",
                        impulse_group=f"{split}-impulse-{i % 4}",
                    ), example))
        weights, bias, cutoff, mode, cal, test, room = fit(examples)
        self.assertGreater(weights[0], 0)
        self.assertEqual(mode, "enforce")
        self.assertEqual(cal["genuine_wakes_kept"], 40)
        self.assertEqual(test["false_wakes_blocked"], 40)

        self.assertEqual(room["held_out"]["false_wakes_blocked"], 40)
        self.assertTrue(room["independent_rooms"])
        self.assertEqual(room["calibration_status"], "met")

        _, _, firmware_cutoff, firmware_mode, _, firmware_test, firmware_room = fit(examples, firmware_recipe=True)
        self.assertTrue(np.isfinite(firmware_cutoff))
        self.assertEqual(firmware_mode, "enforce")
        self.assertEqual(firmware_test["genuine_wakes_kept"], 40)
        self.assertEqual(firmware_test["false_wakes_blocked"], 40)
        self.assertEqual(firmware_room["fit_recipe"], "kaldi_class_balanced")

        changing_holdout_scores = [
            (event, feature - 10) if event.source.split == "test" else (event, feature)
            for event, feature in examples
        ]
        changed_weights, changed_bias, changed_cutoff, changed_mode, _, _, changed_room = fit(changing_holdout_scores)
        self.assertEqual((changed_weights, changed_bias, changed_cutoff), (weights, bias, cutoff))
        self.assertEqual(changed_room["fit_recipe"], room["fit_recipe"])
        self.assertEqual(changed_mode, "observe")

        no_room_negatives = [
            (Window(event.source, event.triggered, "clean", event.pcm), feature)
            if event.source.split == "test" and not event.source.label else (event, feature)
            for event, feature in examples
        ]
        _, _, _, mode, _, test, room = fit(no_room_negatives)
        self.assertEqual(mode, "observe")
        self.assertEqual(test["false_wakes_blocked"], 40)
        self.assertEqual(room["held_out"]["false_wakes"], 0)

    def test_refit_selection_keeps_the_baseline_on_ties_and_protects_noisier_wakes(self):
        baseline, conservative, paired = [
            LinearScorer(name, weights, 0.0, 0.0)
            for name, weights in zip(("matched_room", "conservative_refit", "same_room_refit"), np.eye(3))
        ]
        rows = np.array([[1, 1, -1], [-1, -1, -1], [1, 1, 1], [-1, -1, 1],
                         [-1, -1, -1], [1, -1, -1], [1, 1, -1]])
        labels = np.array([True] * 4 + [False] * 3)
        loud = np.array([True, True, False, False, True, False, False])
        winner, _ = select_refit(baseline, baseline, None, rows, labels, loud)
        self.assertIs(winner, baseline)
        winner, evidence = select_refit(baseline, conservative, paired, rows, labels, loud)
        self.assertIs(winner, conservative)
        self.assertEqual(evidence["paired"]["genuine_wakes_kept"], evidence["conservative"]["genuine_wakes_kept"])
        self.assertEqual(evidence["paired"]["noisier"]["genuine_wakes_kept"], 0)
        rows[0, 2] = 1
        winner, _ = select_refit(baseline, conservative, paired, rows, labels, loud)
        self.assertIs(winner, paired)

    def test_only_same_speaker_in_same_room_replay_forms_a_training_pair(self):
        source = Source(Path("wake.wav"), True, "train", "generated_wake", "speaker", True)
        wake = Window(source, True, "room", np.empty(0), 6, "background", "impulse", room_scene="scene")
        rival = replace(wake, source=replace(source, label=False))
        rows = [(event, None) for event in (
            wake, rival, replace(rival, room_scene="other scene"), replace(rival, triggered=False),
            replace(rival, source=replace(rival.source, identity="other speaker")),
        )]
        differences, weights = matched_room_differences(rows, np.array([[4.], [1.], [7.], [7.], [7.]]))
        np.testing.assert_array_equal(differences, [[3.]])
        np.testing.assert_array_equal(weights, [1.])

    def test_refit_room_reservation_and_independence(self):
        def source(name, kind):
            return Source(Path(name), False, "test", kind, name, True)

        beds = [source(f"bed{i}", "background") for i in range(12)]
        echoes = [source(f"echo{i}", "impulse") for i in range(12)]
        reserved_beds, reserved_echoes = reserve_refit_rooms(beds, echoes, {"bed0"})
        self.assertEqual(len(reserved_beds), 3)
        self.assertEqual(len(reserved_echoes), 4)
        self.assertNotIn("bed0", {item.identity for item in reserved_beds})
        self.assertEqual(reserve_refit_rooms(beds, echoes[:5], set()), ([], []))

        cohort = []
        for index in range(40):
            speaker = source(f"speaker{index % 4}", "piper_room")
            speaker = replace(speaker, label=index < 25, split=REFIT_SELECTION)
            event = Window(speaker, True, "room", np.empty(0), 6,
                           reserved_beds[index % 3].identity, reserved_echoes[index % 4].identity)
            cohort.append((event, np.array([float(speaker.label)])))
        self.assertTrue(refit_selection_rooms(cohort))
        for field in ("background_group", "impulse_group", "source"):
            previous = replace(cohort[0][0], source=replace(speaker, split="test", identity="new speaker"),
                               background_group="new background", impulse_group="new impulse")
            overlap = getattr(cohort[0][0], field)
            if field == "source":
                overlap = replace(overlap, split="test")
            previous = replace(previous, **{field: overlap})
            self.assertFalse(refit_selection_rooms(cohort + [(previous, np.array([0.]))]))

    def test_false_wake_cutoff_picks_strongest_recall_at_the_requested_rejection(self):
        labels = np.asarray([True] * 20 + [False] * 20)
        scores = np.asarray([0.55] * 5 + [0.8] * 15 + list(np.linspace(0.4, 0.7, 20)))
        chosen = false_rejection_cutoff(scores, labels, 0.7)
        stats = quality(scores, labels, chosen)
        self.assertEqual(stats["genuine_wakes_kept"], 15)
        self.assertEqual(stats["false_wakes_blocked"], 14)
        self.assertGreaterEqual(stats["false_wakes_blocked"] / stats["false_wakes"], 0.7)
        self.assertIsNone(false_rejection_cutoff(scores[:28], labels[:28], 0.7))

    def test_cutoff_protects_genuine_wakes_when_the_rejection_target_conflicts(self):
        labels = np.asarray([True] * 20 + [False] * 20)
        scores = np.asarray([.55] * 5 + [.8] * 15 + list(np.linspace(.4, .7, 20)))
        cutoff, _, status = calibration_point(scores, labels, scores, labels, list(range(20)), np.empty(0))
        self.assertEqual(status, "tradeoff")
        self.assertEqual(quality(scores, labels, cutoff)["genuine_wakes_kept"], 20)
        self.assertLess(quality(scores, labels, cutoff)["false_wakes_blocked"], 14)

    def test_background_scores_are_reported_outside_labeled_room_quality(self):
        examples = []
        for split in ("train", "validation", "test"):
            for label in (True, False):
                for i in range(30):
                    source = Source(Path(f"{split}-{label}-{i}.wav"), label, split, "generated_wake",
                                    f"{split}-{i}", True)
                    event = Window(source, True, "room", np.empty(0), background_group=f"shared-{i % 5}",
                                   impulse_group=f"{split}-impulse-{i % 5}")
                    examples.append((event, np.array([float(label)])))
        background = Source(Path("ambient.wav"), False, "test", "background", "room", True)
        examples.append((Window(background, True, "background", np.empty(0)), np.array([1.0])))
        _, _, _, mode, _, held_out, room = fit(examples)
        self.assertEqual(held_out["false_wakes"], 30)
        self.assertEqual(room["background_only"]["test"]["false_wakes"], 1)
        self.assertEqual(room["background_only"]["test"]["false_wakes_blocked"], 0)
        verified = Window(background, True, "verified_background", np.empty(0))
        changed = fit([*examples, (verified, np.array([-1.0]))])
        self.assertEqual(changed[5]["false_wakes"], 31)
        self.assertEqual(changed[6]["verified_background"]["test"]["false_wakes_blocked"], 1)
        self.assertEqual(changed[6]["verified_background"]["test"]["recording_groups"], 1)
        self.assertEqual(changed[6]["held_out"]["false_wakes"], 30)
        self.assertFalse(room["independent_rooms"])
        self.assertEqual(mode, "observe")

    def test_verified_false_triggers_are_phrase_bound_and_training_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            accepted_id, rejected_id = "a" * 64, "b" * 64
            manifest = {"status": "complete", "training_only": True, "phrase": "hello orbit", "clips": [
                {"id": identifier, "path": f"clips/{identifier}.wav",
                 "source": f"/background/living_room.s0_chunk{index}.wav",
                 "verification": {"accepted": index == 0, "transcript": "hello border"}}
                for index, identifier in enumerate((accepted_id, rejected_id))
            ]}
            for identifier in (accepted_id, rejected_id):
                (root / "clips" / f"{identifier}.wav").touch()
            (root / "manifest.json").write_text(json.dumps(manifest))
            accepted, = verified_negatives(root, "Hello Orbit")
            self.assertEqual(accepted.path.name, f"{accepted_id}.wav")
            self.assertEqual(accepted.split, "train")
            self.assertEqual(accepted.identity, "background:living_room")
            self.assertFalse(accepted.label)
            self.assertEqual(verified_negatives(root, "Computer"), [])

    def test_enforce_uses_independent_minimum_rates_when_room_blocking_goal_is_missed(self):
        rows = []
        for split in ("train", "validation", "test"):
            for label in (True, False):
                for i in range(40):
                    source = Source(Path(f"{split}-{label}-{i}.wav"), label, split, "generated_wake",
                                    f"{split}-{label}-{i}", True)
                    score = float(label or (split in {"validation", "test"} and i < 20))
                    window = Window(source, True, "room", np.empty(0),
                                    background_group=f"{split}-bed-{i % 4}", impulse_group=f"{split}-ir-{i % 4}")
                    rows.append((window, np.array([score])))
        _, _, _, mode, _, held_out, room = fit(rows)
        self.assertEqual(held_out["genuine_wakes_kept"], 40)
        self.assertEqual(held_out["false_wakes_blocked"], 20)
        self.assertEqual(room["genuine_recall_target"], 0.90)
        self.assertEqual(room["false_block_target"], 0.70)
        self.assertEqual(room["enforce_false_block_minimum"], 0.30)
        self.assertEqual(room["calibration_status"], "tradeoff")
        self.assertTrue(all(room["enforcement_checks"].values()))
        self.assertEqual(mode, "enforce")

        misses = {f"test-False-{i}" for i in range(32)}
        fewer_blocks = [(event, np.array([1.0]) if event.source.identity in misses else feature)
                        for event, feature in rows]
        _, _, _, mode, _, held_out, room = fit(fewer_blocks)
        self.assertEqual(held_out["false_wakes_blocked"], 8)
        self.assertFalse(room["enforcement_checks"]["held_out"])
        self.assertEqual(mode, "observe")

        genuine_misses = {f"test-True-{i}" for i in range(5)}
        fewer_wakes = [(event, np.array([0.0]) if event.source.identity in genuine_misses else feature)
                       for event, feature in rows]
        _, _, _, mode, _, held_out, room = fit(fewer_wakes)
        self.assertEqual(held_out["genuine_wakes_kept"], 35)
        self.assertFalse(room["enforcement_checks"]["held_out"])
        self.assertEqual(mode, "observe")

    def test_young_child_loud_room_gate_measures_the_subgroup_separately(self):
        rows = []
        for split in ("train", "validation", "test"):
            for label in (True, False):
                for i in range(100):
                    age = "young_child" if i < 20 else "adult"
                    snr = 6 if i < 20 else 12
                    source = Source(Path(f"{split}-{label}-{i}.wav"), label, split, "generated_wake",
                                    f"{split}-{label}-{i}", True, age_group=age)
                    score = 1.0 if label else 0.0
                    if label and split == "test" and i < 3:
                        score = -1.0
                    window = Window(source, True, "room", np.empty(0), snr,
                                    background_group=f"{split}-bed-{i % 4}", impulse_group=f"{split}-ir-{i % 4}")
                    rows.append((window, np.array([score])))
        _, _, cutoff, mode, _, held_out, room = fit(rows)
        self.assertTrue(np.isfinite(cutoff))
        self.assertEqual(held_out["genuine_wakes_kept"], 97)
        self.assertEqual(mode, "observe")
        self.assertFalse(room["enforcement_checks"]["young_children"])
        self.assertTrue(room["enforcement_checks"]["independent_rooms"])
        young = room["young_child_loud"]
        self.assertTrue(young["holdout_evidence_sufficient"])
        self.assertEqual(young["held_out_voices"], 20)
        self.assertEqual(young["held_out"]["genuine_wakes_kept"], 17)
        self.assertEqual(young["threshold_calibration"]["genuine_wakes_kept"], 20)

    def test_room_cutoff_counts_a_weak_voice_once_even_with_many_loud_replays(self):
        scores = np.asarray([0.3, -0.8, *np.repeat(0.9, 90), 0.2, 0.1])
        voices = ["quiet", "quiet", *(["loud"] * 90), "third", "fourth"]
        cutoff = room_recall_cutoff(scores, voices)
        self.assertAlmostEqual(cutoff, -0.80001)
        # More versions of a strong voice do not lift the threshold.
        self.assertEqual(room_recall_cutoff(np.tile(scores, 4), voices * 4), cutoff)
        self.assertIsNone(room_recall_cutoff(np.array([]), []))
        self.assertAlmostEqual(room_recall_cutoff(np.array([0.3, -0.6]), [None, None]), -0.60001)

    def test_room_cutoff_preserves_the_recall_target_with_many_voices(self):
        scores = np.linspace(-1, 1, 200)
        voices = [f"voice-{i}" for i in range(len(scores))]
        cutoff = room_recall_cutoff(scores, voices)
        misses = int(np.count_nonzero(scores < cutoff))
        self.assertGreater(misses, 0)
        self.assertEqual(MIN_GENUINE_RECALL, 0.90)
        self.assertLessEqual(misses, 20)
        selection_cutoff = room_recall_cutoff(scores, voices, SCORER_SELECTION_RECALL)
        self.assertEqual(SCORER_SELECTION_RECALL, 0.95)
        self.assertLess(selection_cutoff, cutoff)
        self.assertLessEqual(int(np.count_nonzero(scores < selection_cutoff)), 10)

    def test_room_render_preserves_the_background_before_both_utterances(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bed = root / "background.wav"
            impulse = root / "room.wav"
            rng = np.random.default_rng(32)
            sf.write(bed, rng.uniform(-0.1, 0.1, 64000), 16000)
            sf.write(impulse, np.array([.5, .2, .1]), 16000)
            ambient = [Source(bed, False, "train", "background", "track-1", True)]
            rooms = [Source(impulse, False, "train", "impulse", "room-1", True)]
            room = make_room(ambient, rooms, [], 20, 6)
            self.assertIsNotNone(room)
            first = room_track(np.ones(2400, dtype=np.float32) * .1, room)
            second = room_track(np.ones(3200, dtype=np.float32) * .4, room)
            np.testing.assert_array_equal(first[:room.onset], second[:room.onset])
            np.testing.assert_array_equal(first[:room.onset], room.track[:room.onset])
            self.assertEqual(first.shape, second.shape)

    def test_training_speech_excludes_wake_text_and_evaluation_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "speech.jsonl"
            rows = [
                {"path": "conversation.wav", "speaker_id": "a", "split": "train", "text": "Is dinner ready?"},
                {"path": "wake.wav", "speaker_id": "b", "split": "train", "text": "Hey, Tater! Turn on the lights."},
                {"path": "holdout.wav", "speaker_id": "c", "split": "test", "text": "It is late."},
                {"path": "unlabelled.wav", "speaker_id": "d", "split": "train"},
            ]
            for row in rows:
                (root / row["path"]).touch()
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            accepted, = training_speech(manifest, "Hey Tater")
            self.assertEqual(accepted.path, root / "conversation.wav")
            self.assertEqual(accepted.split, "train")

    def test_piper_room_bank_uses_only_local_english_multispeaker_onnx(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice = root / "piper-sample-generator" / "voices" / "en_US-libritts_r-medium.onnx"
            voice.parent.mkdir(parents=True)
            voice.touch()
            settings = Path(str(voice) + ".json")
            settings.write_text(json.dumps({"language": {"family": "en"}, "num_speakers": 904}))
            args = SimpleNamespace(data_dir=root, room_piper_model=None, piper_model=[str(root / "legacy.pt")])
            self.assertEqual(room_piper_model(args), voice)
            settings.write_text(json.dumps({"language": {"family": "en"}, "num_speakers": 1}))
            self.assertIsNone(room_piper_model(args))

    def test_fresh_room_piper_setup_verifies_and_caches_both_files(self):
        with tempfile.TemporaryDirectory() as directory, patch("dataset_download.ensure_download") as download:
            root = Path(directory)
            args = SimpleNamespace(data_dir=root, room_piper_model=None, piper_model=[])
            download.side_effect = lambda url, path, **kwargs: path
            model = ensure_room_piper_model(args)
            self.assertEqual(model, root / ".cache/verifier_piper/en_US-libritts_r-medium.onnx")
            self.assertEqual([item.args[1].name for item in download.call_args_list],
                             ["en_US-libritts_r-medium.onnx.json", model.name])
            self.assertTrue(all(len(item.kwargs["sha256"]) == 64 for item in download.call_args_list))

    def test_generated_phrase_names_survive_the_combined_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            combined = root / "combined"
            combined.mkdir()
            (root / ".generation_manifest.json").write_text(json.dumps({"signature": {"phrases": ["hello border"]}}))
            digest = hashlib.sha256(b"hello border").hexdigest()[:8]
            path = combined / f"hello_border_{digest}_0000.wav"
            path.touch()
            self.assertEqual(sources(combined, "generated_negative", False)[0].phrase, "hello border")

    def test_rival_mining_uses_training_triggers_only_for_custom_phrases(self):
        class Phones:
            def tokens(self, phrase):
                return tuple(phrase.split())

            def variants(self, phrase):
                return [[ord(char) - ord("a") for char in phrase if char.isalpha()]]

        events = []
        for phrase, split, triggered in [
            ("hello border", "train", True), ("hello odor", "train", False),
            ("hello corner", "test", True), ("hello order", "validation", True),
        ]:
            source = Source(Path("rival.wav"), False, split, "generated_negative", "voice", True, phrase)
            events.append(Window(source, triggered, "room", np.empty(0)))
        rivals = select_rivals(events, ["hello odor", "hello louder"], "hello orbit", Phones())
        self.assertEqual(rivals, ["hello border", "hello odor", "hello louder"])
        self.assertTrue(make_decoder("hello orbit", rivals, Phones()))

    def test_rival_mining_uses_distinct_room_voices_and_combines_spellings(self):
        class Phones:
            def tokens(self, phrase):
                return tuple(phrase.replace("taylor", "tailor").split())

        def trigger(name, identity, condition):
            source = Source(Path("rival.wav"), False, "train", "generated_negative", identity, True, name)
            return Window(source, True, condition, np.empty(0))

        repeated = [trigger("hey gator", "speaker-1", "room")] * 20
        alternate = [trigger("hey tailor", "speaker-2", "room"),
                     trigger("hey taylor", "speaker-3", "room"),
                     trigger("hey paper", "speaker-4", "clean")]
        selected = select_rivals(repeated + alternate, ["hey paper", "hey tailor", "hey gator"],
                                "hey tater", Phones())
        self.assertEqual(selected, ["hey tailor", "hey gator", "hey paper"])
        examples = [(row, np.empty(0)) for row in alternate]
        self.assertEqual(hard_room_rival_mask(examples, ["hey tailor", "hey paper"], Phones()).tolist(),
                         [True, True, False])

    def test_hard_room_wake_weights_use_only_genuine_training_crossings_for_quantile(self):
        def example(label, condition, score, *, split="train", triggered=True):
            source = Source(Path("room.wav"), label, split, "generated_wake", "voice", True)
            return (Window(source, triggered, condition, np.empty(0)), np.array([score]))

        rows = [example(True, "room", i) for i in range(20)]
        rows.extend([
            example(False, "room", -100), example(True, "clean", -100),
            example(True, "room", -100, split="validation"),
            example(True, "room", -100, triggered=False),
        ])
        scores = np.array([feature[0] for _, feature in rows])
        weights = np.full(len(rows), 1.5)
        expected = weights.copy()
        expected[:5] *= 2
        np.testing.assert_equal(hard_room_wake_weights(rows, scores, weights), expected)
        self.assertIsNone(hard_room_wake_weights(rows[1:], scores[1:], weights[1:]))

    def test_rival_calibration_weights_phrases_voices_and_rooms_equally(self):
        rows, scores = [], []

        def add(phrase, voice, room, count, blocked):
            source = Source(Path("rival.wav"), False, "validation", "generated_negative", voice, True, phrase)
            window = Window(source, True, "room", np.empty(0), background_group=room, impulse_group="ir")
            rows.extend([(window, np.empty(0))] * count)
            scores.extend([-1 if blocked else 1] * count)

        add("Hey Paper", "speaker-1", "kitchen", 20, False)
        add("Hey Paper", "speaker-1", "living room", 1, True)
        add("Hey Paper", "speaker-2", "kitchen", 1, True)
        add("Hey Paper", "speaker-3", "living room", 1, True)
        add("Hey Trader", "speaker-1", "kitchen", 1, True)
        add("Hey Trader", "speaker-2", "living room", 1, False)
        add("Hey Trader", "speaker-3", "living room", 1, False)
        add("Hey Tailor", "speaker-3", "living room", 1, True)
        result = sound_alike_quality(sound_alike_groups(rows), scores, 0)
        self.assertEqual(set(result["phrases"]), {"hey paper", "hey trader"})
        self.assertAlmostEqual(result["phrases"]["hey paper"]["balanced_block_rate"], 5 / 6)
        self.assertAlmostEqual(result["balanced_block_rate"], 7 / 12)

    def test_profile_selection_uses_rival_balance_before_total_blocks_but_keeps_quality_gate(self):
        def rank(passes, blocked, balanced):
            return profile_selection_rank({
                "calibration_fit_rank": (passes, blocked, blocked + 3, 20),
                "sound_alikes": {"selection_block_rate": balanced},
            }, False)

        self.assertGreater(rank(False, 47, .65), rank(False, 50, .58))
        self.assertGreater(rank(True, 40, .49), rank(False, 47, .65))
        self.assertGreater(rank(False, 50, None), rank(False, 47, None))

    def test_custom_rival_list_can_prioritize_confirmed_background_transcripts(self):
        class Phones:
            def tokens(self, phrase):
                return tuple(phrase.casefold().split())

            def variants(self, phrase):
                return [[ord(char) - ord("a") for char in phrase.lower() if char.isalpha()]]

        generated = ["hello " + word for word in ("order", "odor", "more", "other", "over",
                                                    "offer", "older", "orbiting", "oyster")]
        windows = []
        for name in generated:
            source = Source(Path("rival.wav"), False, "train", "generated_negative", "speaker", True, name)
            windows.append(Window(source, True, "room", np.empty(0)))
        for split, transcript in (("train", "hello border please"), ("test", "hello corner now")):
            source = Source(Path("ambient.wav"), False, split, "background", split, True, transcript)
            windows.append(Window(source, True, "verified_background", np.empty(0)))
        options = decoder_options("Hello Orbit", generated, windows, Phones())
        self.assertEqual([strategy for strategy, _, _ in options], ["room_mined", "recording_mined"])
        self.assertEqual(options[1][1][0], "hello border")
        self.assertNotIn("hello border", options[0][1])
        self.assertNotIn("hello corner", options[1][1])

    def test_hey_tater_and_custom_words_use_the_same_rival_options(self):
        class Phones:
            def tokens(self, phrase):
                return tuple(phrase.casefold().split())

            def variants(self, phrase):
                return [[ord(char) - ord("a") for char in phrase.lower() if char.isalpha()]]

        examples = (
            ("Hey Tater", "hey hater", "hey paper"),
            ("Hello Orbit", "hello odor", "hello border"),
        )
        for phrase, automatic, supplied in examples:
            with self.subTest(phrase=phrase):
                options = decoder_options(phrase, [automatic], [], Phones())
                self.assertEqual([(strategy, rivals) for strategy, rivals, _ in options],
                                 [("room_mined", [automatic])])
                options = decoder_options(phrase, [automatic, supplied], [], Phones(), user_rivals=[supplied])
                self.assertEqual([(strategy, rivals) for strategy, rivals, _ in options],
                                 [("room_mined", [automatic, supplied]), ("user_rivals", [supplied])])

    def test_confusable_search_skips_an_unsupported_synthesized_phrase(self):
        class Phones:
            def tokens(self, phrase):
                if phrase == "honey orbit":
                    raise ValueError("unsupported combined pronunciation")
                return tuple(phrase.replace(" ", ""))

        with patch("room_verifier.CONFUSABLE_WORDS", ("honey", "border", "odor")):
            rivals = confusables("hello orbit", Phones())
        self.assertGreaterEqual(len(rivals), 2)
        self.assertNotIn("honey orbit", rivals)

    def test_reject_suggestions_diversify_ties_without_forcing_a_first_word_change(self):
        phonemizer = SimpleNamespace(tokens=lambda phrase: tuple(phrase.split()))
        same_opening = ["hey gator", "hey hater", "hey later", "hey tailor", "hey waiter"]
        with patch("room_verifier.Pronunciations", return_value=phonemizer):
            with patch("room_verifier.confusables", return_value=[*same_opening, "day tater", "ray tater"]):
                choices = suggest_reject_phrases("Hey Tater")
                self.assertEqual(len(choices), 3)
                self.assertTrue(set(choices).intersection({"day tater", "ray tater"}))
            with patch("room_verifier.confusables", return_value=[*same_opening, "good morning tater"]):
                self.assertEqual(suggest_reject_phrases("Hey Tater"), same_opening[:3])
        self.assertEqual(suggest_reject_phrases("Bon matin", "fr"), [])

    def test_profile_publication_requires_exact_detector_and_uses_verified_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            detector = root / "hello_orbit.tflite"
            detector.write_bytes(b"original detector")
            publish_micro_wake_word(trained_dir=root, safe_word="hello_orbit",
                                    phrase="Hello Orbit", metadata={}, model_path=detector)
            staging = root / "scratch"
            staging.mkdir()
            profile = staging / "hello_orbit.verifier.json"
            body = {"wake_word": "hello orbit", "version": 1, "type": PROFILE_TYPE,
                    "detector_sha256": hashlib.sha256(detector.read_bytes()).hexdigest(),
                    "acoustic_sha256": ACOUSTIC_ID, "recommended_mode": "observe"}
            profile.write_text(json.dumps({**body, "detector_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):
                publish_wake_verifier(trained_dir=root, safe_word="hello_orbit", model_path=profile)
            self.assertNotIn("wake_verifier", load_bundle(root, "hello_orbit"))

            profile.write_text(json.dumps(body), encoding="utf-8")
            publish_wake_verifier(trained_dir=root, safe_word="hello_orbit", model_path=profile)
            registered = load_bundle(root, "hello_orbit")["wake_verifier"]
            asset = root / registered["model"]
            self.assertEqual(json.loads(asset.read_text()), body)
            self.assertEqual(registered["model_sha256"], hashlib.sha256(asset.read_bytes()).hexdigest())
            self.assertEqual(registered["recommended_mode"], "observe")

            publish_micro_wake_word(trained_dir=root, safe_word="hello_orbit",
                                    phrase="Hello Orbit", metadata={}, model_path=detector)
            self.assertIn("wake_verifier", load_bundle(root, "hello_orbit"))
            detector.write_bytes(b"replacement detector")
            publish_micro_wake_word(trained_dir=root, safe_word="hello_orbit",
                                    phrase="Hello Orbit", metadata={}, model_path=detector)
            self.assertNotIn("wake_verifier", load_bundle(root, "hello_orbit"))
            self.assertFalse(asset.exists())


if __name__ == "__main__":
    unittest.main()
