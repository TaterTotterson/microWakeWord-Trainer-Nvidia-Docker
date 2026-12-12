from __future__ import annotations

from array import array
from collections import Counter, defaultdict
import ast
import glob
import os
import random
import sys
import types
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from cli import child_voice_data as data
from cli import tts_balanced
from cli import tts_generate_samples as tts_generator
from cli.tts_generate_samples import Generator, qwen_descriptions
from voice_mix import AGE_WEIGHTS, SAMPLE_METADATA_NAME, apply_speaker_splits, read_sample_metadata, speaker_split, weighted_counts


def tone(path: Path, frequency=220, seconds=2.4):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = array("h", (round(5000 * math.sin(2 * math.pi * frequency * i / 16000)) for i in range(round(seconds * 16000))))
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(samples.tobytes())


def fixture_pool(root):
    rows = []
    for group, age in (("young_child", 6), ("older_child", 10), ("teen", 15), ("adult", 25)):
        for index in range(3):
            identity = f"speechocean:{group}-{index}"
            relative = f"references/{group}-{index}.wav"
            tone(root / "child-voices" / relative, frequency=200 + index)
            rows.append({"id": f"{group}-{index}", "speaker_id": identity, "path": relative, "text": "This is the actual reference transcript.", "dataset": "speechocean", "age": age, "age_group": group, "split": speaker_split(identity), "size": (root / "child-voices" / relative).stat().st_size})
    manifest = {"version": data.DATA_VERSION, "identity": "fixture-pool", "sources": data.SOURCES, "references": rows, "speaker_counts": {"jibo": 3, "speechocean": 9}, "age_group_speakers": {group: 3 for group in AGE_WEIGHTS}}
    (root / "child-voices" / "manifest.json").write_text(json.dumps(manifest))
    (root / "child-voices" / "ATTRIBUTION.txt").write_text("Fixture attribution\n")
    return manifest


class FakeBalancedGenerator(Generator):
    def __init__(self, args):
        super().__init__(args)
        self.calls = []
        self.reject_first_young = False
        self.reject_all_young = False
        self.serial = 0

    def engines(self):
        return ["qwen3", "pocket"]

    def generate_balanced_batch(self, engine, group, kind, count, prefix, *, refill=False):
        self.calls.append((engine, group, kind, prefix))
        destination = self.raw_dir / f"{engine}-{group}-{kind}-{prefix}"
        destination.mkdir(parents=True)
        entries = self._balanced_entries(engine, group, kind, count + 1, destination, prefix)
        paths = []
        for entry in entries:
            path = destination / f"{entry['id']}.wav"
            self.serial += 1
            tone(path, frequency=200 + self.serial, seconds=0.8)
            paths.append(path)
        return entries, paths

    def qualify_direct_candidates(self, engine, entries, paths, prefix=""):
        if "young_child" in prefix and (self.reject_all_young or (self.reject_first_young and "main" in prefix)):
            return []
        return paths


class ChildVoiceMixTests(unittest.TestCase):
    def arguments(self, root, samples=40):
        return SimpleNamespace(phrase="hey tater", language="en", english_accent="mixed", tts_mode="hybrid", child_voice_mix="balanced", samples=samples, batch_size=2, voice_count=128, data_dir=root, output_dir=root / "smoke", ffmpeg=shutil.which("ffmpeg") or "ffmpeg", piper_models=[])

    def test_age_quotas_round_to_exact_total(self):
        self.assertEqual(weighted_counts(50000, AGE_WEIGHTS), {"young_child": 12500, "older_child": 12500, "teen": 5000, "adult": 20000})
        for total in range(1, 151):
            counts = weighted_counts(total, AGE_WEIGHTS)
            self.assertEqual(sum(counts.values()), total)
            for key, weight in AGE_WEIGHTS.items():
                self.assertLessEqual(abs(counts[key] - total * weight / 100), 1)

    def test_reference_selector_cycles_speakers_before_repeating(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture_pool(root)
            pool = data.ReferencePool(root, manifest)
            selected = [pool.select("older_child", index) for index in range(6)]
            self.assertEqual(len({row["speaker_id"] for row in selected[:3]}), 3)
            self.assertEqual([row["speaker_id"] for row in selected[:3]], [row["speaker_id"] for row in selected[3:]])
            self.assertTrue(all(row["text"] != "hey tater." for row in selected))

    def test_small_designed_batches_cover_genders_and_ages(self):
        rows = qwen_descriptions("English", 6, age_group="young_child")
        self.assertEqual(sum(" female speaker" in row for row in rows), 3)
        self.assertEqual(sum(" male speaker" in row for row in rows), 3)
        for age in ("four", "six", "seven"):
            self.assertEqual(sum(f"about {age} years old" in row for row in rows), 2)

    def test_reference_cloning_uses_native_workers_and_bounded_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture_pool(root)
            args = self.arguments(root)
            args.batch_size = 100
            instance = Generator(args)
            instance.balanced_attempts = Counter()
            instance.balanced_carriers = defaultdict(list)
            instance.child_reference_pool = data.ReferencePool(root, manifest)
            for engine, worker, flag, batch_size in (
                ("qwen3", "tts_qwen_worker.py", "--batch-size", 4),
                ("pocket", "tts_pocket_worker.py", None, None),
            ):
                with self.subTest(engine=engine), patch.object(instance, "ensure_environment", return_value=Path(sys.executable)), patch.object(instance, "run_balanced_command") as run:
                    entries, _ = instance.generate_balanced_batch(engine, "young_child", "clone", 1, "smoke")
                    command = run.call_args.args[0]
                    self.assertTrue(any(str(part).endswith(worker) for part in command))
                    self.assertFalse(any("mlx" in str(part) for part in command))
                    if flag:
                        self.assertEqual(command[command.index(flag)+1], str(batch_size))
                    self.assertTrue(all(Path(entry["ref_audio"]).is_file() for entry in entries))
                    self.assertTrue(all(entry["ref_text"] == "This is the actual reference transcript." for entry in entries))

    def test_nvidia_wav_loader_obeys_source_speaker_splits(self):
        script = Path(__file__).resolve().parents[1] / "cli/wake_word_sample_augmenter"
        tree = ast.parse(script.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "bind_wav_generator")
        loaded = []

        class Audio:
            def __init__(self, path):
                self.path = path
            def astype(self, *_args, **_kwargs):
                return self.path

        def load_audio(path, **kwargs):
            loaded.append(Path(path).name)
            return Audio(Path(path).name), 16000

        namespace = {"Clips": object, "Path": Path, "read_sample_metadata": read_sample_metadata, "glob": glob, "os": os, "random": random, "types": types, "librosa": SimpleNamespace(load=load_audio), "np": SimpleNamespace(float32=float)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for index, split in enumerate(("train", "validation", "test")):
                path = root/f"{index}.wav"
                path.touch()
                rows.append({"file": path.name, "speaker_id": f"child:{index}", "split": split})
            (root/SAMPLE_METADATA_NAME).write_text("".join(json.dumps(row)+"\n" for row in rows))
            clips = SimpleNamespace(clips=[str(root/row["file"]) for row in rows], split_clips={})
            apply_speaker_splits(clips, root)
            namespace["bind_wav_generator"](clips, str(root))
            for row in rows:
                self.assertEqual(list(clips.audio_generator(row["split"])), [row["file"]])

    def test_jibo_uses_complete_utterances_and_excludes_bad_boundaries(self):
        rows = data.jibo_segments("1\t4\tI brush my teeth.\n5\t5\tZERO LENGTH IS BAD.\n6\t8\t[inaudible]\n9\t11\tA B\n12\t30\tTHIS IS A VERY LONG TURN.\nNaN\t4\tINVALID NUMERIC BOUNDARY.\n")
        self.assertEqual(rows, [{"start": 1.0, "end": 4.0, "text": "I brush my teeth."}])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for float WAV conversion")
    def test_float_wav_reference_conversion_preserves_timestamp_duration(self):
        rate = 16000
        raw = b"".join(struct.pack("<f", 0.1 * math.sin(2 * math.pi * 300 * i / rate)) for i in range(rate * 4))
        fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
        audio = b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference.wav"
            result = data.write_reference(audio, path, 0.5, 3.0)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result["duration"], 2.5, places=3)
            with wave.open(str(path)) as stream:
                self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()), (1, 2, 16000))

    def test_metadata_rejects_speaker_leakage_and_replaces_random_clip_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"file": f"{index}.wav", "speaker_id": "jibo:235", "split": "validation"} for index in range(3)]
            path = root / SAMPLE_METADATA_NAME
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            clips = SimpleNamespace(clips=[str(root / row["file"]) for row in rows], split_clips={"train": ["wrong"], "validation": [], "test": []})
            self.assertTrue(apply_speaker_splits(clips, root))
            self.assertEqual(clips.split_clips["train"], [])
            self.assertEqual(len(clips.split_clips["validation"]), 3)
            rows[1]["split"] = "train"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "speaker leakage"):
                read_sample_metadata(root)

    def test_balanced_candidates_use_repeat_qa_decisions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = Generator(self.arguments(root))
            paths = [root / "single.wav", root / "double.wav"]

            def repeat_verifier(command, **kwargs):
                self.assertEqual(kwargs["env"], instance.env)
                output = Path(command[command.index("--output-jsonl") + 1])
                output.parent.mkdir(parents=True, exist_ok=True)
                rows = [
                    {"id": "single", "accepted": True},
                    {"id": "double", "accepted": False, "reason": "repeated_opening"},
                ]
                output.write_text("".join(json.dumps(row) + "\n" for row in rows))

            with patch.object(instance, "_reference_qa_python", return_value=Path("python")), patch.object(tts_generator, "run", side_effect=repeat_verifier):
                self.assertEqual(instance.qualify_direct_candidates("qwen3", [], paths), paths[:1])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for corpus normalization")
    def test_rejected_child_clips_refill_same_age_quota_and_keep_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture_pool(root)
            instance = FakeBalancedGenerator(self.arguments(root))
            instance.reject_first_young = True
            with patch.object(tts_balanced, "prepare_pool", return_value=manifest):
                instance.generate()
            output = root / "smoke"
            rows = read_sample_metadata(output)
            self.assertEqual(Counter(row["age_group"] for row in rows.values()), {"young_child": 10, "older_child": 10, "teen": 4, "adult": 16})
            self.assertEqual(len(list(output.glob("*.wav"))), 40)
            self.assertTrue(any(group == "young_child" and prefix.startswith("refill") for _, group, _, prefix in instance.calls))
            self.assertTrue(any(row["dataset"] == "speechocean" for row in rows.values()))
            self.assertTrue(any(row["dataset"] == "voice_design" for row in rows.values()))
            self.assertTrue(instance.cache_hit())
            for row in rows.values():
                self.assertEqual(row["split"], speaker_split(row["speaker_id"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for corpus normalization")
    def test_missing_child_quota_keeps_previous_corpus_and_resumes_accepted_clips(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture_pool(root)
            args = self.arguments(root, samples=4)
            args.output_dir.mkdir()
            sentinel = args.output_dir / "previous.wav"
            sentinel.write_bytes(b"previous accepted corpus")
            instance = FakeBalancedGenerator(args)
            instance.reject_all_young = True
            with patch.object(tts_balanced, "prepare_pool", return_value=manifest), self.assertRaisesRegex(RuntimeError, "adult voices cannot replace"):
                instance.generate()
            self.assertEqual(sentinel.read_bytes(), b"previous accepted corpus")
            refill_modes = [(engine, kind) for engine, group, kind, prefix in instance.calls
                            if group == "young_child" and prefix.startswith("refill")]
            self.assertEqual(refill_modes[:3], [("qwen3", "clone"), ("pocket", "clone"), ("qwen3", "design")])
            valid = {path.name: path.read_bytes() for path in instance.final_dir.glob("*.wav")}
            self.assertEqual(len(valid), 3)
            damaged = next(name for name, row in instance.sample_metadata.items() if row["age_group"] == "adult")
            del valid[damaged]
            (instance.final_dir / damaged).write_bytes(b"damaged")

            retry = FakeBalancedGenerator(args)
            retry.serial = instance.serial
            with patch.object(tts_balanced, "prepare_pool", return_value=manifest):
                retry.generate()
            self.assertEqual({group for _, group, _, _ in retry.calls}, {"young_child", "adult"})
            self.assertTrue(all(prefix.startswith("refill") for _, _, _, prefix in retry.calls))
            output = args.output_dir
            for name, audio in valid.items():
                self.assertEqual((output / name).read_bytes(), audio)
            self.assertEqual(set(read_sample_metadata(output)), {path.name for path in output.glob("*.wav")})
            self.assertTrue(retry.cache_hit())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for voice variations")
    def test_small_pitch_and_speed_changes_preserve_source_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = Generator(self.arguments(root))
            path = root / "source.wav"
            tone(path, frequency=300, seconds=2.4)
            instance.speed_by_path[path.resolve()] = 1.06
            instance.pitch_by_path[path.resolve()] = 0.6
            identity = "jibo:235"
            instance.metadata_by_path[path.resolve()] = {"speaker_id": identity, "split": speaker_split(identity), "age_group": "young_child"}
            outputs = instance.normalize([path], 0, 1)
            self.assertEqual(len(outputs), 1)
            with wave.open(str(outputs[0])) as stream:
                self.assertAlmostEqual(stream.getnframes() / stream.getframerate(), 2.4 / 1.06, delta=0.05)
                values = array("h", stream.readframes(stream.getnframes()))
            crossings = sum(values[index - 1] < 0 <= value for index, value in enumerate(values) if index)
            frequency = crossings / (len(values) / 16000)
            self.assertAlmostEqual(frequency, 300 * 2 ** (0.6 / 12), delta=5)
            self.assertEqual(instance.sample_metadata["0.wav"]["speaker_id"], identity)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for voice variations")
    def test_accepted_pcm_is_identical_to_the_audio_checked_after_variation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = Generator(self.arguments(root))
            path = root / "candidate.wav"
            tone(path, seconds=2.4)
            instance.speed_by_path[path.resolve()] = 1.06
            instance.pitch_by_path[path.resolve()] = -0.6
            identity = "jibo:235"
            instance.metadata_by_path[path.resolve()] = {"speaker_id": identity, "split": speaker_split(identity), "age_group": "young_child", "speed": 1.06, "pitch_semitones": -0.6}
            self.assertEqual(instance._prepare_balanced_variations([path]), [path])
            checked_bytes = path.read_bytes()
            outputs = instance.normalize([path], 0, 1)
            self.assertEqual(outputs[0].read_bytes(), checked_bytes)
            self.assertEqual(instance.sample_metadata["0.wav"]["speed"], 1.06)
            with wave.open(str(outputs[0])) as stream:
                self.assertAlmostEqual(stream.getnframes() / stream.getframerate(), 2.4 / 1.06, delta=0.05)

    def test_boundary_tails_cannot_cross_a_speaker_holdout_split(self):
        from cli.prepare_wake_boundary_data import build
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            positives = root / "positive"
            rows = []
            for index, split in enumerate(("train", "train", "test", "test", "validation", "validation")):
                path = positives / f"{index}.wav"
                tone(path, 180 + index * 20, seconds=0.8)
                rows.append({"file": path.name, "speaker_id": f"jibo:{index}", "split": split})
            (positives / SAMPLE_METADATA_NAME).write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest = build([positives], root / "negative", 2)
            self.assertTrue(all(row["split"] == row["tail_split"] for row in manifest["samples"]))
            self.assertEqual(len(read_sample_metadata(root / "negative")), 12)

    def test_near_miss_combination_retains_reference_speaker_splits(self):
        from cli import generate_negative_tts as negatives
        import sys
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generator = root / "fake_generator.py"
            generator.write_text("# test generator\n")

            def fake_run(command, check):
                destination = Path(command[command.index("--output-dir") + 1])
                count = int(command[command.index("--samples") + 1])
                destination.mkdir(parents=True, exist_ok=True)
                rows = []
                for index in range(count):
                    name = f"{index}.wav"
                    (destination / name).write_bytes(b"fixture")
                    identity = f"jibo:{index % 2}"
                    rows.append({"file": name, "speaker_id": identity, "split": speaker_split(identity), "age_group": "young_child"})
                (destination / SAMPLE_METADATA_NAME).write_text("".join(json.dumps(row) + "\n" for row in rows))

            argv = ["generate_negative_tts.py", "--phrases-json", '["hey later", "hey waiter"]', "--target-phrase", "hey tater", "--root-dir", str(root / "negatives"), "--data-dir", str(root), "--generator-script", str(generator)]
            with patch.object(sys, "argv", argv), patch.object(negatives, "MAX_SAMPLES_PER_PHRASE", 3), patch.object(negatives, "MIN_SAMPLES_PER_PHRASE", 3), patch.object(negatives.subprocess, "run", side_effect=fake_run):
                self.assertEqual(negatives.main(), 0)
            rows = read_sample_metadata(root / "negatives/combined")
            self.assertEqual(len(rows), 6)
            for row in rows.values():
                self.assertEqual(row["split"], speaker_split(row["speaker_id"]))


if __name__ == "__main__":
    unittest.main()
