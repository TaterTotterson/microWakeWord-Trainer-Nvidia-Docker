from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import wave

from tts_resume import ClipCheckpoint, TTSCommandRetry, complete_wav

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scripts_macos" if (ROOT / "scripts_macos").is_dir() else "cli"
piper = importlib.import_module(f"{PACKAGE}.tts_piper_worker")
generator = importlib.import_module(f"{PACKAGE}.tts_generate_samples")


def write_wav(path, *_args, **_kwargs):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x01\x02" * 240)


class CheckpointTests(unittest.TestCase):
    def test_resume_repairs_only_missing_truncated_and_modified_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = [{"id": str(index), "text": "hey tater"} for index in range(5)]
            checkpoint = ClipCheckpoint(entries, root, {"engine": "test"})
            for item in entries[:4]:
                with checkpoint.writing(item) as path:
                    write_wav(path)
            untouched = (root / "0.wav").stat().st_mtime_ns
            (root / "1.wav").unlink()
            path = root / "2.wav"
            path.write_bytes(path.read_bytes()[:-2])
            path = root / "3.wav"
            path.write_bytes(path.read_bytes()[:-2] + b"\x05\x06")
            # A torn journal tail must not hide receipts appended on the retry.
            with checkpoint.journal.open("a") as stream:
                stream.write('{"id":')
            checkpoint = ClipCheckpoint(entries, root, {"engine": "test"})
            self.assertEqual([item["id"] for item in checkpoint.pending], ["1", "2", "3", "4"])
            for item in checkpoint.pending:
                with checkpoint.writing(item) as path:
                    write_wav(path)
            checkpoint.finish()
            self.assertEqual((root / "0.wav").stat().st_mtime_ns, untouched)
            self.assertFalse(ClipCheckpoint(entries, root, {"engine": "test"}).pending)

    def test_interrupted_write_never_publishes_partial_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = [{"id": "take", "text": "hey tater"}]
            checkpoint = ClipCheckpoint(entries, root, {})
            with self.assertRaisesRegex(RuntimeError, "GPU reset"):
                with checkpoint.writing(entries[0]) as path:
                    write_wav(path)
                    raise RuntimeError("GPU reset")
            self.assertFalse((root / "take.wav").exists())
            self.assertFalse(list((root / ".tts-partial").iterdir()))
            with self.assertRaisesRegex(RuntimeError, "incomplete WAV"):
                with checkpoint.writing(entries[0]) as path:
                    path.write_bytes(b"broken")
            self.assertEqual(len(ClipCheckpoint(entries, root, {}).pending), 1)

    def test_changed_phrase_reference_or_model_cannot_reuse_stale_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference.wav"
            write_wav(reference)
            item = {"id": "take", "text": "hey tater", "ref_audio": str(reference)}
            checkpoint = ClipCheckpoint([item], root, {"model": "original"})
            with checkpoint.writing(item) as path:
                write_wav(path)
            self.assertTrue(ClipCheckpoint([{**item, "text": "another phrase"}], root, {"model": "original"}).pending)
            self.assertTrue(ClipCheckpoint([item], root, {"model": "different"}).pending)
            reference.write_bytes(reference.read_bytes()[:-2] + b"\x07\x08")
            self.assertTrue(ClipCheckpoint([item], root, {"model": "original"}).pending)

    def test_rejects_duplicate_ids_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            for ids in (["take", "take"], ["../take"], [""]):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    ClipCheckpoint([{"id": name} for name in ids], Path(temporary), {})


class RetryTests(unittest.TestCase):
    def test_batched_engines_keep_smaller_batch_for_later_passes_independently(self):
        retry = TTSCommandRetry()
        runner = MagicMock(side_effect=[subprocess.CalledProcessError(1, "worker"), None, None, None])
        original = ["python", "tts_qwen_worker.py", "--batch-size", "4"]
        retry.run(original, runner=runner, log=lambda _: None, env={}, batch_flag="--batch-size")
        retry.run(original, runner=runner, log=lambda _: None, env={}, batch_flag="--batch-size")
        retry.run(["python", "tts_piper_worker.py", "--batch-size", "8"], runner=runner, log=lambda _: None, env={}, batch_flag="--batch-size")
        self.assertEqual([call.args[0][-1] for call in runner.call_args_list], ["4", "1", "1", "8"])
        self.assertEqual(original[-1], "4")

    def test_nonbatched_and_single_item_failures_retry_only_once(self):
        for batch_flag in (None, "--batch-size"):
            with self.subTest(batch_flag=batch_flag):
                command = ["python", "tts_pocket_worker.py"] + (["--batch-size", "1"] if batch_flag else [])
                runner = MagicMock(side_effect=subprocess.CalledProcessError(1, command))
                with self.assertRaises(subprocess.CalledProcessError):
                    TTSCommandRetry().run(command, runner=runner, log=lambda _: None, env={}, batch_flag=batch_flag)
                self.assertEqual(runner.call_count, 2)

    def test_cancellation_never_retries(self):
        for code in (-15, -9, 130, 143):
            runner = MagicMock(side_effect=subprocess.CalledProcessError(code, "worker"))
            with self.subTest(code=code), self.assertRaises(subprocess.CalledProcessError):
                TTSCommandRetry().run(["python", "worker.py"], runner=runner, log=lambda _: None, env={})
            runner.assert_called_once()

    def test_generator_routes_all_active_engines_through_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = generator.Generator(argparse.Namespace(phrase="hey tater", language="en", tts_mode="hybrid", samples=4,
                batch_size=4, voice_count=128, data_dir=root, output_dir=root / "samples", ffmpeg="ffmpeg", piper_models=[]))
            for engine in ("piper", "qwen3", "pocket"):
                with self.subTest(engine=engine), patch.object(instance, "ensure_environment", return_value=Path("python")), \
                        patch.object(instance, "make_direct_entries", return_value=[]), \
                        patch.object(instance, "run_balanced_command") as run:
                    instance.generate_direct_engine(engine, 1, [root / "reference.wav"])
                self.assertEqual(run.call_count, 1)
                command = run.call_args.args[0]
                self.assertIn("tts_", command[1])
                self.assertEqual("--batch-size" in command, engine != "pocket")
            with patch.object(generator, "run", side_effect=subprocess.CalledProcessError(1, "setup")) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    instance.run_balanced_command(["python", "tts_pocket_worker.py", "--check-cloning"])
            run.assert_called_once()


class QwenWorkerTests(unittest.TestCase):
    def worker(self):
        name = "tts_qwen_mlx_worker" if PACKAGE == "scripts_macos" else "tts_qwen_worker"
        spec = importlib.util.spec_from_file_location("qwen_resume_test", ROOT / PACKAGE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"mlx": MagicMock(), "mlx.core": MagicMock(),
                "mlx_audio": MagicMock(), "mlx_audio.audio_io": SimpleNamespace(write=write_wav),
                "mlx_audio.tts": MagicMock(), "torch": MagicMock(),
                "soundfile": SimpleNamespace(write=write_wav), "qwen_tts": MagicMock()}):
            spec.loader.exec_module(module)
        return module

    def test_bank_direct_and_clone_resume_after_worker_failure(self):
        for mode in ("bank", "direct", "generate"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                reference = root / "reference.wav"
                write_wav(reference)
                entries = [{"id": str(i), "text": f"phrase {i}", "instruct": "clear voice", "language_name": "English",
                            "ref_audio": str(reference), "ref_text": "reference", "seed": i} for i in range(3)]
                worker = self.worker()
                model = MagicMock()
                calls = []
                failing = True

                def mlx_generate(**kwargs):
                    texts = kwargs.get("texts", [kwargs.get("text")])
                    for index, text in enumerate(texts):
                        calls.append(text)
                        if failing and len(calls) == 2:
                            raise RuntimeError("GPU reset")
                        yield SimpleNamespace(sequence_idx=index, audio=[], sample_rate=24000)

                def cuda_generate(**kwargs):
                    calls.extend(kwargs["text"])
                    if failing and len(calls) > 1:
                        raise RuntimeError("GPU reset")
                    return [[] for _ in kwargs["text"]], 24000

                if PACKAGE == "scripts_macos":
                    worker.load = lambda _: model
                    model.batch_generate.side_effect = mlx_generate
                    model.generate.side_effect = mlx_generate
                else:
                    worker.load_model = lambda _: model
                    model.generate_voice_design.side_effect = cuda_generate
                    model.generate_voice_clone.side_effect = cuda_generate
                invoke = lambda: (worker.build_bank(entries, root) if mode == "bank" and PACKAGE == "scripts_macos"
                                  else getattr(worker, "build_bank" if mode == "bank" else "generate_direct" if mode == "direct" else "generate")(entries, root, 1))
                with self.assertRaisesRegex(RuntimeError, "GPU reset"):
                    invoke()
                first_write = (root / "0.wav").stat().st_mtime_ns
                failing = False
                calls.clear()
                invoke()
                self.assertEqual(calls, ["phrase 1", "phrase 2"])
                self.assertEqual((root / "0.wav").stat().st_mtime_ns, first_write)
                calls.clear()
                with patch.object(worker, "load" if PACKAGE == "scripts_macos" else "load_model", side_effect=AssertionError("Model should not load")):
                    invoke()
                self.assertFalse(calls)
                self.assertTrue(all(complete_wav(root / f"{i}.wav") for i in range(3)))

    @unittest.skipUnless(PACKAGE == "scripts_macos", "MLX streams batch results individually")
    def test_failure_inside_batch_preserves_the_completed_sequence(self):
        worker = self.worker()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = [{"id": str(i), "text": str(i), "instruct": "clear", "language_name": "English"} for i in range(4)]
            model = MagicMock()
            worker.load = lambda _: model
            def broken(**_kwargs):
                yield SimpleNamespace(sequence_idx=2, audio=[], sample_rate=24000)
                raise RuntimeError("Metal recovery")
            model.batch_generate.side_effect = broken
            with self.assertRaisesRegex(RuntimeError, "Metal recovery"):
                worker.generate_direct(entries, root, 4)
            model.batch_generate.side_effect = lambda **_: iter([SimpleNamespace(sequence_idx=0, audio=[], sample_rate=24000)])
            worker.generate_direct(entries, root, 1)
            self.assertEqual([call.kwargs["texts"] for call in model.batch_generate.call_args_list[1:]], [["0"], ["1"], ["3"]])


class PiperWorkerTests(unittest.TestCase):
    def plan(self, root, suffix=".pt", speakers=4, count=30):
        model = root / ("voice" + suffix)
        model.write_bytes(b"model fixture")
        Path(str(model) + ".json").write_text(json.dumps({"num_speakers": speakers}))
        source = root / "generator.py"
        source.write_text("# fixture")
        return SimpleNamespace(model=[model], generator=source, text="hey tater", max_samples=count,
                               max_speakers=None, sampling_batch_size=4, batch_size=4)

    def test_pt_resume_keeps_original_speaker_and_speed_assignments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.plan(root)
            entries, identity = piper.sample_plan(args)
            self.assertEqual([(row["speaker_1"], row["speaker_2"]) for row in entries[:6]], [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)])
            self.assertEqual([row["noise_scale"] for row in entries[:8]], [0.667] * 4 + [0.75] * 4)
            self.assertEqual(entries[24]["length_scale"], 0.75)
            checkpoint = ClipCheckpoint(entries, root / "output", identity)
            for row in entries[:5]:
                with checkpoint.writing(row) as path:
                    write_wav(path)
            args.batch_size = 1
            resumed_entries, resumed_identity = piper.sample_plan(args)
            self.assertEqual(resumed_entries, entries)
            pending = ClipCheckpoint(resumed_entries, root / "output", resumed_identity).pending
            self.assertEqual(pending, entries[5:])

    def test_onnx_failure_resumes_the_remaining_speakers_without_loading_completed_voice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.plan(root, suffix=".onnx", speakers=3, count=5)
            entries, identity = piper.sample_plan(args)
            voice = MagicMock(config=SimpleNamespace(sample_rate=24000))
            calls = []
            failing = True
            def synthesize(_text, *, wav_file, syn_config):
                calls.append((syn_config.speaker_id, syn_config.noise_scale))
                if failing and len(calls) == 2:
                    raise RuntimeError("GPU reset")
                wav_file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                wav_file.writeframes(b"\x01\x02" * 240)
            voice.synthesize_wav.side_effect = synthesize
            upstream = SimpleNamespace(PiperVoice=SimpleNamespace(load=lambda *_, **__: voice),
                                       SynthesisConfig=SimpleNamespace, torch=MagicMock())
            with self.assertRaisesRegex(RuntimeError, "GPU reset"):
                piper.generate_onnx(upstream, args, ClipCheckpoint(entries, root / "output", identity))
            failing = False
            calls.clear()
            checkpoint = ClipCheckpoint(entries, root / "output", identity)
            piper.generate_onnx(upstream, args, checkpoint)
            checkpoint.finish()
            self.assertEqual(calls, [(row["speaker_id"], row["noise_scale"]) for row in entries[1:]])


if __name__ == "__main__":
    unittest.main()
