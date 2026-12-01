from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave
from unittest.mock import MagicMock, patch

from tts_config import MODERN_ENGINES, engines_for_language, preserve_huggingface_login

PACKAGE = "scripts_macos" if (Path(__file__).resolve().parents[1] / "scripts_macos").is_dir() else "cli"
worker = importlib.import_module(f"{PACKAGE}.tts_pocket_worker")
generator = importlib.import_module(f"{PACKAGE}.tts_generate_samples")


class PocketTtsTests(unittest.TestCase):
    def test_active_routes_never_select_retired_engines(self):
        self.assertEqual(MODERN_ENGINES, ("qwen3", "pocket"))
        for language in ("en", "fr", "de", "it", "pt", "es", "ja", "zu"):
            for mode in ("piper_pocket", "hybrid", "piper"):
                engines = engines_for_language(language, mode, piper_available=True)
                self.assertFalse(set(engines) & {"omnivoice", "moss"})
        self.assertEqual(engines_for_language("ja", "hybrid"), ["qwen3"])

    def test_login_path_survives_cache_relocation_without_reading_token(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary) / "login"
            original.mkdir()
            (original / "token").touch()
            environment = {"HF_HOME": str(original)}
            preserve_huggingface_login(environment)
            environment["HF_HOME"] = str(Path(temporary) / "trainer-models")
            self.assertEqual(environment["HF_TOKEN_PATH"], str(original / "token"))
            explicit = {"HF_TOKEN_PATH": "/custom/login", "HF_HOME": str(original)}
            preserve_huggingface_login(explicit)
            self.assertEqual(explicit["HF_TOKEN_PATH"], "/custom/login")

    def test_reference_state_identity_tracks_content_and_language(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = Path(temporary) / "ref.wav"
            reference.write_bytes(b"original PCM")
            english = worker.voice_key(reference, "en")
            self.assertNotEqual(english, worker.voice_key(reference, "fr"))
            reference.write_bytes(b"changed PCM")
            self.assertNotEqual(english, worker.voice_key(reference, "en"))

    @unittest.skipUnless(PACKAGE == "scripts_macos", "Apple shell has a compatibility cache layer")
    def test_compatibility_cache_rejects_corpus_from_retired_providers(self):
        from scripts_macos.tts_cache import manifest_matches_requested_corpus

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".generation_manifest.json"
            requested = dict(phrase="hey tater", language="en", english_accent="mixed", tts_mode="hybrid", samples=4, batch_size=4, voice_count=128, child_voice_mix="off")
            signature = dict(requested)
            path.write_text(json.dumps({"signature": signature}))
            self.assertFalse(manifest_matches_requested_corpus(path, **requested))
            signature["provider_policy"] = "qwen-pocket-v1"
            path.write_text(json.dumps({"signature": signature}))
            self.assertTrue(manifest_matches_requested_corpus(path, **requested))

    def run_worker(self, root, model):
        reference = root / "ref.wav"
        reference.write_bytes(b"reference")
        inputs = root / "input.jsonl"
        inputs.write_text("".join(json.dumps({"id": f"take-{index}", "text": "hey tater.", "seed": index + 1, "ref_audio": str(reference)}) + "\n" for index in range(2)))
        torch = MagicMock()
        soundfile = MagicMock()
        def write_clip(path, *_args, **_kwargs):
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x01\x02" * 240)
        soundfile.write.side_effect = write_clip
        pocket = SimpleNamespace(TTSModel=SimpleNamespace(load_model=lambda **_: model), export_model_state=lambda state, path: path.write_bytes(b"cached-state"))
        args = ["worker", "--input-jsonl", str(inputs), "--output-dir", str(root / "raw"), "--voice-cache-dir", str(root / "states")]
        with patch.dict(sys.modules, {"torch": torch, "soundfile": soundfile, "pocket_tts": pocket}), patch.object(sys, "argv", args):
            worker.main()
        return torch, soundfile

    def test_cloning_gate_cannot_fall_back_to_an_adult_preset(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = MagicMock(has_voice_cloning=False)
            with self.assertRaisesRegex(RuntimeError, "without voice cloning"):
                self.run_worker(Path(temporary), model)
            model.generate_audio.assert_not_called()

    def test_reference_encoding_is_cached_and_generation_preserves_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = MagicMock(has_voice_cloning=True, sample_rate=24000)
            model.get_state_for_audio_prompt.return_value = {"original": True}
            torch, soundfile = self.run_worker(root, model)
            self.assertEqual(model.get_state_for_audio_prompt.call_count, 1)
            self.assertEqual(model.generate_audio.call_count, 2)
            self.assertTrue(all(call.kwargs["copy_state"] for call in model.generate_audio.call_args_list))
            self.assertEqual([call.args[0] for call in torch.manual_seed.call_args_list], [1, 2])
            self.assertEqual(soundfile.write.call_count, 2)
            self.run_worker(root, model)
            self.assertEqual(model.generate_audio.call_count, 2)
            self.assertEqual(model.get_state_for_audio_prompt.call_count, 1)
            (root / "raw/take-1.wav").unlink()
            self.run_worker(root, model)
            self.assertEqual(model.generate_audio.call_count, 3)
            self.assertEqual(model.get_state_for_audio_prompt.call_args.args[0].suffix, ".safetensors")

    def test_failed_worker_resumes_without_regenerating_its_completed_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = MagicMock(has_voice_cloning=True, sample_rate=24000)
            model.generate_audio.side_effect = [MagicMock(), RuntimeError("worker failed")]
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                self.run_worker(root, model)
            before = (root / "raw/take-0.wav").stat().st_mtime_ns
            model.generate_audio.side_effect = None
            torch, soundfile = self.run_worker(root, model)
            self.assertEqual(soundfile.write.call_count, 1)
            self.assertEqual(torch.manual_seed.call_args.args[0], 2)
            self.assertEqual((root / "raw/take-0.wav").stat().st_mtime_ns, before)

    def test_clone_command_uses_isolated_runtime_and_persistent_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(phrase="hey tater", language="en", tts_mode="hybrid", samples=4, batch_size=4, voice_count=128, data_dir=root, output_dir=root / "samples", ffmpeg="ffmpeg", piper_models=[])
            instance = generator.Generator(args)
            command = instance.pocket_command(root / "tts-envs/pocket/bin/python", root / "input.jsonl", root / "raw")
            self.assertEqual(command[0], str(root / "tts-envs/pocket/bin/python"))
            self.assertIn(str(root.resolve() / "voice-bank/pocket/en"), command)
            self.assertEqual(instance.signature()["provider_policy"], "qwen-pocket-v1")


if __name__ == "__main__":
    unittest.main()
