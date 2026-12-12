import importlib.util
import os
import sys
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scripts_macos" if (ROOT / "scripts_macos").is_dir() else "cli"
spec = importlib.util.spec_from_file_location("parallel_qa", ROOT / PACKAGE / "tts_reference_qa.py")
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


class ParallelReferenceQATests(unittest.TestCase):
    def test_worker_defaults_bound_cpu_use(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(qa.os, "cpu_count", return_value=28):
            with patch.object(qa, "_large_apple_cpu", return_value=False):
                self.assertEqual(qa.qa_workers(), 4)
            with patch.object(qa, "_large_apple_cpu", return_value=True):
                self.assertEqual(qa.qa_workers(), 8)
        with patch.dict(os.environ, {"MWW_TTS_QA_WORKERS": "0"}):
            with self.assertRaises(ValueError):
                qa.qa_workers()

    def test_parallel_acoustic_results_match_serial_and_each_thread_owns_its_vad(self):
        entries = [{"id": str(i), "path": f"{i}.wav"} for i in range(8)]
        args = SimpleNamespace(profile=None)
        barrier = threading.Barrier(4)
        owners, lock = {}, threading.Lock()

        def ratio(path, vad):
            with lock:
                previous = owners.setdefault(vad, threading.get_ident())
                self.assertEqual(previous, threading.get_ident())
            barrier.wait(timeout=5)
            return .5

        with patch.object(qa, "speech_ratio", side_effect=ratio), patch.object(qa, "acoustic_metrics", return_value={"duration": 1., "rms": .1}):
            parallel = qa.check_entries(entries, object, args, 4)
        self.assertEqual(len(owners), 4)
        with patch.object(qa, "speech_ratio", return_value=.5), patch.object(qa, "acoustic_metrics", return_value={"duration": 1., "rms": .1}):
            serial = qa.check_entries(entries, object, args, 1)
        self.assertEqual(parallel, serial)
        self.assertEqual([r["id"] for r in parallel], [r["id"] for r in entries])
        self.assertTrue(all(r["accepted"] for r in parallel))

    def test_only_acoustically_clean_clips_enter_kaldi(self):
        ids = ("static", "single", "opening", "full", "uncertain")
        entries = [{"id": key, "path": f"{key}.wav"} for key in ids]
        acoustic = [
            {"id": key, "accepted": key != "static",
             "reason": "static_or_broadband_noise" if key == "static" else "accepted"}
            for key in ids
        ]
        decoder = MagicMock()
        decoder.check.return_value = {
            "single": (True, "accepted", "hey neo"),
            "opening": (False, "repeated_opening", "hey hey neo"),
            "full": (False, "repeated_phrase", "hey neo hey neo"),
        }
        phrase_qa = SimpleNamespace(create=MagicMock(return_value=decoder))
        args = SimpleNamespace(profile="pocket", phrase="hey neo", download_root=Path("."))
        with patch.dict(sys.modules, {"kaldi_tts_qa": SimpleNamespace(PhraseQA=phrase_qa), "faster_whisper": None}):
            with patch.object(qa, "check_entries", return_value=acoustic):
                rows = qa.speech_qa(entries, args, "en", object)
        decoder.check.assert_called_once_with(entries[1:], qa.read_resampled_audio)
        self.assertEqual([r["accepted"] for r in rows], [False, True, False, False, True])
        self.assertEqual([r["reason"] for r in rows],
                         ["static_or_broadband_noise", "accepted", "repeated_opening", "repeated_phrase", "accepted"])

    def test_kaldi_errors_propagate_when_the_runtime_should_be_available(self):
        args = SimpleNamespace(profile="pocket", phrase="hey neo", download_root=Path("."))
        decoder = MagicMock()
        decoder.check.side_effect = RuntimeError("decode failed")
        phrase_qa = SimpleNamespace(create=MagicMock(return_value=decoder))
        acoustic = [{"id": "clip", "accepted": True}]
        with patch.dict(sys.modules, {"kaldi_tts_qa": SimpleNamespace(PhraseQA=phrase_qa)}):
            with patch.object(qa, "check_entries", return_value=acoustic):
                with self.assertRaisesRegex(RuntimeError, "decode failed"):
                    qa.speech_qa([{"id": "clip", "path": "clip.wav"}], args, "en", object)


if __name__ == "__main__":
    unittest.main()
