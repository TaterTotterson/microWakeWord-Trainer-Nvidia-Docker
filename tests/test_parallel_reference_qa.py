import importlib.util
import os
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
    def test_worker_defaults_bound_cpu_use_and_preserve_serial_cuda(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(qa.os, "cpu_count", return_value=28), patch.object(qa, "_large_apple_cpu", return_value=False):
            self.assertEqual(qa.qa_workers("cpu"), 4)
            self.assertEqual(qa.qa_workers("cuda"), 1)
            self.assertEqual(qa.qa_cpu_threads("cpu", 4), 4)
        with patch.dict(os.environ, {}, clear=True), patch.object(qa.os, "cpu_count", return_value=28), patch.object(qa, "_large_apple_cpu", return_value=True):
            self.assertEqual(qa.qa_workers("cpu"), 8)
            self.assertEqual(qa.qa_cpu_threads("cpu", 8), 3)
            self.assertEqual(qa.qa_cpu_threads("cpu", 12), 2)
            self.assertEqual(qa.qa_workers("cuda"), 1)
            self.assertEqual(qa.qa_cpu_threads("cuda", 1), 4)
        with patch.dict(os.environ, {}, clear=True), patch.object(qa.os, "cpu_count", return_value=32), patch.object(qa, "_large_apple_cpu", return_value=True):
            self.assertEqual(qa.qa_cpu_threads("cpu", qa.qa_workers("cpu")), 3)
        with patch.dict(os.environ, {}, clear=True), patch.object(qa.os, "cpu_count", return_value=2):
            self.assertEqual(qa.qa_workers("cpu"), 1)
        with patch.dict(os.environ, {"MWW_TTS_QA_WORKERS": "0"}):
            with self.assertRaises(ValueError):
                qa.qa_workers("cpu")

    def test_parallel_results_match_serial_and_each_thread_owns_its_vad(self):
        entries = [{"id": str(i), "path": f"{i}.wav"} for i in range(8)]
        args = SimpleNamespace(profile=None, phrase="hey tater")
        model = MagicMock()
        model.transcribe.side_effect = lambda *a, **kw: (iter([SimpleNamespace(text="Hey, Tater!")]), None)
        barrier = threading.Barrier(4)
        owners, lock = {}, threading.Lock()
        def ratio(path, vad):
            with lock:
                previous = owners.setdefault(vad, threading.get_ident())
                self.assertEqual(previous, threading.get_ident())
            barrier.wait(timeout=5)
            return .5
        with patch.object(qa, "speech_ratio", side_effect=ratio), patch.object(qa, "acoustic_metrics", return_value={"duration": 1., "rms": .1}):
            parallel = qa.check_entries(entries, object, model, args, "en", True, 4)
        self.assertEqual(len(owners), 4)
        with patch.object(qa, "speech_ratio", return_value=.5), patch.object(qa, "acoustic_metrics", return_value={"duration": 1., "rms": .1}):
            serial = qa.check_entries(entries, object, model, args, "en", True, 1)
        self.assertEqual(parallel, serial)
        self.assertEqual([r["id"] for r in parallel], [r["id"] for r in entries])
        self.assertTrue(all(r["accepted"] and r["semantic_checked"] for r in parallel))
        self.assertTrue(all(c.kwargs == {"language": "en", "beam_size": 1, "condition_on_previous_text": False} for c in model.transcribe.call_args_list))

    def test_acoustic_rejections_never_enter_whisper(self):
        model = MagicMock()
        args = SimpleNamespace(profile="pocket", phrase="hey tater")
        with patch.object(qa, "speech_ratio", return_value=.5), patch.object(qa, "acoustic_metrics", return_value={"duration": 1.}), patch.object(qa, "acoustic_rejection_reason", return_value="static_or_broadband_noise"):
            rows = qa.check_entries([{"id": "noise", "path": "noise.wav"}], object, model, args, "en", True, 2)
        self.assertFalse(rows[0]["accepted"])
        self.assertEqual(rows[0]["reason"], "static_or_broadband_noise")
        model.transcribe.assert_not_called()

    def test_decode_errors_propagate_instead_of_accepting_unchecked_audio(self):
        model = MagicMock()
        model.transcribe.side_effect = RuntimeError("decode failed")
        args = SimpleNamespace(profile=None, phrase="hey tater")
        with patch.object(qa, "speech_ratio", return_value=.5), patch.object(qa, "acoustic_metrics", return_value={"duration": 1.}):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                qa.check_entries([{"id": "clip", "path": "clip.wav"}], object, model, args, "en", True, 2)


if __name__ == "__main__":
    unittest.main()
