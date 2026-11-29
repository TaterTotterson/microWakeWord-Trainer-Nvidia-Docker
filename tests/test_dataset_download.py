from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave
import zipfile
import tarfile

import dataset_download as downloads


def zipped(payload=b"training features", name="speech/one.ninja"):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(name, payload)
    return output.getvalue()


def tarred(payload=b"background audio", compressed=True):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz" if compressed else "w") as archive:
        info = tarfile.TarInfo("chime/one.48kHz.wav")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


@contextmanager
def server(routes):
    """Real HTTP responses, including connections that end before Content-Length."""
    calls = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls[self.path] += 1
            responses = routes[self.path]
            response = responses[min(calls[self.path] - 1, len(responses) - 1)]
            status, payload, declared_length = response
            self.send_response(status)
            self.send_header("Content-Length", str(declared_length if declared_length is not None else len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.close_connection = True

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}", calls
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


class DatasetDownloadTests(unittest.TestCase):
    def ensure(self, *args, **kwargs):
        return downloads.ensure_download(*args, backoff_s=0, log=lambda _: None, **kwargs)

    def test_receive_failure_retries_without_publishing_partial_archive(self):
        good = tarred()
        with tempfile.TemporaryDirectory() as temporary, server({
            "/chime": [(200, good[:18], len(good)), (200, good, None)]
        }) as (base, calls):
            target = Path(temporary) / "chime_home.tar.gz"
            self.ensure(base + "/chime", target)
            self.assertEqual(target.read_bytes(), good)
            self.assertEqual(calls["/chime"], 2)
            self.assertFalse(target.with_name(target.name + ".partial").exists())

    def test_old_partial_archives_and_html_responses_are_repaired_automatically(self):
        for name, good in (("fma.zip", zipped()), ("chime.tar.gz", tarred()), ("audioset.tar", tarred(compressed=False))):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary, server({
                "/data": [(200, b"<html>temporary server error</html>", None), (200, good, None)]
            }) as (base, calls):
                target = Path(temporary) / name
                target.write_bytes(good[:20])
                target.with_name(target.name + ".partial").write_bytes(b"older interrupted retry")
                self.ensure(base + "/data", target)
                self.assertEqual(target.read_bytes(), good)
                self.assertEqual(calls["/data"], 2)

    def test_zip_payload_crc_is_checked_not_just_directory_headers(self):
        good = zipped(payload=b"unique training payload")
        bad = good.replace(b"unique training payload", b"broken training payload", 1)
        with tempfile.TemporaryDirectory() as temporary, server({"/data": [(200, bad, None), (200, good, None)]}) as (base, calls):
            target = Path(temporary) / "features.zip"
            self.ensure(base + "/data", target)
            self.assertEqual(calls["/data"], 2)
            self.assertEqual(target.read_bytes(), good)

    def test_gzip_trailer_and_tar_payload_truncation_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "data.tar.gz"
            target.write_bytes(tarred()[:-5])
            with self.assertRaises((EOFError, OSError)):
                downloads.validate_file(target, "tar")
            raw = gzip.decompress(tarred(payload=b"a" * 2000))
            target.write_bytes(raw[:600])
            with self.assertRaises((tarfile.TarError, ValueError)):
                downloads.validate_file(target, "tar")

    def test_completed_download_is_reused_and_changed_cache_is_revalidated(self):
        good = zipped()
        with tempfile.TemporaryDirectory() as temporary, server({"/data": [(200, good, None)]}) as (base, calls):
            target = Path(temporary) / "speech.zip"
            self.ensure(base + "/data", target)
            self.ensure(base + "/data", target)
            self.assertEqual(calls["/data"], 1)
            target.write_bytes(b"truncated")
            self.ensure(base + "/data", target)
            self.assertEqual(calls["/data"], 2)

    def test_failed_source_uses_fallback_and_exhausted_retries_clean_up(self):
        good = zipped()
        with tempfile.TemporaryDirectory() as temporary, server({
            "/bad": [(503, b"offline", None)], "/good": [(200, good, None)]
        }) as (base, calls):
            root = Path(temporary)
            other = root / "already_prepared.wav"
            other.write_bytes(b"keep this completed dataset")
            self.ensure([base + "/bad", base + "/good"], root / "one.zip", attempts=2)
            self.assertEqual(calls["/bad"], 2)
            with self.assertRaisesRegex(downloads.DownloadError, "No files need to be deleted manually"):
                self.ensure(base + "/bad", root / "two.zip", attempts=2)
            self.assertFalse((root / "two.zip").exists())
            self.assertFalse((root / "two.zip.partial").exists())
            self.assertEqual(other.read_bytes(), b"keep this completed dataset")

    def test_known_size_and_checksum_are_enforced_for_reference_and_feature_data(self):
        good = b"reference audio corpus"
        with tempfile.TemporaryDirectory() as temporary, server({
            "/data": [(200, b"bad", None), (200, good, None)]
        }) as (base, calls):
            target = Path(temporary) / "jibo_release_part_aa"
            self.ensure(base + "/data", target, expected_size=len(good), sha256=hashlib.sha256(good).hexdigest())
            self.assertEqual(calls["/data"], 2)

    def test_incomplete_wav_is_replaced(self):
        output = io.BytesIO()
        with wave.open(output, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\0\0" * 100)
        good = output.getvalue()
        with tempfile.TemporaryDirectory() as temporary, server({"/data": [(200, good, None)]}) as (base, _):
            target = Path(temporary) / "rir.wav"
            target.write_bytes(good[:-20])
            self.ensure(base + "/data", target)
            self.assertEqual(target.read_bytes(), good)

    def test_metadata_and_dataset_stream_retry_without_losing_completed_files(self):
        with server({"/manifest": [(503, b"offline", None), (200, b'{"siblings": []}', None)]}) as (base, calls):
            self.assertEqual(downloads.fetch_json(base + "/manifest", backoff_s=0, log=lambda _: None), {"siblings": []})
            self.assertEqual(calls["/manifest"], 2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            attempts = []
            def stream():
                attempts.append(1)
                if len(attempts) == 1:
                    (root / "completed.wav").write_bytes(b"completed")
                    raise OSError("connection reset")
                self.assertEqual((root / "completed.wav").read_bytes(), b"completed")
            downloads.retry_dataset(stream, label="AudioSet", backoff_s=0, log=lambda _: None)
            self.assertEqual(len(attempts), 2)

    def test_interrupted_preparation_cannot_be_mistaken_for_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloads.begin_dataset(root)
            (root / "one.wav").write_bytes(b"finished clip")
            self.assertFalse(downloads.dataset_ready(root))
            downloads.finish_dataset(root)
            self.assertTrue(downloads.dataset_ready(root))
            (root / "one.wav").unlink()
            downloads.begin_dataset(root)
            with self.assertRaises(RuntimeError):
                downloads.finish_dataset(root)
            self.assertTrue((root / ".preparing").exists())

    def test_cancellation_is_not_retried(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(downloads.urllib.request, "urlopen", side_effect=KeyboardInterrupt) as request:
            target = Path(temporary) / "speech.zip"
            with self.assertRaises(KeyboardInterrupt):
                self.ensure("https://unused.invalid/data", target)
            self.assertEqual(request.call_count, 1)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name(target.name + ".partial").exists())


if __name__ == "__main__":
    unittest.main()
