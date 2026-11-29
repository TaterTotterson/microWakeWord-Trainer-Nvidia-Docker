"""Recoverable dataset downloads, shared by the Mac and Docker trainers.

Only validated files receive their final name. Old, damaged downloads are
replaced automatically; interruption never turns a partial file into a cache hit.
This module uses only the standard library so setup scripts can use it before
the training environment is installed.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tarfile
import time
import urllib.request
import urllib.error
import zipfile


class DownloadError(RuntimeError):
    pass


def file_kind(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith((".tar", ".tar.gz", ".tgz")):
        return "tar"
    if name.endswith(".wav"):
        return "wav"
    if name.endswith(".json"):
        return "json"
    return "file"


def validate_file(path: Path, kind: str, expected_size=None, sha256=None, validator=None):
    size = path.stat().st_size
    if not size or (expected_size is not None and size != expected_size):
        raise ValueError("empty or incomplete file")
    if sha256:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError("checksum did not match")
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            if not any(not member.is_dir() for member in archive.infolist()):
                raise ValueError("empty ZIP archive")
            bad = archive.testzip()
            if bad:
                raise ValueError("damaged ZIP member: " + bad)
    elif kind == "tar":
        with path.open("rb") as probe:
            compressed = probe.read(2) == b"\x1f\x8b"
        # Read payloads and the gzip trailer, rather than just listing headers:
        # tar listings alone can miss truncation or corruption in the last file.
        opener = gzip.open if compressed else open
        with opener(path, "rb") as stream:
            files = 0
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    if member.isfile():
                        files += 1
                        with archive.extractfile(member) as source:
                            count = sum(len(block) for block in iter(lambda: source.read(1024 * 1024), b""))
                        if count != member.size:
                            raise ValueError("truncated TAR member")
            for _ in iter(lambda: stream.read(1024 * 1024), b""):
                pass
            if not files:
                raise ValueError("empty TAR archive")
    elif kind == "wav":
        # Accept PCM and float WAVs without requiring an audio library at setup.
        with path.open("rb") as stream:
            header = stream.read(12)
            if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
                raise ValueError("invalid WAV header")
            end = struct.unpack("<I", header[4:8])[0] + 8
            if end > size:
                raise ValueError("truncated WAV")
            found_data = False
            while stream.tell() + 8 <= end:
                chunk, length = struct.unpack("<4sI", stream.read(8))
                if stream.tell() + length > end:
                    raise ValueError("truncated WAV chunk")
                found_data |= chunk == b"data" and length > 0
                stream.seek(length + length % 2, 1)
            if not found_data:
                raise ValueError("empty WAV")
    elif kind == "json":
        json.loads(path.read_text(encoding="utf-8"))
    if validator is not None and not validator(path):
        raise ValueError("dataset format did not match")


def _identity(path: Path, kind: str, expected_size, sha256) -> dict:
    stat = path.stat()
    return {"version": 1, "kind": kind, "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "expected_size": expected_size, "sha256": sha256}


def ensure_download(urls, destination: Path, *, label=None, kind=None,
                    expected_size=None, sha256=None, validator=None,
                    attempts=4, backoff_s=2.0, timeout=60, log=print) -> Path:
    """Reuse a verified download or retry each source with atomic replacement."""
    destination = Path(destination)
    urls = [urls] if isinstance(urls, str) else list(urls)
    if not urls or attempts < 1:
        raise ValueError("a download source and at least one attempt are required")
    label = label or destination.name
    kind = kind or file_kind(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    receipt = destination.with_name(destination.name + ".download-verified.json")
    lock = destination.with_name(destination.name + ".download.lock")
    with lock.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        partial.unlink(missing_ok=True)
        if destination.exists():
            try:
                identity = _identity(destination, kind, expected_size, sha256)
                try:
                    cached = json.loads(receipt.read_text()) == identity and validator is None
                except (OSError, ValueError):
                    cached = False
                if not cached:
                    log(f"→ Checking existing download: {label}")
                    validate_file(destination, kind, expected_size, sha256, validator)
                    receipt.write_text(json.dumps(identity))
                return destination
            except Exception:
                log(f"⚠️ Incomplete or damaged {label}; downloading a clean copy automatically")
                destination.unlink(missing_ok=True)
                receipt.unlink(missing_ok=True)

        last_error = None
        try:
            for source_index, url in enumerate(urls, 1):
                for attempt in range(1, attempts + 1):
                    try:
                        log(f"⬇️ Downloading {label} (attempt {attempt}/{attempts}, source {source_index}/{len(urls)})")
                        request = urllib.request.Request(url, headers={"User-Agent": "TaterWakeWordTrainer/1.0"})
                        with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as target:
                            length = response.headers.get("Content-Length")
                            total = int(length) if length is not None else None
                            downloaded = 0
                            last_report = time.monotonic()
                            while block := response.read(1024 * 1024):
                                target.write(block)
                                downloaded += len(block)
                                if time.monotonic() - last_report >= 20:
                                    progress = f"{downloaded * 100 // total}%" if total else f"{downloaded // (1024 * 1024)} MiB"
                                    log(f"   {label}: {progress} downloaded")
                                    last_report = time.monotonic()
                        if total is not None and downloaded != total:
                            raise ValueError("connection ended before the download was complete")
                        log(f"→ Verifying download: {label}")
                        validate_file(partial, kind, expected_size, sha256, validator)
                        partial.replace(destination)
                        receipt.write_text(json.dumps(_identity(destination, kind, expected_size, sha256)))
                        return destination
                    except Exception as error:
                        if isinstance(error, urllib.error.HTTPError):
                            error.close()
                        last_error = error
                        partial.unlink(missing_ok=True)
                        if attempt < attempts:
                            delay = backoff_s * attempt
                            log(f"⚠️ {label} download or verification failed ({type(error).__name__}); retrying in {delay:g}s")
                            time.sleep(delay)
                if source_index < len(urls):
                    log(f"↪️ Trying another source for {label}")
        finally:
            partial.unlink(missing_ok=True)
        raise DownloadError(
            f"Could not download {label} after automatic retries ({type(last_error).__name__}). "
            "Completed datasets have been kept. Check the network connection and start training again; "
            "the trainer will retry this download automatically. No files need to be deleted manually."
        ) from last_error


def fetch_json(url: str, *, attempts=4, timeout=30, backoff_s=2.0, log=print):
    """Retry dataset manifests as well as the dataset payloads."""
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TaterWakeWordTrainer/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            if attempt == attempts:
                raise DownloadError("Could not read the dataset file list after automatic retries; check the network and retry training.") from error
            log(f"⚠️ Dataset file list unavailable; retrying ({attempt}/{attempts - 1})")
            time.sleep(backoff_s * attempt)


def retry_dataset(operation, *, label, attempts=4, backoff_s=2.0, log=print):
    """Restart interrupted dataset API streams; their completed files are reused."""
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt == attempts:
                raise DownloadError(
                    f"{label} preparation failed after automatic retries. Completed files have been kept; "
                    "check the network connection and start training again to continue."
                ) from error
            log(f"⚠️ {label} preparation interrupted; keeping completed files and retrying ({attempt}/{attempts - 1})")
            time.sleep(backoff_s * attempt)


def dataset_ready(directory: Path) -> bool:
    # Keep older completed datasets reusable. New interrupted preparations are
    # marked so a few finished WAVs cannot hide an unfinished download.
    return not (directory / ".preparing").exists() and any(directory.rglob("*.wav"))


def begin_dataset(directory: Path):
    (directory / ".preparing").touch()


def finish_dataset(directory: Path):
    if not any(directory.rglob("*.wav")):
        raise RuntimeError(f"No usable audio was prepared in {directory}; retry training to recover automatically")
    (directory / ".preparing").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("zip", "tar", "wav", "json", "file"))
    parser.add_argument("urls", nargs="+")
    args = parser.parse_args()
    try:
        ensure_download(args.urls, args.output, kind=args.kind)
    except DownloadError as error:
        parser.exit(1, f"❌ {error}\n")


if __name__ == "__main__":
    main()
