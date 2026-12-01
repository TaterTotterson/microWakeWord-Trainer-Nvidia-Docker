"""Crash-safe receipts for raw TTS clips; speech quality is checked separately."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def complete_wav(path: Path) -> bool:
    """Reject empty/truncated PCM, including a valid header with missing frames."""
    try:
        with wave.open(str(path), "rb") as stream:
            frames = stream.getnframes()
            frame_bytes = stream.getnchannels() * stream.getsampwidth()
            if frames <= 0 or frame_bytes <= 0 or stream.getframerate() <= 0:
                return False
            while frames:
                count = min(frames, 65536)
                if len(stream.readframes(count)) != count * frame_bytes:
                    return False
                frames -= count
        return True
    except (OSError, EOFError, wave.Error):
        return False


class ClipCheckpoint:
    """Reuse only intact clips generated for identical inputs and model settings.

    The append-only journal avoids rewriting a 50k-item manifest per clip. A
    crash can lose the last receipt, in which case only that clip is redone.
    Batch size is deliberately excluded: a smaller retry keeps finished clips.
    """

    def __init__(self, entries: list[dict], output_dir: Path, identity: dict):
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        self.journal = output_dir / ".tts-completed.jsonl"
        self.entries = entries
        self.signatures: dict[str, str] = {}
        references: dict[str, str] = {}
        for entry in entries:
            name = str(entry["id"])
            if not name or Path(name).name != name or name in {".", ".."}:
                raise ValueError("TTS sample IDs must be bare filenames")
            if name in self.signatures:
                raise ValueError(f"Duplicate TTS sample ID: {name}")
            reference = str(entry.get("ref_audio", ""))
            if reference and reference not in references:
                references[reference] = file_digest(Path(reference))
            signature = {"version": 1, "model": identity, "entry": entry,
                         "reference_sha256": references.get(reference)}
            self.signatures[name] = hashlib.sha256(
                json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        receipts = {}
        if self.journal.is_file():
            with self.journal.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        receipt = json.loads(line)
                        if isinstance(receipt, dict) and isinstance(receipt.get("id"), str):
                            receipts[receipt["id"]] = receipt
                    except (ValueError, UnicodeError):
                        continue  # A process may die while appending its final receipt.
        self.completed = set()
        for name, signature in self.signatures.items():
            receipt = receipts.get(name, {})
            path = self.path(name)
            if (receipt.get("signature") == signature and complete_wav(path)
                    and receipt.get("sha256") == file_digest(path)):
                self.completed.add(name)
        self.pending = [entry for entry in entries if str(entry["id"]) not in self.completed]
        if self.completed:
            print(f"Reusing {len(self.completed)}/{len(entries)} completed TTS clips; "
                  f"{len(self.pending)} remaining", flush=True)

    def path(self, name: str) -> Path:
        return self.output_dir / f"{name}.wav"

    @contextmanager
    def writing(self, entry: dict):
        """Publish a clip and its receipt only after a complete WAV was written."""
        partials = self.output_dir / ".tts-partial"
        partials.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=partials, suffix=".wav", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            yield temporary
            if not complete_wav(temporary):
                raise RuntimeError(f"TTS wrote an empty or incomplete WAV: {entry['id']}")
            name = str(entry["id"])
            receipt = {"id": name, "signature": self.signatures[name],
                       "sha256": file_digest(temporary)}
            temporary.replace(self.path(name))
            # A leading newline also separates a torn final line after a crash.
            with self.journal.open("a", encoding="utf-8") as stream:
                stream.write("\n" + json.dumps(receipt) + "\n")
            self.completed.add(name)
        finally:
            temporary.unlink(missing_ok=True)

    def finish(self) -> None:
        missing = len(self.entries) - len(self.completed)
        if missing:
            raise RuntimeError(f"TTS worker did not produce {missing} requested clip(s)")


class TTSCommandRetry:
    """One fresh-process retry per pass, with a smaller batch for later passes."""

    def __init__(self):
        self.batch_limits: dict[str, int] = {}

    def run(self, command, *, runner, log, env, batch_flag=None):
        command = list(command)
        engine = Path(command[1]).stem
        batch_index = command.index(batch_flag) + 1 if batch_flag else None
        if batch_index is not None and engine in self.batch_limits:
            command[batch_index] = str(min(int(command[batch_index]), self.batch_limits[engine]))
        try:
            runner(command, env=env)
        except subprocess.CalledProcessError as error:
            # Cancellation must stop work, rather than start another worker.
            if error.returncode < 0 or error.returncode in (130, 143):
                raise
            if batch_index is not None:
                self.batch_limits[engine] = 1
                log(f"⚠️ {engine} batch size {command[batch_index]} failed; retrying with batch size 1 (attempt 2/2). Completed clips will be reused.")
                command = list(command)
                command[batch_index] = "1"
            else:
                log(f"⚠️ {engine} failed; restarting worker (attempt 2/2). Completed clips will be reused.")
            runner(command, env=env)
