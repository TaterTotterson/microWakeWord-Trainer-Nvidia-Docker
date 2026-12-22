"""Pocket setup jobs; no credentials are exposed through the web API."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
from urllib.parse import urlparse


AGREEMENT_URL = "https://huggingface.co/kyutai/pocket-tts"
LANGUAGES = {"en", "fr", "de", "it", "pt", "es"}
STAGES = {"preparing", "waiting", "checking", "downloading", "needs_agreement", "needs_login", "ready", "error"}


# The full cloning checkpoint and tokenizer revisions in Pocket TTS 4.0.1's
# bundled language configs. Never mistake the public non-cloning weights for
# the gated cloning checkpoint. Cache discovery uses no network or Torch load.
CACHE_SNAPSHOTS = {
    "en": ("english", "db04f0e653473e5c7333c69686ac92b7460b0c1d", "00eac05ed3d16bdc3f6b5d598874019c34a89214"),
    "fr": ("french", "3e82814a68665eec246ff649b14c71331f955c06", "8843db76457a91db32077edf8dfcd1c0e3e755fd"),
    "de": ("german", "3e82814a68665eec246ff649b14c71331f955c06", "4e1e0a3e611c51c0b4ed8174fc10f32a54644303"),
    "it": ("italian", "3e82814a68665eec246ff649b14c71331f955c06", "4e1e0a3e611c51c0b4ed8174fc10f32a54644303"),
    "pt": ("portuguese", "3e82814a68665eec246ff649b14c71331f955c06", "4e1e0a3e611c51c0b4ed8174fc10f32a54644303"),
    "es": ("spanish", "3e82814a68665eec246ff649b14c71331f955c06", "4e1e0a3e611c51c0b4ed8174fc10f32a54644303"),
}


def complete_cloning_checkpoint(path: Path) -> bool:
    """Check the small safetensors header and payload length, without loading weights."""
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 16 * 1024 * 1024:
            return False
        header = json.loads(stream.read(length))
    if not isinstance(header, dict) or "flow_lm.speaker_proj_weight" not in header:
        return False
    offsets = [item["data_offsets"] for key, item in header.items() if key != "__metadata__"]
    if not offsets or any(not isinstance(pair, list) or len(pair) != 2
                          or any(type(value) is not int for value in pair)
                          or not 0 <= pair[0] <= pair[1] for pair in offsets):
        return False
    return path.stat().st_size == 8 + length + max(pair[1] for pair in offsets)


class PocketSetup:
    def __init__(self, root: Path, data: Path):
        self.root, self.data = root, data
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.cancelled = threading.Event()
        self.state = {"stage": "not_ready", "message": "One-time agreement and sign-in required for Pocket voice cloning.", "language": "en"}

    def marker(self, language: str) -> Path:
        # Environment installers replace tts-envs/pocket. Keep readiness with
        # the persistent model cache, which app updates also preserve.
        return self.data / ".cache/huggingface/pocket-setup" / f".cloning-ready-{language}.json"

    def _read_ready_record(self, marker: Path, language: str) -> dict | None:
        try:
            record = json.loads(marker.read_text())
            if (not isinstance(record, dict) or record.get("setup_version") != 1
                    or record.get("pocket_version") != "4.0.1" or record.get("language") != language
                    or not isinstance(record.get("files"), dict) or not record["files"]):
                return None
            cache = (self.data / ".cache/huggingface/hub").resolve()
            if all(Path(name).resolve().is_relative_to(cache) and int(size) > 0
                   and Path(name).stat().st_size == size for name, size in record["files"].items()):
                return record
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def _remember_ready(self, language: str, record: dict) -> None:
        marker = self.marker(language)
        temporary = marker.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(record))
            temporary.replace(marker)
        except OSError:
            # A readable downloaded model is still ready when the cache is
            # read-only. Readiness must not depend on writing a UI receipt.
            pass
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def cached(self, language: str) -> bool:
        marker = self.marker(language)
        legacy = self.data / "tts-envs/pocket" / f".cloning-ready-{language}.json"
        for candidate in (marker, legacy):
            record = self._read_ready_record(candidate, language)
            if record is not None:
                if candidate != marker:
                    self._remember_ready(language, record)
                return True
        # Older training runs downloaded Pocket directly, without completing
        # the setup dialog. Updates and venv rebuilds must recognize that cache.
        try:
            name, weights_revision, tokenizer_revision = CACHE_SNAPSHOTS[language]
            cache = (self.data / ".cache/huggingface/hub").resolve()
            weights = (cache / "models--kyutai--pocket-tts" / "snapshots" / weights_revision
                       / "languages" / name / "model.safetensors").resolve(strict=True)
            tokenizer = (cache / "models--kyutai--pocket-tts-without-voice-cloning" / "snapshots"
                         / tokenizer_revision / "languages" / name / "tokenizer.json").resolve(strict=True)
            if not all(path.is_relative_to(cache) and path.is_file() for path in (weights, tokenizer)):
                return False
            if not complete_cloning_checkpoint(weights) or tokenizer.stat().st_size > 16 * 1024 * 1024:
                return False
            tokens = json.loads(tokenizer.read_text())
            if not isinstance(tokens.get("model"), dict) or not tokens["model"].get("vocab"):
                return False
            record = {"setup_version": 1, "pocket_version": "4.0.1", "language": language,
                      "files": {str(path): path.stat().st_size for path in (weights, tokenizer)}}
            self._remember_ready(language, record)
            return True
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False

    def status(self, language: str = "en") -> dict:
        if language not in LANGUAGES:
            raise ValueError("Pocket voice cloning is not available for this language")
        with self.lock:
            busy = self.thread is not None and self.thread.is_alive()
            ready = self.cached(language)
            state = dict(self.state) if busy or self.state["language"] == language else {"stage": "not_ready", "language": language}
            if not busy and ready:
                state.update(stage="ready", message="Pocket voice cloning is ready on this trainer.")
            elif not busy and state.get("stage") == "ready":
                state.update(stage="not_ready", message="Pocket's cached model needs to be downloaded again.")
            if state.get("stage") != "waiting":
                for key in ("verification_url", "user_code", "expires_at"):
                    state.pop(key, None)
            return {**state, "ready": ready, "busy": busy, "agreement_url": AGREEMENT_URL}

    def environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        home = self.data / ".cache/huggingface"
        # Browser logins persist with /data across Docker container replacements.
        if not environment.get("HF_TOKEN_PATH"):
            environment["HF_TOKEN_PATH"] = str(home / "token")
        environment.update(HF_HOME=str(home), HF_HUB_CACHE=str(home / "hub"),
                           HUGGINGFACE_HUB_CACHE=str(home / "hub"), PYTHONUNBUFFERED="1",
                           HF_HUB_DISABLE_PROGRESS_BARS="1")
        return environment

    def start(self, action: str, language: str) -> dict:
        if action not in {"connect", "check"} or language not in LANGUAGES:
            raise ValueError("Unknown Pocket setup action or language")
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("Pocket setup is already running")
            self.cancelled.clear()
            self.state = {"stage": "preparing", "message": "Preparing Pocket voice setup…", "language": language}
            self.thread = threading.Thread(target=self._run, args=(action, language), daemon=True)
            self.thread.start()
            return self.status(language)

    def event(self, value: dict) -> None:
        if value.get("stage") not in STAGES:
            return
        with self.lock:
            message = re.sub(r"hf_[A-Za-z0-9]+", "[redacted]", str(value.get("message", "")))[:400]
            self.state.update(stage=value["stage"], message=message)
            for key in ("verification_url", "user_code", "expires_at"):
                self.state.pop(key, None)
            if value["stage"] == "waiting":
                url = str(value.get("verification_url", ""))
                parsed = urlparse(url)
                if parsed.scheme == "https" and parsed.netloc in {"huggingface.co", "hf.co"} and parsed.path == "/oauth/device":
                    self.state["verification_url"] = url
                    self.state["user_code"] = str(value.get("user_code", ""))[:32]
                    self.state["expires_at"] = value.get("expires_at")
            if value.get("account"):
                self.state["account"] = str(value["account"])[:100]

    def _command(self, command: list[str], *, events: bool = False) -> int:
        guarded = [sys.executable, str(self.root / "watcher_process.py"), "--parent-pid", str(os.getpid()),
                   "--grace-seconds", "3", "--", *command]
        with self.lock:
            if self.cancelled.is_set():
                return 143
            proc = subprocess.Popen(guarded, env=self.environment(), stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True, start_new_session=True)
            self.proc = proc
        try:
            for line in proc.stdout:
                if events:
                    try:
                        value = json.loads(line)
                        if isinstance(value, dict):
                            self.event(value)
                    except (ValueError, TypeError):
                        pass
            return proc.wait()
        finally:
            proc.stdout.close()
            with self.lock:
                if self.proc is proc:
                    self.proc = None

    def _run(self, action: str, language: str) -> None:
        try:
            code = self._command(["/bin/bash", str(self.root / "cli/setup_modern_tts_envs"),
                                  "--engine=pocket", f"--data-dir={self.data}"])
            if code != 0:
                self.event({"stage": "error",
                            "message": "Pocket could not install or verify its Python packages. "
                                       "Check available disk space and package downloads, then retry setup."})
            elif not self.cancelled.is_set():
                code = self._command([str(self.data / "tts-envs/pocket/bin/python"),
                                      str(self.root / "cli/pocket_setup_worker.py"),
                                      "--action", action, "--language", language,
                                      "--marker", str(self.marker(language))], events=True)
            with self.lock:
                if self.cancelled.is_set():
                    self.state.update(stage="cancelled", message="Pocket setup stopped. You can resume it any time.")
                elif code != 0 and self.state["stage"] not in {"needs_login", "needs_agreement", "error"}:
                    self.state.update(stage="error", message="Pocket setup could not finish. Please try again.")
                elif code == 0 and not self.cached(language):
                    self.state.update(stage="error", message="Pocket's cloning download could not be verified. Please try again.")
        except Exception:
            with self.lock:
                self.state.update(stage="error", message="Pocket setup could not start. Please try again.")

    def cancel(self) -> None:
        with self.lock:
            self.cancelled.set()
            proc, thread = self.proc, self.thread
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                from watcher_process import JobProcesses
                tree = JobProcesses(proc.pid)
                tree.refresh()
                tree.send(signal.SIGKILL)
                proc.wait(timeout=2)
            except ProcessLookupError:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
