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


class PocketSetup:
    def __init__(self, root: Path, data: Path):
        self.root, self.data = root, data
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.cancelled = threading.Event()
        self.state = {"stage": "not_ready", "message": "One-time agreement and sign-in required for Pocket voice cloning.", "language": "en"}

    def marker(self, language: str) -> Path:
        return self.data / "tts-envs/pocket" / f".cloning-ready-{language}.json"

    def cached(self, language: str) -> bool:
        try:
            record = json.loads(self.marker(language).read_text())
            if (not isinstance(record, dict) or record.get("setup_version") != 1
                    or record.get("pocket_version") != "4.0.1" or record.get("language") != language
                    or not isinstance(record.get("files"), dict) or not record["files"]):
                return False
            cache = (self.data / ".cache/huggingface/hub").resolve()
            return all(Path(name).resolve().is_relative_to(cache) and int(size) > 0
                       and Path(name).stat().st_size == size for name, size in record["files"].items())
        except (OSError, ValueError, TypeError, KeyError):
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
            return {**state, "ready": ready and not busy, "busy": busy, "agreement_url": AGREEMENT_URL}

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
            if code == 0 and not self.cancelled.is_set():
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
