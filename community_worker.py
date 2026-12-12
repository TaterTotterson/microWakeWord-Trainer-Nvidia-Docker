"""Opt-in, app-owned watcher service. Never uses the user's shell GitHub login."""
from __future__ import annotations

from collections import deque
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
from urllib.request import Request, urlopen
import uuid
import zipfile

from community_storage import (CATALOG, COMMUNITY_TTS_MODE, REPOSITORY, cleanup_jobs, job_records, owned_directory,
                               read_json, remove_job, storage_status, write_json)

EVENT_PREFIX = "COMMUNITY_EVENT "


class CommunityWorker:
    def __init__(self, source: Path, data: Path, *, acquire_slot, release_slot, readiness):
        self.source, self.data = source, data
        self.root = data / "community-training"
        owned_directory(self.root)
        self.auth_dir = owned_directory(self.root / "auth")
        self.auth_dir.chmod(0o700)
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.shutdown_event = threading.Event()
        self.auth_cancel = threading.Event()
        self.acquire_slot, self.release_slot, self.readiness = acquire_slot, release_slot, readiness
        saved = read_json(self.root / "state.json")
        self.config = {"enabled": False, "worker_name": platform.node().split(".")[0] or "trainer",
                       "worker_id": str(uuid.uuid4()), "tts_mode": COMMUNITY_TTS_MODE}
        # V11 has a fixed recipe. Migrate older selections without changing
        # the worker identity, enabled state, credentials, or contribution history.
        self.config.update({k: saved[k] for k in self.config if k in saved and k != "tts_mode"})
        self.config["enabled"] = self.config["enabled"] is True
        self.history = saved.get("history", {}) if isinstance(saved.get("history"), dict) else {}
        self.account = str(saved.get("account") or "")
        self.can_write = False
        self.stage, self.message = "paused", "Connect GitHub to contribute wake words."
        self.active = None
        self.progress = None
        self.logs = deque(maxlen=180)
        self.auth = {"busy": False}
        self.auth_owner = ""
        self.auth_proc = None
        self.process = None
        self.thread = None
        self.auth_thread = None
        self._storage = {}
        self._import_receipts()
        self._save()

    def _save(self):
        self.config["tts_mode"] = COMMUNITY_TTS_MODE
        write_json(self.root / "state.json", {**self.config, "account": self.account, "history": self.history})

    def _import_receipts(self):
        receipts = job_records(self.root)
        for row in receipts:
            if row.get("status") == "published" and row.get("trained_here"):
                self.history[row["job_id"]] = {k: row.get(k) for k in (
                    "job_id", "issue", "phrase", "safe_word", "finished_at", "account", "commit")}
        return receipts

    def environment(self):
        env = os.environ.copy()
        for key in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "MW_GITHUB_TOKEN"):
            env.pop(key, None)
        env.update(GH_CONFIG_DIR=str(self.auth_dir / "gh"), GH_PROMPT_DISABLED="1",
                   GH_BROWSER="true", BROWSER="true", GH_HOST="github.com", NO_COLOR="1",
                   GIT_CONFIG_GLOBAL=str(self.auth_dir / "gitconfig"), GIT_TERMINAL_PROMPT="0")
        env["PATH"] = os.pathsep.join([str(self.root / "tools"), env.get("PATH", ""),
                                           "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"])
        return env

    def gh(self):
        return shutil.which("gh", path=self.environment()["PATH"])

    def _ensure_gh(self):
        if self.gh():
            return self.gh()
        if platform.system() != "Darwin":
            raise RuntimeError("GitHub CLI is missing from this image. Update the trainer image.")
        # Native apps cannot assume Homebrew's gh is installed. Obtain the
        # official portable CLI and verify its published checksum before use.
        tools = owned_directory(self.root / "tools")
        with urlopen(Request("https://api.github.com/repos/cli/cli/releases/latest",
                             headers={"User-Agent": "Tater-Community-Training"}), timeout=30) as response:
            release = json.load(response)
        version = str(release["tag_name"]).removeprefix("v")
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
            raise RuntimeError("Unrecognized GitHub CLI release.")
        arch = "arm64" if platform.machine() == "arm64" else "amd64"
        name = f"gh_{version}_macOS_{arch}.zip"
        base = f"https://github.com/cli/cli/releases/download/v{version}/"
        with urlopen(base + f"gh_{version}_checksums.txt", timeout=30) as response:
            checksums = dict((parts[1].lstrip("*"), parts[0]) for line in response.read().decode().splitlines()
                             if len(parts := line.split()) == 2)
        expected = checksums.get(name, "")
        if not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise RuntimeError("GitHub CLI checksum is unavailable.")
        archive = tools / "gh-download.zip"
        try:
            with urlopen(base + name, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise RuntimeError("GitHub CLI download failed its checksum check. Try again.")
            with zipfile.ZipFile(archive) as package:
                binary = next(item for item in package.namelist() if item.endswith("/bin/gh"))
                temporary = tools / "gh.partial"
                with package.open(binary) as input_file, temporary.open("wb") as output:
                    shutil.copyfileobj(input_file, output)
                temporary.chmod(0o755)
                os.replace(temporary, tools / "gh")
        finally:
            archive.unlink(missing_ok=True)
        return str(tools / "gh")

    def _gh_json(self, endpoint):
        result = subprocess.run([self.gh(), "api", endpoint], env=self.environment(),
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError("GitHub access check failed. Reconnect, or check your network and repository access.")
        return json.loads(result.stdout)

    def check_access(self):
        if not self.gh():
            raise RuntimeError("Connect GitHub first.")
        user = self._gh_json("user")
        repo = self._gh_json(f"repos/{REPOSITORY}")
        permissions = repo.get("permissions", {})
        with self.lock:
            self.account = str(user["login"])
            self.can_write = bool(permissions.get("push"))
        if not self.can_write:
            raise RuntimeError(f"{self.account} needs collaborator write access to {REPOSITORY}. Accept the repository invitation, then check access again.")

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._loop, daemon=True, name="community-worker")
            self.thread.start()
            if (self.auth_dir / "gh" / "hosts.yml").is_file() and not self.config["enabled"]:
                self.connect("startup", check_only=True)

    def status(self, owner="", *, scan_storage=False):
        with self.lock:
            if scan_storage or not self._storage:
                self._storage = storage_status(self.root, self.process is not None)
            rows = sorted(self.history.values(), key=lambda r: str(r.get("finished_at") or ""), reverse=True)
            auth = dict(self.auth)
            if owner != self.auth_owner:
                auth.pop("user_code", None)
                auth.pop("verification_url", None)
            return {"config": dict(self.config), "repository": REPOSITORY, "account": self.account,
                    "can_write": self.can_write, "stage": self.stage, "message": self.message,
                    "active": self.active, "progress": self.progress, "auth": auth,
                    "completed_words": len({r.get("safe_word") for r in rows}),
                    "completed_jobs": len(rows), "recent": rows[:20], "logs": list(self.logs),
                    "queue_count": len((self.root / "watcher/candidates.tsv").read_text().splitlines()) if (self.root / "watcher/candidates.tsv").is_file() else 0,
                    "running": self.process is not None,
                    "storage": {**self._storage, "cleanup_allowed": self.process is None}}

    def configure(self, values):
        with self.lock:
            if self.process is not None:
                raise RuntimeError("Pause the worker and wait for its current job before changing settings.")
            name = str(values.get("worker_name", self.config["worker_name"])).strip()
            mode = values.get("tts_mode", COMMUNITY_TTS_MODE)
            if not name or len(name) > 64 or any(ord(c) < 32 for c in name):
                raise ValueError("Use a worker name between 1 and 64 characters.")
            if mode != COMMUNITY_TTS_MODE:
                raise ValueError("Community training always uses Qwen + Pocket + Piper for V11.")
            self.config.update(worker_name=name, tts_mode=COMMUNITY_TTS_MODE)
            self._save()

    def connect(self, owner, *, check_only=False):
        with self.lock:
            if self.auth.get("busy") or self.process is not None:
                raise RuntimeError("Wait for the current operation before changing GitHub access.")
            self.auth_owner = owner
            self.auth_cancel.clear()
            self.auth = {"busy": True, "message": "Checking GitHub access…" if check_only else "Preparing GitHub sign-in…"}
            self.auth_thread = threading.Thread(target=self._authenticate, args=(check_only,), daemon=True)
            self.auth_thread.start()

    def _authenticate(self, check_only):
        try:
            binary = self._ensure_gh()
            if self.shutdown_event.is_set() or self.auth_cancel.is_set():
                with self.lock:
                    self.auth = {"busy": False, "message": "GitHub sign-in cancelled."}
                return
            if not check_only:
                command = [sys.executable, str(self.source / "watcher_process.py"),
                           "--parent-pid", str(os.getpid()), "--grace-seconds", "5", "--",
                           binary, "auth", "login", "--hostname", "github.com", "--web",
                           "--git-protocol", "https", "--insecure-storage"]
                proc = subprocess.Popen(command,
                                        env=self.environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
                with self.lock:
                    self.auth_proc = proc
                    if self.shutdown_event.is_set() or self.auth_cancel.is_set():
                        proc.terminate()
                proc.stdin.write("\n")
                proc.stdin.close()
                for line in proc.stdout:
                    match = re.search(r"\b([A-Z0-9]{4}-[A-Z0-9]{4})\b", line)
                    if match:
                        with self.lock:
                            self.auth.update(user_code=match[1], verification_url="https://github.com/login/device",
                                             message="Enter this code on GitHub, approve access, then return here.")
                if proc.wait() != 0:
                    raise RuntimeError("GitHub sign-in did not finish. Try connecting again.")
                proc.stdout.close()
            for path in self.auth_dir.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    path.chmod(0o600)
            self.check_access()
            with self.lock:
                self._save()
                self.auth = {"busy": False, "message": f"Connected as {self.account}. Repository access verified."}
                self.message = "Ready to contribute. Enable the worker when this machine is available."
        except Exception as error:
            with self.lock:
                self.auth = ({"busy": False, "message": "GitHub sign-in cancelled."} if self.auth_cancel.is_set()
                             else {"busy": False, "message": str(error), "error": True})
        finally:
            with self.lock:
                if self.auth_proc and self.auth_proc.stdout:
                    self.auth_proc.stdout.close()
                self.auth_proc = None
                self.auth["busy"] = False
            self.wake.set()

    def enable(self):
        if self.shutdown_event.is_set():
            raise RuntimeError("The trainer is shutting down.")
        with self.lock:
            if self.auth.get("busy"):
                raise RuntimeError("Finish GitHub setup first.")
        self.check_access()
        problem = self.readiness(COMMUNITY_TTS_MODE)
        if problem:
            raise RuntimeError(problem)
        with self.lock:
            if self.auth.get("busy"):
                raise RuntimeError("Finish GitHub setup first.")
            self.config["enabled"] = True
            self._save()
            self.wake.set()

    def pause(self, *, stop_now=False):
        with self.lock:
            self.config["enabled"] = False
            self._save()
            self.message = "Stopping the current job safely…" if stop_now and self.process else "Pausing after the current job." if self.process else "Worker paused."
            if stop_now and self.process:
                with contextlib.suppress(ProcessLookupError):
                    self.process.terminate()
            self.wake.set()

    def cancel_auth(self, owner):
        with self.lock:
            if self.auth.get("busy") and owner != self.auth_owner:
                raise RuntimeError("Finish GitHub setup in the browser that started it.")
            self.auth_cancel.set()
            if self.auth_proc:
                self.auth_proc.terminate()

    def disconnect(self):
        with self.lock:
            if self.process or self.auth.get("busy"):
                raise RuntimeError("Stop the worker and finish GitHub setup before disconnecting.")
            self.config["enabled"] = False
            # Credentials are app-owned files, never the shell login/keychain.
            shutil.rmtree(self.auth_dir / "gh", ignore_errors=True)
            (self.auth_dir / "gitconfig").unlink(missing_ok=True)
            self.account, self.can_write = "", False
            self._save()

    def cleanup(self, *, include_unfinished=False):
        with self.lock:
            if self.process is not None or self.config["enabled"]:
                raise RuntimeError("Pause the worker and wait for it to stop before cleaning job data.")
            self._import_receipts()
            self._save()
            if include_unfinished:
                # Keep the tiny provenance receipt for an already-trained
                # package whose upload is waiting in the retained checkout.
                # Deleting its audio/checkpoints must not lose eventual credit.
                for row in job_records(self.root):
                    if row.get("status") != "published" and row.get("trained_hashes"):
                        directory = owned_directory(self.root / "pending-publications")
                        write_json(directory / f"{row['job_id']}.json", row)
            result = cleanup_jobs(self.root, include_unfinished=include_unfinished)
            self._storage = storage_status(self.root)
            return result

    def _line(self, line):
        with self.lock:
            if line.startswith(EVENT_PREFIX):
                try:
                    event = json.loads(line[len(EVENT_PREFIX):])
                except ValueError:
                    return
                if event.get("type") == "job":
                    self.active = {k: event.get(k) for k in ("issue", "phrase", "safe_word")}
                    self.progress = None
                    self.stage, self.message = "training", "Training the community model package."
                elif event.get("type") == "progress":
                    self.progress = event.get("progress")
                elif event.get("type") == "publishing":
                    self.stage, self.message = "publishing", "Validating and publishing the complete model package…"
                    self.progress = None
                elif event.get("type") == "published":
                    self._import_receipts()
                    self._save()
                    self.message = "Publication verified. Completing the GitHub request…"
                return
            self.logs.append(line.rstrip()[:2000])

    def _cleanup_closed_jobs(self, receipts):
        for row in receipts:
            if row.get("status") != "published" or row.get("issue_closed") is not True:
                continue
            with self.lock:
                self.message = "Removing published community job data…"
            job_id = row["job_id"]
            try:
                remove_job(self.root, job_id)
            except (OSError, ValueError) as error:
                self._line(f"Automatic cleanup for {job_id} deferred: {error}")
            else:
                self._line(f"Cleaned up published community job {job_id}.")

    def _run_poll(self, slot):
        env = self.environment()
        env.update(MW_APP_WORKER="1", MW_APP_PYTHON=sys.executable, MW_ONCE="1", MW_MAX_JOBS="1",
                   MW_ISSUE_REPO=REPOSITORY, MW_CATALOG_REPO=REPOSITORY, MW_CATALOG_BRANCH="main",
                   MW_CATALOG_DIR=CATALOG, MW_DRY_RUN="0", MW_RETRY_FAILED="0",
                   MW_LABEL_PROCESSING="mww-processing", MW_LABEL_DONE="mww-added", MW_LABEL_FAILED="mww-failed",
                   MW_CLAIM_PREFIX="mww-watcher-claim", MW_CLAIM_TTL_SECONDS="86400", MW_CLAIM_REFRESH_SECONDS="300",
                   MW_CLEANUP_AFTER_PUBLISH="0", MW_CLEANUP_PUBLISHED_BACKLOG="0",
                   MW_WATCHER_ID=self.config["worker_id"], MWW_TTS_MODE=COMMUNITY_TTS_MODE,
                   MWW_CHILD_VOICE_MIX="balanced", MW_WATCHER_STATE_DIR=str(self.root / "watcher"),
                   MW_WATCHER_LOG_DIR=str(self.root / "watcher/logs"),
                   MW_CATALOG_REPO_DIR=str(self.root / "catalog"), TATER_WAKE_TMP_ROOT=str(self.root / "tmp"),
                   TATER_WAKE_DATA_DIR=str(self.data), MW_COMMUNITY_ROOT=str(self.root),
                   MW_COMMUNITY_ACCOUNT=self.account, PYTHONUNBUFFERED="1")
        cmd = [sys.executable, str(self.source / "watcher_process.py"), "--parent-pid", str(os.getpid()),
               "--grace-seconds", "20", "--", "/bin/bash", str(self.source / "watcher.sh")]
        with self.lock:
            if not self.config["enabled"] or self.shutdown_event.is_set():
                return
            self.stage, self.message = "working", "Checking the community queue…"
            self.active = self.progress = None
            self.process = subprocess.Popen(cmd, env=env, cwd=self.source, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                                            pass_fds=(slot.fileno(),) if hasattr(slot, "fileno") else ())
            proc = self.process
        try:
            for line in proc.stdout:
                self._line(line)
            code = proc.wait()
            if code not in (0, 130, 143):
                raise RuntimeError("The community watcher stopped. See its log for details.")
        finally:
            try:
                proc.stdout.close()
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
                with self.lock:
                    self.active = self.progress = None
                    receipts = self._import_receipts()
                    self._save()
                # Keep the worker busy until cleanup finishes so manual
                # cleanup and the next job cannot race this deletion.
                self._cleanup_closed_jobs(receipts)
            finally:
                with self.lock:
                    self.process = None
                    self.active = self.progress = None
                    self._storage = {}

    def _loop(self):
        while not self.shutdown_event.is_set():
            if self.config["enabled"] and not self.auth.get("busy"):
                slot = None
                try:
                    self.check_access()
                    slot = self.acquire_slot()
                    if slot is None:
                        with self.lock:
                            self.stage, self.message = "waiting", "Waiting for personal training to finish."
                    else:
                        problem = self.readiness(COMMUNITY_TTS_MODE)
                        if problem:
                            raise RuntimeError(problem)
                        self._run_poll(slot)
                        with self.lock:
                            self.stage, self.message = (("waiting", "Waiting for the next available request.")
                                                       if self.config["enabled"] else ("paused", "Worker paused."))
                except Exception as error:
                    with self.lock:
                        self.stage, self.message = "needs_attention", str(error)
                finally:
                    if slot is not None:
                        self.release_slot(slot)
            else:
                with self.lock:
                    self.stage = "paused"
            self.wake.wait(60)
            self.wake.clear()

    def shutdown(self):
        self.shutdown_event.set()
        self.auth_cancel.set()
        with self.lock:
            if self.process:
                with contextlib.suppress(ProcessLookupError):
                    self.process.terminate()
            if self.auth_proc:
                with contextlib.suppress(ProcessLookupError):
                    self.auth_proc.terminate()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=35)
        if self.auth_thread:
            self.auth_thread.join(timeout=2)
