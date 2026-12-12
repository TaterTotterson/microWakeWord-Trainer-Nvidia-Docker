from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from community_api import install_community_routes, acquire_file_slot, release_file_slot
from community_storage import (REPOSITORY, SUFFIXES, cleanup_jobs, job_directory, now,
                               prepare_workspace, read_json, storage_status, write_json)
from community_worker import CommunityWorker
import community_job

ROOT = Path(__file__).resolve().parents[1]


class CommunityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.data = self.base / "data"
        self.data.mkdir()
        self.worker = CommunityWorker(ROOT, self.data, acquire_slot=Mock(return_value=None),
                                      release_slot=Mock(), readiness=Mock(return_value=""))
        self.addCleanup(self.worker.shutdown)

    def receipt(self, issue=12, status="published", word="hey_tater"):
        job = job_directory(self.worker.root, f"issue-{issue}")
        row = dict(job_id=job.name, repository=REPOSITORY, issue=issue, phrase=word,
                   safe_word=word, status=status, trained_here=True, account="test-user", finished_at=now())
        write_json(job / "job.json", row)
        (job / "scratch.wav").write_bytes(b"scratch" * 100)
        return job

    def test_saved_lighter_modes_migrate_without_losing_worker_state(self):
        identity = self.worker.config["worker_id"]
        history = {"issue-12": {"safe_word": "hey_tater", "finished_at": now()}}
        auth = self.worker.auth_dir / "gh/hosts.yml"
        auth.parent.mkdir(); auth.write_text("local-login-fixture")
        for old_mode in ("piper", "piper_pocket", "modern", "hybrid"):
            with self.subTest(mode=old_mode):
                write_json(self.worker.root / "state.json", dict(enabled=True, worker_id=identity,
                    worker_name="Community PC", tts_mode=old_mode, history=history, account="fixture"))
                migrated = CommunityWorker(ROOT, self.data, acquire_slot=Mock(), release_slot=Mock(), readiness=Mock())
                self.addCleanup(migrated.shutdown)
                self.assertEqual(migrated.config["tts_mode"], "hybrid")
                self.assertEqual(read_json(self.worker.root / "state.json")["tts_mode"], "hybrid")
                self.assertTrue(migrated.config["enabled"])
                self.assertEqual(migrated.config["worker_id"], identity)
                self.assertEqual(migrated.config["worker_name"], "Community PC")
                self.assertEqual(migrated.history, history)
                self.assertEqual(auth.read_text(), "local-login-fixture")

    def test_worker_settings_cannot_select_a_lighter_tts_mode(self):
        for mode in ("piper", "piper_pocket", "modern", None):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "always uses Qwen"):
                self.worker.configure({"tts_mode": mode})
        self.worker.configure({"worker_name": "Community PC"})
        self.assertEqual(self.worker.config["worker_name"], "Community PC")
        self.assertEqual(self.worker.config["tts_mode"], "hybrid")
        self.worker.configure({"tts_mode": "hybrid"})

    def test_workspace_shares_reusable_inputs_but_never_personal_words(self):
        personal = self.data / "personal_samples/take.wav"
        personal.parent.mkdir(); personal.write_bytes(b"personal")
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        self.assertEqual((workspace / "tts-envs").resolve(), self.data / "tts-envs")
        self.assertEqual((workspace / "tools").resolve(), self.data / "tools")
        self.assertFalse((workspace / "personal_samples").exists())
        self.assertFalse((workspace / "wake_word_library").exists())
        self.assertFalse((workspace / "trained_wake_words").exists())
        self.assertEqual(personal.read_bytes(), b"personal")

    def test_shared_input_links_survive_moving_the_data_folder(self):
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        relative = workspace.relative_to(self.data)
        moved = self.base / "moved-data"
        self.data.rename(moved)
        self.assertEqual((moved / relative / "tools").resolve(), moved / "tools")
        self.assertEqual((moved / relative / "openwakeword/assets").resolve(), moved / "openwakeword/assets")

    def test_docker_jobs_reuse_prepared_training_datasets(self):
        prepared = self.data / "training_datasets/negative_datasets/speech/features.npy"
        prepared.parent.mkdir(parents=True)
        prepared.write_bytes(b"prepared")
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        second = prepare_workspace(self.data, self.worker.root, 13)
        self.assertEqual((workspace / "training_datasets").resolve(), prepared.parents[2])
        self.assertEqual((second / prepared.relative_to(self.data)).read_bytes(), b"prepared")
        self.receipt()
        self.worker.cleanup()
        self.assertEqual(prepared.read_bytes(), b"prepared")

    def test_docker_job_can_resume_with_the_shared_cache_and_keep_its_old_data(self):
        workspace = self.worker.root / "jobs/issue-12/data"
        relative = Path("training_datasets/downloads/speech.zip")
        for root, data in ((self.data, b"shared"), (workspace, b"partially staged")):
            archive = root / relative
            archive.parent.mkdir(parents=True)
            archive.write_bytes(data)
        self.assertEqual(prepare_workspace(self.data, self.worker.root, 12), workspace)
        self.assertTrue((workspace / "training_datasets").is_symlink())
        self.assertEqual((workspace / relative).read_bytes(), b"shared")
        self.assertEqual(prepare_workspace(self.data, self.worker.root, 12), workspace)
        backup, = workspace.parent.glob("previous-training-datasets-*")
        self.assertEqual((backup / relative).read_bytes(), b"partially staged")

    def test_docker_job_reuses_legacy_downloads_when_there_is_no_shared_cache(self):
        workspace = self.worker.root / "jobs/issue-12/data"
        relative = Path("training_datasets/downloads/speech.zip")
        archive = workspace / relative
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"previous download")
        self.assertEqual(prepare_workspace(self.data, self.worker.root, 12), workspace)
        self.assertTrue((workspace / "training_datasets").is_symlink())
        self.assertEqual((self.data / relative).read_bytes(), b"previous download")
        self.assertEqual(archive.read_bytes(), b"previous download")

    def test_portable_github_cli_download_verifies_checksum_before_installing(self):
        import hashlib
        import zipfile
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr("gh_2.0.0_macOS_arm64/bin/gh", "#!/bin/sh\nexit 0\n")
        payload = archive.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        def fetch(url, **kwargs):
            if not isinstance(url, str):
                return io.BytesIO(b'{"tag_name":"v2.0.0"}')
            self.assertTrue(url.startswith("https://github.com/cli/cli/releases/download/v2.0.0/"))
            return io.BytesIO(f"{digest}  gh_2.0.0_macOS_arm64.zip\n".encode() if url.endswith("checksums.txt") else payload)
        with patch.object(self.worker, "gh", return_value=None), patch("community_worker.platform.system", return_value="Darwin"), patch("community_worker.platform.machine", return_value="arm64"), patch("community_worker.urlopen", side_effect=fetch):
            binary = Path(self.worker._ensure_gh())
            self.assertEqual(binary.read_text(), "#!/bin/sh\nexit 0\n")
            self.assertTrue(os.access(binary, os.X_OK))
            digest = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                self.worker._ensure_gh()
            self.assertEqual(binary.read_text(), "#!/bin/sh\nexit 0\n")

    def test_cleanup_unlinks_shared_inputs_without_measuring_or_deleting_them(self):
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        shared = self.data / "tts-envs/pocket/model"
        shared.parent.mkdir(); shared.write_bytes(b"x" * 100000)
        self.receipt()
        (workspace / "generated_samples").mkdir()
        (workspace / "generated_samples/sample.wav").write_bytes(b"y" * 123)
        self.assertLess(storage_status(self.worker.root)["reclaimable_bytes"], 5000)
        self.assertEqual(self.worker.cleanup()["removed_jobs"], 1)
        self.assertTrue(shared.is_file())
        self.assertFalse((self.worker.root / "jobs/issue-12").exists())

    def test_worker_cleans_closed_jobs_after_saving_credit_and_keeps_shared_data(self):
        job = self.receipt()
        prepare_workspace(self.data, self.worker.root, 12)
        shared_model = self.data / "tts-envs/shared-model"
        shared_model.write_bytes(b"reused")
        legacy = self.receipt(13, word="older")
        pending = self.receipt(14, "publishing", "pending")
        failed = self.receipt(15, "failed", "failed")
        self.worker.config["enabled"] = True
        process = Mock(stdout=io.StringIO(""))
        process.poll.return_value = 0

        def watcher_exit():
            self.assertTrue((job / "scratch.wav").exists())
            row = read_json(job / "job.json")
            write_json(job / "job.json", {**row, "issue_closed": True})
            return 0

        process.wait.side_effect = watcher_exit
        with patch("community_worker.subprocess.Popen", return_value=process):
            self.worker._run_poll(None)

        self.assertFalse(job.exists())
        self.assertEqual(shared_model.read_bytes(), b"reused")
        self.assertTrue(all(folder.is_dir() for folder in (legacy, pending, failed)))
        self.assertIn("issue-12", read_json(self.worker.root / "state.json")["history"])
        self.assertIn("Cleaned up published community job issue-12.", self.worker.logs)

    def test_worker_retries_failed_cleanup_with_receipt_intact(self):
        job = self.receipt()
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        row = read_json(job / "job.json")
        write_json(job / "job.json", {**row, "issue_closed": True})
        self.worker.config["enabled"] = True

        def watcher():
            process = Mock(stdout=io.StringIO(""))
            process.wait.return_value = process.poll.return_value = 0
            return process

        with (patch("community_worker.subprocess.Popen", return_value=watcher()),
              patch("community_storage.shutil.rmtree", side_effect=PermissionError("busy"))):
            self.worker._run_poll(None)
        self.assertTrue(workspace.is_dir())
        self.assertTrue(read_json(job / "job.json")["issue_closed"])
        self.assertIsNone(self.worker.process)
        self.assertTrue(any("Automatic cleanup for issue-12 deferred" in line for line in self.worker.logs))

        with patch("community_worker.subprocess.Popen", return_value=watcher()):
            self.worker._run_poll(None)
        self.assertFalse(job.exists())
        self.assertIn("issue-12", read_json(self.worker.root / "state.json")["history"])

    def test_cleanup_preserves_unfinished_jobs_catalog_auth_and_personal_data(self):
        self.receipt()
        unfinished = self.receipt(13, "publishing", "hey_spud")
        keep = [self.worker.auth_dir / "gh/hosts.yml", self.worker.root / "catalog/model.tflite",
                self.data / "wake_word_library/words/personal/model", self.data / "personal_samples/take"]
        for path in keep:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"keep")
        self.worker.cleanup()
        self.assertTrue(unfinished.is_dir())
        self.assertTrue(all(p.read_bytes() == b"keep" for p in keep))
        self.worker.cleanup(include_unfinished=True)
        self.assertFalse(unfinished.exists())
        self.assertTrue(all(p.is_file() for p in keep))

    def test_cleanup_refuses_running_enabled_and_symlinked_namespaces(self):
        self.receipt()
        for enabled, process in ((True, None), (False, Mock())):
            self.worker.config["enabled"], self.worker.process = enabled, process
            with self.assertRaises(RuntimeError):
                self.worker.cleanup()
        self.worker.config["enabled"], self.worker.process = False, None
        external = self.base / "external"; external.mkdir()
        (external / "keep").write_text("keep")
        (self.worker.root / "jobs/issue-99").symlink_to(external)
        self.worker.cleanup(include_unfinished=True)
        self.assertTrue((external / "keep").is_file())
        (self.worker.root / "jobs").rename(self.worker.root / "old-jobs")
        (self.worker.root / "jobs").symlink_to(external)
        with self.assertRaises(ValueError):
            job_directory(self.worker.root, "issue-99")

    def test_credit_is_durable_unique_and_excludes_unpublished_or_preexisting_models(self):
        self.receipt()
        self.receipt(14)
        self.receipt(15, "failed", "hey_failed")
        preexisting = self.receipt(16, "published", "hey_existing")
        row = read_json(preexisting / "job.json"); row["trained_here"] = False
        write_json(preexisting / "job.json", row)
        self.worker.cleanup()
        other = CommunityWorker(ROOT, self.data, acquire_slot=Mock(), release_slot=Mock(), readiness=Mock())
        self.assertEqual(other.status()["completed_words"], 1)
        self.assertEqual(other.status()["completed_jobs"], 2)
        self.assertFalse(other.config["enabled"])
        self.assertEqual(other.config["worker_id"], self.worker.config["worker_id"])

    def test_file_slot_excludes_another_worker_and_can_be_released(self):
        path = self.data / "machine.lock"
        first = acquire_file_slot(path)
        self.assertIsNone(acquire_file_slot(path))
        release_file_slot(first)
        release_file_slot(acquire_file_slot(path))

    def test_app_slot_waits_for_dataset_operations_and_excludes_personal_training(self):
        import threading
        import trainer_server as server
        acquired = threading.Event()
        slots = []
        def reserve():
            slots.append(server._community_acquire_slot())
            acquired.set()
        with patch.object(server, "STATE", {"training": {"running": False}}), patch.object(server, "_COMMUNITY_RESERVED", False), patch.object(server, "COMMUNITY_TRAINING_LOCK", self.data / "app-training.lock"):
            with server.DATA_MANAGEMENT_LOCK:
                thread = threading.Thread(target=reserve)
                thread.start()
                self.assertFalse(acquired.wait(.1))
            self.assertTrue(acquired.wait(2))
            thread.join(2)
            try:
                self.assertIsNotNone(slots[0])
                self.assertTrue(server._COMMUNITY_RESERVED)
                self.assertIsNone(server._community_acquire_slot())
            finally:
                server._community_release_slot(slots[0])
            server.STATE["training"]["running"] = True
            self.assertIsNone(server._community_acquire_slot())

    def test_readiness_and_repository_permission_block_enabling(self):
        with patch.object(self.worker, "gh", return_value="gh"), patch.object(self.worker, "_gh_json", side_effect=[{"login": "reader"}, {"permissions": {"push": False}}]):
            with self.assertRaisesRegex(RuntimeError, "collaborator write access"):
                self.worker.enable()
        self.assertFalse(self.worker.config["enabled"])
        with patch.object(self.worker, "check_access"):
            self.worker.config["tts_mode"] = "piper"
            self.worker.readiness.return_value = "Pocket setup is required"
            with self.assertRaisesRegex(RuntimeError, "Pocket"):
                self.worker.enable()
        self.worker.readiness.assert_called_once_with("hybrid")
        self.worker.acquire_slot.assert_not_called()

    def test_app_auth_does_not_use_shell_tokens_or_global_git_config(self):
        with patch.dict(os.environ, {"GH_TOKEN": "secret1", "GITHUB_TOKEN": "secret2", "MW_GITHUB_TOKEN": "secret3"}):
            env = self.worker.environment()
        self.assertNotIn("GH_TOKEN", env)
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("MW_GITHUB_TOKEN", env)
        self.assertTrue(env["GIT_CONFIG_GLOBAL"].startswith(str(self.worker.auth_dir)))
        self.assertTrue(env["GH_CONFIG_DIR"].startswith(str(self.worker.auth_dir)))

    def test_app_job_ignores_shell_watcher_repository_and_storage_overrides(self):
        self.worker.config["enabled"] = True
        self.worker.config["tts_mode"] = "piper_pocket"
        process = Mock(stdout=io.StringIO(""))
        process.wait.return_value = process.poll.return_value = 0
        slot = acquire_file_slot(self.data / "test-slot")
        try:
            with patch.dict(os.environ, {"MW_ISSUE_REPO": "other/queue", "MW_CATALOG_DIR": "old-folder", "MW_WATCHER_LOG_DIR": "/personal/logs", "MW_DRY_RUN": "1", "MWW_TTS_MODE": "piper"}), patch("community_worker.subprocess.Popen", return_value=process) as spawn:
                self.worker._run_poll(slot)
                env = spawn.call_args.kwargs["env"]
            self.assertEqual(env["MW_ISSUE_REPO"], REPOSITORY)
            self.assertEqual(env["MW_CATALOG_REPO"], REPOSITORY)
            self.assertEqual(env["MW_CATALOG_DIR"], "microWakeWordsV11")
            self.assertEqual(env["MW_DRY_RUN"], "0")
            self.assertEqual(env["MWW_TTS_MODE"], "hybrid")
            self.assertEqual(read_json(self.worker.root / "state.json")["tts_mode"], "hybrid")
            self.assertTrue(env["MW_WATCHER_LOG_DIR"].startswith(str(self.worker.root)))
        finally:
            release_file_slot(slot)

    def test_auth_codes_are_visible_only_to_the_browser_that_started_setup(self):
        self.worker.auth_owner = "owner"
        self.worker.auth = {"busy": True, "user_code": "ABCD-1234", "verification_url": "https://github.com/login/device"}
        self.assertNotIn("user_code", self.worker.status("other")["auth"])
        self.assertEqual(self.worker.status("owner")["auth"]["user_code"], "ABCD-1234")
        with self.assertRaises(RuntimeError):
            self.worker.cancel_auth("other")

    def test_device_login_cancellation_reaps_cli_and_clears_code(self):
        gh = self.base / "gh"
        gh.write_text(f"#!{sys.executable}\nimport time\nprint('First copy your one-time code: ABCD-1234', flush=True)\ntime.sleep(30)\n")
        gh.chmod(0o755)
        with patch.object(self.worker, "_ensure_gh", return_value=str(gh)):
            self.worker.connect("browser")
            deadline = time.monotonic() + 5
            while not self.worker.auth.get("user_code") and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertEqual(self.worker.auth.get("user_code"), "ABCD-1234")
            self.worker.cancel_auth("browser")
            self.worker.auth_thread.join(5)
        self.assertFalse(self.worker.auth_thread.is_alive())
        self.assertFalse(self.worker.auth["busy"])
        self.assertNotIn("user_code", self.worker.auth)

    def test_pause_is_persisted_without_stopping_job_stop_now_requests_termination(self):
        self.worker.process = Mock()
        self.worker.pause()
        self.worker.process.terminate.assert_not_called()
        self.assertFalse(read_json(self.worker.root / "state.json")["enabled"])
        self.worker.pause(stop_now=True)
        self.worker.process.terminate.assert_called_once()
        self.worker.process = None

    def test_api_requires_same_origin_cookie_and_protects_cleanup(self):
        app = FastAPI()
        with patch("community_api.CommunityWorker", return_value=self.worker):
            install_community_routes(app, ROOT, self.data, acquire_slot=Mock(), release_slot=Mock(), readiness=Mock())
            client = TestClient(app)
            self.assertEqual(client.post("/api/community/pause").status_code, 403)
            first = client.get("/api/community/status")
            self.assertEqual(first.status_code, 200)
            self.assertIn("HttpOnly", first.headers["set-cookie"])
            self.assertEqual(client.post("/api/community/pause", headers={"Origin": "https://other.example"}).status_code, 403)
            origin = {"Origin": "http://testserver"}
            self.assertEqual(client.post("/api/community/pause", headers=origin).status_code, 200)
            self.assertEqual(client.post("/api/community/settings", headers=origin,
                                         json={"tts_mode": "piper"}).status_code, 400)
            self.assertEqual(client.post("/api/community/settings", headers=origin,
                                         json={"worker_name": "Community PC"}).status_code, 200)
            self.worker.config["enabled"] = True
            self.assertEqual(client.post("/api/community/cleanup", headers=origin).status_code, 409)

    def test_job_training_uses_isolated_paths_and_all_four_detectors(self):
        workspace = prepare_workspace(self.data, self.worker.root, 12)
        server = SimpleNamespace(_append_train_log=lambda line: False,
                                 STATE={"training": {"exit_code": 0}}, _run_training_background=Mock(),
                                 _ensure_training_venv=Mock(), DATA_DIR=workspace)
        suggestions = ["day tater", "ray tater", "hey tailor", "hey later", "hey waiter"]
        with (patch.dict(os.environ, {"TATER_WAKE_DATA_DIR": str(self.data), "MWW_TTS_MODE": "piper"}),
              patch.dict(sys.modules, {"trainer_server": server}),
              patch("room_verifier.suggest_reject_phrases", return_value=suggestions) as generate):
            community_job.train(workspace, "hey tater", "hey_tater")
            self.assertEqual(os.environ["MWW_TTS_MODE"], "hybrid")
            self.assertEqual(Path(os.environ["PERSONAL_DIR"]), workspace / "personal_samples")
            self.assertEqual(Path(os.environ["TRAINED_WAKE_WORDS_DIR"]), workspace / "trained_wake_words")
            self.assertEqual(Path(os.environ["OWW_VENV_DIR"]), self.data / "openwakeword/.venv")
            self.assertEqual(Path(os.environ["NWW_VENV_DIR"]), self.data / "nanowakeword/.venv")
            if (ROOT / "cli").is_dir():
                self.assertIn(str(workspace), os.environ["TRAIN_CMD"])
                self.assertEqual(os.environ["REC_VENV_DIR"], sys.prefix)
        generate.assert_called_once_with("hey tater", "en")
        options = server._run_training_background.call_args.kwargs
        self.assertEqual(options["generated_negative_phrases"], suggestions[:3])
        self.assertEqual(options["tts_mode"], "hybrid")
        self.assertTrue(all(options[name] for name in ("train_microwakeword", "train_openwakeword", "train_nanowakeword_cnn", "train_nanowakeword_gru")))

    def test_shutdown_stops_detached_training_workers_before_releasing_slot(self):
        import shutil
        import threading
        source = self.base / "source"; source.mkdir()
        shutil.copy2(ROOT / "watcher_process.py", source / "watcher_process.py")
        pid_file = self.base / "detached.pid"
        # This represents TTS creating its own session, beyond a simple killpg.
        child = self.base / "child.py"
        child.write_text("import subprocess,time\nfrom pathlib import Path\n"
                         f"p=subprocess.Popen([{sys.executable!r},'-c','import time; time.sleep(60)'],start_new_session=True)\n"
                         f"Path({str(pid_file)!r}).write_text(str(p.pid))\n"
                         "time.sleep(60)\n")
        (source / "watcher.sh").write_text(f"#!/bin/bash\nexec {sys.executable} {child}\n")
        self.worker.source = source
        self.worker.config["enabled"] = True
        slot = acquire_file_slot(self.data / "test.lock")
        thread = __import__('threading').Thread(target=self.worker._run_poll, args=(slot,))
        thread.start()
        deadline = time.monotonic() + 6
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(.03)
        self.assertTrue(pid_file.exists())
        pid = int(pid_file.read_text())
        self.worker.pause(stop_now=True)
        thread.join(10)
        release_file_slot(slot)
        self.assertFalse(thread.is_alive())
        # A killed child can briefly remain a zombie until the OS reaps it.
        result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
        self.assertTrue(not result.stdout.strip() or result.stdout.strip().startswith("Z"))


VALIDATOR = '''import hashlib,json
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
def bundle_model_fields(path):
    row=json.loads(path.read_text())
    return {'valid': True} if all(hashlib.sha256(path.with_name(name).read_bytes()).hexdigest()==sha for name,sha in row['files'].items()) else {}
if __name__=='__main__':
    Path('wake_word_manifest.json').write_text('{}')
'''
PARSER = '''import json,shlex,sys
from pathlib import Path
row=json.loads(Path(sys.argv[1]).read_text())['issue']
phrase=row['title'].split(':',1)[1].strip()
Path(sys.argv[2]).write_text('SAFE_WORD=hey_tater\\nSHOULD_TRAIN=1\\nREQUEST_ERROR=\\n')
'''


class CommunityPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / "catalog"
        self.origin = self.root / "remote.git"
        self.data = self.root / "data"; self.data.mkdir()
        self.community = self.data / "community-training"
        self.git(self.root, "init", "--bare", str(self.origin))
        self.git(self.root, "init", "-b", "main", str(self.repo))
        self.git(self.repo, "config", "user.name", "Fixture")
        self.git(self.repo, "config", "user.email", "fixture@example.com")
        self.git(self.repo, "remote", "add", "origin", str(self.origin))
        (self.repo / "scripts").mkdir()
        (self.repo / "scripts/generate_wake_word_manifest.py").write_text(VALIDATOR)
        (self.repo / "scripts/parse_wake_word_request.py").write_text(PARSER)
        self.git(self.repo, "add", "."); self.git(self.repo, "commit", "-m", "Initial")
        self.git(self.repo, "push", "-u", "origin", "main")
        self.calls = []
        self.original_command = community_job.command
        self.fail_push = False
        self.fail_close = False
        self.cwd = Path.cwd(); os.chdir(self.repo); self.addCleanup(os.chdir, self.cwd)
        env = dict(WAKE_WORD_ISSUE_NUMBER="12", MW_COMMUNITY_ROOT=str(self.community),
                   TATER_WAKE_DATA_DIR=str(self.data), MW_COMMUNITY_ACCOUNT="fixture")
        context = patch.dict(os.environ, env); context.start(); self.addCleanup(context.stop)
        context = patch.object(community_job, "gh_json", return_value={"number": 12, "title": "mww: hey tater", "state": "open"})
        context.start(); self.addCleanup(context.stop)
        context = patch.object(community_job, "command", side_effect=self.command)
        context.start(); self.addCleanup(context.stop)

    def git(self, repo, *args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE).decode()

    def command(self, *args, **kwargs):
        self.calls.append(args)
        if args[:3] == ("gh", "issue", "close") and self.fail_close:
            raise subprocess.CalledProcessError(1, args)
        if args[0] == "gh":
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[:2] == ("git", "push") and self.fail_push:
            return subprocess.CompletedProcess(args, 1, "", "network unavailable")
        return self.original_command(*args, **kwargs)

    def trained(self, workspace, phrase, word):
        import hashlib
        output = workspace / "trained_wake_words"; output.mkdir()
        records = {}
        for suffix in SUFFIXES[1:]:
            path = output / (word + suffix); path.write_bytes(path.name.encode())
            records[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(output / (word + SUFFIXES[0]), {"schema_version": 4, "files": records})
        return output

    def test_full_publication_is_verified_then_recorded_and_closed(self):
        with patch.object(community_job, "train", side_effect=self.trained) as train, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(community_job.run(), 0)
        train.assert_called_once()
        receipt = read_json(self.community / "jobs/issue-12/job.json")
        self.assertEqual(receipt["status"], "published")
        self.assertTrue(receipt["issue_closed"])
        self.assertTrue(receipt["trained_here"])
        self.assertEqual(receipt["commit"], self.git(self.repo, "rev-parse", "origin/main").strip())
        self.assertTrue(any(call[:3] == ("gh", "issue", "close") for call in self.calls))
        for suffix in SUFFIXES:
            self.assertTrue(self.git(self.repo, "show", f"origin/main:microWakeWordsV11/hey_tater{suffix}"))

    def test_publication_restores_the_missing_esphome_manifest_without_retraining(self):
        workspace = self.community / "jobs/issue-12/data"
        workspace.mkdir(parents=True)
        trained = self.trained(workspace, "hey tater", "hey_tater")
        bundle_path = trained / "hey_tater.wake-bundle.json"
        bundle = read_json(bundle_path)
        manifest = trained / "hey_tater.esphome.json"
        manifest.unlink()
        del bundle["files"][manifest.name]
        bundle["micro_wake_word"] = {
            "type": "micro", "wake_word": "hey tater", "model": "hey_tater.tflite",
            "version": 2, "micro": {"probability_cutoff": 0.96},
        }
        write_json(bundle_path, bundle)
        with patch.object(community_job, "train") as train, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(community_job.run(), 0)
        train.assert_not_called()
        committed = json.loads(self.git(self.repo, "show", f"origin/main:microWakeWordsV11/{manifest.name}"))
        self.assertEqual(committed, bundle["micro_wake_word"])

    def test_incomplete_package_does_not_dirty_the_catalog(self):
        def incomplete(workspace, phrase, word):
            output = self.trained(workspace, phrase, word)
            (output / f"{word}.oww.onnx").unlink()
            return output

        with patch.object(community_job, "train", side_effect=incomplete), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "valid community package"):
                community_job.run()
        self.assertEqual(self.git(self.repo, "status", "--porcelain"), "")

    def test_model_checksum_mismatch_does_not_dirty_the_catalog(self):
        def corrupted(workspace, phrase, word):
            output = self.trained(workspace, phrase, word)
            (output / f"{word}.oww.onnx").write_bytes(b"corrupted model")
            return output

        with patch.object(community_job, "train", side_effect=corrupted), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "valid community package"):
                community_job.run()
        self.assertEqual(self.git(self.repo, "status", "--porcelain"), "")

    def test_failed_issue_close_keeps_published_job_available_for_recovery(self):
        self.fail_close = True
        with patch.object(community_job, "train", side_effect=self.trained), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                community_job.run()
        job = self.community / "jobs/issue-12"
        receipt = read_json(job / "job.json")
        self.assertEqual(receipt["status"], "published")
        self.assertNotIn("issue_closed", receipt)
        self.assertTrue((job / "data").is_dir())

    def test_failed_push_keeps_complete_models_for_retry_without_retraining(self):
        self.fail_push = True
        with patch.object(community_job, "train", side_effect=self.trained) as train, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(community_job.run(), 75)
            self.assertEqual(read_json(self.community / "jobs/issue-12/job.json")["status"], "publishing")
            self.assertFalse(any(call[:3] == ("gh", "issue", "close") for call in self.calls))
            self.fail_push = False
            self.assertEqual(community_job.run(), 0)
        train.assert_called_once()
        self.assertTrue(read_json(self.community / "jobs/issue-12/job.json")["trained_here"])

    def test_discarding_job_scratch_preserves_pending_publication_and_credit(self):
        self.fail_push = True
        with patch.object(community_job, "train", side_effect=self.trained) as train, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(community_job.run(), 75)
            worker = CommunityWorker(ROOT, self.data, acquire_slot=Mock(), release_slot=Mock(), readiness=Mock())
            self.assertEqual(worker.cleanup(include_unfinished=True)["removed_jobs"], 1)
            self.assertTrue((self.community / "pending-publications/issue-12.json").is_file())
            self.fail_push = False
            self.assertEqual(community_job.run(), 0)
            worker._import_receipts()
            self.assertEqual(worker.status()["completed_words"], 1)
        train.assert_called_once()
        self.assertFalse((self.community / "pending-publications/issue-12.json").exists())

    def test_retries_v11_package_with_verifier_without_retraining(self):
        def trained_with_verifier(workspace, phrase, word):
            import hashlib
            output = self.trained(workspace, phrase, word)
            bundle_path = output / f"{word}.wake-bundle.json"
            bundle = read_json(bundle_path)
            verifier = output / f"{word}.verifier.json"
            verifier.write_text('{"type": "phone_path_verifier"}')
            bundle["wake_verifier"] = {"model": verifier.name}
            bundle["files"][verifier.name] = hashlib.sha256(verifier.read_bytes()).hexdigest()
            write_json(bundle_path, bundle)
            return output

        self.fail_push = True
        with patch.object(community_job, "train", side_effect=trained_with_verifier) as train, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(community_job.run(), 75)
            self.fail_push = False
            self.assertEqual(community_job.run(), 0)
        train.assert_called_once()
        receipt = read_json(self.community / "jobs/issue-12/job.json")
        self.assertEqual(receipt["catalog"], "microWakeWordsV11")
        self.assertIn(".verifier.json", receipt["trained_hashes"])
        self.assertIn("phone_path_verifier", self.git(self.repo, "show", "origin/main:microWakeWordsV11/hey_tater.verifier.json"))
        self.assertIn("microWakeWordsV11/hey_tater.wake-bundle.json",
                      (self.community / "jobs/issue-12/comment.md").read_text())

    def test_failed_training_never_publishes_or_claims_credit(self):
        with patch.object(community_job, "train", side_effect=RuntimeError("quality failed")), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "quality failed"):
                community_job.run()
        receipt = read_json(self.community / "jobs/issue-12/job.json")
        self.assertEqual(receipt["status"], "failed")
        self.assertFalse(receipt.get("trained_here"))
        self.assertFalse(any(call[:2] == ("git", "push") for call in self.calls))
        self.assertTrue(any("mww-failed" in call for call in self.calls))


if __name__ == "__main__":
    unittest.main()
