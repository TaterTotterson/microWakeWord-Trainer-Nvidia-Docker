import contextlib
import io
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pocket_setup import PocketSetup
from cli import pocket_setup_worker as worker
from tts_config import preserve_huggingface_login


class PocketSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.setup = PocketSetup(self.root, self.root / "data")
        self.addCleanup(self.setup.cancel)

    def mark_ready(self, language="en"):
        weights = self.setup.data / ".cache/huggingface/hub/models--kyutai--pocket-tts/blobs/model"
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b"verified model")
        marker = self.setup.marker(language)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"setup_version": 1, "pocket_version": "4.0.1", "language": language, "files": {str(weights): weights.stat().st_size}}))
        return weights

    def test_ready_requires_verified_files_and_survives_restart(self):
        self.assertFalse(self.setup.status()["ready"])
        weights = self.mark_ready()
        self.assertTrue(PocketSetup(self.root, self.setup.data).status()["ready"])
        self.assertFalse(self.setup.status("fr")["ready"])
        weights.unlink()
        self.assertFalse(self.setup.status()["ready"])

    def test_ready_marker_cannot_reference_unrelated_files(self):
        self.mark_ready()
        marker = self.setup.marker("en")
        record = json.loads(marker.read_text())
        unrelated = self.root / "private"
        unrelated.write_bytes(b"private")
        record["files"] = {str(unrelated): 7}
        marker.write_text(json.dumps(record))
        self.assertFalse(self.setup.cached("en"))

    def test_browser_login_defaults_to_persistent_docker_data(self):
        with patch.dict(os.environ, {"HF_HOME": str(self.root / "ephemeral")}, clear=True):
            environment = self.setup.environment()
        self.assertEqual(environment["HF_TOKEN_PATH"], str(self.setup.data / ".cache/huggingface/token"))
        self.assertEqual(environment["HF_HOME"], str(self.setup.data / ".cache/huggingface"))

    def test_cache_redirection_preserves_explicit_login_and_both_cache_names(self):
        with patch.dict(os.environ, {"HF_TOKEN_PATH": "/configured/login", "HF_HUB_CACHE": "/old-cache"}):
            environment = self.setup.environment()
        self.assertEqual(environment["HF_TOKEN_PATH"], "/configured/login")
        self.assertEqual(environment["HF_HUB_CACHE"], environment["HUGGINGFACE_HUB_CACHE"])
        self.assertEqual(environment["HF_HOME"], str(self.setup.data / ".cache/huggingface"))

    def test_training_uses_persisted_login_and_respects_explicit_credentials(self):
        import argparse
        from cli.tts_generate_samples import Generator
        data = self.root / 'training'
        token = data / '.cache/huggingface/token'
        token.parent.mkdir(parents=True)
        token.write_text('fake-local-login')
        args = argparse.Namespace(phrase='hey tater', language='en', tts_mode='piper_pocket', samples=4, batch_size=4, voice_count=128, data_dir=data, output_dir=data/'samples', ffmpeg='ffmpeg')
        with patch.dict(os.environ, {}, clear=True):
            instance = Generator(args)
        self.assertEqual(instance.env['HF_TOKEN_PATH'], str(token.resolve()))
        self.assertEqual(instance.env['HF_HUB_CACHE'], instance.env['HUGGINGFACE_HUB_CACHE'])
        with patch.dict(os.environ, {'HF_TOKEN_PATH': '/explicit/login'}, clear=True):
            self.assertEqual(Generator(args).env['HF_TOKEN_PATH'], '/explicit/login')

    def test_only_public_authorization_fields_reach_browser_state(self):
        self.setup.event({"stage": "waiting", "message": "Approve sign-in", "verification_url": "https://huggingface.co/oauth/device?user_code=ABCD-EFGH", "user_code": "ABCD-EFGH", "access_token": "secret-access", "refresh_token": "secret-refresh", "device_code": "secret-device"})
        state = self.setup.status()
        self.assertIn("verification_url", state)
        self.assertNotIn("secret-", json.dumps(state))
        self.setup.event({"stage": "error", "message": "Failed hf_supersecretcredential", "access_token": "secret"})
        self.assertNotIn("supersecret", json.dumps(self.setup.status()))
        self.assertNotIn("verification_url", self.setup.status())
        self.setup.state.update(stage="cancelled", verification_url="https://hf.co/oauth/device", user_code="ABCD-EFGH")
        self.assertNotIn("user_code", self.setup.status())
        self.assertNotIn("verification_url", self.setup.status())

    def test_sign_in_links_must_be_hugging_face_device_authorization(self):
        for address in ["http://huggingface.co/oauth/device", "https://evil.example/oauth/device", "https://huggingface.co/settings/tokens"]:
            self.setup.event({"stage": "waiting", "verification_url": address})
            self.assertNotIn("verification_url", self.setup.status())
        for domain in ["huggingface.co", "hf.co"]:
            self.setup.event({"stage": "waiting", "verification_url": f"https://{domain}/oauth/device", "user_code": "ABCD-EFGH"})
            self.assertEqual(self.setup.status()["verification_url"], f"https://{domain}/oauth/device")

    def test_gate_failure_does_not_become_ready_or_a_generic_error(self):
        def command(args, **kwargs):
            if kwargs.get("events"):
                self.setup.event({"stage": "needs_agreement", "message": "Accept the agreement"})
                return 1
            return 0
        with patch.object(self.setup, "_command", side_effect=command):
            self.setup.start("check", "en")
            self.setup.thread.join(timeout=2)
        self.assertEqual(self.setup.status()["stage"], "needs_agreement")
        self.assertFalse(self.setup.status()["ready"])

    def test_failed_runtime_setup_reports_package_problem_before_model_download(self):
        with patch.object(self.setup, "_command", return_value=1) as command:
            self.setup.start("check", "en")
            self.setup.thread.join(timeout=2)
        command.assert_called_once()
        self.assertEqual(self.setup.status()["stage"], "error")
        self.assertIn("Python packages", self.setup.status()["message"])

    def test_worker_distinguishes_tokenizer_and_network_errors_without_exposing_details(self):
        for error, expected in [
            (AttributeError("private", name="get_vocab_size"), "tokenizer"),
            (ImportError("private"), "dependencies"),
            (TimeoutError("private"), "internet connection"),
            (RuntimeError("private"), "Please try again"),
        ]:
            output = io.StringIO()
            with self.subTest(error=error), patch("sys.argv", ["worker", "--action=check", "--marker=test"]), \
                    patch.object(worker, "prepare", side_effect=error), patch.object(worker.os, "umask"), \
                    patch.object(worker.logging, "basicConfig"), contextlib.redirect_stdout(output):
                self.assertEqual(worker.main(), 1)
                event = json.loads(output.getvalue())
                self.assertEqual(event["stage"], "error")
                self.assertIn(expected, event["message"])
                self.assertNotIn("private", output.getvalue())
                if not isinstance(error, TimeoutError):
                    self.assertNotIn("internet", event["message"])

    def test_success_requires_a_verified_cache_marker(self):
        with patch.object(self.setup, "_command", return_value=0):
            self.setup.start("check", "en")
            self.setup.thread.join(timeout=2)
        self.assertEqual(self.setup.status()["stage"], "error")

    def test_cancel_signals_only_the_owned_setup_process(self):
        proc = MagicMock(pid=12345)
        proc.poll.return_value = None
        self.setup.proc = proc
        with patch("pocket_setup.os.killpg") as kill:
            self.setup.cancel()
        kill.assert_called_once_with(12345, signal.SIGTERM)

    def test_connect_never_emits_oauth_secrets(self):
        info = {"verification_uri_complete": "https://hf.co/oauth/device", "user_code": "ABCD-EFGH", "expires_in": 300, "device_code": "private-device-secret"}
        modules = {
            "huggingface_hub": SimpleNamespace(constants=SimpleNamespace(HF_TOKEN_PATH=str(self.root / "token"), HF_STORED_TOKENS_PATH=str(self.root / "stored_tokens"))),
            "huggingface_hub.utils._oauth_device": SimpleNamespace(request_device_code=lambda: info, poll_device_token=lambda _: {"access_token": "private-access", "refresh_token": "private-refresh"}),
            "huggingface_hub._login": SimpleNamespace(_save_oauth_token=lambda _: ("name", "trainer-user")),
        }
        output = io.StringIO()
        with patch.dict("sys.modules", modules), patch.dict(os.environ, {"HF_TOKEN": ""}), contextlib.redirect_stdout(output):
            self.assertEqual(worker.connect(), "trainer-user")
        self.assertIn("ABCD-EFGH", output.getvalue())
        self.assertNotIn("private-", output.getvalue())

    def preparation_modules(self, *, cloning=True, denied=False):
        class HubError(Exception):
            response = None
        class GateError(HubError):
            pass
        metadata = MagicMock(side_effect=GateError() if denied else None)
        model = SimpleNamespace(load_model=MagicMock(return_value=SimpleNamespace(has_voice_cloning=cloning)))
        cache = self.setup.data / ".cache/huggingface/hub/test"
        cache.mkdir(parents=True)
        weights, tokenizer = cache / "model", cache / "tokenizer"
        weights.write_bytes(b"model"); tokenizer.write_bytes(b"tokenizer")
        config = SimpleNamespace(weights_path="hf://kyutai/pocket-tts/model@revision", flow_lm=SimpleNamespace(lookup_table=SimpleNamespace(tokenizer_path="hf://kyutai/pocket-tts/tokenizer@revision")))
        modules = {
            "huggingface_hub": SimpleNamespace(get_hf_file_metadata=metadata, get_token=lambda: "fake-token", hf_hub_url=lambda repo, filename, revision=None: f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"),
            "huggingface_hub.errors": SimpleNamespace(GatedRepoError=GateError, HfHubHTTPError=HubError),
            "pocket_tts": SimpleNamespace(TTSModel=model),
            "pocket_tts.utils.config": SimpleNamespace(CONFIGS_DIR=self.root, load_config=lambda _: config),
            "pocket_tts.utils.utils": SimpleNamespace(download_if_necessary=lambda source: tokenizer if "tokenizer" in source else weights),
            "torch": MagicMock(),
        }
        return modules, model

    def test_gated_access_is_checked_before_downloading_or_loading_a_fallback(self):
        modules, model = self.preparation_modules(denied=True)
        output = io.StringIO()
        with patch.dict("sys.modules", modules), contextlib.redirect_stdout(output):
            self.assertFalse(worker.prepare("en", self.setup.marker("en")))
        model.load_model.assert_not_called()
        self.assertIn("needs_agreement", output.getvalue())
        self.assertFalse(self.setup.cached("en"))

    def test_non_cloning_weights_cannot_produce_a_ready_marker(self):
        modules, _ = self.preparation_modules(cloning=False)
        with patch.dict("sys.modules", modules), contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(worker.prepare("en", self.setup.marker("en")))
        self.assertFalse(self.setup.cached("en"))

    def test_download_is_marked_ready_only_after_cloning_verification(self):
        modules, model = self.preparation_modules()
        with patch.dict("sys.modules", modules), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(worker.prepare("en", self.setup.marker("en"), "trainer-user"))
        model.load_model.assert_called_once_with(language="english")
        self.assertTrue(self.setup.status()["ready"])


if __name__ == "__main__":
    unittest.main()
