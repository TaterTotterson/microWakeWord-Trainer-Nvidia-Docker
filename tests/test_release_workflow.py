"""Exercise the optional code-only release path without Docker or a registry."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
workflow = yaml.safe_load((ROOT / ".github/workflows/docker-publish.yml").read_text())
steps = workflow["jobs"]["docker"]["steps"]
preparation = next(step["run"] for step in steps if step.get("id") == "build-files")
CODE = preparation.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]


class ReleaseWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.original_cwd)
        self.git("init", "-q")
        self.git("config", "user.name", "Release Test")
        self.git("config", "user.email", "release-test@example.invalid")
        for filename, base in (("dockerfile", "ubuntu:24.04"), ("dockerfile.blackwell", "nvidia/cuda:fixture")):
            Path(filename).write_text("FROM " + base + "\nRUN install-system-packages\n\n# Trainer UI port\nEXPOSE 8789\nCOPY original.py /root/mww-scripts/\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.git("tag", "v48.5")
        self.base_revision = self.git("rev-parse", "HEAD").strip()
        for filename in ("dockerfile", "dockerfile.blackwell"):
            path = Path(filename)
            path.write_text(path.read_text().replace("COPY original.py", "COPY tts_resume.py new_worker.py"))
        self.git("add", ".")
        self.git("commit", "-qm", "code update")
        self.revision = self.git("rev-parse", "HEAD").strip()
        self.expected_digests = {}
        self.wrong_revision = False

    def git(self, *args):
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL)

    def registry(self, request, **_kwargs):
        url = request if isinstance(request, str) else request.full_url
        if "/token?" in url:
            payload = {"token": "test-pull-token"}
        elif "/manifests/" in url:
            tag = url.rsplit("/", 1)[1]
            payload = {"config": {"digest": "fixture-config-" + tag}, "layers": []}
            encoded = json.dumps(payload).encode()
            self.expected_digests[tag] = "sha256:" + hashlib.sha256(encoded).hexdigest()
        else:
            tag = url.rsplit("/fixture-config-", 1)[1]
            payload = {"os": "linux", "architecture": "amd64", "config": {"Labels": {
                "org.opencontainers.image.revision": "incorrect" if self.wrong_revision else self.base_revision,
                "org.opencontainers.image.version": tag,
            }}}
        return io.BytesIO(json.dumps(payload).encode())

    def execute(self, *, base="v48.5", release="v48.6", registry=None):
        environment = {"REUSE_BASE_TAG": base, "RELEASE_TAG": release,
                       "IMAGE_REFERENCE": "ghcr.io/tatertotterson/microwakeword", "GITHUB_OUTPUT": str(self.root / "outputs")}
        with patch.dict(os.environ, environment), patch("urllib.request.urlopen", side_effect=registry or self.registry), contextlib.redirect_stdout(io.StringIO()):
            exec(compile(CODE, "release Dockerfile preparation", "exec"), {})
        return dict(line.split("=", 1) for line in Path("outputs").read_text().splitlines())

    def test_default_build_uses_original_dockerfiles_without_registry_requests(self):
        def no_network(*_args, **_kwargs):
            raise AssertionError("Default path must not query base images")
        outputs = self.execute(base="", release="", registry=no_network)
        self.assertEqual(outputs, {"standard": "dockerfile", "blackwell": "dockerfile.blackwell", "revision": self.revision})

    def test_recovery_pins_verified_base_and_replaces_the_entire_application(self):
        outputs = self.execute()
        self.assertEqual(outputs["revision"], self.revision)
        for variant, filename in (("standard", "dockerfile"), ("blackwell", "dockerfile.blackwell")):
            tag = "v48.5" + ("-blackwell" if variant == "blackwell" else "")
            generated = Path(outputs[variant]).read_text()
            self.assertTrue(generated.startswith("FROM ghcr.io/tatertotterson/microwakeword@" + self.expected_digests[tag] + "\n"))
            self.assertIn("RUN rm -rf /root/mww-scripts && mkdir -p /root/mww-scripts", generated)
            self.assertEqual(generated.split("# Trainer UI port", 1)[1], Path(filename).read_text().split("# Trainer UI port", 1)[1])
            self.assertNotIn("install-system-packages", generated)
            self.assertIn("COPY tts_resume.py new_worker.py", generated)

    def test_changed_cuda_or_system_dependencies_reject_reuse_before_network(self):
        path = Path("dockerfile.blackwell")
        path.write_text(path.read_text().replace("nvidia/cuda:fixture", "nvidia/cuda:changed"))
        def no_network(*_args, **_kwargs):
            raise AssertionError("Incompatible dependencies must fail before registry access")
        with self.assertRaisesRegex(SystemExit, "System dependencies changed"):
            self.execute(registry=no_network)

    def test_wrong_published_revision_cannot_be_used_as_the_base(self):
        self.wrong_revision = True
        with self.assertRaisesRegex(SystemExit, "does not match its source tag"):
            self.execute()

    def test_reuse_requires_explicit_distinct_version_tags(self):
        for base, release in (("v48.5", ""), ("v48.5", "v48.5"), ("v48.5\ninvalid", "v48.6")):
            with self.subTest(base=base, release=release), self.assertRaisesRegex(SystemExit, "distinct existing version tags"):
                self.execute(base=base, release=release)


if __name__ == "__main__":
    unittest.main()
