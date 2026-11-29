"""Startup repairs an incompatible audio decoder without touching training data."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else shutil.which("bash")


def decoder_startup():
    source = (ROOT / "run.sh").read_text()
    start = source.index("# Faster Whisper still uses PyAV")
    end = source.index("\nfi\n\n", start) + len("\nfi\n\n")
    return source[start:end]


class WhisperDecoderRuntimeTests(unittest.TestCase):
    def run_startup(self, *, compatible=False, cannot_repair=False, install_fails=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = root / "compatible"
            if compatible:
                state.touch()
            model = root / "existing-model.bin"
            model.write_bytes(b"cached speech model")
            modules = root / "modules" / "faster_whisper"
            modules.mkdir(parents=True)
            (modules / "__init__.py").touch()
            (modules / "audio.py").write_text('''import os
from pathlib import Path
from types import SimpleNamespace
import wave

def decode_audio(audio, sampling_rate):
    if not Path(os.environ['DECODER_STATE']).exists() or os.environ.get('CANNOT_REPAIR'):
        raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
    with wave.open(audio, 'rb') as stream:
        assert stream.getnchannels() == 1
        assert stream.getsampwidth() == 2
        assert stream.getframerate() == sampling_rate == 16000
        return SimpleNamespace(size=stream.getnframes())
''')
            binary = root / "recorder env" / "bin" / "python"
            binary.parent.mkdir(parents=True)
            binary.write_text(f"#!{sys.executable}\n" + '''import os
from pathlib import Path
import sys

if sys.argv[1:3] == ['-m', 'pip']:
    assert sys.argv[3:] == ['install', 'av>=11,<19']
    Path(os.environ['DECODER_INSTALL_LOG']).write_text('decoder repaired')
    if os.environ.get('INSTALL_FAILS'):
        raise SystemExit(1)
    Path(os.environ['DECODER_STATE']).touch()
else:
    assert sys.argv[1:] == ['-']
    exec(compile(sys.stdin.read(), '<decoder-check>', 'exec'))
''')
            binary.chmod(0o755)
            env = dict(os.environ, PYTHONPATH=str(modules.parent),
                       DECODER_STATE=str(state), DECODER_INSTALL_LOG=str(root / "install.log"))
            if cannot_repair:
                env["CANNOT_REPAIR"] = "1"
            if install_fails:
                env["INSTALL_FAILS"] = "1"
            result = subprocess.run(
                [BASH, "-c", "set -euo pipefail\nPY=" + shlex.quote(str(binary)) + "\n" + decoder_startup()],
                env=env, text=True, capture_output=True, timeout=15,
            )
            self.assertEqual(model.read_bytes(), b"cached speech model")
            return result, (root / "install.log").exists()

    def test_compatible_existing_environment_is_reused_without_installing(self):
        result, installed = self.run_startup(compatible=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(installed)

    def test_incompatible_decoder_is_repaired_and_rechecked(self):
        result, installed = self.run_startup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(installed)
        self.assertIn("repairing PyAV", result.stdout)

    def test_failed_repair_reports_real_error_and_prevents_startup(self):
        result, installed = self.run_startup(cannot_repair=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(installed)
        self.assertIn("metadata_errors", result.stderr)
        self.assertIn("self-check failed after repair", result.stderr)

    def test_install_failure_does_not_launch_with_a_broken_decoder(self):
        result, installed = self.run_startup(install_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(installed)


if __name__ == "__main__":
    unittest.main()
