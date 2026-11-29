"""Run the real setup scripts against interrupted/corrupt local downloads."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_dataset_download import server, tarred, zipped


ROOT = Path(__file__).resolve().parents[1]
BASH = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else shutil.which("bash")


class DatasetSetupRecoveryTests(unittest.TestCase):
    def fixture(self, root, name, base):
        cli = root / "cli"
        cli.mkdir()
        for filename in ("shell.functions", name):
            shutil.copy2(ROOT / "cli" / filename, cli / filename)
        shutil.copy2(ROOT / "dataset_download.py", root / "dataset_download.py")
        # Keep all downloads local while executing the actual shell setup flow.
        script = cli / name
        source = script.read_text()
        source = source.replace("https://archive.org/download/chime-home/chime_home.tar.gz", base + "/chime")
        source = source.replace("https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main", base)
        script.write_text(source)
        data = root / "data"
        bin_dir = data / ".venv" / "bin"
        bin_dir.mkdir(parents=True)
        # The test exercises network/archive recovery, not audio decoding.
        # Substitute only the expensive converter with a tiny WAV producer.
        converter = bin_dir / "python"
        converter.write_text(f"#!{sys.executable}\n" + '''import sys
from pathlib import Path
source, output = map(Path, sys.argv[2:4])
output.mkdir(parents=True, exist_ok=True)
for path in source.rglob('*.48kHz.wav'):
    (output / path.name).write_bytes(b'converted WAV fixture')
''')
        converter.chmod(0o755)
        (bin_dir / "activate").write_text('export PATH="' + str(bin_dir) + ':$PATH"\n')
        command = [BASH, str(script), "--data-dir=" + str(data)]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return data, command, env

    def test_chime_repairs_old_partial_and_retries_disconnect_then_reuses_output(self):
        good = tarred()
        with tempfile.TemporaryDirectory() as temporary, server({
            "/chime": [(200, good[:18], len(good)), (200, good, None)]
        }) as (base, calls):
            data, command, env = self.fixture(Path(temporary), "setup_chime", base)
            downloads = data / "training_datasets" / "downloads"
            downloads.mkdir(parents=True)
            archive = downloads / "chime_home.tar.gz"
            archive.write_bytes(good[:20])
            first = subprocess.run(command, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("clean copy automatically", first.stdout)
            self.assertIn("retrying", first.stdout)
            self.assertEqual(calls["/chime"], 2)
            self.assertEqual(archive.read_bytes(), good)
            self.assertFalse(archive.with_name(archive.name + ".partial").exists())
            second = subprocess.run(command, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("valid", second.stdout)
            self.assertEqual(calls["/chime"], 2)

    def test_negative_features_repair_cached_zip_and_keep_completed_sets(self):
        sets = ("dinner_party", "dinner_party_eval", "no_speech", "speech")
        routes = {f"/{name}.zip": [(200, zipped(name=f"{name}/one.ninja"), None)] for name in sets}
        with tempfile.TemporaryDirectory() as temporary, server(routes) as (base, calls):
            data, command, env = self.fixture(Path(temporary), "setup_negative_datasets", base)
            downloads = data / "training_datasets" / "downloads"
            downloads.mkdir(parents=True)
            (downloads / "dinner_party.zip").write_bytes(b"old partial ZIP")
            first = subprocess.run(command, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertEqual(sum(calls.values()), 4)
            features = data / "training_datasets" / "negative_datasets" / "dinner_party" / "one.ninja"
            before = features.stat().st_mtime_ns
            second = subprocess.run(command, env=env, text=True, capture_output=True, timeout=20)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(sum(calls.values()), 4)
            self.assertEqual(features.stat().st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
