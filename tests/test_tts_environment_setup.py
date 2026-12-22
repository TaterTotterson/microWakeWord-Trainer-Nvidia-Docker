from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cli import tts_generate_samples as generator

ROOT = Path(__file__).resolve().parents[1]


class TtsEnvironmentSetupTests(unittest.TestCase):
    def fixture(self, root):
        cli = root / 'cli'
        cli.mkdir()
        for name in ('setup_modern_tts_envs', 'shell.functions'):
            shutil.copy2(ROOT / 'cli' / name, cli / name)
        fake = root / 'fake-python'
        fake.write_text(f'#!{sys.executable}\n' + '''import os, pathlib, sys
log = pathlib.Path(os.environ['FAKE_INSTALL_LOG'])
if sys.argv[1:3] == ['-m', 'venv']:
    destination = pathlib.Path(sys.argv[3])
    (destination/'bin').mkdir(parents=True)
    (destination/'bin/python').symlink_to(pathlib.Path(__file__).resolve())
    with log.open('a') as stream: stream.write('venv\\n')
elif sys.argv[1:3] == ['-m', 'pip']:
    with log.open('a') as stream: stream.write(' '.join(sys.argv[2:])+'\\n')
    if 'tokenizers==0.23.3' in sys.argv:
        if os.environ.get('FAKE_PIP_FAILURE'): raise SystemExit(1)
        (log.parent/'modules/tokenizers.py').write_text('class Tokenizer: get_vocab_size = lambda self: 1')
elif sys.argv[1] == '-c':
    exec(sys.argv[2])
else:
    if len(sys.argv) > 2 and sys.argv[2] == 'pocket_tts': raise SystemExit(0)
    sys.argv = sys.argv[1:]
    exec(compile(sys.stdin.read(), '<runtime-check>', 'exec'))
''')
        fake.chmod(0o755)
        modules = root / 'modules'
        modules.mkdir()
        (modules/'torch.py').write_text('''from types import SimpleNamespace
__version__ = '2.9.1+cu128'
version = SimpleNamespace(cuda='12.8')
cuda = SimpleNamespace(is_available=lambda: False)
''')
        (modules/'qwen_tts.py').write_text("import os\nif os.environ.get('FAKE_IMPORT_FAILURE'): raise ImportError('fixture qwen import failure')\nQwen3TTSModel = object\n")
        env = dict(os.environ, MWW_TTS_PYTHON=str(fake), PYTHONPATH=str(modules), FAKE_INSTALL_LOG=str(root/'installs.log'))
        bash = '/opt/homebrew/bin/bash' if Path('/opt/homebrew/bin/bash').is_file() else shutil.which('bash')
        command = [bash, str(cli/'setup_modern_tts_envs'), '--engine=qwen3', '--data-dir='+str(root/'data')]
        return env, command

    def test_failed_import_is_visible_and_does_not_rebuild_on_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env, command = self.fixture(root)
            env['FAKE_IMPORT_FAILURE'] = '1'
            command.append('--no-gpu')
            first = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(first.returncode, 1)
            self.assertIn('fixture qwen import failure', first.stderr)
            count = (root/'installs.log').read_text()
            self.assertEqual(count.count('venv\n'), 1)
            second = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(second.returncode, 1)
            self.assertIn('fixture qwen import failure', second.stderr)
            self.assertNotIn('Preparing isolated', second.stdout)
            self.assertEqual((root/'installs.log').read_text(), count)
            log = root/'data/tts-envs/.qwen3-runtime-check.log'
            self.assertIn('fixture qwen import failure', log.read_text())

    def test_gpu_check_failure_shows_torch_details_without_reinstalling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env, command = self.fixture(root)
            command.append('--gpu')
            first = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(first.returncode, 1)
            self.assertIn('Torch 2.9.1+cu128', first.stderr)
            self.assertIn('NVIDIA GPU was detected but this environment cannot use CUDA', first.stderr)
            count = (root/'installs.log').read_text()
            subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual((root/'installs.log').read_text(), count)

    def test_healthy_installed_environment_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env, command = self.fixture(root)
            command.append('--no-gpu')
            self.assertEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)
            count = (root/'installs.log').read_text()
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Reusing qwen3', result.stdout)
            self.assertEqual((root/'installs.log').read_text(), count)

    def test_v48_pocket_runtime_upgrades_once_for_browser_login(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env, command = self.fixture(root)
            command[2] = '--engine=pocket'
            old = root/'data/tts-envs/pocket'
            (old/'bin').mkdir(parents=True)
            (old/'bin/python').symlink_to(root/'fake-python')
            (old/'.stack-version').write_text('modern-tts-v1:pocket-tts-4.0.1:torch-2.9.1:cpu')
            sentinel = old/'old-runtime'
            sentinel.touch()
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(sentinel.exists())
            self.assertIn('hub-2.5.0-device-login', (old/'.stack-version').read_text())
            count = (root/'installs.log').read_text()
            self.assertEqual(count.count('venv\n'), 1)
            self.assertEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)
            self.assertEqual((root/'installs.log').read_text(), count)

    def test_pocket_pins_and_repairs_only_the_tokenizer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env, command = self.fixture(root)
            command[2] = '--engine=pocket'
            log = root/'installs.log'
            subprocess.run(command, env=env, capture_output=True, check=True)
            self.assertIn('tokenizers==0.23.3', log.read_text())
            (root/'modules/tokenizers.py').write_text('class Tokenizer: pass')
            marker = root/'data/tts-envs/pocket/keep'
            marker.touch()
            log.write_text('')
            failure = subprocess.run(command, env={**env, 'FAKE_PIP_FAILURE': '1'}, capture_output=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertTrue(marker.exists())
            log.write_text('')
            for _ in range(2):
                subprocess.run(command, env=env, capture_output=True, check=True)
            self.assertTrue(marker.exists())
            self.assertEqual(log.read_text().splitlines(), ['pip install --no-deps --force-reinstall tokenizers==0.23.3'])

    def test_failed_provider_setup_runs_once_per_training_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(phrase='hey tater', language='en', tts_mode='hybrid', samples=4, batch_size=4, voice_count=128, data_dir=root, output_dir=root/'samples', ffmpeg='ffmpeg')
            instance = generator.Generator(args)
            error = subprocess.CalledProcessError(1, ['setup_modern_tts_envs'])
            with patch.object(generator, 'run', side_effect=error) as run:
                for _ in range(3):
                    with self.assertRaisesRegex(RuntimeError, 'skipping repeated setup'):
                        instance.ensure_environment('qwen3')
                run.assert_called_once()
            pocket = root/'tts-envs/pocket/bin/python'
            pocket.parent.mkdir(parents=True)
            pocket.touch()
            with patch.object(generator, 'run') as run:
                self.assertEqual(instance.ensure_environment('pocket'), pocket.resolve())
                run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
