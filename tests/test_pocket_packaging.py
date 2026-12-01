from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PocketPackagingTests(unittest.TestCase):
    def test_both_docker_images_include_the_setup_manager_and_supervisor(self):
        for name in ('dockerfile', 'dockerfile.blackwell'):
            source = (ROOT / name).read_text()
            for module in ('pocket_setup.py', 'watcher_process.py', 'dataset_download.py', 'tts_resume.py'):
                self.assertIn(module, source)
            self.assertIn('cli/', source)
        installer = (ROOT / 'cli/setup_modern_tts_envs').read_text()
        self.assertIn('huggingface_hub==2.5.0', installer)
        self.assertIn('request_device_code, poll_device_token', installer)

    def test_command_line_pairing_stays_in_persistent_data(self):
        bash = '/opt/homebrew/bin/bash' if Path('/opt/homebrew/bin/bash').is_file() else shutil.which('bash')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cli = root / 'cli'
            cli.mkdir()
            for name in ('setup_pocket', 'shell.functions'):
                shutil.copy2(ROOT / 'cli' / name, cli / name)
            installer = cli / 'setup_modern_tts_envs'
            installer.write_text('#!/bin/sh\nexit 0\n')
            installer.chmod(0o755)
            data = root / 'data'
            binary = data / 'tts-envs/pocket/bin/python'
            binary.parent.mkdir(parents=True)
            binary.write_text('#!/bin/sh\nprintf "%s\\n" "$HF_TOKEN_PATH" "$HF_HOME" "$@"\n')
            binary.chmod(0o755)
            result = subprocess.run([bash, str(cli / 'setup_pocket'), '--data-dir='+str(data)], env={key:value for key,value in os.environ.items() if key not in {'HF_TOKEN_PATH','HF_HOME'}}, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(data / '.cache/huggingface/token'), result.stdout)
            self.assertIn('--action=connect', result.stdout)
            self.assertIn('--human', result.stdout)
            self.assertIn('--marker='+str(data / '.cache/huggingface/pocket-setup/.cloning-ready-en.json'), result.stdout)


if __name__ == '__main__':
    unittest.main()
