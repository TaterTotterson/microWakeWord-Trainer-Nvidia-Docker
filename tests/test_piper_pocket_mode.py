from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from tts_config import engines_for_language, normalize_tts_mode
from voice_mix import AGE_WEIGHTS, speaker_split, weighted_counts

PACKAGE = 'scripts_macos' if (Path(__file__).resolve().parents[1] / 'scripts_macos').is_dir() else 'cli'
generator = importlib.import_module(f'{PACKAGE}.tts_generate_samples')
balanced = importlib.import_module(f'{PACKAGE}.tts_balanced')
worker = importlib.import_module(f'{PACKAGE}.tts_pocket_worker')


class PiperPocketModeTests(unittest.TestCase):
    def instance(self, root, *, child_mix='balanced'):
        return generator.Generator(argparse.Namespace(
            phrase='hey tater', language='en', tts_mode='piper_pocket',
            child_voice_mix=child_mix, samples=50000, batch_size=4,
            voice_count=128, data_dir=root, output_dir=root / 'samples',
            ffmpeg='ffmpeg', piper_models=[],
        ))

    def test_lightweight_route_and_legacy_migration_exclude_qwen(self):
        for value in ('piper_pocket', 'piper-pocket', 'piper+pocket', 'modern'):
            self.assertEqual(normalize_tts_mode(value), 'piper_pocket')
            self.assertEqual(engines_for_language('en', value, piper_available=True), ['piper', 'pocket'])
        self.assertEqual(engines_for_language('fr', 'piper_pocket'), ['pocket'])
        # Unsupported Pocket languages cannot quietly pull in Qwen or adult presets.
        self.assertEqual(engines_for_language('ja', 'piper_pocket', piper_available=True), [])
        self.assertEqual(engines_for_language('en', 'hybrid', piper_available=True), ['qwen3', 'pocket', 'piper'])

    def test_exact_age_quotas_use_pocket_for_all_children_and_teens(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = self.instance(Path(temporary))
            with patch.object(instance, 'piper_available', return_value=True):
                plan = instance.balanced_plan()
                self.assertEqual(plan, {
                    'young_child': {'pocket': 12500}, 'older_child': {'pocket': 12500},
                    'teen': {'pocket': 5000}, 'adult': {'piper': 10000, 'pocket': 10000},
                })
                self.assertEqual(instance.balanced_policy()['designed_child_share'], 0)
                self.assertNotIn('qwen3', json.dumps(instance.signature()['engines']))

    def test_adult_pocket_takes_retain_independent_corpus_speakers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = self.instance(root)
            instance.balanced_attempts = Counter()
            carrier = root / 'piper.wav'
            instance.balanced_carriers = defaultdict(list, adult=[carrier])
            instance.sample_metadata[carrier.name] = {
                'speaker_id': 'piper:unlabelled-catalog', 'dataset': 'piper', 'split': 'train',
            }
            identity = 'speechocean:adult-validation'
            reference = dict(path=str(root / 'adult.wav'), text='Original recording.', id='adult-ref',
                             speaker_id=identity, dataset='speechocean', split=speaker_split(identity))
            instance.child_reference_pool = SimpleNamespace(select=MagicMock(return_value=reference))
            entries = instance._balanced_entries('pocket', 'adult', 'clone', 10, root, 'test')
            self.assertEqual(sum(row['dataset'] == 'speechocean' for row in entries), 8)
            self.assertEqual(sum(row['dataset'] == 'piper' for row in entries), 2)
            for row in entries:
                if row['dataset'] == 'speechocean':
                    self.assertEqual(row['split'], speaker_split(identity))
                else:
                    self.assertEqual(row['split'], 'train')

    def test_missing_cloning_access_stops_before_direct_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = self.instance(root, child_mix='off')
            instance.output_dir.mkdir()
            sentinel = instance.output_dir / 'previous.wav'
            sentinel.write_bytes(b'previous corpus')
            with patch.object(instance, 'cache_hit', return_value=False), \
                 patch.object(instance, 'ensure_environment', return_value=Path('/isolated/pocket/python')) as setup, \
                 patch.object(instance, 'run_balanced_command', side_effect=RuntimeError('Pocket agreement required')) as run, \
                 patch.object(instance, 'generate_direct_engine') as generate:
                with self.assertRaisesRegex(RuntimeError, 'agreement required'):
                    instance.generate()
            setup.assert_called_once_with('pocket')
            self.assertIn('--check-cloning', run.call_args.args[0])
            generate.assert_not_called()
            self.assertEqual(sentinel.read_bytes(), b'previous corpus')

    def test_balanced_refills_preserve_age_quotas_without_qwen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instance = self.instance(root)
            instance.args.samples = 40
            (root / 'child-voices').mkdir()
            (root / 'child-voices/ATTRIBUTION.txt').write_text('Fixture credits')
            pool = dict(version='test', identity='test', sources={}, speaker_counts={}, age_group_speakers={})
            calls = []
            def accept(engine, group, kind, count, prefix, accepted, *, refill=False):
                self.assertEqual(refill, prefix.startswith('refill'))
                calls.append((engine, group, kind, prefix))
                # Force every initial Pocket batch to need a refill.
                if engine == 'pocket' and not refill:
                    return 0
                for index in range(count):
                    destination = instance.final_dir / f'{len(accepted)}.wav'
                    destination.touch()
                    instance.sample_metadata[destination.name] = dict(dataset=engine, generation_mode=kind, speaker_id=f'{engine}:{group}', age_group=group)
                    accepted.append(destination)
                instance.actual_age_counts[group] += count
                instance.actual_counts[engine] = instance.actual_counts.get(engine, 0) + count
                return count
            with patch.object(instance, 'piper_available', return_value=True), \
                 patch.object(balanced, 'prepare_pool', return_value=pool), \
                 patch.object(balanced, 'ReferencePool'), \
                 patch.object(instance, 'cache_hit', return_value=False), \
                 patch.object(instance, 'preflight_pocket_cloning') as preflight, \
                 patch.object(instance, '_accept_balanced_batch', side_effect=accept):
                instance.generate()
            preflight.assert_called_once()
            self.assertEqual(dict(instance.actual_age_counts), weighted_counts(40, AGE_WEIGHTS))
            self.assertTrue(any(prefix.startswith('refill') for _, _, _, prefix in calls))
            self.assertFalse(any(engine == 'qwen3' or kind == 'design' for engine, _, kind, _ in calls))
            self.assertTrue(all(engine == 'pocket' for engine, group, _, _ in calls if group != 'adult'))
            manifest = json.loads((instance.output_dir / '.generation_manifest.json').read_text())
            self.assertEqual(manifest['generation_strategy']['designed_child_share_target'], 0)
            self.assertEqual(manifest['signature']['tts_mode'], 'piper_pocket')

    def test_check_only_worker_verifies_cloning_without_creating_audio(self):
        for cloning in (True, False):
            model = MagicMock(has_voice_cloning=cloning)
            pocket = SimpleNamespace(TTSModel=SimpleNamespace(load_model=lambda **_: model), export_model_state=MagicMock())
            with self.subTest(cloning=cloning), patch.dict(sys.modules, {'torch': MagicMock(), 'soundfile': MagicMock(), 'pocket_tts': pocket}), \
                 patch.object(sys, 'argv', ['worker', '--check-cloning', '--language', 'en']):
                if cloning:
                    self.assertEqual(worker.main(), 0)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'without voice cloning'):
                        worker.main()
            model.generate_audio.assert_not_called()

    def test_old_qwen_pocket_corpus_is_rebuilt_once_for_new_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = self.instance(Path(temporary), child_mix='off')
            instance.args.samples = 1
            instance.output_dir.mkdir()
            (instance.output_dir / 'take.wav').touch()
            manifest = instance.output_dir / '.generation_manifest.json'
            old = dict(instance.signature(), tts_mode='modern', engines=['qwen3', 'pocket'])
            manifest.write_text(json.dumps({'signature': old}))
            self.assertFalse(instance.cache_hit())
            # A new corpus is reusable with the same provider mode and inputs.
            manifest.write_text(json.dumps({'signature': instance.signature()}))
            self.assertTrue(instance.cache_hit())

    def test_nvidia_cli_accepts_lightweight_mode_and_migrates_legacy_value(self):
        root = Path(__file__).resolve().parents[1]
        bash = '/opt/homebrew/bin/bash' if Path('/opt/homebrew/bin/bash').is_file() else shutil.which('bash')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            tools = directory / 'bin'
            tools.mkdir()
            stub = tools / 'python3'
            stub.write_text(f'#!{sys.executable}\n' + "import json, os, sys\nfrom pathlib import Path\nfor arg in sys.argv:\n    if arg.startswith('--output-dir='):\n        destination=Path(arg.split('=',1)[1]); destination.mkdir(parents=True,exist_ok=True); (destination/'take.wav').touch(); Path(os.environ['MODE_TEST_COMMAND']).write_text(json.dumps(sys.argv))\n")
            stub.chmod(0o755)
            (tools / "python").symlink_to(stub)
            command_file = directory / 'command.json'
            env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ['PATH'], MODE_TEST_COMMAND=str(command_file))
            for mode in ('piper_pocket', 'modern'):
                result = subprocess.run([bash, str(root / 'cli/wake_word_sample_generator'), 'hey tater', '--samples=1', '--child-voice-mix=off', f'--data-dir={directory / "data"}', f'--tts-mode={mode}'], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn('--tts-mode=piper_pocket', json.loads(command_file.read_text()))

    def test_existing_matching_corpus_skips_pocket_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = self.instance(Path(temporary), child_mix='off')
            with patch.object(instance, 'cache_hit', return_value=True), patch.object(instance, 'preflight_pocket_cloning') as preflight:
                instance.generate()
            preflight.assert_not_called()


if __name__ == '__main__':
    unittest.main()
