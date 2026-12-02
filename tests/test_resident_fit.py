import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ResidentFitLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        shutil.copy2(ROOT / 'run-server-fit.sh', self.folder)
        (self.folder / 'models').mkdir()
        self.model = self.folder / 'models/DeepSeek-V4.1-Flash-1017-Pruned.gguf'
        self.model.touch()
        launcher = self.folder / 'run-server.sh'
        launcher.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                            'print(json.dumps({"env":dict(os.environ),"args":sys.argv[1:],"cwd":os.getcwd()}))\n')
        launcher.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('DSV4F_') and k not in ('MODEL', 'LOAD_TIMEOUT')}

    def run_launcher(self, overrides=None, args=('--dry-run',)):
        return subprocess.run([str(self.folder / 'run-server-fit.sh'), *args],
                              env={**self.env, **(overrides or {})}, capture_output=True, text=True, cwd='/tmp')

    def test_exported_model_is_resident_despite_inherited_fit_settings(self):
        result = self.run_launcher({'DSV4F_RAM_FIT': '1', 'DSV4F_ADAPTIVE_PRUNING': '20',
                                    'DSV4F_ADAPTIVE_ROUTING': '1', 'DSV4F_RAM_PRELOAD': '1',
                                    'DSV4F_RAM_BUDGET_MIB': '184320', 'DSV4F_IMATRIX': '/missing-imatrix'})
        self.assertEqual(result.returncode, 0, result.stderr)
        values = json.loads(result.stdout)
        expected = {'DSV4F_RAM_FIT': '0', 'DSV4F_ADAPTIVE_PRUNING': '0', 'DSV4F_ADAPTIVE_ROUTING': '0',
                    'DSV4F_RAM_BUDGET_MIB': '0', 'MODEL': str(self.model),
                    'DSV4F_RAM_PRELOAD': '0', 'DSV4F_PINNED_WEIGHTS': '1', 'DSV4F_MTP': '0', 'DSV4F_LOOP': '0',
                    'DSV4F_EXPERT_CACHE_MIB': '14336', 'DSV4F_V41_CACHE_Q3_MIB': '12288',
                    'DSV4F_V41_CACHE_Q2_MIB': '2048', 'DSV4F_V41_CACHE_PTQ_MIB': '0'}
        self.assertEqual({k: values['env'][k] for k in expected}, expected)
        self.assertEqual(values['cwd'], str(self.folder))
        self.assertEqual(values['args'], ['--dry-run'])

    def test_loop_settings_are_forwarded_to_common_launcher(self):
        settings = {'DSV4F_LOOP': '1', 'DSV4F_LOOP_DIR': '/common-launcher-validates-this',
                    'DSV4F_LOOP_PASSES': '4', 'DSV4F_LOOP_CD_OMEGA': '0.25'}
        result = self.run_launcher(settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        env = json.loads(result.stdout)['env']
        self.assertEqual({key: env[key] for key in settings}, settings)
        result = self.run_launcher({'DSV4F_LOOP': '1'})
        self.assertEqual(result.returncode, 0, result.stderr)
        env = json.loads(result.stdout)['env']
        for key in ('DSV4F_LOOP_DIR', 'DSV4F_LOOP_PASSES', 'DSV4F_LOOP_CD_OMEGA'):
            self.assertNotIn(key, env)

    def test_model_paths_and_arguments_are_preserved(self):
        model = self.folder / 'exported model with spaces.gguf'
        model.touch()
        result = self.run_launcher({'MODEL': str(model), 'DSV4F_RAM_BUDGET_MIB': '163840'},
                                   ('--port', '18081', '--alias', 'fit model'))
        self.assertEqual(result.returncode, 0, result.stderr)
        values = json.loads(result.stdout)
        self.assertEqual(values['args'], ['--port', '18081', '--alias', 'fit model'])
        self.assertEqual(values['env']['MODEL'], str(model))
        self.assertEqual(values['env']['DSV4F_RAM_BUDGET_MIB'], '0')

    def test_missing_exported_model_fails(self):
        self.model.unlink()
        result = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Cannot read exported model', result.stderr)

    def test_cache_budget_is_distributed_only_to_present_formats(self):
        for budget in ('0', '7168', '14336', '16384', '014336'):
            with self.subTest(budget=budget):
                result = self.run_launcher({'DSV4F_EXPERT_CACHE_MIB': budget})
                self.assertEqual(result.returncode, 0, result.stderr)
                env = json.loads(result.stdout)['env']
                self.assertEqual(int(env['DSV4F_V41_CACHE_PTQ_MIB']), 0)
                self.assertEqual(int(env['DSV4F_V41_CACHE_Q3_MIB']) + int(env['DSV4F_V41_CACHE_Q2_MIB']), int(budget))

    def test_explicit_cache_overrides_including_zero_are_preserved(self):
        explicit = {'DSV4F_V41_CACHE_Q3_MIB': '13000', 'DSV4F_V41_CACHE_Q2_MIB': '0',
                    'DSV4F_V41_CACHE_PTQ_MIB': '0'}
        result = self.run_launcher(explicit)
        self.assertEqual(result.returncode, 0, result.stderr)
        env = json.loads(result.stdout)['env']
        self.assertEqual({key: env[key] for key in explicit}, explicit)

    def test_invalid_aggregate_cache_budget_fails(self):
        for value in ('-1', 'NaN', '1.5', '17592186044416'):
            with self.subTest(value=value):
                result = self.run_launcher({'DSV4F_EXPERT_CACHE_MIB': value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('DSV4F_EXPERT_CACHE_MIB', result.stderr)
