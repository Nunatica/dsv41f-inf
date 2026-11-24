import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ExportFitLauncherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        shutil.copy2(ROOT / 'export-model-fit.sh', self.folder)
        binary = self.folder / 'build/bin/dsv4f-export-fit'
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                          'print(json.dumps({"args":sys.argv[1:],"env":dict(os.environ),"cwd":os.getcwd()}))\n')
        binary.chmod(0o755)
        model = self.folder / 'input model.gguf'
        matrix = self.folder / 'importance matrix.gguf'
        model.touch(); matrix.touch()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('DSV4F_') and k not in ('MODEL', 'BUILD_DIR')}
        self.env.update(MODEL=str(model), DSV4F_IMATRIX=str(matrix))

    def run_script(self, *args, overrides=None):
        return subprocess.run([str(self.folder / 'export-model-fit.sh'), *args],
                              env={**self.env, **(overrides or {})}, cwd=self.folder.parent,
                              capture_output=True, text=True)

    def test_output_relative_to_caller_and_default_settings(self):
        result = self.run_script('--dry-run', 'exported model.gguf')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data['cwd'], str(self.folder))
        self.assertEqual(data['args'], ['--model', self.env['MODEL'], '--output',
                                      str(self.folder.parent / 'exported model.gguf'), '--dry-run'])
        for key, value in {'DSV4F_RAM_FIT': '1', 'DSV4F_ADAPTIVE_PRUNING': '20',
                           'DSV4F_ADAPTIVE_ROUTING': '0', 'DSV4F_MTP': '0',
                           'DSV4F_RAM_BUDGET_MIB': '184320', 'DSV4F_FIT_RESERVE_MIB': '8192'}.items():
            self.assertEqual(data['env'][key], value)

    def test_output_flag_and_budget_override(self):
        output = self.folder / 'destination/model.gguf'
        result = self.run_script('--output', str(output), overrides={'DSV4F_RAM_BUDGET_MIB': '163840'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['args'][-2:], ['--output', str(output)])
        self.assertFalse(output.parent.exists())

    def test_missing_invalid_existing_and_duplicate_destinations_fail(self):
        existing = self.folder / 'existing.gguf'; existing.write_bytes(b'keep me')
        for args in ((), ('--output',), ('--bad',), ('output.bin',), (str(existing),),
                     ('one.gguf', 'two.gguf'), ('--output', 'one.gguf', 'two.gguf')):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_script(*args).returncode, 0)
        self.assertEqual(existing.read_bytes(), b'keep me')
        self.assertNotEqual(self.run_script('output.gguf', overrides={'DSV4F_RAM_BUDGET_MIB': '0'}).returncode, 0)
