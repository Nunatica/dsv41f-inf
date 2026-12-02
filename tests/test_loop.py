import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LoopLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'scripts').mkdir()
        (self.root / 'models').mkdir()
        (self.root / 'models/DeepSeek-V4.1-Flash-1017-Pruned.gguf').touch()
        shutil.copy2(ROOT / 'run-server-fit.sh', self.root)
        shutil.copy2(ROOT / 'scripts/loop_info.py', self.root / 'scripts')
        launcher = self.root / 'run-server.sh'
        launcher.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                            'print(json.dumps({"env":dict(os.environ),"args":sys.argv[1:]}))\n')
        launcher.chmod(0o755)
        self.bundle = self.root / 'adapter with spaces'
        self.bundle.mkdir()
        header = json.dumps({'tensor': {'dtype': 'F32', 'shape': [1, 1], 'data_offsets': [0, 4]}}).encode()
        payload = struct.pack('<Q', len(header)) + header + struct.pack('<f', 1.)
        digest = hashlib.sha256(payload).hexdigest()
        (self.bundle / 'entry.safetensors').write_bytes(payload)
        meta = {'format': 'sushi-dsv41-loop-v1', 'passes': 3, 'core': [24, 36], 'lora_rank': 16,
                'lora_scale': 2., 'entry_sha256': digest, 'adapters': {}}
        for role, layers in [('core', list(range(24, 36))), ('coda', list(range(36, 40)))]:
            folder = self.bundle / role
            folder.mkdir()
            (folder / 'adapter.safetensors').write_bytes(payload)
            cfg = {'adapter_sha256': digest, 'adapter_layers': layers, 'rank': 16, 'alpha': 32.}
            (folder / 'adapter_config.json').write_text(json.dumps(cfg))
            meta['adapters'][role] = {'adapter_sha256': digest, 'layers': layers}
        (self.bundle / 'loop.json').write_text(json.dumps(meta))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('DSV4F_') and k != 'MODEL'}

    def run_launcher(self, overrides=None):
        return subprocess.run([str(self.root / 'run-server-fit.sh'), '--dry-run', '--port', '18081'],
                              env={**self.env, 'DSV4F_LOOP_DIR': str(self.bundle), **(overrides or {})},
                              text=True, capture_output=True)

    def test_enabled_by_default_and_overrides_reach_server(self):
        for overrides in ({}, {'DSV4F_LOOP_PASSES': '2', 'DSV4F_LOOP_CD_OMEGA': '0.3', 'DSV4F_MTP': '0'}):
            result = self.run_launcher(overrides)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(data['env']['DSV4F_LOOP_DIR'], str(self.bundle))
            self.assertEqual(data['env']['DSV4F_LOOP_PASSES'], overrides.get('DSV4F_LOOP_PASSES', '3'))
            self.assertEqual(data['env']['DSV4F_LOOP_CD_OMEGA'], overrides.get('DSV4F_LOOP_CD_OMEGA', '0'))
            self.assertEqual(data['env']['DSV4F_MTP'], '0')
            self.assertEqual(data['args'], ['--dry-run', '--port', '18081'])

    def test_disabled_mode_needs_no_bundle(self):
        shutil.rmtree(self.bundle)
        result = self.run_launcher({'DSV4F_LOOP': '0'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('DSV4F_LOOP_DIR', json.loads(result.stdout)['env'])

    def test_bad_inputs_fail_before_server(self):
        for key, values in {'DSV4F_LOOP': ('2', 'yes'), 'DSV4F_LOOP_PASSES': ('0', '5', '1.5', ''),
                            'DSV4F_LOOP_CD_OMEGA': ('nan', 'inf', '-0.1', '1.1', '')}.items():
            for value in values:
                result = self.run_launcher({key: value})
                # Empty optional variables deliberately select launcher defaults.
                if value == '':
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(key, result.stderr)

    def test_corruption_and_missing_files_fail(self):
        file = self.bundle / 'core/adapter.safetensors'
        file.write_bytes(file.read_bytes() + b'corrupt')
        result = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('SHA256 mismatch', result.stderr)
        file.unlink()
        self.assertNotEqual(self.run_launcher().returncode, 0)


if __name__ == '__main__':
    unittest.main()
