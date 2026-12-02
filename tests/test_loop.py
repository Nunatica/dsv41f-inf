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
        for name in ('run-server-fit.sh', 'run-server.sh'):
            shutil.copy2(ROOT / name, self.root)
        shutil.copy2(ROOT / 'scripts/loop_info.py', self.root / 'scripts')
        # Exercise both real launchers through --dry-run; model inspection is
        # the only stub, capturing the environment passed to the server tools.
        (self.root / 'scripts/model_info.py').write_text(
            'import json,os\nprint("LAUNCH_ENV="+json.dumps(dict(os.environ)))\n')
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

    def run_launcher(self, overrides=None, launcher='run-server-fit.sh'):
        env = {**self.env, 'DSV4F_LOOP_DIR': str(self.bundle), **(overrides or {})}
        env = {key: value for key, value in env.items() if value is not None}
        return subprocess.run([str(self.root / launcher), '--dry-run', '--port', '18081'],
                              env=env, text=True, capture_output=True, cwd='/tmp')

    def launch_env(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(next(line.removeprefix('LAUNCH_ENV=') for line in result.stdout.splitlines()
                               if line.startswith('LAUNCH_ENV=')))

    def test_explicit_enable_and_overrides_reach_common_launcher(self):
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            for overrides in ({}, {'DSV4F_LOOP_PASSES': '4', 'DSV4F_LOOP_CD_OMEGA': '0.3'}):
                with self.subTest(launcher=launcher, overrides=overrides):
                    result = self.run_launcher({'DSV4F_LOOP': '1', **overrides}, launcher)
                    env = self.launch_env(result)
                    self.assertEqual(env['DSV4F_LOOP_DIR'], str(self.bundle))
                    self.assertEqual(env['DSV4F_LOOP_PASSES'], overrides.get('DSV4F_LOOP_PASSES', '2'))
                    self.assertEqual(env['DSV4F_LOOP_CD_OMEGA'], overrides.get('DSV4F_LOOP_CD_OMEGA', '0'))
                    self.assertEqual(env['DSV4F_MTP'], '0')
                    self.assertTrue(result.stdout.rstrip().endswith('--port 18081'))

    def test_default_adapter_path_is_resolved_by_common_launcher(self):
        default = self.root / 'models/r5a-000300'
        self.bundle.rename(default)
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            env = self.launch_env(self.run_launcher({'DSV4F_LOOP': '1', 'DSV4F_LOOP_DIR': None}, launcher))
            self.assertEqual(env['DSV4F_LOOP_DIR'], str(default))

    def test_disabled_mode_needs_no_bundle(self):
        shutil.rmtree(self.bundle)
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            for switch in (None, '0'):
                env = self.launch_env(self.run_launcher({'DSV4F_LOOP': switch, 'DSV4F_LOOP_PASSES': 'bad',
                                                         'DSV4F_LOOP_CD_OMEGA': 'nan'}, launcher))
                self.assertEqual(env['DSV4F_LOOP'], '0')
                for key in ('DSV4F_LOOP_DIR', 'DSV4F_LOOP_PASSES', 'DSV4F_LOOP_CD_OMEGA'):
                    self.assertNotIn(key, env)

    def test_bad_inputs_fail_before_server(self):
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            for key, values in {'DSV4F_LOOP': ('2', 'yes'), 'DSV4F_LOOP_PASSES': ('0', '5', '1.5', ''),
                                'DSV4F_LOOP_CD_OMEGA': ('nan', 'inf', '-0.1', '1.1', '')}.items():
                for value in values:
                    result = self.run_launcher({'DSV4F_LOOP': '1', key: value}, launcher)
                    # Empty optional variables deliberately select launcher defaults.
                    if value == '':
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(key, result.stderr)

    def test_corruption_and_missing_files_fail(self):
        file = self.bundle / 'core/adapter.safetensors'
        file.write_bytes(file.read_bytes() + b'corrupt')
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            result = self.run_launcher({'DSV4F_LOOP': '1'}, launcher)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('SHA256 mismatch', result.stderr)
        file.unlink()
        for launcher in ('run-server-fit.sh', 'run-server.sh'):
            self.assertNotEqual(self.run_launcher({'DSV4F_LOOP': '1'}, launcher).returncode, 0)


if __name__ == '__main__':
    unittest.main()
