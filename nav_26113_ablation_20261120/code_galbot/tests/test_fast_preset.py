"""Fast preset shell contracts with a fake launcher; no model, GPU or API."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PRESET = Path(__file__).resolve().parents[1] / 'scripts/run_fast_eval.sh'
FAKE_LAUNCHER = r'''#!/usr/bin/env bash
set -euo pipefail
"$SPATIALVLN_TEST_PYTHON" - "$@" <<'PY'
import json, os, sys
keys = ('SPATIALVLN_OUTPUT', 'SPATIALVLN_CACHE_PATH', 'SPATIALVLN_ATTENTION',
        'SPATIALVLN_INFERENCE_OPTIMIZATIONS', 'SPATIALVLN_FIXED_KV_CACHE',
        'SPATIALVLN_FP32_K_CACHE', 'SPATIALVLN_BATCH_SIZE',
        'SPATIALVLN_PERCEPTION_GPUS', 'SPATIALVLN_REGION_GPUS',
        'SPATIALVLN_SIM_GPU', 'SPATIALVLN_WORKERS')
print(json.dumps({'args': sys.argv[1:], 'environment': {key: os.environ.get(key) for key in keys}}))
PY
'''


class FastPresetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.preset = self.root / 'repo/scripts/run_fast_eval.sh'
        self.preset.parent.mkdir(parents=True)
        shutil.copy2(PRESET, self.preset)
        self.preset.with_name('run_eval.sh').write_text(FAKE_LAUNCHER)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith('SPATIALVLN_') and key != 'ARK_API_KEY'}
        self.env.update(SPATIALVLN_TEST_PYTHON=sys.executable,
                        SPATIALVLN_DATA_ROOT=str(self.root / 'data'))

    def launch(self, args=(), **changes):
        result = subprocess.run(['bash', str(self.preset), *args],
                                env=dict(self.env, **changes), capture_output=True,
                                text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_defaults_keep_v7_and_leave_device_placement_explicit(self):
        result = self.launch()
        values = result['environment']
        output = self.root / 'data/runs/fixed20_speed_v7_reproduction'
        self.assertEqual(values['SPATIALVLN_OUTPUT'], str(output))
        self.assertEqual(values['SPATIALVLN_CACHE_PATH'], str(output / 'perception.sqlite'))
        self.assertEqual(values['SPATIALVLN_ATTENTION'], 'flash_prefill')
        self.assertEqual(values['SPATIALVLN_INFERENCE_OPTIMIZATIONS'], '1')
        self.assertEqual(values['SPATIALVLN_FIXED_KV_CACHE'], '1')
        self.assertEqual(values['SPATIALVLN_FP32_K_CACHE'], '0')
        self.assertEqual(values['SPATIALVLN_BATCH_SIZE'], '12')
        for key in ('SPATIALVLN_PERCEPTION_GPUS', 'SPATIALVLN_REGION_GPUS',
                    'SPATIALVLN_SIM_GPU', 'SPATIALVLN_WORKERS'):
            self.assertIsNone(values[key])
        self.assertEqual(result['args'], ['--staged-perception', '--api-direct'])
        self.assertFalse(output.exists(), 'Preset must leave atomic output creation to the launcher')

    def test_explicit_v8_fp32_region_mapping_and_resources_pass_through(self):
        output = self.root / 'explicit_v8_reproduction'
        result = self.launch(SPATIALVLN_OUTPUT=str(output),
                             SPATIALVLN_FP32_K_CACHE='1', SPATIALVLN_REGION_GPUS='4,4,6,6',
                             SPATIALVLN_PERCEPTION_GPUS='0,1,2,3', SPATIALVLN_SIM_GPU='7',
                             SPATIALVLN_WORKERS='4')
        values = result['environment']
        self.assertEqual(values['SPATIALVLN_OUTPUT'], str(output))
        self.assertEqual(values['SPATIALVLN_CACHE_PATH'], str(output / 'perception.sqlite'))
        self.assertEqual(values['SPATIALVLN_FP32_K_CACHE'], '1')
        self.assertEqual(values['SPATIALVLN_REGION_GPUS'], '4,4,6,6')
        self.assertEqual(values['SPATIALVLN_PERCEPTION_GPUS'], '0,1,2,3')
        self.assertEqual(values['SPATIALVLN_SIM_GPU'], '7')
        self.assertEqual(values['SPATIALVLN_WORKERS'], '4')
        self.assertEqual(result['args'], ['--staged-perception', '--api-direct'])

    def test_user_output_cache_inference_settings_and_argument_boundaries_survive(self):
        output = self.root / 'custom output'
        cache = self.root / 'custom cache.sqlite'
        args = ['--manifest', str(self.root / 'frozen manifest.json'), '--max-steps', '40', '--resume']
        result = self.launch(args, SPATIALVLN_OUTPUT=str(output), SPATIALVLN_CACHE_PATH=str(cache),
                             SPATIALVLN_ATTENTION='eager', SPATIALVLN_INFERENCE_OPTIMIZATIONS='0',
                             SPATIALVLN_FIXED_KV_CACHE='0', SPATIALVLN_FP32_K_CACHE='0',
                             SPATIALVLN_BATCH_SIZE='4', SPATIALVLN_REGION_GPUS='')
        self.assertEqual(result['args'], ['--staged-perception', '--api-direct', *args])
        values = result['environment']
        self.assertEqual(values['SPATIALVLN_OUTPUT'], str(output))
        self.assertEqual(values['SPATIALVLN_CACHE_PATH'], str(cache))
        self.assertEqual(values['SPATIALVLN_ATTENTION'], 'eager')
        for key in ('SPATIALVLN_INFERENCE_OPTIMIZATIONS', 'SPATIALVLN_FIXED_KV_CACHE', 'SPATIALVLN_FP32_K_CACHE'):
            self.assertEqual(values[key], '0')
        self.assertEqual(values['SPATIALVLN_BATCH_SIZE'], '4')
        self.assertEqual(values['SPATIALVLN_REGION_GPUS'], '')
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
