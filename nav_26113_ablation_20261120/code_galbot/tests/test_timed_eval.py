"""Pure fake-child CPU tests: no real launcher, simulator, GPU, HTTP or API."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPT = Path(__file__).resolve().parents[1]/'scripts/run_timed_eval.py'
FAKE = r'''#!/usr/bin/env bash
set -euo pipefail
test ! -e "$SPATIALVLN_OUTPUT" || exit 91
if [[ "${FAKE_MODE:-}" == before_output ]]; then exit 23; fi
if [[ "${FAKE_MODE:-}" == steal_output ]]; then
  mkdir "$SPATIALVLN_OUTPUT"
  printf 'OTHER_OWNER\n' > "$SPATIALVLN_OUTPUT/evaluation.log"
  exit 2
fi
mkdir "$SPATIALVLN_OUTPUT"
printf 'launcher invocation %s-%s resume=0\n' "$(date -u +%Y%m%dT%H%M%SZ)" "$$" > "$SPATIALVLN_OUTPUT/evaluation.log"
"$FAKE_PYTHON" - "$@" <<'PY'
import json,os,sys
from pathlib import Path
keys=['SPATIALVLN_OUTPUT','SPATIALVLN_PERCEPTION_GPUS','SPATIALVLN_REGION_GPUS',
      'SPATIALVLN_SIM_GPU','SPATIALVLN_WORKERS','SPATIALVLN_PORT',
      'SPATIALVLN_ATTENTION','SPATIALVLN_INFERENCE_OPTIMIZATIONS','SPATIALVLN_FIXED_KV_CACHE',
      'SPATIALVLN_FP32_K_CACHE','SPATIALVLN_BATCH_SIZE','SPATIALVLN_CACHE_PATH']
out=Path(os.environ['SPATIALVLN_OUTPUT'])
(out/'seen.json').write_text(json.dumps({'argv':sys.argv[1:],'settings':{k:os.environ[k] for k in keys},
 'credential_unchanged':os.environ.get('ARK_API_KEY')=='CPU_TEST_SECRET_NEVER_PRINT'}))
PY
if [[ "${FAKE_MODE:-}" == mutate_source ]]; then printf '# changed\n' >> spatialvln/example.py; fi
if [[ "${FAKE_MODE:-}" == unreadable_input ]]; then chmod 000 "$FAKE_DATASET"; fi
if [[ "${FAKE_MODE:-}" == occupied_timer ]]; then printf 'KEEP\n' > "$SPATIALVLN_OUTPUT/launcher_timing.json"; fi
if [[ "${FAKE_MODE:-}" == terminate ]]; then kill -TERM "$$"; fi
if [[ "${FAKE_MODE:-}" == hold ]]; then
  trap 'exit 143' TERM
  touch "$SPATIALVLN_OUTPUT/ready"
  sleep 8
fi
sleep 0.08
exit "${FAKE_EXIT_STATUS:-0}"
'''


class TimedLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.control = self.directory/'control'
        self.control.mkdir()
        self.script = self.control/'launch_timed_speed.py'
        shutil.copy2(SCRIPT, self.script)
        self.snapshot = self.directory/'frozen'
        (self.snapshot/'scripts').mkdir(parents=True)
        (self.snapshot/'spatialvln').mkdir()
        (self.snapshot/'spatialvln/example.py').write_text('VALUE = 1\n')
        (self.snapshot/'scripts/run_eval.sh').write_text(FAKE)
        self.output = self.directory/'output'
        self.log = self.control/'run.log'
        self.timer = self.control/'run.log.launcher_timing.json'
        self.env = os.environ.copy()
        self.manifest = self.directory/'manifest.json'
        self.dataset = self.directory/'episodes.json.gz'
        self.manifest.write_text('{}')
        self.dataset.write_bytes(b'dataset')
        self.dataset.with_name('episodes_gt.json.gz').write_bytes(b'reference')
        self.env.update(SPATIALVLN_DATA_ROOT=str(self.directory), FAKE_PYTHON=sys.executable, ARK_API_KEY='CPU_TEST_SECRET_NEVER_PRINT',
                        SPATIALVLN_FP32_K_CACHE='1', SPATIALVLN_REGION_GPUS='99',
                        SPATIALVLN_ATTENTION='wrong', SPATIALVLN_CACHE_PATH='/wrong/shared-cache')

    def command(self, extra=()):
        return [sys.executable,str(self.script),'--root',str(self.snapshot),'--output',str(self.output),
                '--log',str(self.log),'--perception-gpus','5','--sim-gpu','7','--workers','1','--port','23100',
                '--manifest',str(self.manifest),'--dataset',str(self.dataset),*extra]

    def launch(self, extra=(), **env):
        return subprocess.run(self.command(extra), env=dict(self.env, **env),
                              capture_output=True, text=True, timeout=10)

    def test_fresh_output_is_created_only_by_child_and_default_flags_are_explicit(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        seen = json.loads((self.output/'seen.json').read_text())
        self.assertEqual(seen['argv'], ['--staged-perception','--api-direct',
                         '--manifest',str(self.manifest),'--dataset',str(self.dataset)])
        self.assertTrue(json.loads(self.timer.read_text())['inputs_unchanged'])
        self.assertEqual(seen['settings']['SPATIALVLN_FP32_K_CACHE'], '0')
        self.assertEqual(seen['settings']['SPATIALVLN_REGION_GPUS'], '')
        self.assertEqual(seen['settings']['SPATIALVLN_CACHE_PATH'], str(self.output/'perception.sqlite'))
        self.assertEqual(seen['settings']['SPATIALVLN_ATTENTION'], 'flash_prefill')
        self.assertEqual(seen['settings']['SPATIALVLN_INFERENCE_OPTIMIZATIONS'], '1')
        self.assertEqual(seen['settings']['SPATIALVLN_FIXED_KV_CACHE'], '1')
        self.assertEqual(seen['settings']['SPATIALVLN_BATCH_SIZE'], '12')
        self.assertTrue(seen['credential_unchanged'])
        control = json.loads(self.timer.read_text())
        output = json.loads((self.output/'launcher_timing.json').read_text())
        self.assertEqual(control, output)
        self.assertTrue(control['output_ownership_verified'])
        self.assertTrue(control['output_timer_published'])
        self.assertTrue(control['source_unchanged'])
        self.assertFalse(control['service_cleanup_waited'])
        self.assertEqual(control['source_sha256'], control['source_sha256_before'])
        self.assertEqual(control['exit_code'], control['child_returncode'])
        self.assertEqual(control['kind'], 'subprocess_monotonic')
        self.assertEqual(control['elapsed_clock'], 'time.monotonic')
        self.assertEqual(control['workers'], 1)
        self.assertEqual(control['perception_gpus'], [5])
        self.assertEqual(control['region_gpus'], [])
        self.assertEqual(control['simulator_gpu'], 7)
        self.assertGreaterEqual(control['end_to_end_seconds'], .08)
        self.assertLess(control['end_to_end_seconds'], 3)
        for filename in (self.log,self.timer,self.output/'launcher_timing.json'):
            self.assertNotIn('CPU_TEST_SECRET_NEVER_PRINT',filename.read_text())
        self.assertNotIn('CPU_TEST_SECRET_NEVER_PRINT',result.stdout+result.stderr)

    def test_fp32_and_region_settings_pass_explicitly(self):
        result = self.launch(['--fp32-k-cache','--region-gpus','4'])
        self.assertEqual(result.returncode,0,result.stderr)
        values = json.loads((self.output/'seen.json').read_text())['settings']
        self.assertEqual(values['SPATIALVLN_FP32_K_CACHE'],'1')
        self.assertEqual(values['SPATIALVLN_REGION_GPUS'],'4')

    def test_development_budget_and_input_hashes_are_recorded(self):
        result = self.launch(['--max-steps', '1'])
        self.assertEqual(result.returncode, 0, result.stderr)
        seen = json.loads((self.output/'seen.json').read_text())
        self.assertEqual(seen['argv'][-2:], ['--max-steps', '1'])
        timer = json.loads(self.timer.read_text())
        self.assertEqual(set(timer['evaluation_inputs']), {'manifest', 'dataset', 'reference'})
        self.assertEqual(timer['evaluation_inputs']['dataset']['sha256'],
                         hashlib.sha256(self.dataset.read_bytes()).hexdigest())

    def test_missing_reference_fails_before_creating_artifacts(self):
        self.dataset.with_name('episodes_gt.json.gz').unlink()
        result = self.launch()
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.log.exists())

    def test_dataset_symlink_hashes_the_reference_used_by_runner(self):
        alias = self.directory/'alias.json.gz'
        alias.symlink_to(self.dataset)
        result = self.launch(['--dataset', str(alias)])
        self.assertEqual(result.returncode, 0, result.stderr)
        timer = json.loads(self.timer.read_text())
        self.assertEqual(timer['evaluation_inputs']['reference']['path'],
                         str(self.dataset.with_name('episodes_gt.json.gz')))
        seen = json.loads((self.output/'seen.json').read_text())
        self.assertIn(str(self.dataset), seen['argv'])

    @unittest.skipIf(os.geteuid() == 0, 'root can read mode-000 files')
    def test_input_hash_error_preserves_final_cost_and_status(self):
        result = self.launch(FAKE_MODE='unreadable_input', FAKE_DATASET=str(self.dataset))
        self.assertEqual(result.returncode, 2, result.stderr)
        timer = json.loads(self.timer.read_text())
        self.assertEqual(timer['status'], 'shell_exited')
        self.assertEqual(timer['exit_code'], 0)
        self.assertEqual(timer['wrapper_exit_status'], 2)
        self.assertFalse(timer['inputs_unchanged'])
        self.assertEqual(timer['input_check_error_type'], 'PermissionError')
        self.assertGreater(timer['end_to_end_seconds'], 0)

    def test_two_auxiliary_gpus_can_each_host_two_distinct_region_instances(self):
        result = self.launch(['--perception-gpus','0,1,2,3','--region-gpus','4,4,6,6',
                              '--workers','4','--fp32-k-cache'])
        self.assertEqual(result.returncode,0,result.stderr)
        values=json.loads((self.output/'seen.json').read_text())['settings']
        self.assertEqual(values['SPATIALVLN_PERCEPTION_GPUS'],'0,1,2,3')
        self.assertEqual(values['SPATIALVLN_REGION_GPUS'],'4,4,6,6')
        self.assertEqual(values['SPATIALVLN_WORKERS'],'4')
        timer=json.loads(self.timer.read_text())
        self.assertEqual(timer['perception_gpus'],[0,1,2,3])
        self.assertEqual(timer['region_gpus'],[4,4,6,6])
        self.assertEqual(timer['workers'],4)

    def test_failure_before_output_is_preserved_only_in_control(self):
        result = self.launch(FAKE_MODE='before_output')
        self.assertEqual(result.returncode,23,result.stderr)
        self.assertFalse(self.output.exists())
        timer = json.loads(self.timer.read_text())
        self.assertEqual(timer['exit_status'],23)
        self.assertEqual(timer['child_returncode'],23)
        self.assertFalse(timer['output_ownership_verified'])
        self.assertFalse(timer['output_timer_published'])
        self.assertGreater(timer['end_to_end_seconds'],0)

    def test_failure_after_output_keeps_original_status_and_timer(self):
        result = self.launch(FAKE_EXIT_STATUS='17')
        self.assertEqual(result.returncode,17,result.stderr)
        timer = json.loads((self.output/'launcher_timing.json').read_text())
        self.assertEqual(timer['exit_status'],17)
        self.assertEqual(timer['wrapper_exit_status'],17)
        self.assertTrue(timer['output_timer_published'])

    def test_existing_output_log_and_control_timer_are_never_overwritten(self):
        for kind in ('output','log','timer','broken_output_symlink'):
            with self.subTest(kind=kind):
                if kind=='output':self.output.mkdir()
                elif kind=='log':self.log.write_text('KEEP')
                elif kind=='timer':self.timer.write_text('KEEP')
                else:self.output.symlink_to(self.directory/'absent')
                before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.directory.rglob('*') if p.is_file()}
                result=self.launch()
                self.assertEqual(result.returncode,2)
                after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.directory.rglob('*') if p.is_file()}
                self.assertEqual(before,after)
                if kind=='output':self.output.rmdir()
                elif kind=='log':self.log.unlink()
                elif kind=='timer':self.timer.unlink()
                else:self.output.unlink()

    def test_race_loser_does_not_write_winners_output(self):
        result=self.launch(FAKE_MODE='steal_output')
        self.assertEqual(result.returncode,2)
        self.assertEqual((self.output/'evaluation.log').read_text(),'OTHER_OWNER\n')
        self.assertFalse((self.output/'launcher_timing.json').exists())
        self.assertFalse(json.loads(self.timer.read_text())['output_ownership_verified'])

    def test_changed_snapshot_retains_child_success_but_refuses_wrapper_success(self):
        result=self.launch(FAKE_MODE='mutate_source')
        self.assertEqual(result.returncode,2)
        timer=json.loads(self.timer.read_text())
        self.assertEqual(timer['exit_status'],0)
        self.assertEqual(timer['wrapper_exit_status'],2)
        self.assertFalse(timer['source_unchanged'])
        self.assertNotEqual(timer['source_sha256_before'],timer['source_sha256_after'])

    def test_existing_output_timer_is_not_replaced(self):
        result=self.launch(FAKE_MODE='occupied_timer')
        self.assertEqual(result.returncode,2)
        self.assertEqual((self.output/'launcher_timing.json').read_text(),'KEEP\n')
        timer=json.loads(self.timer.read_text())
        self.assertFalse(timer['output_timer_published'])
        self.assertEqual(timer['timer_publish_error_type'],'FileExistsError')

    def test_child_signal_exit_and_wrapper_signal_forwarding_are_recorded(self):
        result=self.launch(FAKE_MODE='terminate')
        self.assertEqual(result.returncode,143)
        timer=json.loads(self.timer.read_text())
        self.assertEqual(timer['child_returncode'],-signal.SIGTERM)
        self.assertEqual(timer['exit_code'],-signal.SIGTERM)
        self.assertEqual(timer['exit_status'],143)
        self.timer.unlink();self.log.unlink();shutil.rmtree(self.output)
        child=subprocess.Popen(self.command(),env=dict(self.env,FAKE_MODE='hold'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            deadline=time.monotonic()+4
            while not (self.output/'ready').exists():
                if time.monotonic()>deadline:self.fail('Fake child did not become ready')
                time.sleep(.01)
            child.send_signal(signal.SIGTERM)
            stdout,stderr=child.communicate(timeout=4)
            self.assertEqual(child.returncode,143,stderr)
            timer=json.loads(self.timer.read_text())
            self.assertEqual(timer['signals_forwarded'],[signal.SIGTERM])
            self.assertFalse(timer['service_cleanup_waited'])
        finally:
            if child.poll() is None:
                child.kill();child.wait(timeout=2)

    def test_bad_devices_and_ports_fail_before_creating_artifacts(self):
        for extra in (['--region-gpus','5'],['--region-gpus','3,4'],['--perception-gpus','5,5'],
                      ['--sim-gpu','-1'],['--workers','0'],['--port','65536']):
            with self.subTest(extra=extra):
                result=self.launch(extra)
                self.assertEqual(result.returncode,2)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.log.exists())
                self.assertFalse(self.timer.exists())


if __name__=='__main__':
    unittest.main()
