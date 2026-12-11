"""Launch shell contracts using fake child programs; no models, API or HTTP.

By default inspect ../scripts/run_eval.sh. Set SPATIALVLN_TEST_LAUNCHER to test
another staged or installed copy. Every launch operates in a temporary root.
"""
import fcntl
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


LAUNCHER = Path(os.environ.get("SPATIALVLN_TEST_LAUNCHER",
                              str(Path(__file__).resolve().parents[1]/"scripts/run_eval.sh")))
FAKE_PROGRAM = r'''
import json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
events = Path(os.environ["SPATIALVLN_TEST_EVENTS"])
output = Path(os.environ["SPATIALVLN_OUTPUT"])
mode = args[1] if args[:1] == ["-m"] else "health"
leaked = []
for fd in Path("/proc/self/fd").iterdir():
    try:
        if fd.resolve() == output/".launcher.lock": leaked.append(fd.name)
    except OSError:
        pass
def event(kind, **extra):
    row = dict(kind=kind, mode=mode, pid=os.getpid(), args=args, leaked_lock_fds=leaked, **extra)
    fd = os.open(str(events), os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o600)
    os.write(fd, (json.dumps(row)+"\n").encode()); os.close(fd)
event("start")
if mode == "spatialvln.perception_service":
    def finish(signum, frame):
        event("terminated", signal=signum)
        if os.environ.get("SPATIALVLN_TEST_DELAY_SERVICE_EXIT") == "1":
            deadline = time.monotonic()+8
            while not (events.parent/"release_service").exists() and time.monotonic() < deadline:
                time.sleep(.02)
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, finish)
    (events.parent/("service_ready_"+str(os.getpid()))).write_text("ready")
    print("fake perception initialized", flush=True)
    while True: time.sleep(.02)
elif mode == "health":
    deadline = time.monotonic()+3
    while not (events.parent/("service_ready_"+args[2])).exists():
        if time.monotonic() >= deadline: raise SystemExit(91)
        time.sleep(.01)
    print("fake readiness only; no HTTP", flush=True)
    raise SystemExit(int(os.environ.get("SPATIALVLN_TEST_HEALTH_EXIT", "0")))
elif mode == "spatialvln.runner":
    (output/"config.json").write_text("{}")
    (events.parent/"runner_started").write_text("started")
    if os.environ.get("SPATIALVLN_TEST_HOLD_RUNNER") == "1":
        deadline = time.monotonic()+8
        while not (events.parent/"release_runner").exists():
            if time.monotonic() >= deadline: raise SystemExit(92)
            time.sleep(.02)
    print("fake runner output", flush=True)
    raise SystemExit(int(os.environ.get("SPATIALVLN_TEST_RUNNER_EXIT", "0")))
raise SystemExit(93)
'''


class LauncherContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.script = self.root/"repo/scripts/run_eval.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy2(LAUNCHER, self.script)
        self.output = self.root/"output"
        self.events = self.root/"events.jsonl"
        fake = self.root/"fake_python"
        fake.write_text("#!"+sys.executable+"\n"+FAKE_PROGRAM)
        fake.chmod(0o700)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith("SPATIALVLN_") and key != "ARK_API_KEY"}
        self.env.update(SPATIALVLN_OUTPUT=str(self.output), SPATIALVLN_PYTHON=str(fake),
                        SPATIALVLN_DATA_ROOT=str(self.root/"data"),
                        SPATIALVLN_PERCEPTION_GPUS="3,6", SPATIALVLN_SIM_GPU="7",
                        SPATIALVLN_WORKERS="4", SPATIALVLN_PORT="21000",
                        SPATIALVLN_TEST_EVENTS=str(self.events))
        self.children = []
        self.addCleanup(self.stop_children)

    def records(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()] if self.events.exists() else []

    def stop_children(self):
        (self.root/"release_runner").touch()
        (self.root/"release_service").touch()
        for child in self.children:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait(timeout=2)
        for row in self.records():
            if row["kind"] == "start" and row["mode"] == "spatialvln.perception_service":
                try: os.kill(row["pid"], signal.SIGTERM)
                except ProcessLookupError: pass
                # Keep temporary release markers alive until these fake services
                # exit; otherwise the deliberately delayed-exit test could linger.
                deadline = time.monotonic()+2
                while time.monotonic() < deadline:
                    try:
                        state = Path("/proc/%d/stat" % row["pid"]).read_text().rsplit(")", 1)[1].split()[0]
                    except FileNotFoundError:
                        break
                    if state == "Z": break
                    time.sleep(.01)

    def run_launcher(self, args=(), updates=None):
        env = dict(self.env, **(updates or {}))
        return subprocess.run(["bash", str(self.script), *args], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)

    def start_launcher(self, args=(), updates=None):
        child = subprocess.Popen(["bash", str(self.script), *args], env=dict(self.env, **(updates or {})),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.children.append(child)
        return child

    def wait_until(self, predicate):
        deadline = time.monotonic()+4
        while not predicate():
            if time.monotonic() >= deadline: self.fail("Timed out waiting for fake child contract")
            time.sleep(.02)

    def hashes(self):
        return {str(p.relative_to(self.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.output.rglob("*") if p.is_file()}

    def prepare_resume(self):
        self.output.mkdir()
        (self.output/"config.json").write_text("{}")
        for name in ["evaluation.log", "perception_0.log", "perception_1.log"]:
            (self.output/name).write_text("KEEP_PRIOR_LOG\n")

    def test_fresh_launch_preserves_default_flags_and_no_child_inherits_lock(self):
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.records()
        runner = next(row for row in rows if row["mode"] == "spatialvln.runner")
        args = runner["args"]
        for key, value in [("--output", str(self.output)), ("--gpu", "7"), ("--workers", "4"),
                           ("--attention-backend", "eager"), ("--perception-batch-size", "4"),
                           ("--perception-ports", "21000,21001")]:
            self.assertEqual(args[args.index(key)+1], value)
        self.assertIn("--no-inference-optimizations", args)
        self.assertIn("--no-fixed-kv-cache", args)
        self.assertNotIn("--staged-perception", args)
        self.assertNotIn("--api-direct", args)
        self.assertEqual(sum(row["kind"] == "start" and row["mode"] == "spatialvln.perception_service" for row in rows), 2)
        self.assertTrue(all(not row["leaked_lock_fds"] for row in rows))

    def test_existing_output_rejected_before_any_log_or_child_side_effect(self):
        self.prepare_resume(); before = self.hashes()
        result = self.run_launcher()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.hashes(), before)
        self.assertFalse(self.events.exists())
        self.assertFalse((self.output/".launcher.lock").exists())

    def test_parallel_region_devices_and_fp32_mode_are_forwarded_consistently(self):
        result = self.run_launcher(updates={
            'SPATIALVLN_REGION_GPUS': '4,4', 'SPATIALVLN_FP32_K_CACHE': '1',
            'SPATIALVLN_FIXED_KV_CACHE': '1', 'SPATIALVLN_ATTENTION': 'flash_prefill'})
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [row for row in self.records() if row['kind'] == 'start']
        for service in [row for row in rows if row['mode'] == 'spatialvln.perception_service']:
            args = service['args']
            self.assertEqual(args[args.index('--region-device')+1], 'cuda:4')
        runner = next(row['args'] for row in rows if row['mode'] == 'spatialvln.runner')
        self.assertIn('--fp32-k-cache', runner)
        self.assertEqual(runner[runner.index('--region-devices')+1], 'cuda:4,cuda:4')

    def test_invalid_parallel_region_and_fp32_settings_fail_before_children(self):
        for updates in ({'SPATIALVLN_REGION_GPUS': '4'}, {'SPATIALVLN_REGION_GPUS': '3,4'},
                        {'SPATIALVLN_REGION_GPUS': '4,x'}, {'SPATIALVLN_REGION_GPUS': '4,4,'},
                        {'SPATIALVLN_FP32_K_CACHE': '1'}, {'SPATIALVLN_FP32_K_CACHE': 'yes'}):
            with self.subTest(updates=updates):
                result = self.run_launcher(updates=updates)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.events.exists())
                self.assertFalse(self.output.exists())
    def test_existing_empty_output_also_requires_fresh_path(self):
        self.output.mkdir()
        result = self.run_launcher()
        self.assertEqual(result.returncode, 2)
        self.assertFalse(list(self.output.iterdir()))
        self.assertFalse(self.events.exists())

    def test_resume_requires_config_before_log_or_child_side_effect(self):
        self.output.mkdir(); (self.output/"evaluation.log").write_text("KEEP")
        before = self.hashes()
        result = self.run_launcher(["--resume"])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.hashes(), before)
        self.assertFalse(self.events.exists())

    def test_resume_appends_logs_with_distinct_invocation_ids(self):
        self.prepare_resume()
        for _ in range(2):
            result = self.run_launcher(["--resume"])
            self.assertEqual(result.returncode, 0, result.stderr)
        for name in ["evaluation.log", "perception_0.log", "perception_1.log"]:
            text = (self.output/name).read_text()
            self.assertTrue(text.startswith("KEEP_PRIOR_LOG\n"))
            markers = [line for line in text.splitlines() if line.startswith("launcher invocation ")]
            self.assertEqual(len(markers), 2)
            self.assertEqual(len(set(markers)), 2)
            self.assertTrue(all(line.endswith("resume=1") for line in markers))

    def test_all_output_abbreviations_and_equals_forms_rejected_before_side_effect(self):
        for name in ["--o", "--ou", "--out", "--outp", "--outpu", "--output"]:
            for args in [[name, str(self.root/"other")], [name+"="+str(self.root/"other")]]:
                with self.subTest(args=args):
                    result = self.run_launcher(args)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(self.output.exists())
                    self.assertFalse(self.events.exists())

    def test_same_output_concurrent_resume_is_locked_before_logging(self):
        self.prepare_resume()
        first = self.start_launcher(["--resume"], {"SPATIALVLN_TEST_HOLD_RUNNER": "1"})
        self.wait_until(lambda: (self.root/"runner_started").exists())
        before, count = self.hashes(), len(self.records())
        second = self.run_launcher(["--resume"])
        self.assertEqual(second.returncode, 2)
        self.assertIn("Another launcher", second.stderr)
        self.assertEqual(self.hashes(), before)
        self.assertEqual(len(self.records()), count)
        (self.root/"release_runner").touch()
        _, error = first.communicate(timeout=5)
        self.assertEqual(first.returncode, 0, error)

    def test_two_fresh_invocations_cannot_both_claim_output(self):
        a = self.start_launcher(); b = self.start_launcher()
        a.communicate(timeout=5); b.communicate(timeout=5)
        self.assertEqual(sum(child.returncode == 0 for child in (a, b)), 1)
        self.assertEqual(sum(row["mode"] == "spatialvln.runner" for row in self.records()), 1)

    def test_runner_failure_exit_is_preserved_through_tee_and_cleanup(self):
        result = self.run_launcher(updates={"SPATIALVLN_TEST_RUNNER_EXIT": "17"})
        self.assertEqual(result.returncode, 17, result.stderr)
        self.wait_until(lambda: sum(row["kind"] == "terminated" for row in self.records()) == 2)

    def test_health_failure_only_signals_owned_service_and_preserves_exit(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.children.append(unrelated)
        result = self.run_launcher(updates={"SPATIALVLN_TEST_HEALTH_EXIT": "23"})
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertIsNone(unrelated.poll())
        self.wait_until(lambda: any(row["kind"] == "terminated" for row in self.records()))
        self.assertFalse(any(row["mode"] == "spatialvln.runner" for row in self.records()))

    def test_service_exit_delay_does_not_retain_launcher_lock(self):
        result = self.run_launcher(updates={"SPATIALVLN_TEST_DELAY_SERVICE_EXIT": "1"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.wait_until(lambda: sum(row["kind"] == "terminated" for row in self.records()) == 2)
        with (self.output/".launcher.lock").open("a") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        self.assertTrue(all(not row["leaked_lock_fds"] for row in self.records()))
        (self.root/"release_service").touch()

    def test_invalid_inference_environment_has_no_output_side_effect(self):
        result = self.run_launcher(updates={"SPATIALVLN_INFERENCE_OPTIMIZATIONS": "invalid"})
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.events.exists())


if __name__ == "__main__":
    unittest.main()
