"""Posthoc fixed-20 timing contracts; synthetic files only, no model or API."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1]/"scripts/compare_step_latency.py"
SPEC = importlib.util.spec_from_file_location("compare_step_latency_under_test", SCRIPT)
REPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORTER)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(path, scale=1., workers=4):
    ids = [str(index) for index in range(20)]
    write(path/"config.json", {"manifest": {"episode_ids": ids, "split": "val_unseen",
        "dataset_sha256": "a"*64, "seed": 17}, "dataset_sha256": "a"*64,
        "reference_sha256": "b"*64, "workers": workers, "gpu": 7,
        "max_steps": 40, "max_actions": 500, "max_probe_actions": 150, "max_stalled_steps": 8,
        "controller": "depth_steer", "exploration": True, "parallel_branches": True,
        "source_sha256": "c"*64, "key_file": "/PRIVATE_KEY_LOCATION_MUST_NOT_COPY"})
    write(path/"summary.json", {"requested": 20, "completed": 20, "evaluation_complete": True,
        "errors": [], "episode_ids": ids, "wall_seconds_this_invocation": 1,
        "newly_executed": 20, "resumed_episodes": 0})
    (path/"invocations.jsonl").write_text(json.dumps({"wall_seconds": 2000., "newly_executed": 20, "errors": []})+"\n")
    write(path/"launcher_timing.json", {"started_utc": "start", "finished_utc": "finish", "end_to_end_seconds": 2200.})
    for index, eid in enumerate(ids):
        values = [2., 4., 6.] if index == 0 else [10.]
        trace = [{"step": step, "seconds": seconds*scale, "executed_action": "stop" if step == len(values)-1 else "wp0",
                  "evidence": {"private_debug": "OBSERVATION_CONTENT_MUST_NOT_COPY"}}
                 for step, seconds in enumerate(values)]
        if index == 0:
            trace[1].update(probe={"outbound": {}}, probe_return_failed=True)
            del trace[1]["executed_action"]
            del trace[-1]["step"]  # Missing a saved index must not drop this STOP cycle.
        sr = int(index % 3 == 0)
        write(path/"episodes"/eid/"result.json", {"episode_id": eid, "status": "complete",
            "termination": "policy_stop", "high_level_steps": len(trace),
            "episode_seconds": 100+sum(item["seconds"] for item in trace),
            "metrics": {"success": sr, "oracle_success": 1, "spl": .5*sr,
                        "navigation_error": 1 if sr else 7, "stop_called": True,
                        "primitive_actions": 10+index}, "api_calls": []})
        write(path/"episodes"/eid/"trace.json", trace)


def snapshot(*roots):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for root in roots for path in root.rglob("*") if path.is_file()}


class StepLatencyTests(unittest.TestCase):
    def test_weighted_cycles_stop_failed_return_and_episode_pairing_are_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .5, workers=2)
            left, right = REPORTER.load_run(a, "baseline"), REPORTER.load_run(b, "candidate")
            comparison = REPORTER.compare(left, right)
            self.assertEqual(left["requested"], 20)
            self.assertEqual(left["groups"]["valid_completed_episode_cycles"]["n"], 22)
            self.assertAlmostEqual(left["groups"]["valid_completed_episode_cycles"]["mean"], 202/22)
            self.assertEqual(left["groups"]["valid_completed_episode_cycles"]["median"], 10)
            self.assertEqual(left["groups"]["valid_completed_episode_cycles"]["p95"], 10)
            self.assertAlmostEqual(left["episode_equal_weight_mean_steps_completed_only"]["mean"], 9.7)
            self.assertEqual(left["groups"]["probe_cycles"]["n"], 1)
            self.assertEqual(left["groups"]["nonprobe_cycles"]["n"], 21)
            self.assertEqual(left["groups"]["stop_subset"]["n"], 20)
            self.assertEqual(left["groups"]["failed_return_subset"]["n"], 1)
            self.assertTrue(comparison["primary"]["eligible"])
            self.assertTrue(comparison["primary"]["observed_target_met"])
            self.assertEqual(comparison["primary"]["candidate_over_baseline"], .5)
            self.assertAlmostEqual(comparison["paired_episode_equal_weight_delta_seconds"]["mean"], -4.85)
            self.assertEqual(comparison["completed_timing_pairs"], 20)
            self.assertTrue(any(row["field"] == "workers" for row in comparison["configuration_differences"]))
            self.assertEqual(left["metrics_completed_only"]["sr"]["mean"], .35)
            self.assertEqual(left["successes_over_requested_lower_bound"], .35)

    def test_error_and_missing_episode_preserve_twenty_and_suppress_target_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .2)
            (b/"episodes/19/result.json").unlink()
            write(b/"episodes/19/error.json", {"error": "APIError"})
            summary = json.loads((b/"summary.json").read_text())
            summary.update(completed=19, evaluation_complete=False, errors=[{"episode_id": "19", "error": "APIError"}])
            write(b/"summary.json", summary)
            right = REPORTER.load_run(b, "candidate")
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), right)
            self.assertEqual(right["requested"], 20)
            self.assertEqual(right["valid_timing_episodes"], 19)
            self.assertEqual(right["groups"]["all_current_saved_cycles"]["n"], 22)
            self.assertEqual(right["groups"]["valid_completed_episode_cycles"]["n"], 21)
            self.assertEqual(comparison["completed_timing_pairs"], 19)
            self.assertTrue(comparison["paired_subset_only"])
            self.assertIsNone(comparison["primary"]["observed_target_met"])
            self.assertEqual(len(comparison["paired_episodes"]), 20)

    def test_bad_seconds_count_and_corrupt_result_cannot_look_fast(self):
        for damage in ("boolean", "nan", "negative", "missing_seconds", "count", "bad_index", "corrupt_result"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); a = root/"a"; b = root/"b"
                fixture(a); fixture(b, .2)
                trace_path = b/"episodes/0/trace.json"; trace = json.loads(trace_path.read_text())
                if damage in ("boolean", "nan", "negative"):
                    trace[0]["seconds"] = {"boolean": True, "nan": float("nan"), "negative": -1}[damage]
                if damage == "missing_seconds": del trace[0]["seconds"]
                if damage == "bad_index": trace[0]["step"] = 1
                write(trace_path, trace)
                if damage == "count":
                    path = b/"episodes/0/result.json"; value = json.loads(path.read_text())
                    value["high_level_steps"] = 99; write(path, value)
                if damage == "corrupt_result": (b/"episodes/0/result.json").write_text("broken")
                right = REPORTER.load_run(b, "candidate")
                result = REPORTER.compare(REPORTER.load_run(a, "baseline"), right)
                self.assertFalse(result["primary"]["eligible"])
                self.assertEqual(right["valid_timing_episodes"], 19)
                json.dumps(result, allow_nan=False)

    def test_archived_attempts_are_separate_and_cumulative_ledgers_not_added_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .2)
            ledger = [{"wall_seconds": 10., "newly_executed": 20, "errors": [{"episode_id": "1"}]},
                      {"wall_seconds": 20., "newly_executed": 1, "errors": []}]
            (b/"invocations.jsonl").write_text("\n".join(json.dumps(row) for row in ledger)+"\n")
            archived = b/"attempt_archive/snapshot/invocations.jsonl"; archived.parent.mkdir(parents=True)
            archived.write_text(json.dumps(ledger[0])+"\n")
            write(b/"episodes/1/attempt_archive/001/failed_attempt.json", {
                "elapsed_seconds": 9., "elapsed_before_cleanup_seconds": 7., "cleanup_seconds": 2.,
                "completed_high_level_steps": 2, "primitive_actions": 3})
            timer = {"started_utc": "start", "finished_utc": "finish", "end_to_end_seconds": 50.}
            write(b/"launcher_timing.json", timer); write(b/"launcher_timing_duplicate.json", timer)
            right = REPORTER.load_run(b, "candidate"); costs = right["attempt_costs"]
            self.assertEqual(costs["runner_invocations"], 2)
            self.assertEqual(costs["runner_invocation_wall_seconds"]["sum"], 30)
            self.assertEqual(costs["finished_launcher_records"], 1)
            self.assertEqual(costs["finished_launcher_seconds"], 50)
            self.assertEqual(costs["failed_attempts_reported_by_invocations"], 1)
            self.assertEqual(costs["failed_attempt_records"][0]["elapsed_seconds"], 9)
            self.assertTrue(costs["archived_ledger_prefix_checks"][0]["matches_current_ledger_prefix"])
            self.assertFalse(costs["archived_ledger_prefix_checks"][0]["counted_again"])
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), right)
            self.assertEqual(comparison["completed_timing_pairs"], 20)
            self.assertIsNone(comparison["primary"]["observed_target_met"])

    def test_changed_budget_blocks_target_but_preserves_descriptive_means(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .2)
            config = json.loads((b/"config.json").read_text()); config["max_steps"] = 1
            write(b/"config.json", config)
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), REPORTER.load_run(b, "candidate"))
            self.assertFalse(comparison["primary"]["eligible"])
            self.assertTrue(any("max_steps" in value for value in comparison["primary"]["blockers"]))
            self.assertIsNotNone(comparison["primary"]["candidate_weighted_mean_seconds"])

    def test_missing_runtime_source_provenance_blocks_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .2)
            config = json.loads((b/"config.json").read_text()); del config["source_sha256"]
            write(b/"config.json", config)
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), REPORTER.load_run(b, "candidate"))
            self.assertFalse(comparison["primary"]["eligible"])
            self.assertTrue(any("source SHA256" in value for value in comparison["primary"]["blockers"]))
            self.assertIsNone(comparison["primary"]["observed_target_met"])

    def test_missing_cost_ledger_is_unknown_not_zero_failed_attempts_proof(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .2)
            (b/"invocations.jsonl").unlink()
            right = REPORTER.load_run(b, "candidate")
            self.assertFalse(right["attempt_costs"]["internal_cost_provenance_available"])
            self.assertIn("missing_or_empty_invocation_ledger", right["attempt_costs"]["warnings"])
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), right)
            self.assertIsNone(comparison["primary"]["observed_target_met"])

    def test_observed_launcher_provenance_is_retained_without_affecting_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"
            fixture(a); fixture(b, .5)
            timer = {"started_utc": "start", "finished_utc": "finish", "end_to_end_seconds": 2200.,
                "kind": "proc_startticks_poll_exit", "start_source": "Linux /proc/PID/stat starttime",
                "elapsed_clock": "CLOCK_BOOTTIME", "started_utc_source": "approximate UTC mapping",
                "scope": "bash process lifetime; TERM without service join", "observed_from_utc": "middle",
                "observed_exit": True, "finish_detection_interval_seconds": .21, "poll_interval_seconds": .2,
                "end_to_end_lower_bound_seconds": 2199.78, "end_to_end_upper_bound_seconds": 2200.01,
                "process_start_ticks": 1234, "clock_ticks_per_second": 100,
                "exit_code_source": "parent exec", "exit_code": 0, "service_cleanup_waited": False,
                "source_sha256": "c"*64, "root": "/repo", "output": str(b), "workers": 4,
                "perception_gpus": [0, 1, 2, 3], "simulator_gpu": 7,
                "authorization": "DO_NOT_COPY_UNRECOGNIZED_TIMING_FIELDS"}
            write(b/"launcher_timing.json", timer)
            right = REPORTER.load_run(b, "candidate")
            records = right["attempt_costs"]["launcher_timing_records"]
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["service_cleanup_waited"])
            self.assertEqual(records[0]["end_to_end_lower_bound_seconds"], 2199.78)
            self.assertEqual(records[0]["elapsed_clock"], "CLOCK_BOOTTIME")
            self.assertTrue(records[0]["counted_in_total"])
            self.assertNotIn("authorization", records[0])
            comparison = REPORTER.compare(REPORTER.load_run(a, "baseline"), right)
            self.assertTrue(comparison["primary"]["observed_target_met"])
            self.assertEqual(comparison["primary"]["candidate_over_baseline"], .5)

    def test_v8_subprocess_timer_keeps_shared_auxiliary_devices_and_source_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); candidate = root/"candidate"
            fixture(candidate)
            timer = {"started_utc": "start", "finished_utc": "finish", "end_to_end_seconds": 1234.,
                "kind": "subprocess_monotonic", "elapsed_clock": "time.monotonic", "invocation_id": "unique",
                "source_sha256_before": "a"*64, "source_sha256_after": "a"*64,
                "launcher_sha256_before": "b"*64, "launcher_sha256_after": "b"*64,
                "source_unchanged": True, "service_cleanup_waited": False, "workers": 4,
                "perception_gpus": [0, 1, 2, 3], "region_gpus": [4, 4, 6, 6], "simulator_gpu": 7,
                "exit_code": 0, "exit_status": 0, "wrapper_exit_status": 0, "output_ownership_verified": True}
            write(candidate/"launcher_timing.json", timer)
            record = REPORTER.load_run(candidate, "candidate")["attempt_costs"]["launcher_timing_records"][0]
            self.assertTrue(all(record[key] == value for key, value in timer.items()))
            self.assertEqual(len(record["region_gpus"]), 4)
            self.assertEqual(len(set(record["region_gpus"])), 2)

    def test_cohort_reference_seed_order_and_split_must_match_before_output(self):
        for change in ("reference", "dataset", "seed", "order", "split"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); a = root/"a"; b = root/"b"; output = root/"report"
                fixture(a); fixture(b)
                config = json.loads((b/"config.json").read_text())
                if change == "reference": config["reference_sha256"] = "d"*64
                if change == "dataset":
                    config["dataset_sha256"] = config["manifest"]["dataset_sha256"] = "d"*64
                if change == "seed": config["manifest"]["seed"] = 18
                if change == "order": config["manifest"]["episode_ids"].reverse()
                if change == "split": config["manifest"]["split"] = "val_seen"
                write(b/"config.json", config)
                with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(output)]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit): REPORTER.main()
                self.assertFalse(output.exists())

    def test_outputs_are_readonly_posthoc_and_do_not_copy_trace_contents_or_key_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"; output = root/"report"
            fixture(a); fixture(b, .7)
            before = snapshot(a, b)
            with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(output)]), contextlib.redirect_stdout(io.StringIO()):
                REPORTER.main()
            self.assertEqual(snapshot(a, b), before)
            text = (output/"report.json").read_text()
            self.assertNotIn("OBSERVATION_CONTENT_MUST_NOT_COPY", text)
            self.assertNotIn("PRIVATE_KEY_LOCATION_MUST_NOT_COPY", text)
            self.assertFalse(json.loads(text)["comparison"]["primary"]["observed_target_met"])
            for filename in ("steps.csv", "episodes.csv", "paired_episodes.csv", "comparison.md"):
                self.assertTrue((output/filename).is_file())
            with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(a/"nested")]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit): REPORTER.main()
            self.assertFalse((a/"nested").exists())

    def test_report_preserves_exact_readonly_script_sources_matching_recorded_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); a = root/"a"; b = root/"b"; output = root/"report"
            fixture(a); fixture(b, .7)
            with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(output)]), contextlib.redirect_stdout(io.StringIO()):
                REPORTER.main()
            report = json.loads((output/"report.json").read_text())
            for path, hash_field in ((SCRIPT, "script_sha256"), (REPORTER.HELPER_PATH, "helper_sha256")):
                record = report["script_sources"][path.name]
                copied = output/record["path"]
                self.assertEqual(copied.read_bytes(), path.read_bytes())
                self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), report[hash_field])
                self.assertEqual(record["sha256"], report[hash_field])
                self.assertEqual(copied.stat().st_mode & 0o222, 0)


if __name__ == "__main__":
    unittest.main()
