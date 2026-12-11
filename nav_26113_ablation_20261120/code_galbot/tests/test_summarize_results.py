"""Read-only aggregation must not hide failed or malformed episodes."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_results.py"
SPEC = importlib.util.spec_from_file_location("summarize_results", SCRIPT)
REPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORTER)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fixture(path, full=False):
    write(path / "config.json", {
        "manifest": {"episode_ids": ["a", "b", "c", "d"], "split": "val_seen", "dataset_sha256": "frozen"},
        "dataset_sha256": "frozen", "workers": 2 if full else 1,
        "cache_mode": "disabled", "source_sha256": "source2" if full else "source1",
    })
    write(path / "summary.json", {"wall_seconds_this_invocation": 40, "newly_executed": 4, "resumed_episodes": 0})
    for episode_id in (["a", "b", "c", "d"] if full else ["a", "c"]):
        sr = 0 if full and episode_id == "a" else 1
        result = {
            "episode_id": episode_id, "status": "complete", "termination": "policy_stop",
            "metrics": {"success": sr, "oracle_success": 0 if episode_id == "c" and not full else 1,
                        "spl": 0.5 * sr, "navigation_error": 5 if sr == 0 else 1, "ndtw": 0.6,
                        "trajectory_length": 6, "primitive_actions": 20, "stop_called": True},
            "episode_seconds": 5 if full else 10, "high_level_steps": 1, "collision_count": 2,
            "timing": {"perception": 3, "waypoints": 0.1, "reasoning": 2, "probe": 1, "execution": 0.2},
            "api_calls": [{"attempts": 2, "seconds": 2,
                           "usage": {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}}],
            "perception_backend": {"backend": "test"},
        }
        write(path / "episodes" / episode_id / "result.json", result)
        write(path / "episodes" / episode_id / "trace.json", [{"seconds": 4, "decision": {"conflict": True},
                                                               "probe": {"outbound": {"collision": True}},
                                                               "motion": {"collision": False}}])
    if not full:
        write(path / "episodes" / "b" / "error.json", {"episode_id": "b", "error": "APIError"})
        write(path / "episodes" / "b" / "trace.json", [{"seconds": 2, "decision": {"conflict": True}, "probe": None}])


class ResultSummaryTest(unittest.TestCase):
    def test_partial_denominators_paired_changes_resources_and_readonly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); a = root / "baseline"; b = root / "optimized"; out = root / "report"
            fixture(a); fixture(b, full=True)
            original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for run in (a, b) for p in run.rglob("*.json")}
            with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(out)]), contextlib.redirect_stdout(io.StringIO()):
                REPORTER.main()
            report = json.loads((out / "report.json").read_text())
            aggregate = report["runs"][0]["aggregate"]
            self.assertEqual(aggregate["valid_complete"], 1)
            self.assertEqual(aggregate["invalid"], 1)
            self.assertEqual(aggregate["error"], 1)
            self.assertEqual(aggregate["missing"], 1)
            self.assertEqual(aggregate["observed_successes_over_requested"], 0.25)
            self.assertEqual(aggregate["statistics_complete_only"]["sr"]["mean"], 1)
            self.assertEqual(aggregate["statistics_observed_resources"]["conflicts"]["sum"], 3)
            self.assertIsNone(aggregate["full_batch_wall_seconds_verified"])
            self.assertEqual(report["runs"][1]["aggregate"]["full_batch_wall_seconds_verified"], 40)
            paired = report["comparisons"][0]
            self.assertEqual(paired["paired_valid"], 1)
            self.assertEqual(paired["rows"][0]["delta_sr"], -1)
            self.assertEqual(paired["rows"][0]["delta_episode_seconds"], -5)
            self.assertIsNone(paired["rows"][1]["delta_sr"])
            self.assertTrue(any(change["field"] == "workers" for change in paired["differences"]))
            self.assertTrue((out / "per_episode.csv").exists())
            self.assertTrue((out / "summary.csv").exists())
            self.assertIn("墙钟/N", (out / "comparison.md").read_text())
            self.assertEqual(original, {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in original})

    def test_different_manifests_are_rejected_before_writing_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); a = root / "a"; b = root / "b"; out = root / "out"
            fixture(a); fixture(b)
            config = json.loads((b / "config.json").read_text())
            config["manifest"]["split"] = "val_unseen"
            write(b / "config.json", config)
            with patch("sys.argv", [str(SCRIPT), str(a), str(b), "--output", str(out)]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    REPORTER.main()
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
