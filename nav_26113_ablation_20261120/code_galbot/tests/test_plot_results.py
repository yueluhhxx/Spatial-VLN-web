"""Plot calculations use synthetic results only, without navigation data."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_results.py"
SPEC = importlib.util.spec_from_file_location("plot_results", SCRIPT)
PLOTTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLOTTER)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(run):
    ids = ["success", "fail", "error", "running", "absent", "invalid_timing", "bad_result"]
    write(run / "config.json", {"manifest": {"episode_ids": ids, "split": "synthetic",
                                              "dataset_sha256": "synthetic_only"},
                                "dataset": "/must/not/open/dataset", "api_key": "SYNTHETIC_SECRET"})
    write(run / "summary.json", {"episode_ids": ids, "errors": [{"episode_id": "error"}],
                                 "wall_seconds_this_invocation": 42})
    for episode_id, elapsed, success, factor in (("success", 30, 1, 1), ("fail", 60, 0, 2),
                                               ("invalid_timing", 5, 0, 1)):
        timing = {phase: value*factor for phase, value in
                  {"perception": 10, "reasoning": 5, "probe": 4, "execution": 2, "waypoints": 1}.items()}
        timing["perception_queue"] = 1000  # Nested diagnostic must never be added.
        write(run / "episodes" / episode_id / "result.json", {
            "episode_id": episode_id, "status": "complete", "episode_seconds": elapsed,
            "metrics": {"success": success, "stop_called": bool(success)}, "timing": timing,
        })
    (run / "episodes" / "running").mkdir(parents=True)
    (run / "episodes" / "running" / "trace.json").write_text("DO NOT READ POLICY TRACE")
    (run / "episodes" / "bad_result").mkdir(parents=True)
    (run / "episodes" / "bad_result" / "result.json").write_text("invalid JSON")


class PlotResultsTest(unittest.TestCase):
    def test_manifest_statuses_nonoverlap_denominator_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); run = root / "synthetic_run"; output = root / "figures"
            fixture(run)
            original = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in run.rglob("*.json")}
            with patch("sys.argv", [str(SCRIPT), str(run), "--output", str(output)]), contextlib.redirect_stdout(io.StringIO()):
                PLOTTER.main()
            report = json.loads((output / "plot_metadata.json").read_text())
            self.assertEqual([r["episode_id"] for r in report["rows"]],
                             ["success", "fail", "error", "running", "absent", "invalid_timing", "bad_result"])
            self.assertEqual(report["status_counts"], {"complete_success": 1, "complete_failure": 2,
                                                     "error": 1, "incomplete": 1, "not_run": 1, "invalid": 1})
            self.assertEqual(report["stage_mean_denominator"], 2)
            self.assertEqual(report["mean_stage_seconds"], {"perception": 15., "reasoning": 7.5,
                                                          "probe": 6., "execution": 3., "waypoints": 1.5, "other": 12.})
            self.assertEqual(sum(report["mean_stage_seconds"].values()), 45)
            self.assertIsNone(report["rows"][2]["episode_seconds"])
            self.assertIn("invalid_timing", report["stage_excluded_episode_ids"])
            self.assertEqual(report["rows"][5]["phase_exclusion_reason"], "stage_sum_exceeds_episode_seconds")
            self.assertNotIn("SYNTHETIC_SECRET", json.dumps(report))
            self.assertTrue(all(Path(source["path"]).name in ("config.json", "summary.json", "result.json")
                                for source in report["sources"]))
            for basename in ("episode_latency", "mean_stage_times"):
                self.assertTrue((output / (basename + ".png")).read_bytes().startswith(b"\x89PNG"))
                self.assertTrue((output / (basename + ".pdf")).read_bytes().startswith(b"%PDF"))
            self.assertEqual(original, {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in original})

    def test_empty_or_partial_timings_are_not_fabricated_and_source_output_rejected(self):
        self.assertEqual(PLOTTER.phase_breakdown({"episode_seconds": 10, "timing": {}}),
                         (None, "missing_or_invalid_stage_perception"))
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            write(run / "config.json", {"manifest": {"episode_ids": ["a", "b"]}})
            report = PLOTTER.load_run(run)
            self.assertIsNone(report["mean_stage_seconds"])
            self.assertEqual(report["stage_mean_denominator"], 0)
            self.assertEqual(report["status_counts"]["not_run"], 2)
            with patch("sys.argv", [str(SCRIPT), str(run), "--output", str(run / "plots")]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    PLOTTER.main()
            self.assertFalse((run / "plots").exists())


if __name__ == "__main__":
    unittest.main()
