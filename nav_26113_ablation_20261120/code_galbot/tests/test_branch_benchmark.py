"""The benchmark executes without simulator access and keeps inputs identical."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_branches.py"
SPEC = importlib.util.spec_from_file_location("branch_benchmark", SCRIPT)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


class Provider:
    def __init__(self, **kwargs):
        self.calls = []

    def json(self, system, data, stage, max_tokens):
        self.calls.append({"stage": stage, "seconds": 0.001,
                           "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}})
        if stage == "decompose":
            return {"waypoint_tasks": ["Walk"], "region_tasks": ["Enter room"], "stop_condition": "Near chair"}
        return {"action": "wp0" if stage == "waypoint" else "front", "evidence": "Visible room"}


class BenchmarkTest(unittest.TestCase):
    def test_fake_provider_replay_preserves_prompt_hashes_and_excludes_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "episodes" / "dev" / "trace.json"
            trace.parent.mkdir(parents=True)
            (root / "config.json").write_text(json.dumps({"manifest": {"split": "val_seen", "episode_ids": ["dev"]}}))
            trace.write_text(json.dumps([{
                "memory": {"regions": "Start", "waypoints": "No movement"},
                "progress": {"waypoint_index": 0, "region_index": 0},
                "odometry": {"navigation_distance_m": 1.5, "physical_distance_m": 3.5,
                             "heading_from_start_degrees": 45.0},
                "evidence": {"views": [], "regions": {}, "doors": []},
                "candidates": [{"id": "wp0", "bearing": 0.0, "distance": 1.0}],
            }]))
            output = root / "benchmark.json"
            argv = [str(SCRIPT), "--trace", str(trace), "--instruction", "Walk near the chair",
                    "--output", str(output), "--repeats", "3", "--warmup", "1"]
            with patch.object(BENCHMARK, "ArkClient", Provider), patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                BENCHMARK.main()
            result = json.loads(output.read_text())
            self.assertTrue(result["complete"])
            self.assertEqual(result["frozen_input"]["odometry"]["physical_distance_m"], 3.5)
            self.assertEqual(result["odometry_source"], "saved_trace_odometry")
            self.assertEqual(len(result["trials"]), 8)
            self.assertEqual(result["summary"]["serial"]["runs"], 3)
            self.assertEqual(result["summary"]["parallel"]["runs"], 3)
            self.assertTrue(all(p["identical_prompts"] and p["waypoint_agreement"] and p["region_agreement"]
                                for p in result["summary"]["paired_checks"]))
            self.assertEqual(result["trials"][0]["token_usage"]["total_tokens"], 30)

    def test_missing_noninitial_odometry_is_not_fabricated(self):
        value, source = BENCHMARK.frozen_odometry({}, 0)
        self.assertEqual(value["physical_distance_m"], 0)
        self.assertEqual(source, "legacy_initial_zero")
        with self.assertRaises(ValueError):
            BENCHMARK.frozen_odometry({}, 1)


if __name__ == "__main__":
    unittest.main()
