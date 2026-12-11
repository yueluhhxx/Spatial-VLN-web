"""CPU-only contracts for step clocks, physical counters and API context."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from spatialvln import runner
from test_runner_budget import (EpisodeSim, FakePerception, FakePlanner,
                                FakePredictor, RecordedController)


class StepTelemetryTests(unittest.TestCase):
    def run_episode(self, mode="normal", max_steps=1):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        clock, contexts, policy_inputs = [0.], [], []

        class Perception(FakePerception):
            fail_at = None

            def observe(self, *args):
                clock[0] += 2.
                return super().observe(*args)

        class Predictor(FakePredictor):
            def predict(self, *args):
                clock[0] += 3.
                return super().predict(*args)

        class Planner(FakePlanner):
            def prepare(self, raw, motion, prefiltered=None):
                policy_inputs.append(copy.deepcopy((raw, motion)))
                clock[0] += 5.
                return super().prepare(raw, motion, prefiltered=prefiltered)

            def decide(self, evidence, candidates):
                policy_inputs.append(copy.deepcopy((evidence, candidates)))
                clock[0] += 7.
                return {"conflict": mode == "failed_return",
                        "waypoint": {"action": "stop" if mode == "stop" else "go"}}

            def exploration_region(self, *args):
                clock[0] += 11.
                return super().exploration_region(*args)

        class MotionController(RecordedController):
            def execute(self, *args, **kwargs):
                result = super().execute(*args, **kwargs)
                clock[0] += 19.
                self.sim.collision_count += 1
                return result

            def return_probe(self, *args):
                result = super().return_probe(*args)
                clock[0] += 23.
                result["returned"] = False
                return result

        client = types.SimpleNamespace(calls=[], set_context=lambda **kwargs: contexts.append(kwargs))
        config = dict(output=str(root), gpu=0, perception_port=1, model="fixture", key_file=None,
                      scene_root=str(root), seed=0, max_actions=200, max_steps=max_steps,
                      controller="depth_steer", parallel_branches=False, exploration=True,
                      max_probe_actions=150, max_stalled_steps=8)
        episode = dict(episode_id="synthetic", scene_id="mp3d/fixture.glb",
                       start_position=[1., 0., -2.], start_rotation=[0., 0., 0., 1.],
                       instruction={"instruction_text": "Synthetic instruction"})
        evaluation_calls = []

        def evaluate(sim, episode, stopped, reference, diagnostics_path=None):
            evaluation_calls.append(diagnostics_path)
            return {"stop_called": stopped, "primitive_actions": len(sim.actions)+int(stopped)}

        modules = {
            "torch": types.SimpleNamespace(set_num_threads=lambda unused: None),
            "spatialvln.simulator": types.SimpleNamespace(Simulation=EpisodeSim),
            "spatialvln.waypoints": types.SimpleNamespace(WaypointPredictor=Predictor),
            "spatialvln.perception_service": types.SimpleNamespace(RemotePerception=Perception),
            "spatialvln.evaluation": types.SimpleNamespace(evaluate=evaluate),
        }
        with patch.dict("sys.modules", modules), patch.object(runner, "_PREDICTOR", Predictor()), \
                patch.object(runner, "ArkClient", return_value=client), \
                patch.object(runner, "Planner", Planner), patch.object(runner, "Controller", MotionController), \
                patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]), \
                contextlib.redirect_stdout(io.StringIO()):
            result = runner.run_episode((config, episode, None))
        trace = json.loads((root/"episodes/synthetic/trace.json").read_text())
        self.assertEqual(evaluation_calls, [root/"episodes/synthetic/evaluation_diagnostics.json"])
        return result, trace, contexts, policy_inputs

    def test_stage_difference_excludes_overlapping_queue_and_does_not_mutate_inputs(self):
        before = {name: float(i) for i, name in enumerate(runner.STEP_STAGE_NAMES)}
        after = {name: before[name]+i+1 for i, name in enumerate(runner.STEP_STAGE_NAMES)}
        before["perception_queue"], after["perception_queue"] = 5., 999.
        original_before, original_after = copy.deepcopy(before), copy.deepcopy(after)
        row = {"seconds": 15.}
        runner.finish_step_telemetry(row, before, after, 7, 2)
        self.assertEqual(row["stage_seconds"], dict(zip(runner.STEP_STAGE_NAMES, [1., 2., 3., 4., 5.])))
        self.assertEqual(row["seconds"], 15.)
        self.assertEqual(row["action_index_end"], 7)
        self.assertEqual(row["collision_count_end"], 2)
        self.assertEqual((before, after), (original_before, original_after))

    def test_normal_steps_reset_stage_differences_and_capture_only_real_counters(self):
        result, trace, contexts, policy_inputs = self.run_episode(max_steps=2)
        expected = dict(perception=2., waypoints=3., reasoning=12., execution=19., probe=0.)
        self.assertEqual(contexts, [{"step_index": 0}, {"step_index": 1}])
        for index, row in enumerate(trace):
            self.assertEqual(row["stage_seconds"], expected)
            self.assertEqual(row["seconds"], 36.)
            self.assertEqual(row["collision_count_start"], index)
            self.assertEqual(row["collision_count_end"], index+1)
            self.assertGreater(row["action_index_end"], row["action_index_start"])
            self.assertEqual(row["heading_unit"], "radians")
        self.assertEqual(trace[0]["position"], [1., 0., -2.])
        self.assertEqual(trace[0]["action_index_start"], 0)
        self.assertEqual(trace[1]["action_index_start"], trace[0]["action_index_end"])
        self.assertEqual(result["api_usage_scope"], runner.API_USAGE_SCOPE)
        # No trace-only diagnostic is passed into prepare/decide.
        serialized = json.dumps(policy_inputs)
        for key in ("stage_seconds", "action_index_start", "collision_count_start", "heading_unit"):
            self.assertNotIn(key, serialized)

    def test_stop_keeps_zero_physical_actions_and_full_reasoning_time(self):
        result, trace, contexts, _ = self.run_episode(mode="stop")
        row = trace[0]
        self.assertEqual(row["executed_action"], "stop")
        self.assertEqual(row["seconds"], 17.)
        self.assertEqual(row["stage_seconds"], dict(perception=2., waypoints=3., reasoning=12., execution=0., probe=0.))
        self.assertEqual((row["action_index_start"], row["action_index_end"]), (0, 0))
        self.assertEqual((row["collision_count_start"], row["collision_count_end"]), (0, 0))
        self.assertTrue(result["metrics"]["stop_called"])
        self.assertEqual(contexts, [{"step_index": 0}])

    def test_failed_return_counts_probe_once_and_preserves_actual_actions(self):
        result, trace, _, _ = self.run_episode(mode="failed_return")
        row = trace[0]
        self.assertTrue(row["probe_return_failed"])
        expected = dict(perception=2., waypoints=3., reasoning=12., execution=0., probe=55.)
        self.assertEqual(row["stage_seconds"], expected)
        self.assertEqual(row["seconds"], sum(expected.values()))
        self.assertEqual(row["action_index_end"], result["exploration_primitive_actions"])
        self.assertEqual(row["collision_count_end"], 1)
        self.assertEqual(result["timing"]["probe"], 55.)
        self.assertNotIn("executed_action", row)


if __name__ == "__main__":
    unittest.main()
