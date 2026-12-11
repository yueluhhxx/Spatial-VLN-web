"""Post-rollout metric and primitive-index contracts without Habitat/GPU."""
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from spatialvln.evaluation import evaluate


class EvaluationDiagnosticsTests(unittest.TestCase):
    def evaluate_distances(self, distances, stopped=False, diagnostics_path=None, disconnected=False,
                           actions_override=None):
        queries = []

        def find_path(path):
            queries.append(path.requested_start.copy())
            path.geodesic_distance = float(path.requested_start[0])
            return not disconnected

        positions = [[float(distance), 0., 0.] for distance in distances]
        actions = ["move_forward"]*(len(positions)-1) if actions_override is None else actions_override
        sim = types.SimpleNamespace(
            sim=types.SimpleNamespace(pathfinder=types.SimpleNamespace(find_path=find_path)),
            positions=positions, actions=actions, path_length=10.)
        episode = {"start_position": positions[0], "goals": [{"position": [0., 0., 0.]}]}
        with patch.dict("sys.modules", {"habitat_sim": types.SimpleNamespace(ShortestPath=types.SimpleNamespace)}):
            result = evaluate(sim, episode, stopped, diagnostics_path=diagnostics_path)
        return result, queries

    def test_endpoint_rule_is_inclusive_and_does_not_change_legacy_stop_rule(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                result, _ = self.evaluate_distances([6., 3.], stopped=stopped)
                self.assertEqual(result["success"], 0.)
                self.assertEqual(result["spl"], 0.)
                self.assertEqual(result["oracle_success"], 0.)
                self.assertEqual(result["endpoint_success_le3"], 1.)
                self.assertEqual(result["endpoint_spl_le3"], .6)
                self.assertEqual(result["primitive_actions"], 1+int(stopped))

    def test_inside_threshold_preserves_original_success_requires_stop(self):
        without_stop, _ = self.evaluate_distances([6., 2.], stopped=False)
        stopped, _ = self.evaluate_distances([6., 2.], stopped=True)
        self.assertEqual(without_stop["success"], 0.)
        self.assertEqual(stopped["success"], 1.)
        self.assertEqual(stopped["spl"], .6)
        self.assertEqual(without_stop["endpoint_success_le3"], stopped["endpoint_success_le3"])
        self.assertEqual(without_stop["endpoint_spl_le3"], stopped["endpoint_spl_le3"])

    def test_diagnostic_indices_preserve_every_primitive_pose_and_reuse_distances(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"episode/evaluation_diagnostics.json"
            result, queries = self.evaluate_distances([6., 3., 3., 1., 4.], diagnostics_path=path)
            diagnostics = json.loads(path.read_text())
            self.assertEqual(diagnostics["geodesic_distances_m"], [6., 3., 3., 1., 4.])
            self.assertEqual(diagnostics["first_le3_action_index"], 1)
            self.assertEqual(diagnostics["minimum_distance_m"], 1.)
            self.assertEqual(diagnostics["terminal_distance_m"], 4.)
            self.assertEqual(diagnostics["physical_primitive_actions"], 4)
            self.assertEqual(diagnostics["scope"], "post_rollout_evaluation_only")
            self.assertEqual(len(queries), 6, "Diagnostics must reuse distances, without more pathfinder calls")
            self.assertEqual(result["oracle_success"], 1.)
            self.assertEqual(result["endpoint_success_le3"], 0.)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_initial_pose_and_never_entered_threshold_are_distinct(self):
        for distances, first in (([3., 4.], 0), ([5., 4.], None)):
            with self.subTest(distances=distances), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)/"diagnostics.json"
                self.evaluate_distances(distances, diagnostics_path=path)
                self.assertEqual(json.loads(path.read_text())["first_le3_action_index"], first)

    def test_invalid_geometry_does_not_publish_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"diagnostics.json"
            with self.assertRaisesRegex(RuntimeError, "disconnected goal"):
                self.evaluate_distances([6., 3.], diagnostics_path=path, disconnected=True)
            self.assertFalse(path.exists())

    def test_index_mapping_rejects_missing_primitive_poses(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"diagnostics.json"
            with self.assertRaisesRegex(ValueError, "every primitive pose"):
                self.evaluate_distances([6., 3.], diagnostics_path=path, actions_override=[])
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
