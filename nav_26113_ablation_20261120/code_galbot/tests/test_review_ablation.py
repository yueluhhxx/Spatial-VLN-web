"""CPU checks for the frozen reviewer-ablation configuration and PSP masking."""
import unittest

from spatialvln.planner import Planner
from spatialvln.runner import ABLATION_ARMS, arm_settings


class FakeClient:
    audit_path = None

    def __init__(self):
        self.inputs = {}

    def json(self, prompt, data, stage, budget):
        self.inputs[stage] = data
        if stage == "decompose":
            return {"waypoint_tasks": ["Walk toward the goal"],
                    "region_tasks": ["Move through the hallway"],
                    "stop_condition": "Stand at the goal"}
        if stage == "memory":
            return {"memory": {"regions": "In a hallway", "waypoints": "Goal ahead"},
                    "current_region": "hallway"}
        if stage == "progress":
            return {"active_tasks": {
                branch: {"id": prefix + "0", "task_text": data["task_catalog"][branch][prefix + "0"]}
                for branch, prefix in (("waypoint", "W"), ("region", "R"))},
                "progress_evidence": {
                    branch: {"completion_evidence": "", "missing_cue": "goal not reached"}
                    for branch in ("waypoint", "region")}}
        raise AssertionError("Unexpected API stage: " + stage)


class ReviewAblationTests(unittest.TestCase):
    def test_arm_matrix_has_exact_400_plus_210_design(self):
        self.assertEqual(len(ABLATION_ARMS), 11)
        self.assertEqual([arm_settings(name)["trigger"] for name in ("M0", "M1", "M2", "M3")],
                         ["off", "off", "conflict", "conflict"])
        self.assertEqual(arm_settings("E4")["return_mode"], "continue")
        self.assertEqual(arm_settings("S1")["semantic_filter"], False)
        self.assertEqual(arm_settings("S2")["door_evidence"], False)
        self.assertEqual(arm_settings("S3")["region_memory"], False)

    def test_raw_psp_ablation_masks_doors_and_region_history(self):
        client = FakeClient()
        planner = Planner(client, "Walk to the goal", semantic_filter=False,
                          door_evidence=False, region_memory=False)
        evidence = {"views": [
                        {"view_index": index, "tags": ["door"] if index == 0 else [],
                         "description": "A door ahead" if index == 0 else "Open room"}
                        for index in range(12)],
                    "regions": [{"region": "front", "description": "hallway"}],
                    "doors": [{"view_index": 0, "bearing": 0.0, "distance": 1.0}],
                    "occupancy": {}}
        try:
            prefiltered = planner._filter_observation(evidence)
            prepared = planner.prepare(evidence, {"actual_distance": 0,
                                                  "heading_change_degrees": 0},
                                       prefiltered=prefiltered)
            self.assertEqual(prepared["doors"], [])
            self.assertNotIn("filter", client.inputs)
            self.assertEqual(client.inputs["memory"]["region_memory"]["evidence"]["doors"], [])
            self.assertEqual(planner.memory["regions"],
                             "No persistent region-transition memory.")
            self.assertEqual(planner.memory["waypoints"], "Goal ahead")
        finally:
            planner.close()


if __name__ == "__main__":
    unittest.main()
