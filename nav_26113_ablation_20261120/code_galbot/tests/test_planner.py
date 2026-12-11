"""Action-contract tests using a fake provider; no dataset or network access."""
import copy
import json
import math
import threading
import unittest

from spatialvln.planner import Planner, align_probe_doors, consistent, region_of


EVIDENCE = {
    "views": [{"view_index": i, "description": "Visible scene", "tags": []}
              for i in range(12)],
    "regions": {r: {"description": "Visible region"}
                for r in ("front", "left", "back", "right")},
    "doors": [],
}
CANDIDATES = [{"id": "wp0", "bearing": 0.0, "distance": 1.0, "view_index": 0}]


class ProbeAlignmentTest(unittest.TestCase):
    def test_rotation_and_translation_use_measured_positive_left_frame(self):
        # Two metres forward from a probe rotated left 90 degrees and located
        # one metre forward/left of the original pose is (forward=1,left=3).
        doors = [{"bearing": 0.0, "distance": 2.0, "view_index": 0,
                  "state": "open", "geometry_verified": True, "box": [0, 0, 1, 1]}]
        before = copy.deepcopy(doors)
        aligned = align_probe_doors(doors, {"forward_m": 1, "left_m": 1,
                                          "heading_change_degrees": 90})
        self.assertAlmostEqual(aligned[0]["bearing"], math.atan2(3, 1))
        self.assertAlmostEqual(aligned[0]["distance"], math.sqrt(10))
        self.assertEqual(aligned[0]["frame"], "original_frame")
        self.assertEqual(aligned[0]["probe_state"], "open")
        self.assertEqual(aligned[0]["original_path_traversability"], "unverified")
        self.assertNotIn("box", aligned[0])
        self.assertNotIn("view_index", aligned[0])
        self.assertEqual(doors, before)

    def test_right_rotation_wraparound_and_missing_geometry(self):
        aligned = align_probe_doors([{"bearing": math.pi, "distance": 2}],
                                   {"forward_m": 0, "left_m": -1,
                                    "heading_change_degrees": -270})
        self.assertAlmostEqual(aligned[0]["bearing"], -math.pi/2)
        self.assertAlmostEqual(aligned[0]["distance"], 3)
        self.assertEqual(align_probe_doors([{"bearing": 1, "distance": 2}]), [])
        self.assertEqual(align_probe_doors([
            {"bearing": 0, "distance": None}, {"bearing": float("nan"), "distance": 2},
            {"bearing": 0, "distance": -1}, {"bearing": 0, "distance": 1}],
            {"forward_m": -1, "left_m": 0, "heading_change_degrees": 0}), [])
        with self.assertRaises(ValueError):
            align_probe_doors([], {"forward_m": 0, "left_m": 0,
                                   "heading_change_degrees": float("inf")})


class FakeClient:
    def __init__(self, waypoint="wp0", region="front", responses=None, branch_barrier=None):
        self.waypoint, self.region = waypoint, region
        self.responses = copy.deepcopy(responses or {})
        self.calls = []
        self.lock = threading.Lock()
        self.branch_barrier = branch_barrier

    def json(self, system, data, stage, max_tokens):
        with self.lock:
            self.calls.append({"stage": stage, "data": copy.deepcopy(data)})
            queued = self.responses.get(stage)
            response = queued.pop(0) if queued else None
        if self.branch_barrier and stage in ("waypoint", "region"):
            # Both requests must actually overlap; no unreliable speed threshold.
            self.branch_barrier.wait(timeout=3)
        if response is not None:
            return response
        if stage == "decompose":
            return {"waypoint_tasks": ["Walk to the chair"],
                    "region_tasks": ["Enter the room"],
                    "stop_condition": "Stop beside the chair"}
        if stage in ("waypoint", "waypoint_rethink"):
            return {"action": self.waypoint, "evidence": "Observed chair", "confidence": 0.8}
        if stage == "region":
            return {"action": self.region, "evidence": "Observed room", "confidence": 0.8}
        if stage == "explore":
            return {"region": "front", "evidence": "Need more observation"}
        if stage == "progress":
            return {"active_tasks": {
                "waypoint": {"id": "W0", "task_text": data["task_catalog"]["waypoint"]["W0"]},
                "region": {"id": "R0", "task_text": data["task_catalog"]["region"]["R0"]}},
                "progress_evidence": {
                    "waypoint": {"completion_evidence": "", "missing_cue": ""},
                    "region": {"completion_evidence": "", "missing_cue": ""}}}
        if stage in ("filter", "memory"):
            return {}
        raise AssertionError("Unexpected provider stage: " + stage)


class ConflictTest(unittest.TestCase):
    def make_planner(self, client, parallel=False):
        planner = Planner(client, "Walk to the chair and stop.", parallel=parallel)
        self.addCleanup(planner.close)
        return planner

    def test_both_stop_agree_and_single_stop_disagrees(self):
        for waypoint, region, conflict in (("stop", "stop", False),
                                           ("wp0", "stop", True),
                                           ("stop", "front", True),
                                           ("wp0", "front", False),
                                           ("wp0", "back", True)):
            planner = self.make_planner(FakeClient(waypoint=waypoint, region=region))
            with self.subTest(waypoint=waypoint, region=region):
                self.assertEqual(planner.decide(EVIDENCE, CANDIDATES)["conflict"], conflict)

    def test_angular_tolerance_includes_boundary_and_wraparound(self):
        for degrees in (0, 45, 59.9, 60, -60, 360, 300):
            with self.subTest(degrees=degrees):
                self.assertTrue(consistent({"bearing": math.radians(degrees)}, "front"))
        self.assertFalse(consistent({"bearing": math.radians(60.1)}, "front"))
        self.assertTrue(consistent({"bearing": math.radians(-179)}, "back"))
        self.assertEqual(region_of(math.radians(90)), "left")
        self.assertEqual(region_of(math.radians(-90)), "right")

    def test_branches_execute_concurrently(self):
        client = FakeClient(branch_barrier=threading.Barrier(2))
        planner = self.make_planner(client, parallel=True)
        self.assertFalse(planner.decide(EVIDENCE, CANDIDATES)["conflict"])

    def test_invalid_waypoint_is_retried_with_valid_set_and_rejected(self):
        client = FakeClient(responses={"waypoint": [{"action": "wp99"}, {"action": "wp0"}]})
        planner = self.make_planner(client)
        self.assertEqual(planner.waypoint(EVIDENCE, CANDIDATES)["action"], "wp0")
        second = [c for c in client.calls if c["stage"] == "waypoint"][1]["data"]
        self.assertEqual(second["valid_actions"], ["wp0", "stop"])
        self.assertIn("format_error", second)
        planner = self.make_planner(FakeClient(waypoint="wp99"))
        with self.assertRaises(ValueError):
            planner.waypoint(EVIDENCE, CANDIDATES)

    def test_invalid_region_cannot_become_stop(self):
        planner = self.make_planner(FakeClient(region="unknown"))
        with self.assertRaises(ValueError):
            planner.region(EVIDENCE)

    def test_malformed_filter_fields_preserve_observed_evidence(self):
        client = FakeClient(responses={"filter": [{
            "views": [{"view_index": [0], "description": "invalid index"},
                      {"view_index": 1, "description": "", "tags": ["chair", {"bad": "tag"}]}],
        }], "memory": [{"memory": None, "current_region": None}],
            "progress": [{"progress": {"waypoint_index": True}}]*2})
        planner = self.make_planner(client)
        result = planner.prepare(EVIDENCE, {})
        self.assertEqual(len(result["views"]), 12)
        self.assertEqual(result["views"][0], EVIDENCE["views"][0])
        self.assertEqual(result["views"][1]["description"], "Visible scene")
        self.assertEqual(result["views"][1]["tags"], [])
        self.assertEqual(planner.progress["waypoint_index"], 0)
        self.assertEqual(result["current_region"], "unknown")

    def test_completion_requires_two_consecutive_grounded_confirmations(self):
        done = {"active_tasks": {
                    "waypoint": {"id": "W_DONE", "task_text": "ALL TASKS COMPLETE"},
                    "region": {"id": "R_DONE", "task_text": "ALL TASKS COMPLETE"}},
                "progress_evidence": {
                    "waypoint": {"completion_evidence": "At the chair.", "missing_cue": ""},
                    "region": {"completion_evidence": "Inside the room.", "missing_cue": ""}}}
        client = FakeClient(responses={"progress": [done, done]})
        planner = self.make_planner(client)
        planner.prepare(EVIDENCE, {})
        self.assertFalse(planner._base()["completion_confirmed"])
        planner.prepare(EVIDENCE, {})
        base = planner._base()
        self.assertTrue(base["completion_confirmed"])
        self.assertEqual(base["completion_confirmation_steps"], 2)
        planner.waypoint(EVIDENCE, CANDIDATES)
        request = [call for call in client.calls if call["stage"] == "waypoint"][-1]
        self.assertTrue(request["data"]["completion_confirmed"])
        self.assertEqual(request["data"]["stop_condition"], "Stop beside the chair")

    def test_bad_instruction_decomposition_is_not_used_as_navigation_plan(self):
        client = FakeClient(responses={"decompose": [{"waypoint_tasks": "go forward"}]*2})
        with self.assertRaises(ValueError):
            Planner(client, "Walk to the chair.")

    def test_rethink_keeps_original_candidates_and_probe_pose_context(self):
        client = FakeClient()
        planner = self.make_planner(client)
        extra = {"context": "Observation from probe pose; returned to original pose",
                 "target": {"id": "probe", "distance": 1.0}}
        planner.waypoint(EVIDENCE, CANDIDATES, extra=extra)
        call = next(c for c in client.calls if c["stage"] == "waypoint_rethink")
        self.assertEqual(call["data"]["valid_actions"], ["wp0", "stop"])
        self.assertEqual(call["data"]["candidates"], CANDIDATES)
        self.assertEqual(call["data"]["probe_evidence"], extra)

    def test_ram_filter_retains_source_labels_and_cannot_add_caption_objects(self):
        evidence = copy.deepcopy(EVIDENCE)
        evidence["views"][0]["tags"] = ["Chair", "table", "doorway"]
        evidence["views"][0]["description"] = "Chair near a doorway"
        evidence["views"][1]["tags"] = ["door"]
        evidence["doors"] = [{"view_index": 0, "geometry_verified": True},
                             {"view_index": 1, "geometry_verified": True}]
        client = FakeClient(responses={"filter": [{"views": [
            {"view_index": 0, "tags": ["chair", "table", "invented lamp"],
             "description": "A chair near a doorway"},
            {"view_index": 1, "tags": ["door"], "description": "Doorway"},
        ]}]})
        planner = self.make_planner(client)
        filtered = planner.prepare(evidence, {})
        self.assertEqual(filtered["views"][0]["tags"], ["Chair", "table"])
        # A caption mentioning a doorway cannot revive a rejected RAM door label.
        self.assertEqual(filtered["doors"], [{"view_index": 1, "geometry_verified": True}])
        self.assertEqual(evidence["views"][0]["tags"], ["Chair", "table", "doorway"])

    def test_partial_collision_motion_and_probe_distance_have_distinct_odometry(self):
        client = FakeClient(responses={"memory": [{"memory": {
            "waypoints": "No movement yet", "regions": "Starting pose"}}]})
        planner = self.make_planner(client)
        planner.remember_action(CANDIDATES[0], {"actual_distance": 0.567, "collision": True})
        self.assertEqual(planner.odometry["navigation_distance_m"], 0.567)
        # Physical travel includes a completed out-and-back probe, while route
        # navigation distance increases only through remember_action().
        planner.prepare(EVIDENCE, {"physical_distance_m": 2.567, "heading_from_start_degrees": 15})
        planner.decide(EVIDENCE, CANDIDATES)
        for stage in ("memory", "progress", "waypoint", "region"):
            call = next(c for c in client.calls if c["stage"] == stage)
            self.assertEqual(call["data"]["authoritative_odometry"], {
                "navigation_distance_m": 0.567, "physical_distance_m": 2.567,
                "heading_from_start_degrees": 15})

    def test_probe_fusion_preserves_progress_frame_and_restricts_policy_evidence(self):
        client = FakeClient(responses={"filter": [{}],
                                      "probe_fusion": [{"memory": None, "progress": {"waypoint_index": 99},
                                                        "probe_summary": "Observed an adjacent room"}]})
        planner = self.make_planner(client)
        evidence = copy.deepcopy(EVIDENCE)
        # Synthetic sentinels verify the API boundary without reading real GT.
        evidence["goals"] = "FORBIDDEN_GOAL_METADATA"
        evidence["reference_path"] = "FORBIDDEN_REFERENCE_METADATA"
        evidence["service_queue_seconds"] = 100
        filtered = planner.prepare(evidence, {})
        planner.decide(filtered, CANDIDATES)
        expected_progress = copy.deepcopy(planner.progress)
        expected_memory = copy.deepcopy(planner.memory)
        planner.odometry["physical_distance_m"] = 2.0  # runner updates after physical return
        probe = {"id": "probe", "bearing": math.pi / 2, "distance": 1.0}
        fused = planner.fuse_probe(filtered, evidence, probe, {"actual_distance": 1.0},
                                   {"returned": True, "path_length": 1.0})
        self.assertEqual(planner.progress, expected_progress)
        self.assertEqual(planner.memory, expected_memory)
        self.assertEqual(planner.odometry["navigation_distance_m"], 0)
        self.assertEqual(planner.odometry["physical_distance_m"], 2)
        planner.waypoint(filtered, CANDIDATES, extra=fused)
        serialized = json.dumps(client.calls)
        self.assertNotIn("FORBIDDEN_GOAL_METADATA", serialized)
        self.assertNotIn("FORBIDDEN_REFERENCE_METADATA", serialized)
        self.assertNotIn("service_queue_seconds", serialized)
        call = next(c for c in client.calls if c["stage"] == "waypoint_rethink")
        self.assertEqual(call["data"]["valid_actions"], ["wp0", "stop"])
        self.assertEqual(call["data"]["authoritative_odometry"]["physical_distance_m"], 2)

    def test_fusion_and_rethink_receive_only_aligned_probe_door_geometry(self):
        client = FakeClient(responses={"probe_fusion": [{"probe_summary": "Observed a door panel"}]})
        planner = self.make_planner(client)
        probe_evidence = copy.deepcopy(EVIDENCE)
        probe_evidence["views"][0].update({"bearing": 0.123456789,
                                           "tags": ["door"],
                                           "description": "Door on the right of this image"})
        probe_evidence["regions"]["front"]["bearing"] = 0.987654321
        probe_evidence["doors"] = [{"view_index": 0, "bearing": 0., "distance": 2.,
                                    "state": "open", "box": "RAW_PROBE_IMAGE_BOX"}]
        pose_delta = {"forward_m": 1., "left_m": 1., "heading_change_degrees": 90.}
        fused = planner.fuse_probe(EVIDENCE, probe_evidence,
                                   {"id": "probe", "bearing": .7, "distance": 2.},
                                   {"actual_distance": 1.5}, {"returned": True},
                                   pose_delta=pose_delta)
        planner.waypoint(EVIDENCE, CANDIDATES, extra=fused)
        fusion = next(c["data"] for c in client.calls if c["stage"] == "probe_fusion")
        rethink = next(c["data"] for c in client.calls if c["stage"] == "waypoint_rethink")
        self.assertEqual(fusion["probe_doors_in_original_frame"], fused["probe_doors"])
        self.assertAlmostEqual(fused["probe_doors"][0]["bearing"], math.atan2(3, 1))
        self.assertAlmostEqual(fused["probe_doors"][0]["distance"], math.sqrt(10))
        self.assertEqual(fusion["measured_probe_pose_delta"], pose_delta)
        self.assertNotIn("probe_pose_evidence", fusion)
        semantic = fusion["probe_pose_semantic_evidence"]
        self.assertEqual(semantic["frame"], "probe_pose")
        self.assertEqual(semantic["views"][0]["description"], "Door on the right of this image")
        self.assertNotIn("bearing", semantic["views"][0])
        self.assertNotIn("bearing", semantic["regions"][0])
        self.assertEqual(rethink["candidates"], CANDIDATES)
        serialized = json.dumps([fusion, rethink])
        for forbidden in ("0.123456789", "0.987654321", "RAW_PROBE_IMAGE_BOX"):
            self.assertNotIn(forbidden, serialized)


if __name__ == "__main__":
    unittest.main()
