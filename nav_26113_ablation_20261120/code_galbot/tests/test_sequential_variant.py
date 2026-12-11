"""Sequential PSP contracts using synthetic evidence and a fake API client."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from spatialvln.planner import Planner


INSTRUCTION = "Approach the table, enter the doorway, then stop beside the chair."
TASKS = {
    "waypoint_tasks": ["Approach the table", "Enter the doorway", "Stop beside the chair"],
    "region_tasks": ["Approach within this room", "Enter the next room", "Stop beside the chair"],
    "stop_condition": "Stop beside the chair",
}
EVIDENCE = {
    "views": [{"view_index": index, "description": "Observed room", "tags": []}
              for index in range(12)],
    "regions": {name: {"description": "Observed region"}
                for name in ("front", "left", "back", "right")},
    "doors": [],
    "occupancy": {"front_clearance_m": 1.5},
}
CANDIDATES = [{"id": "wp0", "bearing": 0., "distance": 1., "view_index": 0}]


def active_response(waypoint=0, region=0):
    """Build a synthetic valid progress reply from this fixture's exact task text."""
    return {"active_tasks": {
        "waypoint": {"id": "W"+str(waypoint), "task_text": TASKS["waypoint_tasks"][waypoint]},
        "region": {"id": "R"+str(region), "task_text": TASKS["region_tasks"][region]}},
        "progress_evidence": {
            "waypoint": {"completion_evidence": "", "missing_cue": ""},
            "region": {"completion_evidence": "", "missing_cue": ""}}}


class SequentialClient:
    """Snapshot requests, provide stage responses, and inspect state at each call."""

    def __init__(self, responses=None, before_stage=None):
        self.responses = copy.deepcopy(responses or {})
        self.before_stage = before_stage or {}
        self.calls = []

    def json(self, system, data, stage, max_tokens):
        self.calls.append({"stage": stage, "data": copy.deepcopy(data)})
        if stage in self.before_stage:
            self.before_stage[stage](data)
        queued = self.responses.get(stage)
        if queued:
            return copy.deepcopy(queued.pop(0))
        if stage == "decompose":
            return copy.deepcopy(TASKS)
        if stage == "filter":
            return {"views": copy.deepcopy(data["evidence"]["views"])}
        if stage == "memory":
            return {"memory": {"regions": "Observed the room after moving.",
                               "waypoints": "Table remains ahead after an approach."},
                    "current_region": "room"}
        if stage == "progress":
            return active_response()
        if stage in ("waypoint", "waypoint_rethink"):
            return {"action": "wp0", "evidence": "Observed table", "confidence": .8}
        if stage == "region":
            return {"action": "front", "evidence": "Observed room", "confidence": .8}
        if stage == "probe_fusion":
            return {"probe_summary": "An adjacent room was observed during the temporary probe.",
                    "confirmed_connections": [], "remaining_uncertainties": ["Passage unverified"]}
        raise AssertionError("Unexpected stage: " + stage)

    def data(self, stage):
        return next(call["data"] for call in self.calls if call["stage"] == stage)


class SequentialVariantTests(unittest.TestCase):
    def planner(self, client):
        planner = Planner(client, INSTRUCTION, parallel=False)
        self.addCleanup(planner.close)
        return planner

    def test_stage_order_and_exact_input_namespaces_exclude_benchmark_metadata(self):
        evidence = copy.deepcopy(EVIDENCE)
        evidence.update({"goals": "FORBIDDEN_GOAL", "reference_path": "FORBIDDEN_REFERENCE",
                         "episode_id": "FORBIDDEN_EPISODE", "service_queue_seconds": 99})
        before = copy.deepcopy(evidence)
        motion = {"actual_distance": .25, "physical_distance_m": 2.25,
                  "heading_from_start_degrees": 15., "primitive_actions": ["move_forward"]}
        client = SequentialClient()
        planner = self.planner(client)
        old_memory = copy.deepcopy(planner.memory)
        planner.remember_action(CANDIDATES[0], motion)
        filtered = planner.prepare(evidence, motion)
        planner.decide(filtered, CANDIDATES)

        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "memory", "progress", "waypoint", "region"])
        self.assertEqual(client.data("filter"), {"evidence": {
            "views": evidence["views"], "regions": evidence["regions"]}})
        memory = client.data("memory")
        self.assertEqual(set(memory), {"region_memory", "waypoint_memory", "authoritative_odometry",
                                      "executed_motion_since_last_observation", "recent_actions"})
        self.assertEqual(memory["region_memory"], {
            "previous_memory": old_memory["regions"],
            "evidence": {"regions": filtered["regions"], "doors": filtered["doors"]}})
        self.assertEqual(memory["waypoint_memory"], {
            "previous_memory": old_memory["waypoints"],
            "evidence": {"views": filtered["views"], "doors": filtered["doors"]}})
        progress = client.data("progress")
        self.assertEqual(set(progress), {"instruction", "subtasks", "previous_active_tasks",
                                        "task_catalog", "memory",
                                        "evidence", "authoritative_odometry",
                                        "executed_motion_since_last_observation", "recent_actions"})
        self.assertEqual(progress["instruction"], INSTRUCTION)
        self.assertEqual(progress["subtasks"], TASKS)
        self.assertEqual(set(progress["evidence"]), {"views", "regions", "doors", "occupancy"})
        expected_odometry = {"navigation_distance_m": .25, "physical_distance_m": 2.25,
                             "heading_from_start_degrees": 15.}
        for stage in ("memory", "progress", "waypoint", "region"):
            self.assertEqual(client.data(stage)["authoritative_odometry"], expected_odometry)
        self.assertEqual(memory["executed_motion_since_last_observation"]["primitive_action_count"], 1)
        self.assertEqual(planner.history[0]["motion"]["primitive_actions"], ["move_forward"])
        serialized = json.dumps(client.calls)
        for forbidden in ("FORBIDDEN_GOAL", "FORBIDDEN_REFERENCE", "FORBIDDEN_EPISODE",
                          "service_queue_seconds", "primitive_actions"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(evidence, before)

    def test_rejected_ram_door_is_gated_before_memory_and_progress(self):
        evidence = copy.deepcopy(EVIDENCE)
        evidence["views"][0].update({"tags": ["Chair", "doorway"],
                                      "description": "Chair near a doorway"})
        evidence["views"][1]["tags"] = ["Door"]
        evidence["doors"] = [
            {"view_index": 0, "appearance": "REJECTED_DOOR_GEOMETRY", "geometry_verified": True},
            {"view_index": 1, "appearance": "Retained door", "geometry_verified": True},
        ]
        original = copy.deepcopy(evidence)
        client = SequentialClient(responses={"filter": [{"views": [
            {"view_index": 0, "tags": ["chair", "invented lamp"],
             "description": "A chair near a doorway"},
            {"view_index": 1, "tags": ["door"], "description": "Door visible"},
        ]}]})
        planner = self.planner(client)
        filtered = planner.prepare(evidence, {})
        self.assertEqual(filtered["views"][0]["tags"], ["Chair"])
        self.assertEqual(filtered["views"][1]["tags"], ["Door"])
        self.assertEqual(filtered["doors"], [original["doors"][1]])
        for stage in ("memory", "progress"):
            self.assertNotIn("REJECTED_DOOR_GEOMETRY", json.dumps(client.data(stage)))
            self.assertNotIn("invented lamp", json.dumps(client.data(stage)))
            self.assertIn("Retained door", json.dumps(client.data(stage)))
        self.assertEqual(evidence, original)

    def test_stage_outputs_cannot_update_another_stages_state(self):
        accepted_memory = {"regions": "A connected room is observed.",
                           "waypoints": "Approach movement was observed."}
        client = SequentialClient(responses={
            "filter": [{"views": [], "memory": {"regions": "FILTER_MEMORY_POISON"},
                        "progress": {"waypoint_index": 3, "region_index": 3},
                        "current_region": "FILTER_REGION_POISON"}],
            "memory": [{"memory": accepted_memory, "current_region": "observed room",
                        "progress": {"waypoint_index": 3, "region_index": 3},
                        "views": [{"view_index": 0, "description": "MEMORY_VIEW_POISON"}]}],
            "progress": [dict(active_response(1, 1),
                              memory={"regions": "PROGRESS_MEMORY_POISON"},
                              current_region="PROGRESS_REGION_POISON")],
        })
        planner = self.planner(client)
        previous_memory = copy.deepcopy(planner.memory)
        previous_progress = copy.deepcopy(planner.progress)

        def before_memory(data):
            self.assertEqual(planner.memory, previous_memory)
            self.assertEqual(planner.progress, previous_progress)
            self.assertEqual(data["region_memory"]["previous_memory"], previous_memory["regions"])

        def before_progress(data):
            self.assertEqual(planner.memory, accepted_memory)
            self.assertEqual(planner.progress, previous_progress)
            self.assertEqual(data["memory"], accepted_memory)
            self.assertEqual(data["previous_active_tasks"], active_response()["active_tasks"])

        client.before_stage.update({"memory": before_memory, "progress": before_progress})
        filtered = planner.prepare(EVIDENCE, {})
        self.assertEqual(planner.memory, accepted_memory)
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 1})
        self.assertEqual(filtered["current_region"], "observed room")
        self.assertEqual(filtered["views"], EVIDENCE["views"])
        self.assertNotIn("POISON", json.dumps(client.calls))

    def test_progress_receives_latest_accepted_bounded_memory(self):
        latest = "Recent approach motion observed; the table is now beside the agent."
        oversized = "Older room observation. " * 100 + latest
        client = SequentialClient(responses={"memory": [{
            "memory": {"regions": oversized, "waypoints": oversized}, "current_region": "room"}]})
        planner = self.planner(client)
        old_memory = copy.deepcopy(planner.memory)
        planner.prepare(EVIDENCE, {})
        memory = client.data("progress")["memory"]
        self.assertEqual(memory, planner.memory)
        self.assertNotEqual(memory, old_memory)
        for stored in memory.values():
            self.assertNotEqual(stored, oversized)
            self.assertLessEqual(len(stored.split()), 100)
            self.assertLessEqual(len(stored), 1000)
            self.assertTrue(stored.endswith(latest))
        self.assertEqual(client.data("memory")["region_memory"]["previous_memory"], old_memory["regions"])

    def test_legacy_numeric_or_missing_progress_is_ignored_after_one_retry(self):
        cases = [{"waypoint_index": 2.0, "region_index": True},
                 {"waypoint_index": 99, "region_index": -1},
                 {"waypoint_index": "1.0"}, {},
                 {"waypoint_index": " 02 ", "region_index": 3}]
        for returned in cases:
            with self.subTest(returned=returned):
                client = SequentialClient(responses={"progress": [{"progress": returned}]*2})
                planner = self.planner(client)
                planner.progress = {"waypoint_index": 1, "region_index": 1}
                planner.prepare(EVIDENCE, {"actual_distance": 100.})
                self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 1})
                self.assertEqual(sum(call["stage"] == "progress" for call in client.calls), 2)
                fields = planner.progress_audit[-1]["fields"]
                self.assertEqual(fields["waypoint_index"]["status"], "invalid_preserved")
                self.assertEqual(fields["region_index"]["status"], "invalid_preserved")
                self.assertEqual(fields["waypoint_index"]["previous"], 1)
                self.assertEqual(fields["waypoint_index"]["used"], 1)

    def test_progress_evidence_is_audited_but_not_used_as_policy_memory(self):
        progress_evidence = {"waypoint": {"completion_evidence": "AUDIT_ONLY_COMPLETION", "missing_cue": ""},
                             "region": {"completion_evidence": "", "missing_cue": "Crossing not observed"}}
        client = SequentialClient(responses={"progress": [
            dict(active_response(1, 0), progress_evidence=progress_evidence)]})
        with tempfile.TemporaryDirectory() as directory:
            client.audit_path = Path(directory) / "api_requests.jsonl"
            planner = self.planner(client)
            filtered = planner.prepare(EVIDENCE, {})
            planner.decide(filtered, CANDIDATES)
            record = json.loads((Path(directory) / "progress_audit.jsonl").read_text())
        self.assertEqual(record["model_progress_evidence"], progress_evidence)
        self.assertEqual(record["fields"]["waypoint_index"]["raw_type"], "dict")
        self.assertEqual(record["fields"]["region_index"]["raw_type"], "dict")
        self.assertEqual(record["stored_memory"], planner.memory)
        for stage in ("waypoint", "region"):
            self.assertNotIn("AUDIT_ONLY_COMPLETION", json.dumps(client.data(stage)))

    def test_probe_filter_gates_doors_before_alignment_fusion_and_rethink(self):
        probe_evidence = copy.deepcopy(EVIDENCE)
        probe_evidence["views"][0].update({"tags": ["Chair", "doorway"],
                                            "description": "A chair beside a doorway",
                                            "bearing": .123456789})
        probe_evidence["views"][1]["tags"] = ["Door"]
        probe_evidence["doors"] = [
            {"view_index": 0, "bearing": -1., "distance": 3.,
             "appearance": "REJECTED_PROBE_DOOR_MARKER", "geometry_verified": True},
            {"view_index": 1, "bearing": 0., "distance": 2., "state": "open",
             "appearance": "Retained probe door", "geometry_verified": True,
             "box": "RAW_PROBE_BOX"},
        ]
        probe_evidence.update({"goals": "FORBIDDEN_PROBE_GOAL",
                               "reference_path": "FORBIDDEN_PROBE_REFERENCE"})
        raw_before = copy.deepcopy(probe_evidence)
        client = SequentialClient(responses={
            "filter": [{"views": copy.deepcopy(EVIDENCE["views"])}, {
                "views": [{"view_index": 0, "tags": ["chair", "INVENTED_PROBE_LAMP"],
                           "description": "Chair near a doorway"},
                          {"view_index": 1, "tags": ["door"], "description": "Door panel visible"}],
                "memory": {"regions": "PROBE_FILTER_MEMORY_POISON"},
                "progress": {"waypoint_index": 3, "region_index": 3},
            }],
            "progress": [active_response(1, 1)],
            "probe_fusion": [{"memory": {"regions": "A door was observed during the probe.",
                                          "waypoints": "Returned to the prior decision pose."},
                              "progress": {"waypoint_index": 3, "region_index": 3},
                              "probe_summary": "Observed a door panel; original passage unverified."}],
        })
        planner = self.planner(client)
        original = planner.prepare(EVIDENCE, {})
        original_before = copy.deepcopy(original)
        progress_before = copy.deepcopy(planner.progress)
        audit_before = copy.deepcopy(planner.progress_audit)
        memory_before = copy.deepcopy(planner.memory)
        history_before = copy.deepcopy(planner.history)
        odometry_before = copy.deepcopy(planner.odometry)

        def before_fusion(data):
            self.assertEqual(planner.memory, memory_before)
            self.assertEqual(planner.progress, progress_before)
            self.assertEqual(planner.progress_audit, audit_before)

        client.before_stage["probe_fusion"] = before_fusion
        target = {"id": "probe", "bearing": -1., "distance": 1.5}
        pose_delta = {"forward_m": 1., "left_m": 1., "heading_change_degrees": 90.}
        fused = planner.fuse_probe(original, probe_evidence, target,
                                   {"actual_distance": 1.5}, {"returned": True},
                                   pose_delta=pose_delta)
        candidates = copy.deepcopy(CANDIDATES)
        planner.waypoint(original, candidates, extra=fused)

        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "memory", "progress", "filter",
                          "probe_fusion", "waypoint_rethink"])
        probe_filter = [call["data"] for call in client.calls if call["stage"] == "filter"][1]
        self.assertEqual(probe_filter, {"evidence": {
            "views": raw_before["views"], "regions": raw_before["regions"]}})
        fusion = client.data("probe_fusion")
        rethink = client.data("waypoint_rethink")
        for payload in (fusion, rethink, fused):
            serialized = json.dumps(payload)
            for forbidden in ("REJECTED_PROBE_DOOR_MARKER", "INVENTED_PROBE_LAMP",
                              "PROBE_FILTER_MEMORY_POISON", "RAW_PROBE_BOX", ".123456789",
                              "FORBIDDEN_PROBE_GOAL", "FORBIDDEN_PROBE_REFERENCE"):
                self.assertNotIn(forbidden, serialized)
        semantic_views = fusion["probe_pose_semantic_evidence"]["views"]
        self.assertEqual(semantic_views[0]["tags"], ["Chair"])
        self.assertEqual(semantic_views[1]["tags"], ["Door"])
        aligned = fusion["probe_doors_in_original_frame"]
        self.assertEqual(len(aligned), 1)
        self.assertEqual(aligned[0]["appearance"], "Retained probe door")
        self.assertAlmostEqual(aligned[0]["bearing"], math.atan2(3., 1.))
        self.assertAlmostEqual(aligned[0]["distance"], math.sqrt(10.))
        self.assertEqual(aligned[0]["frame"], "original_frame")
        self.assertEqual(aligned[0]["probe_state"], "open")
        self.assertEqual(aligned[0]["original_path_traversability"], "unverified")
        self.assertEqual(rethink["probe_evidence"]["probe_doors"], aligned)
        self.assertEqual(rethink["candidates"], CANDIDATES)
        self.assertEqual(rethink["valid_actions"], ["wp0", "stop"])
        self.assertEqual(candidates, CANDIDATES)
        self.assertEqual(planner.progress, progress_before)
        self.assertEqual(planner.progress_audit, audit_before)
        self.assertEqual(planner.history, history_before)
        self.assertEqual(planner.odometry, odometry_before)
        self.assertEqual(original, original_before)
        self.assertEqual(probe_evidence, raw_before)

    def test_each_probe_runs_its_own_filter_without_route_progress_update(self):
        probe_evidence = copy.deepcopy(EVIDENCE)
        probe_evidence["views"][0]["tags"] = ["Door"]
        probe_evidence["doors"] = [{"view_index": 0, "bearing": 0., "distance": 2.}]
        client = SequentialClient(responses={"filter": [
            {"views": [{"view_index": 0, "tags": ["door"]}]},
            {"views": [{"view_index": 0, "tags": []}]},
        ]})
        planner = self.planner(client)
        planner.progress = {"waypoint_index": 1, "region_index": 2}
        previous_memory = copy.deepcopy(planner.memory)
        target = {"id": "probe", "bearing": 0., "distance": 1.}
        delta = {"forward_m": 1., "left_m": 0., "heading_change_degrees": 0.}
        first = planner.fuse_probe(EVIDENCE, probe_evidence, target, {}, {"returned": True},
                                   pose_delta=delta)
        second = planner.fuse_probe(EVIDENCE, probe_evidence, target, {}, {"returned": True},
                                    pose_delta=delta)
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "probe_fusion", "filter", "probe_fusion"])
        self.assertEqual(len(first["probe_doors"]), 1)
        self.assertEqual(second["probe_doors"], [])
        self.assertEqual(second["probe_views"][0]["tags"], [])
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 2})
        self.assertEqual(planner.progress_audit, [])
        self.assertEqual(planner.memory, previous_memory)


if __name__ == "__main__":
    unittest.main()
