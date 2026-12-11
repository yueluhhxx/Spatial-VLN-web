"""Task-ID schema and atomic progress contracts with synthetic observations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from spatialvln.planner import Planner, task_id_catalog, validate_active_tasks
from test_sequential_variant import (CANDIDATES, EVIDENCE, INSTRUCTION, TASKS,
                                     SequentialClient, active_response)


EXPECTED_CATALOG = {
    "waypoint": {"W0": "Approach the table", "W1": "Enter the doorway",
                 "W2": "Stop beside the chair", "W_DONE": "ALL TASKS COMPLETE"},
    "region": {"R0": "Approach within this room", "R1": "Enter the next room",
               "R2": "Stop beside the chair", "R_DONE": "ALL TASKS COMPLETE"},
}


def done_response():
    response = active_response()
    for branch, prefix in (("waypoint", "W"), ("region", "R")):
        response["active_tasks"][branch] = {"id": prefix+"_DONE", "task_text": "ALL TASKS COMPLETE"}
        response["progress_evidence"][branch]["completion_evidence"] = "Reached the instructed stopping place."
    return response


class TaskIdValidatorTests(unittest.TestCase):
    def test_catalog_preserves_task_order_exact_text_and_distinct_repeated_tasks(self):
        self.assertEqual(task_id_catalog(TASKS), EXPECTED_CATALOG)
        tasks = copy.deepcopy(TASKS)
        tasks["waypoint_tasks"] = ["  Walk  forward.\n", "Turn left.", "  Walk  forward.\n"]
        before = copy.deepcopy(tasks)
        catalog = task_id_catalog(tasks)
        self.assertEqual(list(catalog["waypoint"]), ["W0", "W1", "W2", "W_DONE"])
        self.assertEqual(catalog["waypoint"]["W0"], "  Walk  forward.\n")
        self.assertEqual(catalog["waypoint"]["W2"], "  Walk  forward.\n")
        self.assertEqual(tasks, before)

    def test_validation_uses_id_and_matching_text_without_mutating_response(self):
        response = active_response(2, 1)
        response["progress"] = {"waypoint_index": -99, "region_index": 999}
        before = copy.deepcopy(response)
        progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
        self.assertEqual(progress, {"waypoint_index": 2, "region_index": 1})
        self.assertEqual(errors, {})
        self.assertEqual(response, before)

    def test_only_text_whitespace_normalization_is_allowed(self):
        response = active_response(1, 1)
        response["active_tasks"]["waypoint"]["task_text"] = " \n Enter\tthe   doorway \n"
        progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
        self.assertEqual(progress, {"waypoint_index": 1, "region_index": 1})
        self.assertEqual(errors, {})
        for changed in ("enter the doorway", "Enter the doorway.", "Enter a doorway"):
            with self.subTest(changed=changed):
                response["active_tasks"]["waypoint"]["task_text"] = changed
                progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
                self.assertIsNone(progress)
                self.assertIn("waypoint", errors)

    def test_pseudo_ids_wrong_text_and_malformed_types_are_rejected(self):
        invalid_selections = [
            {"id": "W2", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": " W1", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "W1 ", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "w1", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "W01", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "R1", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "W99", "task_text": TASKS["waypoint_tasks"][1]},
            {"id": 1, "task_text": TASKS["waypoint_tasks"][1]},
            {"id": True, "task_text": TASKS["waypoint_tasks"][1]},
            {"id": ["W1"], "task_text": TASKS["waypoint_tasks"][1]},
            {"id": "W1", "task_text": [TASKS["waypoint_tasks"][1]]},
            {"id": "W1"}, None, [], "W1",
        ]
        for selected in invalid_selections:
            with self.subTest(selected=selected):
                response = active_response(1, 2)
                response["active_tasks"]["waypoint"] = selected
                progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
                self.assertIsNone(progress)
                self.assertTrue(errors.get("waypoint"))
                self.assertNotIn("region", errors)
        for malformed in (None, [], "W1", 1, {}, {"active_tasks": []}):
            with self.subTest(malformed=malformed):
                progress, errors = validate_active_tasks(malformed, EXPECTED_CATALOG)
                self.assertIsNone(progress)
                self.assertEqual(set(errors), {"waypoint", "region"})

    def test_evidence_requires_string_fields_and_done_requires_completion(self):
        for bad_evidence in (None, {}, {"completion_evidence": "Observed crossing"},
                             {"completion_evidence": 1, "missing_cue": ""},
                             {"completion_evidence": "", "missing_cue": None}):
            with self.subTest(bad_evidence=bad_evidence):
                response = active_response()
                response["progress_evidence"]["region"] = bad_evidence
                progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
                self.assertIsNone(progress)
                self.assertIn("region", errors)
        response = done_response()
        progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
        self.assertEqual(progress, {"waypoint_index": 3, "region_index": 3})
        self.assertEqual(errors, {})
        for missing in ("", " \t\n "):
            with self.subTest(missing=missing):
                invalid = copy.deepcopy(response)
                invalid["progress_evidence"]["waypoint"]["completion_evidence"] = missing
                progress, errors = validate_active_tasks(invalid, EXPECTED_CATALOG)
                self.assertIsNone(progress)
                self.assertIn("waypoint", errors)
        response["active_tasks"]["waypoint"]["task_text"] = "All tasks complete"
        progress, errors = validate_active_tasks(response, EXPECTED_CATALOG)
        self.assertIsNone(progress)
        self.assertIn("waypoint", errors)


class TaskIdPlannerTests(unittest.TestCase):
    def planner(self, client):
        planner = Planner(client, INSTRUCTION, parallel=False)
        self.addCleanup(planner.close)
        return planner

    def test_id_wins_over_legacy_numeric_progress_and_request_has_exact_catalog(self):
        response = active_response(1, 2)
        response["progress"] = {"waypoint_index": 999, "region_index": -7}
        client = SequentialClient(responses={"progress": [response]})
        planner = self.planner(client)
        planner.prepare(EVIDENCE, {})
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 2})
        data = client.data("progress")
        self.assertEqual(data["task_catalog"], EXPECTED_CATALOG)
        self.assertEqual(data["previous_active_tasks"], active_response()["active_tasks"])
        self.assertNotIn("previous_progress", data)
        self.assertEqual(data["subtasks"], TASKS)
        audit = planner.progress_audit[-1]
        self.assertTrue(audit["schema_valid"])
        self.assertEqual(audit["ignored_numeric_progress"], response["progress"])
        self.assertEqual(len(audit["schema_attempts"]), 1)
        self.assertEqual(audit["schema_attempts"][0]["ignored_numeric_progress"], response["progress"])
        self.assertTrue(all(field["status"] == "accepted_task_id" for field in audit["fields"].values()))

    def test_mismatched_w2_and_w1_text_twice_preserves_both_branches_atomically(self):
        response = active_response(2, 2)
        response["active_tasks"]["waypoint"]["task_text"] = TASKS["waypoint_tasks"][1]
        response["progress"] = {"waypoint_index": 3, "region_index": 3}
        client = SequentialClient(responses={"progress": [response, response]})
        planner = self.planner(client)
        planner.progress = {"waypoint_index": 1, "region_index": 0}
        planner.prepare(EVIDENCE, {"actual_distance": 100., "primitive_actions": ["move_forward"]*400})
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 0})
        audit = planner.progress_audit[-1]
        self.assertFalse(audit["schema_valid"])
        self.assertTrue(audit["validation_errors"].get("waypoint"))
        self.assertNotIn("region", audit["validation_errors"])
        self.assertEqual(len(audit["schema_attempts"]), 2)
        self.assertTrue(all(not attempt["valid"] for attempt in audit["schema_attempts"]))
        self.assertEqual(audit["fields"]["waypoint_index"]["raw_value"], response["active_tasks"]["waypoint"])
        self.assertEqual(audit["fields"]["region_index"]["used"], 0)
        self.assertTrue(audit["fields"]["region_index"]["reason"])
        self.assertTrue(all(field["status"] == "invalid_preserved" for field in audit["fields"].values()))
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "memory", "progress", "progress"])

    def test_retry_correction_reuses_filtered_evidence_memory_and_motion_once(self):
        invalid = active_response(2, 2)
        invalid["active_tasks"]["waypoint"]["task_text"] = TASKS["waypoint_tasks"][1]
        corrected = active_response(1, 2)
        evidence = copy.deepcopy(EVIDENCE)
        evidence["views"][0]["tags"] = ["chair", "door"]
        evidence["doors"] = [{"view_index": 0, "appearance": "REJECTED_ONCE_DOOR"}]
        new_memory = {"regions": "Movement was observed within the room.",
                      "waypoints": "The table has been approached; doorway ahead."}
        client = SequentialClient(responses={
            "filter": [{"views": [{"view_index": 0, "tags": ["chair"]}]}],
            "memory": [{"memory": new_memory, "current_region": "observed room"}],
            "progress": [invalid, corrected],
        })
        planner = self.planner(client)
        motion = {"actual_distance": .5, "physical_distance_m": 2.,
                  "heading_from_start_degrees": 15., "primitive_actions": ["move_forward", "move_forward"]}
        planner.remember_action(CANDIDATES[0], motion)
        history_before = copy.deepcopy(planner.history)

        def before_progress(data):
            self.assertEqual(planner.progress, {"waypoint_index": 0, "region_index": 0})
            self.assertEqual(planner.memory, new_memory)
            self.assertEqual(data["memory"], new_memory)
            self.assertNotIn("REJECTED_ONCE_DOOR", json.dumps(data))

        client.before_stage["progress"] = before_progress
        filtered = planner.prepare(evidence, motion)
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 2})
        self.assertEqual(planner.history, history_before)
        self.assertEqual(planner.memory, new_memory)
        self.assertEqual(filtered["doors"], [])
        calls = [call["data"] for call in client.calls if call["stage"] == "progress"]
        self.assertEqual(len(calls), 2)
        self.assertNotIn("format_error", calls[0])
        self.assertTrue(calls[1]["format_error"])
        self.assertEqual({key: value for key, value in calls[1].items() if key != "format_error"}, calls[0])
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "memory", "progress", "progress"])
        audit = planner.progress_audit[-1]
        self.assertTrue(audit["schema_valid"])
        self.assertEqual([attempt["valid"] for attempt in audit["schema_attempts"]], [False, True])
        self.assertEqual(audit["schema_attempts"][0]["active_tasks"], invalid["active_tasks"])
        self.assertEqual(audit["schema_attempts"][1]["active_tasks"], corrected["active_tasks"])
        self.assertEqual(audit["validation_errors"], {})

    def test_done_requires_evidence_and_valid_done_maps_to_task_count(self):
        invalid = done_response()
        invalid["progress_evidence"]["region"]["completion_evidence"] = ""
        client = SequentialClient(responses={"progress": [invalid, invalid]})
        planner = self.planner(client)
        planner.progress = {"waypoint_index": 2, "region_index": 2}
        planner.prepare(EVIDENCE, {})
        self.assertEqual(planner.progress, {"waypoint_index": 2, "region_index": 2})
        client.responses["progress"] = [done_response()]
        planner.prepare(EVIDENCE, {})
        self.assertEqual(planner.progress, {"waypoint_index": len(TASKS["waypoint_tasks"]),
                                             "region_index": len(TASKS["region_tasks"])})
        self.assertEqual([audit["schema_valid"] for audit in planner.progress_audit], [False, True])

    def test_done_does_not_bypass_action_experts_or_force_stop(self):
        client = SequentialClient(responses={"progress": [done_response(), active_response(2, 2)]})
        planner = self.planner(client)
        filtered = planner.prepare(EVIDENCE, {})
        decision = planner.decide(filtered, CANDIDATES)
        self.assertEqual(decision["waypoint"]["action"], "wp0")
        self.assertEqual(decision["region"]["action"], "front")
        self.assertFalse(decision["conflict"])
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter", "memory", "progress", "waypoint", "region"])
        for stage in ("waypoint", "region"):
            self.assertEqual(client.data(stage)["progress"],
                             {"waypoint_index": 3, "region_index": 3})
            self.assertEqual(client.data(stage)["subtasks"]["stop_condition"], TASKS["stop_condition"])

        # DONE is a valid prior catalog entry, including on a later observation;
        # progress can be revised from new evidence without terminal lock-in.
        planner.prepare(EVIDENCE, {})
        progress_calls = [call["data"] for call in client.calls if call["stage"] == "progress"]
        self.assertEqual(progress_calls[1]["previous_active_tasks"], done_response()["active_tasks"])
        self.assertEqual(planner.progress, {"waypoint_index": 2, "region_index": 2})

    def test_malformed_active_values_are_audited_and_do_not_trigger_extra_retries(self):
        invalid = {"active_tasks": {"waypoint": {"id": ["W1"], "task_text": "Enter the doorway"},
                                     "region": None},
                   "progress": {"waypoint_index": 3, "region_index": 3}}
        client = SequentialClient(responses={"progress": [invalid, invalid, active_response(2, 2)]})
        with tempfile.TemporaryDirectory() as directory:
            client.audit_path = Path(directory) / "api_requests.jsonl"
            planner = self.planner(client)
            planner.prepare(EVIDENCE, {})
            audit = json.loads((Path(directory) / "progress_audit.jsonl").read_text())
        self.assertEqual(planner.progress, {"waypoint_index": 0, "region_index": 0})
        self.assertEqual(len(client.responses["progress"]), 1)
        self.assertEqual(audit["fields"]["waypoint_index"]["raw_value"], invalid["active_tasks"]["waypoint"])
        self.assertEqual(audit["fields"]["waypoint_index"]["raw_type"], "dict")
        self.assertIsNone(audit["fields"]["region_index"]["raw_value"])
        self.assertEqual(audit["fields"]["region_index"]["raw_type"], "NoneType")
        self.assertEqual(audit["ignored_numeric_progress"], invalid["progress"])
        self.assertEqual(len(audit["schema_attempts"]), 2)
        self.assertEqual(set(audit["validation_errors"]), {"waypoint", "region"})


if __name__ == "__main__":
    unittest.main()
