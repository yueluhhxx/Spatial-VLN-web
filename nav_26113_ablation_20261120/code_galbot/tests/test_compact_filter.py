"""Compact-filter and early-filter joining contracts; synthetic evidence only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from spatialvln.planner import Planner, validate_compact_filter
from test_sequential_variant import CANDIDATES, EVIDENCE, INSTRUCTION, SequentialClient, active_response


def reply():
    return {"views": [{"view_index": i, "description": "Filtered observed room.",
                       "remove_tag_indices": []} for i in range(12)]}


def evidence():
    data = copy.deepcopy(EVIDENCE)
    data["views"][0].update({"description": "A chair and uncertain doorway.", "tags": ["Chair", "Door"]})
    data["views"][1]["tags"] = ["entryway"]
    data["doors"] = [{"view_index": 0, "appearance": "DOOR_TO_REMOVE"},
                     {"view_index": 1, "appearance": "FULL_FINAL_DOOR"}]
    data["backend"] = {"kind": "full_pipeline"}
    data["service_queue_seconds"] = 3.0
    return data


class CompactClient(SequentialClient):
    def json(self, system, data, stage, max_tokens):
        if stage != "filter_compact":
            return super().json(system, data, stage, max_tokens)
        self.calls.append({"stage": stage, "data": copy.deepcopy(data),
                           "system": system, "max_tokens": max_tokens})
        if stage in self.before_stage:
            self.before_stage[stage](data)
        responses = self.responses.get(stage)
        if responses:
            value = responses.pop(0)
            if isinstance(value, Exception):
                raise value
            return copy.deepcopy(value)
        return reply()


class CompactFilterTests(unittest.TestCase):
    def planner(self, client=None, **kwargs):
        planner = Planner(client or CompactClient(), INSTRUCTION, parallel=False, **kwargs)
        self.addCleanup(planner.close)
        return planner

    def test_disabled_default_retains_full_v6_stage_and_output(self):
        client = CompactClient(responses={"filter": [{"views": [{"view_index": 0,
            "description": "A chair.", "tags": ["chair", "invented door"]}]}]})
        planner = self.planner(client)
        result = planner._filter_observation(evidence())
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter"])
        self.assertEqual(result["views"][0]["tags"], ["Chair"])
        self.assertEqual(result["doors"], [evidence()["doors"][1]])
        self.assertEqual(planner.filter_audit, [])
        with self.assertRaises(TypeError):
            Planner(client, INSTRUCTION, compact_filter="false")

    def test_full_view_compact_reply_removes_only_indexed_source_tags_and_gates_doors(self):
        raw = evidence()
        response = reply()
        response["views"][0]["remove_tag_indices"] = [1]
        response["views"].reverse()  # Output order need not equal sensor order.
        client = CompactClient(responses={"filter_compact": [response]})
        planner = self.planner(client, compact_filter=True)
        original = copy.deepcopy(raw)
        result = planner._filter_observation(raw)
        self.assertEqual(raw, original)
        self.assertEqual([view["view_index"] for view in result["views"]], list(range(12)))
        self.assertEqual(result["views"][0]["tags"], ["Chair"])
        self.assertEqual(result["doors"], [raw["doors"][1]])
        self.assertTrue(all(view["description"] == "Filtered observed room." for view in result["views"]))
        self.assertEqual(planner.filter_audit[-1]["status"], "accepted")
        self.assertEqual(planner.progress, {"waypoint_index": 0, "region_index": 0})
        self.assertIn("EVERY one of the 12", client.calls[-1]["system"])
        self.assertEqual(set(client.calls[-1]["data"]), {"evidence"})

    def test_strict_complete_schema_rejects_unknown_missing_and_malformed_fields(self):
        originals = {view["view_index"]: view for view in evidence()["views"]}
        self.assertFalse(validate_compact_filter(reply(), originals))
        invalid = [None, [], {}, {"views": []}, dict(reply(), progress={})]
        for malformed in [None, {}, dict(reply()["views"][0], tags=["Door"]),
                          {"view_index": 0, "description": "Missing remove list"}]:
            value = reply(); value["views"][0] = malformed; invalid.append(value)
        for index in [True, 0.0, "0", -1, 12, [], None, 1]:
            value = reply(); value["views"][0]["view_index"] = index; invalid.append(value)
        for description in [None, [], "", " \n ", "word "*31]:
            value = reply(); value["views"][0]["description"] = description; invalid.append(value)
        for removed in [None, "1", True, [True], [1.0], ["1"], [-1], [2], [[1]], [1, 1]]:
            value = reply(); value["views"][0]["remove_tag_indices"] = removed; invalid.append(value)
        missing = reply(); missing["views"].pop(); invalid.append(missing)
        extra = reply(); extra["views"].append(copy.deepcopy(extra["views"][0])); invalid.append(extra)
        for value in invalid:
            with self.subTest(value=value):
                self.assertTrue(validate_compact_filter(value, originals))

    def test_single_schema_retry_reuses_original_evidence_without_partial_application(self):
        bad = reply(); bad["views"][0]["remove_tag_indices"] = [1]
        bad["views"][-1]["view_index"] = 0
        good = reply()
        client = CompactClient(responses={"filter_compact": [bad, good]})
        planner = self.planner(client, compact_filter=True)
        raw = evidence(); before = copy.deepcopy(raw)
        filtered = planner._filter_observation(raw)
        calls = [call for call in client.calls if call["stage"] == "filter_compact"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["data"]["evidence"], calls[1]["data"]["evidence"])
        self.assertNotIn("format_error", calls[0]["data"])
        self.assertIn("format_error", calls[1]["data"])
        self.assertEqual(raw, before)
        self.assertEqual(filtered["views"][0]["tags"], ["Chair", "Door"])
        self.assertEqual([a["valid"] for a in planner.filter_audit[-1]["attempts"]], [False, True])

    def test_second_schema_failure_falls_back_to_full_v6_and_audits_attempts(self):
        bad = reply(); bad["views"][0]["remove_tag_indices"] = [1]
        bad["views"][-1]["description"] = ""
        full = {"views": [{"view_index": 0, "description": "Original door remains.", "tags": ["Door"]}]}
        client = CompactClient(responses={"filter_compact": [bad, bad, reply()], "filter": [full]})
        with tempfile.TemporaryDirectory() as directory:
            client.audit_path = Path(directory)/"api_requests.jsonl"
            planner = self.planner(client, compact_filter=True)
            result = planner._filter_observation(evidence())
            audit = json.loads((Path(directory)/"filter_audit.jsonl").read_text())
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter_compact", "filter_compact", "filter"])
        self.assertEqual(len(client.responses["filter_compact"]), 1)
        self.assertEqual(result["views"][0]["tags"], ["Door"])
        self.assertEqual(result["doors"], evidence()["doors"])
        self.assertEqual(audit["status"], "fallback_full_v6")
        self.assertTrue(all(not attempt["valid"] for attempt in audit["attempts"]))
        self.assertEqual(audit["attempts"][0]["response"], bad)

    def test_transport_error_is_recorded_and_propagated_not_silently_called_valid(self):
        client = CompactClient(responses={"filter_compact": [RuntimeError("synthetic request failed")]})
        planner = self.planner(client, compact_filter=True)
        with self.assertRaises(RuntimeError):
            planner._filter_observation(evidence())
        self.assertEqual(planner.filter_audit[-1]["status"], "request_error")
        self.assertEqual(planner.filter_audit[-1]["error_type"], "RuntimeError")
        self.assertNotIn("synthetic request failed", json.dumps(planner.filter_audit))
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter_compact"])

    def test_probe_also_filters_before_gating_and_does_not_advance_route_progress(self):
        response = reply(); response["views"][0]["remove_tag_indices"] = [1]
        client = CompactClient(responses={"filter_compact": [response]})
        planner = self.planner(client, compact_filter=True)
        old_progress = copy.deepcopy(planner.progress)
        fused = planner.fuse_probe(evidence(), evidence(), CANDIDATES[0], {}, {"returned": True},
                                   pose_delta={"forward_m": .5, "left_m": 0., "heading_change_degrees": 0.})
        self.assertNotIn("DOOR_TO_REMOVE", json.dumps(fused))
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter_compact", "probe_fusion"])
        self.assertEqual(planner.progress, old_progress)


class PrefilteredJoinTests(unittest.TestCase):
    def planner(self, client=None, **kwargs):
        planner = Planner(client or CompactClient(), INSTRUCTION, parallel=False, **kwargs)
        self.addCleanup(planner.close)
        return planner

    def test_join_only_accepts_view_descriptions_tags_and_gates_full_final_doors(self):
        planner = self.planner()
        full = evidence(); early = copy.deepcopy(full)
        early["views"][0]["tags"] = ["Chair"]
        early["views"][0]["description"] = "A chair only."
        early["views"][0]["view_metadata_poison"] = "MUST_NOT_COPY"
        early.update({"regions": "EARLY_REGION_POISON", "occupancy": "EARLY_OCCUPANCY_POISON",
                      "doors": [{"view_index": 0, "appearance": "EARLY_DOOR_POISON"}],
                      "backend": "EARLY_BACKEND_POISON", "service_queue_seconds": 999})
        before_full, before_early = copy.deepcopy(full), copy.deepcopy(early)
        result = planner.combine_filtered_observation(full, early)
        self.assertEqual(result["doors"], [full["doors"][1]])
        self.assertEqual(result["views"][0]["tags"], ["Chair"])
        self.assertEqual(result["views"][0]["description"], "A chair only.")
        for field in ("regions", "occupancy", "backend", "service_queue_seconds"):
            self.assertEqual(result[field], full[field])
        self.assertNotIn("POISON", json.dumps(result))
        self.assertNotIn("MUST_NOT_COPY", json.dumps(result))
        self.assertEqual(full, before_full); self.assertEqual(early, before_early)
        result["views"][1]["tags"].clear()
        self.assertEqual(full, before_full); self.assertEqual(early, before_early)

    def test_join_rejects_incomplete_or_invented_ram_without_mutating_inputs(self):
        planner = self.planner(); full = evidence(); variants = []
        missing = copy.deepcopy(full); missing["views"].pop(); variants.append(missing)
        duplicate = copy.deepcopy(full); duplicate["views"][1]["view_index"] = 0; variants.append(duplicate)
        boolean = copy.deepcopy(full); boolean["views"][0]["view_index"] = False; variants.append(boolean)
        for tags in [["invented door"], ["door"], ["Door", "Door"], None, "Door", [True]]:
            value = copy.deepcopy(full); value["views"][0]["tags"] = tags; variants.append(value)
        absent_tags = copy.deepcopy(full); del absent_tags["views"][0]["tags"]; variants.append(absent_tags)
        empty = copy.deepcopy(full); empty["views"][0]["description"] = " "; variants.append(empty)
        for value in variants:
            before = copy.deepcopy(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                planner.combine_filtered_observation(full, value)
            self.assertEqual(value, before)
        self.assertEqual(full, evidence())

    def test_prepare_prefiltered_skips_second_filter_and_progress_reads_current_memory(self):
        response = reply(); response["views"][0]["remove_tag_indices"] = [1]
        client = CompactClient(responses={"filter_compact": [response], "progress": [active_response(1, 1)]})
        planner = self.planner(client, compact_filter=True)
        full = evidence(); early_input = copy.deepcopy(full); early_input["doors"] = []
        prefiltered = planner._filter_observation(early_input)
        old_progress = copy.deepcopy(planner.progress)
        def on_memory(data):
            self.assertEqual(planner.progress, old_progress)
            self.assertEqual(data["region_memory"]["evidence"]["doors"], [full["doors"][1]])
            self.assertNotIn("DOOR_TO_REMOVE", json.dumps(data))
        def on_progress(data):
            self.assertEqual(data["memory"], planner.memory)
            self.assertEqual(planner.progress, old_progress)
            self.assertEqual(data["evidence"]["doors"], [full["doors"][1]])
        client.before_stage.update(memory=on_memory, progress=on_progress)
        result = planner.prepare(full, {}, prefiltered=prefiltered)
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter_compact", "memory", "progress"])
        self.assertEqual(result["doors"], [full["doors"][1]])
        self.assertEqual(planner.progress, {"waypoint_index": 1, "region_index": 1})
        self.assertTrue(planner.progress_audit[-1]["schema_valid"])
        self.assertEqual(client.data("progress")["task_catalog"]["waypoint"]["W1"], "Enter the doorway")

    def test_bad_prefiltered_data_fails_before_any_memory_or_progress_request(self):
        client = CompactClient(); planner = self.planner(client)
        wrong = evidence(); wrong["views"][0]["tags"].append("invented tag")
        before_memory, before_progress = copy.deepcopy(planner.memory), copy.deepcopy(planner.progress)
        with self.assertRaises(ValueError):
            planner.prepare(evidence(), {}, prefiltered=wrong)
        self.assertEqual([call["stage"] for call in client.calls], ["decompose"])
        self.assertEqual(planner.memory, before_memory); self.assertEqual(planner.progress, before_progress)


if __name__ == "__main__":
    unittest.main()
