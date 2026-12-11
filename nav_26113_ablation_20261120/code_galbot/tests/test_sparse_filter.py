"""Sparse PSP protocol contracts with synthetic evidence and fake responses.

These check schema, state and prompt obligations; they do not establish that a
real model noticed every contradiction or that checked_views is a proof.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from spatialvln.planner import Planner, validate_sparse_filter
from test_compact_filter import evidence
from test_sequential_variant import CANDIDATES, INSTRUCTION, SequentialClient


def reply(edits=None):
    return {"checked_views": list(range(12)), "edits": copy.deepcopy(edits or [])}


class SparseClient(SequentialClient):
    def __init__(self, responses=None, before_stage=None):
        super().__init__(responses=responses, before_stage=before_stage)
        # Keep exception identity, which transport propagation must preserve.
        for stage, values in (responses or {}).items():
            if stage in ("filter_sparse", "filter"):
                self.responses[stage] = list(values)

    def json(self, system, data, stage, max_tokens):
        if stage not in ("filter_sparse", "filter"):
            return super().json(system, data, stage, max_tokens)
        self.calls.append({"stage": stage, "data": copy.deepcopy(data),
                           "system": system, "max_tokens": max_tokens})
        if stage in self.before_stage:
            self.before_stage[stage](data)
        queued = self.responses.get(stage)
        if queued:
            value = queued.pop(0)
            if isinstance(value, Exception):
                raise value
            return copy.deepcopy(value)
        return reply() if stage == "filter_sparse" else {"views": copy.deepcopy(data["evidence"]["views"])}


class SparseFilterTests(unittest.TestCase):
    def planner(self, client=None, **kwargs):
        planner = Planner(client or SparseClient(), INSTRUCTION, parallel=False, **kwargs)
        self.addCleanup(planner.close)
        return planner

    @staticmethod
    def state(planner):
        return copy.deepcopy({key: getattr(planner, key) for key in
                              ("memory", "progress", "history", "tasks", "odometry", "last_step")})

    def test_default_is_original_full_protocol_and_incompatible_flags_fail_before_requests(self):
        client = SparseClient()
        planner = self.planner(client)
        planner._filter_observation(evidence())
        self.assertFalse(planner.sparse_filter)
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter"])
        self.assertEqual(planner.filter_audit, [])
        for flags, error in [({"sparse_filter": "false"}, TypeError),
                             ({"sparse_filter": 1}, TypeError),
                             ({"sparse_filter": True, "compact_filter": True}, ValueError),
                             ({"sparse_filter": True, "filter_workers": 4}, ValueError)]:
            fresh = SparseClient()
            with self.subTest(flags=flags), self.assertRaises(error):
                Planner(fresh, INSTRUCTION, **flags)
            self.assertEqual(fresh.calls, [])

    def test_empty_edits_preserve_long_caption_whitespace_tags_and_state_verbatim(self):
        raw = evidence()
        raw["views"][3]["description"] = "  " + "long original description  " * 20 + "\n"
        raw["views"][3]["tags"] = ["Chair", "chair", " Chair "]
        original = copy.deepcopy(raw)
        planner = self.planner(sparse_filter=True)
        state = self.state(planner)
        result = planner._filter_observation(raw)
        self.assertEqual(result, original)
        self.assertEqual(raw, original)
        self.assertEqual(self.state(planner), state)
        self.assertEqual(planner.filter_audit[-1]["status"], "accepted")
        result["views"][3]["tags"].clear()
        result["regions"]["front"]["description"] = "MUTATION"
        self.assertEqual(raw, original)

    def test_exact_removal_description_only_and_all_tags_removal_apply_before_door_gate(self):
        raw = evidence()
        raw["views"][2]["tags"] = ["Chair", "chair", " Chair "]
        changed = reply([
            {"view_index": 0, "remove_tags": ["Door"], "reason": "The visible surface is a continuous wall."},
            {"view_index": 1, "remove_tags": ["entryway"]},
            {"view_index": 2, "remove_tags": ["chair"]},
            {"view_index": 3, "description": "The distant opening remains uncertain."},
        ])
        changed["checked_views"].reverse()
        original = copy.deepcopy(raw)
        planner = self.planner(SparseClient({"filter_sparse": [changed]}), sparse_filter=True)
        result = planner._filter_observation(raw)
        self.assertEqual(result["views"][0]["tags"], ["Chair"])
        self.assertEqual(result["views"][0]["description"], raw["views"][0]["description"])
        self.assertEqual(result["views"][1]["tags"], [])
        self.assertEqual(result["views"][2]["tags"], ["Chair", " Chair "])
        self.assertEqual(result["views"][3]["description"], changed["edits"][3]["description"])
        self.assertEqual(result["views"][3]["tags"], raw["views"][3]["tags"])
        self.assertEqual(result["doors"], [])
        self.assertEqual(raw, original)
        self.assertEqual(result["regions"], raw["regions"])
        self.assertEqual(result["occupancy"], raw["occupancy"])
        self.assertFalse(any("reason" in view for view in result["views"]))

    def test_complete_input_and_prompt_require_every_view_both_fields_and_safe_uncertainty(self):
        raw = evidence()
        raw.update({"goals": "FORBIDDEN_GOAL", "reference_path": "FORBIDDEN_PATH",
                    "instruction": "FORBIDDEN_TASK", "memory": "FORBIDDEN_MEMORY"})
        client = SparseClient()
        planner = self.planner(client, sparse_filter=True)
        planner._filter_observation(raw)
        call = client.calls[-1]
        self.assertEqual(call["data"], {"evidence": {key: raw[key] for key in ("views", "regions")}})
        self.assertEqual(len(call["data"]["evidence"]["views"]), 12)
        self.assertEqual(set(call["data"]["evidence"]["regions"]), {"front", "left", "back", "right"})
        for obligation in ("tags AND", "EVERY one of the 12", "absence from a wider region alone",
                           "Keep uncertainty explicit", "Do not add or rename RAM labels",
                           "Do not update memory, progress or doorway state",
                           "Preserve each unchanged view's tags AND description verbatim"):
            self.assertIn(obligation, call["system"])
        self.assertNotIn("FORBIDDEN", json.dumps(call))

    def test_validator_rejects_wrong_cover_unknown_duplicate_blank_noop_and_nonexact_edits(self):
        originals = {view["view_index"]: view for view in evidence()["views"]}
        self.assertEqual(validate_sparse_filter(reply(), originals), [])
        self.assertTrue(validate_sparse_filter({"checked_views": [0], "edits": []}, {0: originals[0]}))
        self.assertEqual(validate_sparse_filter(reply([{"view_index": 0, "remove_tags": ["Chair", "Door"]}]), originals), [])
        invalid = [None, [], {}, {"checked_views": list(range(12))}, dict(reply(), memory={})]
        for checked in (None, [], list(range(11)), list(range(12))+[12],
                        [True]+list(range(1, 12)), [0.]+list(range(1, 12)),
                        ["0"]+list(range(1, 12)), [[]]+list(range(1, 12)),
                        [0]+list(range(11)), [-1]+list(range(1, 12))):
            value = reply(); value["checked_views"] = checked; invalid.append(value)
        for edits in (None, {}, "none", [None], [[]], [{}],
                      [{"view_index": 0}], [{"view_index": 0, "reason": "No actual change."}],
                      [{"view_index": 0, "remove_tags": ["Door"], "tags": []}]):
            value = reply(); value["edits"] = edits; invalid.append(value)
        for index in (True, False, 0., "0", -1, 12, [], None):
            invalid.append(reply([{"view_index": index, "remove_tags": ["Door"]}]))
        for removed in (None, [], "Door", [True], [1], [["Door"]], [""], [" "],
                        ["Door", "Door"], ["door"], [" Door "], ["invented object"]):
            invalid.append(reply([{"view_index": 0, "remove_tags": removed}]))
        for description in (None, [], "", " \n ", "word "*31,
                            originals[0]["description"], " A chair  and uncertain doorway.\n"):
            invalid.append(reply([{"view_index": 0, "description": description}]))
        for reason in (None, [], "", " ", "word "*26):
            invalid.append(reply([{"view_index": 0, "remove_tags": ["Door"], "reason": reason}]))
        invalid.append(reply([{"view_index": 0, "remove_tags": ["Door"]},
                              {"view_index": 0, "description": "A solid wall."}]))
        invalid.append(reply([{"view_index": 0, "description": "A solid wall."}]*13))
        for value in invalid:
            with self.subTest(value=value):
                self.assertTrue(validate_sparse_filter(value, originals))

    def test_invalid_later_edit_never_partially_applies_before_retry_or_progress(self):
        bad = reply([{"view_index": 0, "remove_tags": ["Door"]},
                     {"view_index": 11, "remove_tags": ["invented"]}])
        good = reply([{"view_index": 0, "description": "The doorway state remains uncertain."}])
        raw = evidence(); original = copy.deepcopy(raw)
        client = SparseClient({"filter_sparse": [bad, good]})
        planner = self.planner(client, sparse_filter=True)
        initial = self.state(planner)
        def before_filter(data):
            self.assertEqual(raw, original)
            self.assertEqual(self.state(planner), initial)
            self.assertEqual(data["evidence"]["views"][0]["tags"], ["Chair", "Door"])
        client.before_stage["filter_sparse"] = before_filter
        result = planner._filter_observation(raw)
        calls = [call for call in client.calls if call["stage"] == "filter_sparse"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["data"]["evidence"], calls[1]["data"]["evidence"])
        self.assertNotIn("format_error", calls[0]["data"])
        self.assertIn("format_error", calls[1]["data"])
        self.assertEqual(result["views"][0]["tags"], ["Chair", "Door"])
        self.assertEqual(result["doors"], original["doors"])
        self.assertEqual(self.state(planner), initial)
        self.assertEqual([entry["valid"] for entry in planner.filter_audit[-1]["attempts"]], [False, True])

    def test_two_schema_failures_use_full_v6_on_original_input_and_write_strict_audit(self):
        bad = reply([{"view_index": 0, "remove_tags": ["Door"]},
                     {"view_index": 5, "description": float("nan")}])
        full = {"views": [{"view_index": 0, "description": "A doorway remains visible.", "tags": ["Door"]}]}
        client = SparseClient({"filter_sparse": [bad, bad, reply()], "filter": [full]})
        raw = evidence(); original = copy.deepcopy(raw)
        with tempfile.TemporaryDirectory() as directory:
            client.audit_path = Path(directory)/"api_requests.jsonl"
            planner = self.planner(client, sparse_filter=True)
            initial = self.state(planner)
            result = planner._filter_observation(raw)
            audit = json.loads((Path(directory)/"filter_audit.jsonl").read_text(),
                               parse_constant=lambda token: self.fail("nonfinite audit token "+token))
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter_sparse", "filter_sparse", "filter"])
        self.assertEqual(len(client.responses["filter_sparse"]), 1)
        self.assertEqual(client.calls[-1]["data"], {"evidence": {key: original[key] for key in ("views", "regions")}})
        self.assertEqual(result["views"][0]["tags"], ["Door"])
        self.assertEqual(result["doors"], original["doors"])
        self.assertEqual(audit["protocol"], "sparse_filter_v1")
        self.assertEqual(audit["status"], "fallback_full_v6")
        self.assertEqual(audit["fallback"], "full_v6")
        self.assertEqual(audit["attempts"][0]["response"]["edits"][1]["description"], "nan")
        self.assertEqual(raw, original)
        self.assertEqual(self.state(planner), initial)

    def test_transport_errors_preserve_original_exception_and_do_not_become_schema_fallback(self):
        for failed_attempt in (1, 2):
            original_error = RuntimeError("sensitive transport detail must not enter audit")
            responses = [original_error] if failed_attempt == 1 else [{}, original_error]
            client = SparseClient({"filter_sparse": responses})
            planner = self.planner(client, sparse_filter=True)
            raw = evidence(); original = copy.deepcopy(raw); state = self.state(planner)
            with self.subTest(attempt=failed_attempt), self.assertRaises(RuntimeError) as caught:
                planner._filter_observation(raw)
            self.assertIs(caught.exception, original_error)
            audit = planner.filter_audit[-1]
            self.assertEqual(audit["status"], "request_error")
            self.assertEqual(audit["error_type"], "RuntimeError")
            self.assertEqual(len(audit["attempts"]), failed_attempt-1)
            self.assertNotIn("sensitive", json.dumps(audit))
            self.assertNotIn("filter", [call["stage"] for call in client.calls])
            self.assertEqual(raw, original); self.assertEqual(self.state(planner), state)

    def test_full_fallback_transport_failure_is_audited_and_has_no_memory_side_effects(self):
        error = RuntimeError("private fallback transport message")
        client = SparseClient({"filter_sparse": [{}, {}], "filter": [error]})
        planner = self.planner(client, sparse_filter=True)
        raw = evidence(); original = copy.deepcopy(raw); state = self.state(planner)
        with self.assertRaises(RuntimeError) as caught:
            planner.prepare(raw, {})
        self.assertIs(caught.exception, error)
        self.assertEqual(planner.filter_audit[-1]["status"], "fallback_error")
        self.assertEqual(planner.filter_audit[-1]["fallback"], "full_v6")
        self.assertNotIn("private", json.dumps(planner.filter_audit))
        self.assertEqual(raw, original); self.assertEqual(self.state(planner), state)
        self.assertFalse(any(call["stage"] in ("memory", "progress") for call in client.calls))

    def test_prepare_memory_and_progress_receive_only_final_gated_observation(self):
        client = SparseClient({"filter_sparse": [reply([{"view_index": 0, "remove_tags": ["Door"]}])]})
        planner = self.planner(client, sparse_filter=True)
        old_progress = copy.deepcopy(planner.progress)
        raw = evidence()
        def before_memory(data):
            self.assertEqual(planner.progress, old_progress)
            self.assertEqual(data["waypoint_memory"]["evidence"]["views"][0]["tags"], ["Chair"])
            self.assertEqual(data["region_memory"]["evidence"]["doors"], [raw["doors"][1]])
            self.assertNotIn("DOOR_TO_REMOVE", json.dumps(data))
        def before_progress(data):
            self.assertEqual(data["memory"], planner.memory)
            self.assertEqual(data["evidence"]["doors"], [raw["doors"][1]])
            self.assertEqual(data["evidence"]["views"][0]["description"], raw["views"][0]["description"])
        client.before_stage.update(memory=before_memory, progress=before_progress)
        planner.prepare(raw, {})
        self.assertEqual([call["stage"] for call in client.calls],
                         ["decompose", "filter_sparse", "memory", "progress"])

    def test_probe_also_uses_sparse_filter_before_gate_without_progress_update(self):
        client = SparseClient({"filter_sparse": [reply([{"view_index": 0, "remove_tags": ["Door"]}])]})
        planner = self.planner(client, sparse_filter=True)
        state = self.state(planner)
        fused = planner.fuse_probe(evidence(), evidence(), CANDIDATES[0], {}, {"returned": True},
                                   pose_delta={"forward_m": .5, "left_m": 0., "heading_change_degrees": 0.})
        self.assertNotIn("DOOR_TO_REMOVE", json.dumps(fused))
        self.assertEqual([call["stage"] for call in client.calls], ["decompose", "filter_sparse", "probe_fusion"])
        self.assertEqual(self.state(planner), state)

    def test_source_must_supply_all_twelve_views_and_four_regions_before_request(self):
        for damage in ("missing_view", "duplicate_view", "missing_regions", "missing_region", "blank_description"):
            raw = evidence()
            if damage == "missing_view": raw["views"].pop()
            if damage == "duplicate_view": raw["views"][1]["view_index"] = 0
            if damage == "missing_regions": del raw["regions"]
            if damage == "missing_region": del raw["regions"]["back"]
            if damage == "blank_description": raw["views"][0]["description"] = " "
            client = SparseClient(); planner = self.planner(client, sparse_filter=True)
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                planner._filter_observation(raw)
            self.assertEqual([call["stage"] for call in client.calls], ["decompose"])
        raw = evidence()
        raw["regions"] = [dict(value, region=key) for key, value in raw["regions"].items()]
        self.assertEqual(self.planner(sparse_filter=True)._filter_observation(raw), raw)

    def test_runtime_flag_mutation_cannot_silently_select_a_conflicting_protocol(self):
        for attribute, value in (("compact_filter", True), ("filter_workers", 4)):
            client = SparseClient(); planner = self.planner(client, sparse_filter=True)
            setattr(planner, attribute, value)
            with self.assertRaises(ValueError):
                planner._filter_observation(evidence())
            self.assertEqual([call["stage"] for call in client.calls], ["decompose"])


if __name__ == "__main__":
    unittest.main()
