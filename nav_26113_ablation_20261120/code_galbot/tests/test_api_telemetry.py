"""Offline provider-accounting tests; no credentials or network required."""
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import requests

from spatialvln.api import APIError, ArkClient, parse_json


def answer(text='{"ok":true}', tokens=3):
    return {"output": [{"type": "message", "content": [
        {"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": tokens, "output_tokens": 2,
                  "total_tokens": tokens+2,
                  "input_tokens_details": {"cached_tokens": 1}}}


class Response:
    def __init__(self, value=None, status=200):
        self.status_code = status
        self.value = value

    def json(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class Session:
    def __init__(self, items, barrier=None):
        self.items = items
        self.posts = []
        self.barrier = barrier
        self.closed = False

    def post(self, url, **kwargs):
        self.posts.append(kwargs)
        if self.barrier:
            self.barrier.wait(timeout=5)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


class APITelemetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"ARK_API_KEY": "unit-test-api-secret"})
        self.env.start()
        self.sleep = patch("spatialvln.api.time.sleep")
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        self.env.stop()
        self.temp.cleanup()

    def client(self, **kwargs):
        return ArkClient(audit_path=self.root/"api_requests.jsonl", **kwargs)

    def rows(self, filename):
        return [json.loads(line) for line in (self.root/filename).read_text().splitlines()]

    def assert_no_credentials(self):
        for path in self.root.glob("*.jsonl"):
            content = path.read_text()
            self.assertNotIn("unit-test-api-secret", content)
            self.assertNotIn("Authorization", content)

    def test_success_context_and_durable_records(self):
        session = Session([Response(answer())])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client(trust_env=False)
            client.set_context(step_index=4)
            self.assertEqual(client.json("system", {"observation": 1}, "waypoint"), {"ok": True})
            call = self.rows("api_calls.jsonl")[0]
            self.assertEqual(call, client.calls[0])
            self.assertEqual(call["step_index"], 4)
            self.assertEqual(call["status"], "success")
            self.assertTrue(call["usage_complete"])
            self.assertEqual(call["usage_scope"], "all_attempts_in_attempt_records")
            self.assertEqual(call["attempt_records"], self.rows("api_attempts.jsonl"))
            self.assertEqual(self.rows("api_responses.jsonl")[0]["output_text"], '{"ok":true}')
            payload = self.rows("api_requests.jsonl")[0]["payload"]
            self.assertNotIn("step_index", payload)
            self.assertFalse(session.trust_env)
            client.close()
            self.assertTrue(session.closed)
        self.assert_no_credentials()

    def test_invalid_output_still_preserves_both_billed_usages(self):
        session = Session([Response(answer("not json", 10)), Response(answer(tokens=20))])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            client.json("system", {}, "filter")
        call = client.calls[0]
        self.assertEqual(call["attempts"], 2)
        self.assertEqual([r["status"] for r in call["attempt_records"]],
                         ["invalid_output_json", "success"])
        self.assertEqual(sum(r["usage"]["input_tokens"] for r in self.rows("api_attempts.jsonl")), 30)
        self.assertEqual(call["usage"]["input_tokens"], 20)
        self.assertTrue(call["usage_complete"])

    def test_bare_object_keys_are_repaired_without_relaxing_other_json(self):
        source = ('{action:"front",evidence:"comma, action: stays text",'
                  'confidence:0.9,nested:{valid_key:true}}')
        self.assertEqual(parse_json(source), {
            "action": "front", "evidence": "comma, action: stays text",
            "confidence": 0.9, "nested": {"valid_key": True}})
        for invalid in ('{action:"front",}', "{'action':'front'}", '{action:undefined}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_json(invalid)

    def test_http_retry_has_unknown_usage_not_false_zero_total(self):
        session = Session([Response(status=429), Response(answer())])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            client.json("system", {})
        call = client.calls[0]
        self.assertFalse(call["usage_complete"])
        self.assertEqual(call["attempt_records"][0]["http_status"], 429)
        self.assertFalse(call["attempt_records"][0]["usage_reported"])
        self.assertEqual(call["attempt_records"][0]["usage"], {})

    def test_http_error_usage_is_retained_without_error_body(self):
        value = answer(tokens=8)
        value["error"] = "unit-test-api-secret"
        value["usage"]["unexpected_text"] = "unit-test-api-secret"
        session = Session([Response(value, status=500), Response(answer(tokens=5))])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            client.json("system", {})
        records = self.rows("api_attempts.jsonl")
        self.assertEqual(records[0]["usage"]["input_tokens"], 8)
        self.assertEqual(sum(x["usage"]["input_tokens"] for x in records), 13)
        self.assertTrue(client.calls[0]["usage_complete"])
        self.assert_no_credentials()

    def test_partial_or_invalid_usage_does_not_claim_complete(self):
        value = answer()
        value["usage"] = {"input_tokens": 2, "output_tokens": True,
                          "total_tokens": -1,
                          "output_tokens_details": {"reasoning_tokens": 1}}
        with patch("spatialvln.api.requests.Session", return_value=Session([Response(value)])):
            client = self.client()
            client.json("system", {})
        record = client.calls[0]["attempt_records"][0]
        self.assertTrue(record["usage_reported"])
        self.assertFalse(record["usage_complete"])
        self.assertFalse(client.calls[0]["usage_complete"])
        self.assertNotIn("output_tokens", record["usage"])
        self.assertNotIn("total_tokens", record["usage"])

    def test_nonretryable_failure_is_logged_once_without_body(self):
        session = Session([Response({"error": "unit-test-api-secret"}, status=401)])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            with self.assertRaisesRegex(APIError, "Ark HTTP 401"):
                client.json("system", {}, "decompose")
        call = self.rows("api_calls.jsonl")[0]
        self.assertEqual(call["status"], "error")
        self.assertEqual(call["attempts"], 1)
        self.assertIsNone(call["step_index"])
        self.assertEqual(call["attempt_records"][0]["status"], "http_error")
        self.assert_no_credentials()

    def test_exhausted_transport_attempts_survive_failure(self):
        session = Session([requests.Timeout("unit-test-api-secret") for _ in range(3)])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            with self.assertRaises(APIError) as error:
                client.json("system", {})
        self.assertNotIn("unit-test-api-secret", str(error.exception))
        self.assertEqual(len(self.rows("api_attempts.jsonl")), 3)
        self.assertEqual(client.calls[0]["attempts"], 3)
        self.assertEqual(client.calls[0]["status"], "error")
        self.assertTrue(all(x["status"] == "transport_error" for x in client.calls[0]["attempt_records"]))
        self.assert_no_credentials()

    def test_invalid_envelope_and_nonobject_output_are_distinguished(self):
        session = Session([Response(ValueError("bad response")), Response(answer("[]")),
                           Response(answer())])
        with patch("spatialvln.api.requests.Session", return_value=session):
            client = self.client()
            client.json("system", {})
        self.assertEqual([x["status"] for x in client.calls[0]["attempt_records"]],
                         ["invalid_response_json", "non_object_output", "success"])
        self.assertFalse(client.calls[0]["usage_complete"])

    def test_concurrent_calls_keep_unique_identity_and_context(self):
        barrier = threading.Barrier(2)
        sessions = []

        def factory():
            session = Session([Response(answer())], barrier)
            sessions.append(session)
            return session

        with patch("spatialvln.api.requests.Session", side_effect=factory):
            client = self.client()
            client.set_context(step_index=7)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(client.json, "system", {}, stage)
                           for stage in ("waypoint", "region")]
                self.assertEqual([f.result() for f in futures], [{"ok": True}, {"ok": True}])
            client.close()
        calls = self.rows("api_calls.jsonl")
        self.assertEqual(sorted(x["call_id"] for x in calls), [1, 2])
        self.assertTrue(all(x["step_index"] == 7 for x in calls))
        self.assertEqual({x["stage"] for x in calls}, {"waypoint", "region"})
        self.assertEqual(len(self.rows("api_attempts.jsonl")), 2)
        self.assertTrue(all(session.closed for session in sessions))
        self.assert_no_credentials()

    def test_empty_usage_is_unknown_and_context_is_validated(self):
        value = answer()
        value.pop("usage")
        with patch("spatialvln.api.requests.Session", return_value=Session([Response(value)])):
            client = self.client()
            for invalid in (-1, True, "1"):
                with self.assertRaises(ValueError):
                    client.set_context(invalid)
            client.json("system", {})
        self.assertFalse(client.calls[0]["usage_complete"])
        self.assertEqual(client.calls[0]["usage"], {})


if __name__ == "__main__":
    unittest.main()
