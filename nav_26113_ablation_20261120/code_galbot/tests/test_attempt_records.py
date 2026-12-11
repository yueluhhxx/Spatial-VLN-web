import copy
import json
import tempfile
import unittest
from pathlib import Path

from spatialvln.runner import archive_incomplete_attempt, validate_completed_result


class AttemptRecordsTests(unittest.TestCase):
    def setUp(self):
        self.result = {"episode_id": "synthetic", "status": "complete", "episode_seconds": 1.2,
                       "metrics": {"success": 1, "oracle_success": 1, "spl": .8,
                                   "navigation_error": 1., "stop_called": True, "ndtw": .5, "sdtw": .5}}

    def test_valid_success_and_completed_failure_are_resumable(self):
        validate_completed_result(self.result, "synthetic", require_ndtw=True)
        self.result["metrics"].update(success=0, spl=0, stop_called=False)
        validate_completed_result(self.result, "synthetic", require_ndtw=True)

    def test_corrupt_outcomes_cannot_be_resumed_or_selected_for_retry(self):
        for key, value in (("success", .5), ("spl", 1.1), ("oracle_success", 0),
                           ("navigation_error", float("nan")), ("stop_called", False),
                           ("ndtw", 1.2)):
            result = copy.deepcopy(self.result)
            result["metrics"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_completed_result(result, "synthetic", require_ndtw=True)
        with self.assertRaises(ValueError):
            validate_completed_result(self.result, "different")
        del self.result["metrics"]["ndtw"]
        with self.assertRaises(ValueError):
            validate_completed_result(self.result, "synthetic", require_ndtw=True)

    def test_restart_preserves_failed_artifacts_and_starts_disjoint_request_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary)/"synthetic"
            episode.mkdir()
            first_payload = '{"stage":"decompose","payload":{}}\n'
            (episode/"api_requests.jsonl").write_text(first_payload)
            (episode/"trace.json").write_text('[]\n')
            (episode/"failed_attempt.json").write_text('{"elapsed_seconds":2.1}')
            first = archive_incomplete_attempt(episode)
            self.assertEqual(first.name, "001")
            self.assertFalse((episode/"api_requests.jsonl").exists())
            self.assertEqual((first/"api_requests.jsonl").read_text(), first_payload)
            self.assertEqual(json.loads((first/"failed_attempt.json").read_text())["elapsed_seconds"], 2.1)
            (episode/"api_requests.jsonl").write_text('{"stage":"new_attempt"}\n')
            second = archive_incomplete_attempt(episode)
            self.assertEqual(second.name, "002")
            self.assertEqual((first/"api_requests.jsonl").read_text(), first_payload)
            self.assertNotIn("decompose", (second/"api_requests.jsonl").read_text())
            self.assertIsNone(archive_incomplete_attempt(episode))


if __name__ == "__main__":
    unittest.main()
