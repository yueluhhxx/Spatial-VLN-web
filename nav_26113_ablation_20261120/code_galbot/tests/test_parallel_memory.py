"""CPU-only contracts for atomic independent memory requests and persistent pools."""
import copy
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import spatialvln.planner as planner_module
from spatialvln.planner import Planner, RULES, APPROACH_RULES, MEMORY_RULES
from test_compact_filter import evidence
from test_parallel_filter import ParallelFullClient
from test_sequential_variant import SequentialClient, INSTRUCTION, EVIDENCE, CANDIDATES


class SplitMemoryClient(SequentialClient):
    def __init__(self, responses=None, block_stage=None, fail_stage=None):
        super().__init__()
        self.branch_responses = responses or {
            "memory_region": {"memory": "Observed a room after moving.", "current_region": "room"},
            "memory_waypoint": {"memory": "Approached the table."}}
        self.barrier = threading.Barrier(2)
        self.lock = threading.Lock()
        self.block_stage, self.fail_stage = block_stage, fail_stage
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.fast_finished = threading.Event()
        self.error = RuntimeError("Synthetic memory transport failure")
        self.finished, self.thread_ids, self.prompts = [], [], {}

    def json(self, system, data, stage, max_tokens):
        if stage not in ("memory_region", "memory_waypoint"):
            return super().json(system, data, stage, max_tokens)
        with self.lock:
            self.calls.append({"stage": stage, "data": copy.deepcopy(data)})
            self.thread_ids.append(threading.get_ident())
            self.prompts[stage] = system
        self.barrier.wait(timeout=3)
        if stage == self.block_stage:
            self.blocked.set()
            if not self.release.wait(timeout=3):
                raise AssertionError("Test did not release the blocked branch")
        with self.lock:
            self.finished.append(stage)
        if stage != self.block_stage:
            self.fast_finished.set()
        if stage == self.fail_stage:
            raise self.error
        return copy.deepcopy(self.branch_responses[stage])


class ParallelMemoryTests(unittest.TestCase):
    def make(self, client, **kwargs):
        planner = Planner(client, INSTRUCTION, parallel_memory=True, **kwargs)
        self.addCleanup(planner.close)
        return planner

    def test_default_keeps_original_single_request_and_does_not_create_filter_pool(self):
        client = SequentialClient()
        planner = Planner(client, INSTRUCTION)
        self.addCleanup(planner.close)
        self.assertFalse(planner.parallel_memory)
        planner.prepare(EVIDENCE, {})
        self.assertEqual([x["stage"] for x in client.calls], ["decompose", "filter", "memory", "progress"])
        self.assertIsNone(planner.filter_pool)
        self.assertEqual(planner.progress_audit[-1]["expert_stages"], ["filter", "memory", "progress"])

    def test_flag_requires_boolean_before_any_provider_call(self):
        for value in (None, 0, 1, "true", []):
            client = SequentialClient()
            with self.assertRaises(TypeError):
                Planner(client, INSTRUCTION, parallel_memory=value)
            self.assertEqual(client.calls, [])

    def test_requests_overlap_and_read_only_own_previous_evidence_and_shared_motion(self):
        client = SplitMemoryClient()
        planner = self.make(client)
        previous = copy.deepcopy(planner.memory)
        raw = copy.deepcopy(EVIDENCE)
        raw.update({"goals": "FORBIDDEN_GOAL", "reference_path": "FORBIDDEN_REFERENCE"})
        motion = {"actual_distance": .25, "physical_distance_m": .25,
                  "heading_from_start_degrees": 15, "primitive_actions": ["move_forward"]}
        before = copy.deepcopy(raw)
        result = planner.prepare(raw, motion)
        self.assertEqual(len(set(client.thread_ids)), 2)  # Barrier also requires actual overlap.
        shared = {"authoritative_odometry", "executed_motion_since_last_observation", "recent_actions"}
        for stage, key, evidence_keys in (
                ("memory_region", "regions", {"regions", "doors"}),
                ("memory_waypoint", "waypoints", {"views", "doors"})):
            data = client.data(stage)
            self.assertEqual(set(data), shared | {"previous_memory", "evidence"})
            self.assertEqual(data["previous_memory"], previous[key])
            self.assertEqual(set(data["evidence"]), evidence_keys)
            self.assertTrue(client.prompts[stage].startswith(RULES + APPROACH_RULES + MEMORY_RULES))
            self.assertNotIn("primitive_actions", str(data))
            self.assertNotIn("FORBIDDEN", str(data))
        for key in shared:
            self.assertEqual(client.data("memory_region")[key], client.data("memory_waypoint")[key])
        self.assertEqual(client.data("progress")["memory"], planner.memory)
        self.assertEqual(result["current_region"], "room")
        self.assertEqual(raw, before)
        self.assertEqual(planner.progress_audit[-1]["expert_stages"],
                         ["filter", "memory_region", "memory_waypoint", "progress"])

    def test_no_memory_or_progress_acceptance_until_both_requests_join(self):
        client = SplitMemoryClient(block_stage="memory_waypoint")
        planner = self.make(client)
        previous, progress = copy.deepcopy(planner.memory), copy.deepcopy(planner.progress)
        with ThreadPoolExecutor(max_workers=1) as owner:
            future = owner.submit(planner.prepare, EVIDENCE, {})
            try:
                self.assertTrue(client.blocked.wait(timeout=2))
                self.assertTrue(client.fast_finished.wait(timeout=2))
                self.assertFalse(future.done())
                self.assertEqual(planner.memory, previous)
                self.assertEqual(planner.progress, progress)
                self.assertNotIn("progress", [x["stage"] for x in client.calls])
            finally:
                client.release.set()
            future.result(timeout=3)
        self.assertEqual(set(client.finished), {"memory_region", "memory_waypoint"})
        self.assertEqual(client.data("progress")["memory"], planner.memory)

    def test_transport_error_waits_for_sibling_preserves_original_error_and_all_old_memory(self):
        for failing, blocked in (("memory_region", "memory_waypoint"),
                                 ("memory_waypoint", "memory_region")):
            with self.subTest(failing=failing):
                client = SplitMemoryClient(block_stage=blocked, fail_stage=failing)
                planner = self.make(client)
                previous, progress = copy.deepcopy(planner.memory), copy.deepcopy(planner.progress)
                with ThreadPoolExecutor(max_workers=1) as owner:
                    future = owner.submit(planner.prepare, EVIDENCE, {})
                    try:
                        self.assertTrue(client.blocked.wait(timeout=2))
                        self.assertTrue(client.fast_finished.wait(timeout=2))
                        self.assertFalse(future.done())
                        self.assertEqual(planner.memory, previous)
                    finally:
                        client.release.set()
                    with self.assertRaises(RuntimeError) as caught:
                        future.result(timeout=3)
                self.assertIs(caught.exception, client.error)
                self.assertEqual(len(client.finished), 2)
                self.assertEqual(planner.memory, previous)
                self.assertEqual(planner.progress, progress)
                self.assertEqual(planner.progress_audit, [])
                self.assertNotIn("progress", [x["stage"] for x in client.calls])

    def test_invalid_values_preserve_old_field_valid_values_bounded_and_region_owner_only(self):
        latest = "Actual approach and following landmark observed."
        oversized = "Older observed room. " * 150 + latest
        for invalid in (None, {}, [], True, 3.2, "", "   "):
            with self.subTest(invalid=invalid):
                client = SplitMemoryClient(responses={
                    "memory_region": {"memory": oversized, "current_region": "observed room"},
                    "memory_waypoint": {"memory": invalid, "current_region": "POISON"}})
                planner = self.make(client)
                previous = copy.deepcopy(planner.memory)
                result = planner.prepare(EVIDENCE, {})
                self.assertTrue(planner.memory["regions"].endswith(latest))
                self.assertLessEqual(len(planner.memory["regions"]), 1000)
                self.assertLessEqual(len(planner.memory["regions"].split()), 100)
                self.assertEqual(planner.memory["waypoints"], previous["waypoints"])
                self.assertEqual(result["current_region"], "observed room")
                self.assertEqual(client.data("progress")["memory"], planner.memory)

    def test_nonobject_reply_and_bad_region_use_old_memory_and_unknown(self):
        client = SplitMemoryClient(responses={
            "memory_region": None, "memory_waypoint": {"memory": "Moved toward table.", "current_region": "POISON"}})
        planner = self.make(client)
        old_region = planner.memory["regions"]
        result = planner.prepare(EVIDENCE, {})
        self.assertEqual(planner.memory["regions"], old_region)
        self.assertEqual(planner.memory["waypoints"], "Moved toward table.")
        self.assertEqual(result["current_region"], "unknown")

    def test_memory_helper_is_pure_and_reuses_same_threads_across_steps_and_wr(self):
        client = SplitMemoryClient()
        planner = self.make(client)
        pool = planner.pool
        filtered = planner.prepare(EVIDENCE, {})
        first_threads = set(client.thread_ids)
        planner.decide(filtered, CANDIDATES)
        planner.prepare(EVIDENCE, {})
        self.assertIs(planner.pool, pool)
        self.assertEqual(set(client.thread_ids[2:]), first_threads)
        memory_data = {"region_memory": {"previous_memory": "OLD REGION", "evidence": {"regions": [], "doors": []}},
                       "waypoint_memory": {"previous_memory": "OLD WAYPOINT", "evidence": {"views": [], "doors": []}}}
        before = copy.deepcopy(planner.memory)
        returned = planner._update_memories(memory_data)
        self.assertEqual(planner.memory, before)
        self.assertEqual(set(returned["memory"]), {"regions", "waypoints"})
        self.assertEqual(client.calls[-3]["stage"], "progress")
        latest = {call["stage"]: call["data"] for call in client.calls[-2:]}
        self.assertEqual(latest["memory_region"]["previous_memory"], "OLD REGION")
        self.assertEqual(latest["memory_waypoint"]["previous_memory"], "OLD WAYPOINT")


class PersistentFilterPoolTests(unittest.TestCase):
    def make(self, client):
        planner = Planner(client, INSTRUCTION, filter_workers=4)
        self.addCleanup(planner.close)
        return planner

    def test_filter_threads_reused_and_close_joins_both_pools(self):
        class ThreadClient(ParallelFullClient):
            def __init__(self):
                super().__init__()
                self.thread_ids = []
            def json(self, system, data, stage, max_tokens):
                if stage == "filter_part":
                    self.thread_ids.append(threading.get_ident())
                return super().json(system, data, stage, max_tokens)
        client = ThreadClient()
        planner = self.make(client)
        self.assertIsNone(planner.filter_pool)
        planner._filter_observation(evidence())
        pool, threads = planner.filter_pool, set(client.thread_ids)
        self.assertEqual(len(threads), 4)
        planner._filter_observation(evidence())
        self.assertIs(planner.filter_pool, pool)
        self.assertEqual(set(client.thread_ids[4:]), threads)
        planner.pool.submit(lambda: None).result(timeout=2)
        all_threads = list(pool._threads) + list(planner.pool._threads)
        planner.close()
        self.assertTrue(all(not thread.is_alive() for thread in all_threads))
        planner.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            planner._filter_observation(evidence())

    def test_unexpected_validator_error_still_joins_every_filter_worker(self):
        client = ParallelFullClient()
        planner = self.make(client)
        validator = planner_module.validate_partition_filter
        entered, release = threading.Event(), threading.Event()
        error = ArithmeticError("Synthetic validator failure")

        def controlled_validator(response, source):
            if set(source) == {11, 0, 1}:
                entered.set()
                raise error
            if set(source) == {2, 3, 4}:
                if not release.wait(timeout=3):
                    raise AssertionError("Blocked validator not released")
            return validator(response, source)

        with patch.object(planner_module, "validate_partition_filter", controlled_validator):
            with ThreadPoolExecutor(max_workers=1) as owner:
                future = owner.submit(planner._filter_observation, evidence())
                try:
                    self.assertTrue(entered.wait(timeout=2))
                    self.assertFalse(future.done())
                finally:
                    release.set()
                with self.assertRaises(ArithmeticError) as caught:
                    future.result(timeout=3)
        self.assertIs(caught.exception, error)
        self.assertEqual(len(client.finished), 4)

    def test_close_waits_for_active_work_in_both_persistent_pools(self):
        planner = self.make(ParallelFullClient())
        planner._filter_observation(evidence())
        started = [threading.Event(), threading.Event()]
        release = threading.Event()
        closing = threading.Event()

        def block(index):
            started[index].set()
            if not release.wait(timeout=3):
                raise AssertionError("Pool worker was not released")

        tasks = [planner.pool.submit(block, 0), planner.filter_pool.submit(block, 1)]
        self.assertTrue(all(event.wait(timeout=2) for event in started))

        def close():
            closing.set()
            planner.close()

        with ThreadPoolExecutor(max_workers=1) as owner:
            future = owner.submit(close)
            try:
                self.assertTrue(closing.wait(timeout=2))
                self.assertFalse(future.done())
            finally:
                release.set()
            future.result(timeout=3)
        for task in tasks:
            task.result(timeout=2)
        self.assertTrue(all(not t.is_alive() for t in planner.pool._threads | planner.filter_pool._threads))


if __name__ == "__main__":
    unittest.main()
