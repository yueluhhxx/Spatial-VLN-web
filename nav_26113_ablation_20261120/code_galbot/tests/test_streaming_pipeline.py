import contextlib
import io
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

import numpy as np

from spatialvln.perception_service import RemotePerception, PerceptionError, make_handler
from spatialvln.pipeline import prepare_observation


@contextlib.contextmanager
def service(model):
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(model, threading.Lock(), {}))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    client = RemotePerception(server.server_address[1])
    try:
        yield client
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(2)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((12, 4, 4, 3), dtype=np.uint8)
        self.depth = np.ones((12, 4, 4), dtype=np.float32)

    def test_normal_and_stream_failures_expose_only_safe_structured_diagnostics(self):
        class Model:
            def observe(inner, *args, **kwargs):
                raise RuntimeError('PRIVATE_SYNTHETIC_MODEL_FAILURE_BODY')
        with contextlib.redirect_stderr(io.StringIO()), service(Model()) as client:
            with self.assertRaises(PerceptionError) as failure:
                client.observe(self.rgb, self.depth)
            self.assertEqual(failure.exception.error_code, 'http_error')
            self.assertEqual(failure.exception.http_status, 500)
            self.assertEqual(failure.exception.model_error_type, 'RuntimeError')
            self.assertNotIn('PRIVATE_SYNTHETIC', str(failure.exception))
            job = client.start_observation(self.rgb, self.depth)
            with self.assertRaises(PerceptionError) as failure:
                job.complete.result(timeout=2)
            self.assertEqual(failure.exception.error_code, 'model_error')
            self.assertEqual(failure.exception.http_status, 200)
            self.assertEqual(failure.exception.model_error_type, 'RuntimeError')
            self.assertNotIn('PRIVATE_SYNTHETIC', str(failure.exception))
        malformed = PerceptionError('safe', model_error_type='provider body with spaces', http_status=True)
        self.assertIsNone(malformed.model_error_type)
        self.assertIsNone(malformed.http_status)

    def test_semantics_arrive_before_door_completion(self):
        release = threading.Event()
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                np.testing.assert_array_equal(depth, self.depth)
                semantics_callback({'views': [], 'regions': []})
                if not release.wait(3):
                    raise RuntimeError('Consumer did not receive early semantics')
                return {'views': [], 'regions': [], 'doors': ['finished']}
        with service(Model()) as client:
            job = client.start_observation(self.rgb, self.depth)
            try:
                self.assertEqual(job.semantics.result(timeout=2)['regions'], [])
                self.assertFalse(job.complete.done())
            finally:
                release.set()
            self.assertEqual(job.complete.result(timeout=2)['doors'], ['finished'])

    def test_filter_overlaps_doors_but_memory_waits_and_cwp_keeps_owner(self):
        filter_entered, doors_ready = threading.Event(), threading.Event()
        owner = threading.get_ident()
        events = []
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                semantics_callback({'views': [], 'regions': []})
                if not filter_entered.wait(3):
                    raise RuntimeError('Filtering did not overlap door work')
                events.append('doors')
                doors_ready.set()
                return {'views': [], 'regions': [], 'doors': ['complete']}
        class Predictor:
            def predict(inner, rgb, depth):
                self.assertEqual(threading.get_ident(), owner)
                return ['candidate']
        class Planner:
            def _filter_observation(inner, evidence):
                self.assertNotIn('doors', evidence)
                self.assertFalse(doors_ready.is_set())
                events.append('filter')
                filter_entered.set()
                return {'views': ['accepted']}
            def prepare(inner, raw, motion, prefiltered=None):
                self.assertTrue(doors_ready.is_set())
                self.assertEqual(raw['doors'], ['complete'])
                self.assertEqual(prefiltered['views'], ['accepted'])
                events.append('memory')
                return {'accepted': True}
        with service(Model()) as client:
            raw, evidence, candidates, phases, spans = prepare_observation(
                Planner(), client, Predictor(), self.rgb, self.depth, {}, staged=True)
        self.assertEqual(events, ['filter', 'doors', 'memory'])
        self.assertEqual(candidates, ['candidate'])
        self.assertTrue(evidence['accepted'])
        self.assertTrue(all(value >= 0 for value in phases.values()))
        self.assertAlmostEqual(sum(phases.values()), spans['prepare_wall_seconds'], delta=.02)

    def test_late_model_failure_does_not_run_memory(self):
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                semantics_callback({'views': [], 'regions': []})
                raise RuntimeError('model failed after semantics')
        class Predictor:
            def predict(inner, rgb, depth):
                return []
        class Planner:
            def _filter_observation(inner, evidence):
                return evidence
            def prepare(inner, *args, **kwargs):
                self.fail('Memory must not use incomplete perception')
        with contextlib.redirect_stderr(io.StringIO()), service(Model()) as client:
            with self.assertRaises(PerceptionError) as failure:
                prepare_observation(Planner(), client, Predictor(), self.rgb, self.depth, {}, staged=True)
            partial = failure.exception.pipeline_completed_stage_seconds
            self.assertGreater(partial['waypoints'], 0)
            self.assertGreater(partial['reasoning'], 0)
            self.assertLessEqual(sum(partial.values()), failure.exception.pipeline_elapsed_seconds)

    def test_early_failure_finishes_both_futures(self):
        class Model:
            def observe(inner, *args, **kwargs):
                raise RuntimeError('early model failure')
        with contextlib.redirect_stderr(io.StringIO()), service(Model()) as client:
            job = client.start_observation(self.rgb, self.depth)
            with self.assertRaises(PerceptionError):
                job.semantics.result(timeout=2)
            with self.assertRaises(PerceptionError):
                job.complete.result(timeout=2)

    def test_complete_without_semantics_rejected(self):
        class Model:
            def observe(inner, *args, **kwargs):
                return {'doors': []}
        with service(Model()) as client:
            job = client.start_observation(self.rgb, self.depth)
            with self.assertRaises(PerceptionError):
                job.semantics.result(timeout=2)
            with self.assertRaises(PerceptionError):
                job.complete.result(timeout=2)

    def test_predictor_failure_cancels_before_semantics_and_close_does_not_wait_for_model(self):
        entered, release = threading.Event(), threading.Event()
        jobs = []
        error = ValueError('synthetic predictor failure')
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test did not release model')
                semantics_callback({'views': [], 'regions': []})
                return {'views': [], 'regions': [], 'doors': []}
        class Predictor:
            def predict(inner, rgb, depth):
                self.assertTrue(entered.wait(2))
                raise error
        class Planner:
            def _filter_observation(inner, *args):
                self.fail('Filter must not run after predictor failure')
            def prepare(inner, *args, **kwargs):
                self.fail('Memory must not run after predictor failure')
        with service(Model()) as client:
            original_start = client.start_observation
            def tracked_start(*args):
                job = original_start(*args); jobs.append(job); return job
            client.start_observation = tracked_start
            try:
                with self.assertRaises(ValueError) as failure:
                    prepare_observation(Planner(), client, Predictor(), self.rgb, self.depth, {}, staged=True)
                self.assertIs(failure.exception, error)
                self.assertEqual(error.pipeline_completed_stage_seconds['waypoints'], 0.)
                self.assertEqual(error.pipeline_completed_stage_seconds['reasoning'], 0.)
                with self.assertRaises(PerceptionError):
                    jobs[0].semantics.result(timeout=2)
                closed = threading.Event()
                closer = threading.Thread(target=lambda: (client.close(), closed.set()), daemon=True)
                closer.start()
                self.assertTrue(closed.wait(2), 'Client cleanup waited for blocked model instead of heartbeat')
                closer.join(1)
                self.assertFalse(release.is_set())
                with self.assertRaises(PerceptionError):
                    jobs[0].complete.result(timeout=1)
            finally:
                release.set()

    def test_filter_failure_preserves_completed_phases_and_cancels_only_own_stream(self):
        release = threading.Event()
        error = LookupError('synthetic filter failure')
        jobs = []
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                semantics_callback({'views': [], 'regions': []})
                if not release.wait(5):
                    raise RuntimeError('Test did not release model')
                return {'views': [], 'regions': [], 'doors': []}
        class Predictor:
            def predict(inner, rgb, depth):
                return []
        class Planner:
            def _filter_observation(inner, *args):
                raise error
            def prepare(inner, *args, **kwargs):
                self.fail('Memory must not continue after filter failure')
        with service(Model()) as client:
            original_start = client.start_observation
            def tracked_start(*args):
                job = original_start(*args); jobs.append(job); return job
            client.start_observation = tracked_start
            try:
                with self.assertRaises(LookupError) as failure:
                    prepare_observation(Planner(), client, Predictor(), self.rgb, self.depth, {}, staged=True)
                self.assertIs(failure.exception, error)
                self.assertGreater(error.pipeline_completed_stage_seconds['perception'], 0.)
                self.assertGreater(error.pipeline_completed_stage_seconds['waypoints'], 0.)
                self.assertEqual(error.pipeline_completed_stage_seconds['reasoning'], 0.)
                self.assertLessEqual(sum(error.pipeline_completed_stage_seconds.values()), error.pipeline_elapsed_seconds)
                before = time.monotonic()
                with self.assertRaises(PerceptionError):
                    jobs[0].complete.result(timeout=2)
                client.close()
                self.assertLess(time.monotonic()-before, 2.)
                self.assertEqual(jobs[0].semantics.result()['views'], [])
                self.assertFalse(release.is_set())
            finally:
                release.set()

    def test_close_cancels_running_and_queued_jobs_without_sending_queued_request(self):
        release = threading.Event()
        calls = []
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                calls.append(1)
                semantics_callback({'views': [], 'regions': []})
                if not release.wait(5):
                    raise RuntimeError('Test did not release model')
                return {'views': [], 'regions': [], 'doors': []}
        with service(Model()) as client:
            first = client.start_observation(self.rgb, self.depth)
            self.assertEqual(first.semantics.result(timeout=2)['views'], [])
            second = client.start_observation(self.rgb, self.depth)
            try:
                closed = threading.Event()
                closer = threading.Thread(target=lambda: (client.close(), closed.set()), daemon=True)
                closer.start()
                self.assertTrue(closed.wait(2))
                closer.join(1)
                with self.assertRaises(PerceptionError):
                    first.complete.result(timeout=1)
                with self.assertRaises(PerceptionError):
                    second.semantics.result(timeout=1)
                with self.assertRaises(PerceptionError):
                    second.complete.result(timeout=1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(client._jobs), 0)
                with self.assertRaises(PerceptionError):
                    client.start_observation(self.rgb, self.depth)
            finally:
                release.set()

    def test_cancel_and_close_do_not_change_an_already_completed_result(self):
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                semantics_callback({'views': [], 'regions': []})
                return {'views': [], 'regions': [], 'doors': ['final']}
        with service(Model()) as client:
            job = client.start_observation(self.rgb, self.depth)
            final = job.complete.result(timeout=2)
            semantics = job.semantics.result(timeout=1)
            self.assertFalse(job.cancel())
            client.close()
            self.assertIs(job.complete.result(), final)
            self.assertIs(job.semantics.result(), semantics)

    def test_heartbeat_lines_do_not_corrupt_semantic_or_complete_messages(self):
        original_heartbeats = {thread.ident for thread in threading.enumerate()
                               if thread.name == 'spatialvln-observation-heartbeat'}
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                time.sleep(.55)  # A heartbeat must precede the semantic event.
                semantics_callback({'views': [], 'regions': ['x'*10000]})
                return {'views': [], 'regions': ['x'*10000], 'doors': ['done']}
        with service(Model()) as client:
            job = client.start_observation(self.rgb, self.depth)
            self.assertEqual(job.semantics.result(timeout=2)['regions'], ['x'*10000])
            self.assertEqual(job.complete.result(timeout=2)['doors'], ['done'])
        remaining = {thread.ident for thread in threading.enumerate()
                     if thread.name == 'spatialvln-observation-heartbeat'}
        self.assertEqual(remaining, original_heartbeats)

    def test_serial_failure_keeps_completed_phases_and_original_exception(self):
        error = ArithmeticError('synthetic prepare failure')
        class Perception:
            def observe(inner, *args):
                return {}
        class Predictor:
            def predict(inner, *args):
                return []
        class Planner:
            def prepare(inner, *args, **kwargs):
                raise error
        with self.assertRaises(ArithmeticError) as failure:
            prepare_observation(Planner(), Perception(), Predictor(), self.rgb, self.depth, {}, staged=False)
        self.assertIs(failure.exception, error)
        self.assertGreater(error.pipeline_completed_stage_seconds['perception'], 0.)
        self.assertGreater(error.pipeline_completed_stage_seconds['waypoints'], 0.)
        self.assertEqual(error.pipeline_completed_stage_seconds['reasoning'], 0.)
        self.assertLessEqual(sum(error.pipeline_completed_stage_seconds.values()), error.pipeline_elapsed_seconds)

    def test_cancellation_cleanup_failure_does_not_mask_original_pipeline_error(self):
        error = ValueError('predictor failed first')
        class Job:
            def cancel(inner):
                raise RuntimeError('cleanup failed second')
        class Perception:
            def start_observation(inner, *args):
                return Job()
        class Predictor:
            def predict(inner, *args):
                raise error
        with self.assertRaises(ValueError) as failure:
            prepare_observation(None, Perception(), Predictor(), self.rgb, self.depth, {}, staged=True)
        self.assertIs(failure.exception, error)
        self.assertEqual(error.pipeline_cancel_error_type, 'RuntimeError')
        self.assertGreater(error.pipeline_completed_stage_seconds['perception'], 0.)


if __name__ == '__main__':
    unittest.main()
