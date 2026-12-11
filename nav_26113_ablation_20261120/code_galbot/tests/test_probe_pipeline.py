"""CSE overlap contracts with synthetic loopback perception and no GPU/provider."""
import contextlib
import copy
import io
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from spatialvln.perception_service import PerceptionError
from spatialvln.pipeline import observe_probe_during_return
from spatialvln.planner import Planner
from test_planner import EVIDENCE, FakeClient
from test_streaming_pipeline import service


class ProbePipelineTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((12, 4, 4, 3), dtype=np.uint8)
        self.depth = np.ones((12, 4, 4), dtype=np.float32)

    def test_default_serial_retains_observe_then_return_without_early_filter(self):
        events = []
        raw = {'views': [], 'doors': ['full']}
        back = {'returned': False, 'actions': ['actual return attempt']}
        def observe(*args):
            events.append('observe'); return raw
        def physical_return():
            events.append('return'); return back
        planner = SimpleNamespace(_filter_observation=lambda unused: self.fail('Unexpected early filter'))
        result = observe_probe_during_return(planner, SimpleNamespace(observe=observe),
                                            self.rgb, self.depth, physical_return)
        self.assertEqual(events, ['observe', 'return'])
        self.assertIs(result[0], raw)
        self.assertIs(result[1], back)
        self.assertIsNone(result[2])
        self.assertEqual(result[3]['mode'], 'serial')

    def test_staged_return_overlaps_perception_then_filter_overlaps_doors_on_owner_thread(self):
        started, returned, filtering = threading.Event(), threading.Event(), threading.Event()
        owner = threading.get_ident()
        events = []
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                started.set()
                if not returned.wait(3):
                    raise RuntimeError('Physical return failed to overlap perception')
                np.testing.assert_array_equal(rgb, np.zeros_like(rgb))
                semantics_callback({'views': [], 'regions': []})
                if not filtering.wait(3):
                    raise RuntimeError('Filter did not overlap final door processing')
                events.append('doors')
                return {'views': [], 'regions': [], 'doors': ['final']}
        def physical_return():
            self.assertEqual(threading.get_ident(), owner)
            self.assertTrue(started.wait(2))
            # The server must retain the captured probe snapshot after movement.
            self.rgb[:] = 255
            events.append('physical return')
            returned.set()
            return {'returned': True, 'actions': ['actual return']}
        def filter_views(evidence):
            self.assertEqual(threading.get_ident(), owner)
            self.assertTrue(returned.is_set())
            self.assertNotIn('doors', evidence)
            events.append('filter')
            filtering.set()
            return {'views': ['filtered']}
        with service(Model()) as client:
            raw, back, prefiltered, spans = observe_probe_during_return(
                SimpleNamespace(_filter_observation=filter_views), client,
                self.rgb, self.depth, physical_return, staged=True)
        self.assertEqual(events, ['physical return', 'filter', 'doors'])
        self.assertEqual(raw['doors'], ['final'])
        self.assertEqual(prefiltered, {'views': ['filtered']})
        self.assertTrue(back['returned'])
        self.assertFalse(spans['observation_cancelled'])

    def test_failed_physical_return_cancels_pending_observation_without_filter_or_fusion(self):
        entered, release = threading.Event(), threading.Event()
        jobs, actions = [], []
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test model was not released')
                semantics_callback({'views': [], 'regions': []})
                return {'views': [], 'regions': [], 'doors': []}
        def physical_return():
            self.assertTrue(entered.wait(2))
            actions.extend(['turn', 'blocked move'])
            return {'returned': False, 'actions': actions.copy()}
        planner = SimpleNamespace(_filter_observation=lambda unused: self.fail('Filter after failed return'))
        with service(Model()) as client:
            start = client.start_observation
            def track(*args):
                job = start(*args); jobs.append(job); return job
            client.start_observation = track
            try:
                raw, back, prefiltered, spans = observe_probe_during_return(
                    planner, client, self.rgb, self.depth, physical_return, staged=True)
                self.assertIsNone(raw)
                self.assertIsNone(prefiltered)
                self.assertEqual(back['actions'], ['turn', 'blocked move'])
                self.assertTrue(spans['observation_cancelled'])
                with self.assertRaises(PerceptionError):
                    jobs[0].semantics.result(timeout=2)
                with self.assertRaises(PerceptionError):
                    jobs[0].complete.result(timeout=2)
                self.assertFalse(release.is_set())
            finally:
                release.set()

    def test_return_exception_keeps_actual_actions_and_cancels_own_rpc(self):
        entered, release = threading.Event(), threading.Event()
        jobs, actions = [], []
        error = LookupError('Return controller failed')
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test model was not released')
                semantics_callback({'views': [], 'regions': []})
                return {'views': [], 'regions': [], 'doors': []}
        def physical_return():
            self.assertTrue(entered.wait(2))
            actions.append('actual partial return')
            raise error
        with service(Model()) as client:
            start = client.start_observation
            def track(*args):
                job = start(*args); jobs.append(job); return job
            client.start_observation = track
            try:
                with self.assertRaises(LookupError) as failure:
                    observe_probe_during_return(None, client, self.rgb, self.depth, physical_return, staged=True)
                self.assertIs(failure.exception, error)
                self.assertEqual(actions, ['actual partial return'])
                self.assertIsNone(error.probe_return_result)
                self.assertGreater(error.probe_pipeline_elapsed_seconds, 0.)
                self.assertFalse(hasattr(error, 'pipeline_completed_stage_seconds'))
                with self.assertRaises(PerceptionError):
                    jobs[0].complete.result(timeout=2)
            finally:
                release.set()

    def test_rpc_launch_failure_still_attempts_real_return_before_original_error(self):
        actions = []
        error = PerceptionError('Client cannot start')
        def launch(*args):
            raise error
        def physical_return():
            actions.append('actual return'); return {'returned': True}
        with self.assertRaises(PerceptionError) as failure:
            observe_probe_during_return(None, SimpleNamespace(start_observation=launch),
                                       self.rgb, self.depth, physical_return, staged=True)
        self.assertIs(failure.exception, error)
        self.assertEqual(actions, ['actual return'])
        self.assertEqual(error.probe_return_result, {'returned': True})

    def test_early_and_late_model_failures_are_joined_only_after_physical_return(self):
        for late in (False, True):
            with self.subTest(late=late):
                entered = threading.Event()
                actions, filters = [], []
                class Model:
                    def observe(inner, rgb, depth, semantics_callback=None):
                        entered.set()
                        if late:
                            semantics_callback({'views': [], 'regions': []})
                        raise RuntimeError('Synthetic model failure')
                def physical_return():
                    self.assertTrue(entered.wait(2))
                    actions.append('actual return'); return {'returned': True}
                def filter_views(evidence):
                    self.assertEqual(actions, ['actual return'])
                    filters.append(1); return evidence
                with contextlib.redirect_stderr(io.StringIO()), service(Model()) as client:
                    with self.assertRaises(PerceptionError) as failure:
                        observe_probe_during_return(SimpleNamespace(_filter_observation=filter_views),
                            client, self.rgb, self.depth, physical_return, staged=True)
                self.assertEqual(actions, ['actual return'])
                self.assertEqual(len(filters), int(late))
                self.assertEqual(failure.exception.probe_return_result, {'returned': True})

    def test_filter_failure_after_return_cancels_late_model_work(self):
        release = threading.Event()
        jobs = []
        error = ValueError('Synthetic filter failure')
        class Model:
            def observe(inner, rgb, depth, semantics_callback=None):
                semantics_callback({'views': [], 'regions': []})
                if not release.wait(5):
                    raise RuntimeError('Test model was not released')
                return {'views': [], 'regions': [], 'doors': []}
        def filter_views(evidence):
            raise error
        with service(Model()) as client:
            start = client.start_observation
            def track(*args):
                job = start(*args); jobs.append(job); return job
            client.start_observation = track
            try:
                with self.assertRaises(ValueError) as failure:
                    observe_probe_during_return(SimpleNamespace(_filter_observation=filter_views),
                        client, self.rgb, self.depth, lambda: {'returned': True}, staged=True)
                self.assertIs(failure.exception, error)
                self.assertTrue(error.probe_return_result['returned'])
                with self.assertRaises(PerceptionError):
                    jobs[0].complete.result(timeout=2)
            finally:
                release.set()


class ProbePrefilterFusionTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient(responses={'probe_fusion': [{'probe_summary': 'Observed evidence'}]})
        self.planner = Planner(self.client, 'Walk to the chair and stop.', parallel=False)
        self.addCleanup(self.planner.close)
        self.raw = copy.deepcopy(EVIDENCE)
        self.raw['views'][0]['tags'] = ['chair', 'door']
        self.raw['views'][1]['tags'] = ['door']
        self.raw['doors'] = [
            {'view_index': 0, 'bearing': 0., 'distance': 1., 'appearance': 'REMOVED'},
            {'view_index': 1, 'bearing': 0., 'distance': 2., 'appearance': 'FINAL_FULL_DOOR'}]
        self.raw['regions']['front']['description'] = 'Full regional evidence'
        self.prefiltered = copy.deepcopy(self.raw)
        self.prefiltered['views'][0]['tags'] = ['chair']
        self.prefiltered['views'][0]['description'] = 'Filtered chair'
        self.prefiltered['doors'] = [{'appearance': 'MUST_NOT_REPLACE_FULL_DOORS'}]
        self.prefiltered['regions'] = {'front': {'description': 'MUST_NOT_REPLACE_FULL_REGIONS'}}
        self.delta = {'forward_m': 1., 'left_m': 0., 'heading_change_degrees': 0.}

    def test_prefiltered_fusion_rechecks_final_door_gate_without_second_filter_or_progress(self):
        before_raw, before_filtered = copy.deepcopy(self.raw), copy.deepcopy(self.prefiltered)
        before_progress = copy.deepcopy(self.planner.progress)
        fused = self.planner.fuse_probe(EVIDENCE, self.raw, {'id': 'probe'}, {}, {'returned': True},
                                       pose_delta=self.delta, prefiltered=self.prefiltered)
        self.assertEqual([call['stage'] for call in self.client.calls], ['decompose', 'probe_fusion'])
        self.assertEqual(self.raw, before_raw)
        self.assertEqual(self.prefiltered, before_filtered)
        self.assertEqual(self.planner.progress, before_progress)
        self.assertEqual(fused['probe_views'][0]['description'], 'Filtered chair')
        self.assertEqual(fused['probe_regions'][0]['description'], 'Full regional evidence')
        self.assertEqual(len(fused['probe_doors']), 1)
        self.assertEqual(fused['probe_doors'][0]['appearance'], 'FINAL_FULL_DOOR')
        self.assertEqual(fused['probe_doors'][0]['distance'], 3.)

    def test_invalid_prefiltered_tags_rejected_before_any_fusion_request(self):
        self.prefiltered['views'][0]['tags'].append('invented entrance')
        with self.assertRaises(ValueError):
            self.planner.fuse_probe(EVIDENCE, self.raw, {'id': 'probe'}, {}, {'returned': True},
                                   pose_delta=self.delta, prefiltered=self.prefiltered)
        self.assertEqual([call['stage'] for call in self.client.calls], ['decompose'])


if __name__ == '__main__':
    unittest.main()
