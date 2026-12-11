import copy
import threading
import unittest

from spatialvln.planner import Planner, validate_partition_filter
from test_compact_filter import evidence
from test_sequential_variant import SequentialClient, INSTRUCTION


class ParallelClient(SequentialClient):
    def __init__(self, failure=None):
        super().__init__()
        self.barrier = threading.Barrier(4)
        self.part_calls = []
        self.finished = []
        self.failure = failure

    def json(self, system, data, stage, max_tokens):
        if stage != 'filter_compact_part':
            return super().json(system, data, stage, max_tokens)
        assigned = tuple(data['assigned_view_indices'])
        if 'format_error' not in data:
            self.barrier.wait(timeout=2)
        self.part_calls.append(copy.deepcopy(data))
        if self.failure == 'transport' and assigned == (11, 0, 1):
            self.finished.append(assigned)
            raise RuntimeError('Synthetic transport failure')
        result = {'views': [{'view_index': index, 'description': 'Observed room.',
                             'remove_tag_indices': [1] if index == 0 else []}
                            for index in assigned]}
        if self.failure == 'schema' and assigned == (11, 0, 1):
            result['views'].pop()
        self.finished.append(assigned)
        return result


class ParallelFilterTests(unittest.TestCase):
    def make(self, client):
        planner = Planner(client, INSTRUCTION, compact_filter=True, filter_workers=4)
        self.addCleanup(planner.close)
        return planner

    def test_requests_overlap_read_full_context_and_join_all_views_atomically(self):
        client = ParallelClient()
        planner = self.make(client)
        raw = evidence()
        before = copy.deepcopy(raw)
        result = planner._filter_observation(raw)
        self.assertEqual(raw, before)
        self.assertEqual(len(client.part_calls), 4)
        self.assertEqual(set(client.finished), {(11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10)})
        self.assertTrue(all(len(call['evidence']['views']) == 12 for call in client.part_calls))
        self.assertEqual([v['view_index'] for v in result['views']], list(range(12)))
        self.assertEqual(result['views'][0]['tags'], ['Chair'])
        self.assertEqual(result['doors'], [raw['doors'][1]])
        self.assertEqual(planner.filter_audit[-1]['status'], 'accepted')
        self.assertEqual(planner.progress, {'waypoint_index': 0, 'region_index': 0})

    def test_bad_partition_retries_then_full_fallback_without_partial_merge(self):
        client = ParallelClient('schema')
        planner = self.make(client)
        raw = evidence()
        result = planner._filter_observation(raw)
        self.assertEqual(len(client.part_calls), 5)
        self.assertEqual(planner.filter_audit[-1]['status'], 'fallback_full_v6')
        self.assertIn('filter', [call['stage'] for call in client.calls])
        # The invalid shard's requested deletion is never applied to raw input.
        self.assertEqual(raw['views'][0]['tags'], ['Chair', 'Door'])
        self.assertEqual(len(result['views']), 12)

    def test_transport_error_joins_other_requests_and_preserves_error_type(self):
        client = ParallelClient('transport')
        planner = self.make(client)
        with self.assertRaisesRegex(RuntimeError, 'Synthetic transport failure'):
            planner._filter_observation(evidence())
        self.assertEqual(len(client.finished), 4)
        self.assertEqual(planner.filter_audit[-1]['status'], 'request_error')
        self.assertEqual(planner.progress, {'waypoint_index': 0, 'region_index': 0})

    def test_parallel_flag_rejects_invalid_counts(self):
        for value in (0, 2, True, 4.0):
            with self.assertRaises(ValueError):
                Planner(ParallelClient(), INSTRUCTION, compact_filter=True, filter_workers=value)


class ParallelFullClient(ParallelClient):
    def json(self, system, data, stage, max_tokens):
        if stage != 'filter_part':
            return super().json(system, data, stage, max_tokens)
        response = super().json(system, data, 'filter_compact_part', max_tokens)
        originals = {view['view_index']: view for view in data['evidence']['views']}
        for view in response['views']:
            removed = set(view.pop('remove_tag_indices'))
            view['tags'] = [tag for i, tag in enumerate(originals[view['view_index']]['tags']) if i not in removed]
        return response


class ParallelFullFilterTests(ParallelFilterTests):
    def make(self, client):
        client.__class__ = ParallelFullClient
        planner = Planner(client, INSTRUCTION, compact_filter=False, filter_workers=4)
        self.addCleanup(planner.close)
        return planner

    def test_exact_ram_subset_validation_rejects_invention_and_wrong_types(self):
        source = {view['view_index']: view for view in evidence()['views'][:3]}
        good = {'views': [{'view_index': i, 'description': 'Observed room.', 'tags': list(v['tags'])}
                          for i, v in source.items()]}
        self.assertEqual(validate_partition_filter(good, source), [])
        for tags in (['hallucinated object'], [True], [{'bad': 'tag'}], ['Chair', 'Chair']):
            bad = copy.deepcopy(good)
            bad['views'][0]['tags'] = tags
            self.assertTrue(validate_partition_filter(bad, source))


if __name__ == '__main__':
    unittest.main()
