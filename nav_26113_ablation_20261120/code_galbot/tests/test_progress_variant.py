"""Inherited memory/motion contracts adapted to v6 task-ID progress."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from spatialvln.planner import (Planner, bounded_memory, compact_motion, progress_index,
                                MEMORY_MAX_WORDS, MEMORY_MAX_CHARACTERS)
from test_planner import FakeClient, EVIDENCE, CANDIDATES


class RecordingClient(FakeClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.systems = []

    def json(self, system, data, stage, max_tokens):
        self.systems.append((stage, system))
        return super().json(system, data, stage, max_tokens)


class ProgressVariantTests(unittest.TestCase):
    def planner(self, client):
        planner = Planner(client, 'Approach the sculpture, then enter the doorway.', parallel=False)
        self.addCleanup(planner.close)
        return planner

    def test_decomposition_schema_retry_is_bounded_and_preserves_instruction(self):
        client = RecordingClient(responses={'decompose': [{'waypoint_tasks': 'invalid'}]})
        planner = self.planner(client)
        calls = [call for call in client.calls if call['stage'] == 'decompose']
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]['data']['instruction'], calls[1]['data']['instruction'])
        self.assertIn('format_error', calls[1]['data'])
        self.assertIsInstance(planner.tasks['waypoint_tasks'], list)
        invalid = RecordingClient(responses={'decompose': [{'stop_condition': ''}]*3})
        with self.assertRaisesRegex(ValueError, 'after 2 attempts'):
            Planner(invalid, 'Synthetic instruction')
        self.assertEqual(len(invalid.calls), 2)
        self.assertEqual(len(invalid.responses['decompose']), 1)

    def test_progress_accepts_only_legal_integer_or_digit_string(self):
        for value, expected in [(0, 0), (3, 3), ('0', 0), ('3', 3), (' 02 ', 2)]:
            with self.subTest(value=value):
                self.assertEqual(progress_index(value, 3), expected)
        for invalid in [True, False, -1, 4, 1.0, '1.0', '1e0', '-1', '+1', '4',
                        '', 'one', '１', None, [], {'index': 1}]:
            with self.subTest(invalid=invalid):
                self.assertIsNone(progress_index(invalid, 3))

    def test_rejected_progress_is_preserved_instead_of_clamped_to_completion(self):
        client = RecordingClient(responses={'progress': [
            {'progress': {'waypoint_index': 999, 'region_index': True}}]*2})
        planner = self.planner(client)
        planner.prepare(EVIDENCE, {'actual_distance': 2.})
        self.assertEqual(planner.progress, {'waypoint_index': 0, 'region_index': 0})
        self.assertTrue(all(field['status'] == 'invalid_preserved'
                            for field in planner.progress_audit[-1]['fields'].values()))

    def test_memory_bounds_keep_last_completed_task_sentence(self):
        completion = 'Completed the approach beside the sculpture; the doorway is now visible.'
        original = 'Old observed corridor fact. '*80+completion
        bounded = bounded_memory(original)
        self.assertLessEqual(len(bounded.split()), MEMORY_MAX_WORDS)
        self.assertLessEqual(len(bounded), MEMORY_MAX_CHARACTERS)
        self.assertTrue(bounded.endswith(completion))
        self.assertIn('…', bounded)
        self.assertEqual(bounded_memory('  Passage observed.  '), 'Passage observed.')

    def test_oversized_single_sentence_preserves_marked_suffix_and_character_bound(self):
        for text in [('old '*300)+'completed', ('地标'*900)+'完成']:
            bounded = bounded_memory(text)
            self.assertLessEqual(len(bounded.split()), MEMORY_MAX_WORDS)
            self.assertLessEqual(len(bounded), MEMORY_MAX_CHARACTERS)
            self.assertTrue(bounded.startswith('… '))
            self.assertTrue(bounded.endswith('completed' if text.endswith('completed') else '完成'))

    def test_prepare_and_fusion_enforce_memory_limits(self):
        oversized = 'Observed a corridor. '*100+'Approach completed.'
        client = RecordingClient(responses={
            'memory': [{'memory': {'regions': oversized, 'waypoints': oversized}}],
            'probe_fusion': [{'memory': {'regions': oversized, 'waypoints': oversized}}],
        })
        planner = self.planner(client)
        planner.prepare(EVIDENCE, {})
        for value in planner.memory.values():
            self.assertLessEqual(len(value.split()), 100)
            self.assertTrue(value.endswith('Approach completed.'))
        result = planner.fuse_probe(EVIDENCE, EVIDENCE, CANDIDATES[0], {}, {'returned': True})
        self.assertEqual(result['fusion']['memory'], planner.memory)
        self.assertTrue(all(len(value.split()) <= 100 for value in planner.memory.values()))

    def test_progress_audit_records_raw_types_evidence_and_does_not_feed_policy(self):
        evidence = {'waypoint': {'completion_evidence': 'AUDIT_ONLY_FACT', 'missing_cue': ''},
                    'region': {'completion_evidence': '',
                               'missing_cue': 'Crossing not seen'}}
        client = RecordingClient(responses={'progress': [{
            'active_tasks': {'waypoint': {'id': 'W_DONE', 'task_text': 'ALL TASKS COMPLETE'},
                             'region': {'id': 'R0', 'task_text': 'Enter the room'}},
            'progress_evidence': evidence}]})
        with tempfile.TemporaryDirectory() as directory:
            client.audit_path = Path(directory)/'api_requests.jsonl'
            planner = self.planner(client)
            planner.prepare(EVIDENCE, {'actual_distance': .25, 'primitive_actions': ['move_forward']})
            record = json.loads((Path(directory)/'progress_audit.jsonl').read_text())
        self.assertEqual(planner.progress['waypoint_index'], 1)
        self.assertEqual(record['fields']['waypoint_index']['raw_value'],
                         {'id': 'W_DONE', 'task_text': 'ALL TASKS COMPLETE'})
        self.assertEqual(record['fields']['waypoint_index']['raw_type'], 'dict')
        self.assertEqual(record['fields']['waypoint_index']['status'], 'accepted_task_id')
        self.assertEqual(record['model_progress_evidence'], evidence)
        self.assertEqual(record['executed_motion']['actual_distance'], .25)
        self.assertEqual(len(record['current_observations']), 12)
        self.assertNotIn('AUDIT_ONLY_FACT', json.dumps(planner._base()))

    def test_missing_progress_never_advances_from_distance_or_action_count(self):
        client = RecordingClient(responses={'progress': [{}, {}]})
        planner = self.planner(client)
        planner.prepare(EVIDENCE, {'actual_distance': 100., 'primitive_actions': ['move_forward']*400})
        self.assertEqual(planner.progress, {'waypoint_index': 0, 'region_index': 0})
        self.assertTrue(all(field['status'] == 'invalid_preserved'
                            for field in planner.progress_audit[-1]['fields'].values()))

    def test_motion_compaction_keeps_measured_facts_and_original_action_log(self):
        motion = {'actual_distance': .4, 'heading_change_degrees': 15.,
                  'primitive_actions': ['turn_left', 'move_forward', 'move_forward'],
                  'return': {'primitive_actions': ['move_forward'], 'returned': False}}
        original = copy.deepcopy(motion)
        compact = compact_motion(motion)
        self.assertEqual(motion, original)
        self.assertEqual(compact['primitive_action_count'], 3)
        self.assertEqual(compact['return']['primitive_action_count'], 1)
        self.assertEqual(compact['actual_distance'], .4)
        client = RecordingClient(responses={'progress': [{}]})
        planner = self.planner(client)
        planner.remember_action(CANDIDATES[0], motion)
        planner.prepare(EVIDENCE, motion)
        planner.waypoint(EVIDENCE, CANDIDATES)
        self.assertEqual(planner.history[0]['motion']['primitive_actions'], original['primitive_actions'])
        reasoning_data = [call['data'] for call in client.calls if call['stage'] != 'decompose']
        self.assertNotIn('primitive_actions', json.dumps(reasoning_data))
        self.assertIn('primitive_action_count', json.dumps(reasoning_data))

    def test_prompt_contract_distinguishes_approach_and_observed_transition(self):
        client = RecordingClient(responses={'progress': [{}]})
        planner = self.planner(client)
        planner.prepare(EVIDENCE, {})
        planner.decide(EVIDENCE, CANDIDATES)
        prompts = dict(client.systems)
        for stage in ('decompose', 'memory', 'progress', 'waypoint', 'region'):
            self.assertIn('NONTERMINAL', prompts[stage])
            self.assertIn('same-room travel', prompts[stage])
        self.assertIn('override stale negative', prompts['memory'])
        self.assertIn('completion_evidence', prompts['progress'])
        self.assertIn('active_tasks', prompts['progress'])
        self.assertIn('task_text', prompts['progress'])


if __name__ == '__main__':
    unittest.main()
