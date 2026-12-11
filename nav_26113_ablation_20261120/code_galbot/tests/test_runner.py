"""Frozen-manifest and failure-accounting tests without models, API or Habitat."""
from concurrent.futures import Future
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from spatialvln import runner


class FakePool:
    outcomes = {}
    submitted = []
    ports = []

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, function, job):
        episode_id = str(job[1]['episode_id'])
        self.submitted.append(episode_id)
        self.ports.append(job[0]['perception_port'])
        future = Future()
        outcome = self.outcomes[episode_id]
        if isinstance(outcome, Exception):
            future.set_exception(outcome)
        else:
            future.set_result(outcome)
        return future


class RunnerManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root/'episodes.json.gz'
        self.manifest = self.root/'manifest.json'
        self.output = self.root/'output'
        # Minimal fixture episodes; no real benchmark goals or labels are read.
        payload = {'episodes': [{'episode_id': 1}, {'episode_id': 2}]}
        self.dataset.write_bytes(gzip.compress(json.dumps(payload).encode()))
        self.reference = self.root/'episodes_gt.json.gz'
        self.reference.write_bytes(gzip.compress(json.dumps({str(i): {'locations': [[0.,0.,0.],[1.,0.,0.]]}
                                                            for i in (1,2)}).encode()))
        self.hash = hashlib.sha256(self.dataset.read_bytes()).hexdigest()
        self.write_manifest(['1', '2'])
        FakePool.submitted = []
        FakePool.ports = []
        FakePool.outcomes = {}

    def tearDown(self):
        self.temporary.cleanup()

    def write_manifest(self, ids, dataset_hash=None):
        self.manifest.write_text(json.dumps({'episode_ids': ids,
                                             'dataset_sha256': dataset_hash or self.hash}))

    def run_main(self, *extra):
        arguments = ['runner', '--manifest', str(self.manifest), '--dataset', str(self.dataset),
                     '--output', str(self.output), '--workers', '2']+list(extra)
        with patch('sys.argv', arguments), patch.object(runner, 'ProcessPoolExecutor', FakePool), \
                patch.object(runner, 'freeze_perception_services',
                             side_effect=lambda config, ports, source: {str(p): {'fixture_source': source} for p in ports}), \
                patch('sys.stdout', new_callable=io.StringIO), patch('sys.stderr', new_callable=io.StringIO):
            runner.main()

    @staticmethod
    def complete(episode_id, success=1.):
        return {'episode_id': str(episode_id), 'status': 'complete', 'episode_seconds': 10.,
                'timing': {'perception': 3., 'perception_queue': 1., 'execution': 1.},
                'metrics': {'success': success, 'spl': success, 'navigation_error': 1.,
                            'oracle_success': 1., 'ndtw': .5, 'sdtw': .5*success,
                            'primitive_actions': 10, 'stop_called': True}}

    def test_resume_freezes_evaluator_reference_hash(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        self.run_main()
        config = json.loads((self.output/'config.json').read_text())
        self.assertEqual(config['reference_sha256'], hashlib.sha256(self.reference.read_bytes()).hexdigest())
        self.reference.write_bytes(gzip.compress(json.dumps({str(i): {'locations': [[0.,0.,0.],[2.,0.,0.]]}
                                                            for i in (1,2)}).encode()))
        FakePool.submitted = []
        with self.assertRaisesRegex(ValueError, 'config changed'):
            self.run_main('--resume')
        self.assertEqual(FakePool.submitted, [])

    def test_cli_freezes_environment_perception_settings(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        with patch.dict(os.environ, {'SPATIALVLN_ATTENTION': 'flash_prefill',
                                     'SPATIALVLN_INFERENCE_OPTIMIZATIONS': '1',
                                     'SPATIALVLN_BATCH_SIZE': '12'}):
            self.run_main()
        config = json.loads((self.output/'config.json').read_text())
        self.assertEqual(config['attention_backend'], 'flash_prefill')
        self.assertIs(config['inference_optimizations'], True)
        self.assertEqual(config['perception_batch_size'], 12)

    def test_sparse_and_transport_settings_are_frozen_for_resume(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        self.run_main('--sparse-filter', '--api-direct')
        config = json.loads((self.output/'config.json').read_text())
        self.assertIs(config['sparse_filter'], True)
        self.assertIs(config['api_direct'], True)
        with self.assertRaisesRegex(ValueError, 'config changed'):
            self.run_main('--resume', '--sparse-filter')

    def test_sparse_rejects_incompatible_filter_options_before_work(self):
        for extra in (('--compact-filter',), ('--filter-workers', '4')):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.run_main('--sparse-filter', *extra)
        self.assertEqual(FakePool.submitted, [])

    def test_fixed_kv_environment_is_frozen_and_cli_can_disable_it(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        with patch.dict(os.environ, {'SPATIALVLN_FIXED_KV_CACHE': '1'}):
            self.run_main('--no-fixed-kv-cache')
            self.assertIs(json.loads((self.output/'config.json').read_text())['fixed_kv_cache'], False)
            with self.assertRaisesRegex(ValueError, 'config changed'):
                self.run_main('--resume')

    def test_explicit_runtime_cli_overrides_environment_defaults(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        with patch.dict(os.environ, {'SPATIALVLN_ATTENTION': 'flash_prefill',
                                     'SPATIALVLN_INFERENCE_OPTIMIZATIONS': '1',
                                     'SPATIALVLN_BATCH_SIZE': '12'}):
            self.run_main('--attention-backend', 'eager', '--no-inference-optimizations',
                          '--perception-batch-size', '4')
        config = json.loads((self.output/'config.json').read_text())
        self.assertEqual(config['attention_backend'], 'eager')
        self.assertIs(config['inference_optimizations'], False)
        self.assertEqual(config['perception_batch_size'], 4)

    def test_resume_rejects_changed_backend_memory_or_batch_environment(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        defaults = {'SPATIALVLN_ATTENTION': 'eager', 'SPATIALVLN_INFERENCE_OPTIMIZATIONS': '0',
                    'SPATIALVLN_BATCH_SIZE': '4'}
        with patch.dict(os.environ, defaults):
            self.run_main()
        original = (self.output/'config.json').read_bytes()
        for key, value in [('SPATIALVLN_ATTENTION', 'flash_prefill'),
                           ('SPATIALVLN_INFERENCE_OPTIMIZATIONS', '1'),
                           ('SPATIALVLN_BATCH_SIZE', '12')]:
            with self.subTest(setting=key), patch.dict(os.environ, dict(defaults, **{key: value})):
                FakePool.submitted = []
                with self.assertRaisesRegex(ValueError, 'config changed'):
                    self.run_main('--resume')
                self.assertEqual(FakePool.submitted, [])
                self.assertEqual((self.output/'config.json').read_bytes(), original)

    def test_invalid_runtime_environment_is_rejected_before_workers(self):
        defaults = {'SPATIALVLN_ATTENTION': 'eager', 'SPATIALVLN_INFERENCE_OPTIMIZATIONS': '0',
                    'SPATIALVLN_BATCH_SIZE': '4'}
        for key, value in [('SPATIALVLN_ATTENTION', 'unknown'),
                           ('SPATIALVLN_INFERENCE_OPTIMIZATIONS', 'true'),
                           ('SPATIALVLN_BATCH_SIZE', '0'), ('SPATIALVLN_BATCH_SIZE', 'not-an-int')]:
            with self.subTest(setting=key, value=value), patch.dict(os.environ, dict(defaults, **{key: value})):
                with self.assertRaises(SystemExit) as error:
                    self.run_main()
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(FakePool.submitted, [])

    def test_missing_reference_does_not_silently_change_metrics(self):
        self.reference.write_bytes(gzip.compress(json.dumps({'1': {'locations': [[0.,0.,0.]]}}).encode()))
        with self.assertRaisesRegex(ValueError, 'reference trajectory'):
            self.run_main()
        self.assertEqual(FakePool.submitted, [])

    def test_duplicate_ids_rejected_before_workers_start(self):
        self.write_manifest(['1', '1'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.run_main()
        self.assertEqual(FakePool.submitted, [])

    def test_dataset_hash_is_frozen(self):
        self.write_manifest(['1', '2'], 'incorrect_hash')
        with self.assertRaisesRegex(ValueError, 'frozen manifest'):
            self.run_main()
        self.assertEqual(FakePool.submitted, [])

    def test_unavailable_id_is_not_silently_dropped(self):
        self.write_manifest(['1', 'missing'])
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            self.run_main()
        self.assertEqual(FakePool.submitted, [])

    def test_failed_episode_stays_in_requested_denominator(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': RuntimeError('synthetic worker failure')}
        with self.assertRaises(SystemExit) as error:
            self.run_main()
        self.assertEqual(error.exception.code, 1)
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['requested'], 2)
        self.assertEqual(summary['completed'], 1)
        self.assertFalse(summary['evaluation_complete'])
        self.assertEqual(summary['successes_over_requested'], .5)
        self.assertNotIn('metrics', summary)
        self.assertIn('metrics_completed_only', summary)
        self.assertEqual(summary['errors'][0]['episode_id'], '2')
        self.assertEqual(set(FakePool.submitted), {'1', '2'})

    def test_complete_summary_and_resume_use_same_frozen_membership(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2', success=0.)}
        self.run_main()
        for episode_id, result in FakePool.outcomes.items():
            runner.write_json(self.output/'episodes'/episode_id/'result.json', result)
        FakePool.submitted = []
        self.run_main('--resume')
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['episode_ids'], ['1', '2'])
        self.assertEqual(summary['completed'], 2)
        self.assertTrue(summary['evaluation_complete'])
        self.assertEqual(summary['metrics']['success'], .5)
        self.assertEqual(summary['mean_stage_seconds']['perception_queue'], 1.)
        self.assertEqual(FakePool.submitted, [])

    def test_json_rejects_nonfinite_metrics_instead_of_emitting_invalid_json(self):
        with self.assertRaises(ValueError):
            runner.write_json(self.root/'bad.json', {'navigation_error': float('inf')})
        self.assertFalse((self.root/'bad.json').exists())

    def test_resume_rejects_result_for_different_episode(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        self.run_main()
        runner.write_json(self.output/'episodes'/'1'/'result.json', self.complete('2'))
        FakePool.submitted = []
        with self.assertRaisesRegex(ValueError, 'episode_id'):
            self.run_main('--resume')
        self.assertEqual(FakePool.submitted, [])

    def test_replica_ports_are_assigned_across_jobs(self):
        FakePool.outcomes = {'1': self.complete('1'), '2': self.complete('2')}
        self.run_main('--perception-ports', '18765,18766')
        self.assertEqual(FakePool.ports, [18765, 18766])

    def test_disconnected_evaluation_fails_explicitly_before_nonfinite_json(self):
        from spatialvln.evaluation import evaluate
        backend = types.SimpleNamespace(pathfinder=types.SimpleNamespace(find_path=lambda path: False))
        simulator = types.SimpleNamespace(sim=backend, positions=[[0., 0., 0.]],
                                         path_length=0., actions=[])
        episode = {'start_position': [0., 0., 0.], 'goals': [{'position': [1., 0., 0.]}]}
        with patch.dict('sys.modules', {'habitat_sim': types.SimpleNamespace(ShortestPath=types.SimpleNamespace)}):
            with self.assertRaisesRegex(RuntimeError, 'disconnected goal'):
                evaluate(simulator, episode, stopped=True)


if __name__ == '__main__':
    unittest.main()
