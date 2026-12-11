"""Exercise runner budgets with real local control and CPU-only fake services."""
import contextlib
from concurrent.futures import Future
import io
import json
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from spatialvln import runner
from spatialvln.controller import Controller
from test_geometry import FakeSim


class EpisodeSim(FakeSim):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(heading=math.radians(67))
        self.collision_count = 0
        self.closed = False
        self.instances.append(self)

    def reset(self, position, rotation):
        self.position = np.asarray(position, dtype=float).copy()
        self.positions = [self.position.tolist()]

    def observe(self):
        return np.zeros((12, 2, 2, 3), np.uint8), np.full((12, 2, 2), 10., np.float32)

    def close(self):
        self.closed = True


class RecordedController(Controller):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_limits = []
        self.instances.append(self)

    def _act(self, action):
        self.action_limits.append(self.max_actions)
        result = super()._act(action)
        if len(self.sim.actions) > self.max_actions:
            raise AssertionError('An executed primitive exceeded the active action limit')
        return result


class ScriptedMotionController(RecordedController):
    displacements = []

    def execute(self, waypoint, reserve=0, reversible=False):
        displacement = self.displacements.pop(0)
        before = self.sim.position.copy()
        self._act('move_forward')
        self.sim.position = before + np.array([0., 0., -displacement])
        self.sim.positions[-1] = self.sim.position.tolist()
        self.sim.path_length += displacement-.25
        return {'actual_distance': displacement, 'displacement': displacement,
                'heading_change_degrees': 0., 'primitive_actions': ['move_forward']}


class FakePredictor:
    metadata = {'fixture': True}

    def predict(self, rgb, depth):
        return [{'id': 'go', 'bearing': math.pi/2, 'distance': 1., 'view_index': 3}]


class FakePerception:
    fail_at = None
    backend = {'fixture': True, 'stream_semantics': True}

    def __init__(self, port):
        self.calls = 0

    def close(self):
        pass

    def observe(self, rgb, depth):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('synthetic probe observation failure')
        return {'views': [{'view_index': 3, 'description': 'synthetic visible space'}]}

    def start_observation(self, rgb, depth):
        semantics, complete = Future(), Future()
        try:
            raw = self.observe(rgb, depth)
            semantics.set_result(raw)
            complete.set_result(raw)
        except Exception as error:
            semantics.set_exception(error)
            complete.set_exception(error)
        return types.SimpleNamespace(semantics=semantics, complete=complete, cancel=lambda: None)


class FakePlanner:
    def __init__(self, *args, **kwargs):
        self.memory, self.odometry, self.progress = {}, {}, {}

    def prepare(self, raw, motion, prefiltered=None):
        return raw

    def _filter_observation(self, raw):
        return raw

    def decide(self, evidence, candidates):
        return {'conflict': True, 'waypoint': {'action': 'go'}}

    def exploration_region(self, evidence, decision):
        return {'region': runner.region_of(math.pi/2)}

    def fuse_probe(self, *args, **kwargs):
        return {'fixture': True}

    def waypoint(self, *args, **kwargs):
        return {'action': 'go'}

    def remember_action(self, *args):
        pass

    def close(self):
        pass


class RunnerBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = {
            'output': str(self.root), 'gpu': 0, 'waypoint_device': 'cpu',
            'perception_port': 1, 'model': 'fixture',
            'key_file': None, 'scene_root': str(self.root), 'seed': 0,
            'max_actions': 200, 'max_steps': 40, 'controller': 'depth_steer',
            'parallel_branches': False, 'exploration': True,
            'max_probe_actions': 150, 'max_stalled_steps': 8,
        }
        # There are no goals, reference paths, real episode IDs, or API credentials.
        self.episode = {'episode_id': 'synthetic', 'scene_id': 'mp3d/fixture.glb',
                        'start_position': [1., 0., -2.], 'start_rotation': [0., 0., 0., 1.],
                        'instruction': {'instruction_text': 'Synthetic instruction'}}
        EpisodeSim.instances.clear()
        RecordedController.instances.clear()
        FakePerception.fail_at = None

    def tearDown(self):
        self.temp.cleanup()

    def run_episode(self, controller=RecordedController, planner=FakePlanner):
        modules = {
            'torch': types.SimpleNamespace(set_num_threads=lambda count: None),
            'spatialvln.simulator': types.SimpleNamespace(Simulation=EpisodeSim),
            'spatialvln.waypoints': types.SimpleNamespace(WaypointPredictor=FakePredictor),
            'spatialvln.perception_service': types.SimpleNamespace(RemotePerception=FakePerception),
            'spatialvln.evaluation': types.SimpleNamespace(evaluate=lambda sim, episode, stop, reference, diagnostics_path=None:
                {'primitive_actions': len(sim.actions)+int(stop), 'stop_called': bool(stop)}),
        }
        with patch.dict('sys.modules', modules), \
                patch.object(runner, '_PREDICTOR', FakePredictor()), \
                patch.object(runner, 'ArkClient', return_value=types.SimpleNamespace(
                    calls=[], set_context=lambda **context: None)), \
                patch.object(runner, 'Planner', planner), \
                patch.object(runner, 'Controller', controller), \
                contextlib.redirect_stdout(io.StringIO()):
            return runner.run_episode((self.config, self.episode, None))

    def trace(self):
        return json.loads((self.root/'episodes'/'synthetic'/'trace.json').read_text())

    def test_global_probe_limit_and_episode_actions_are_conserved(self):
        result = self.run_episode()
        sim, controller = EpisodeSim.instances[-1], RecordedController.instances[-1]
        accounted = []
        probe_count = 0
        for row in self.trace():
            probe = row.get('probe', {})
            if 'outbound' in probe:
                actions = probe['outbound']['primitive_actions']+probe['return']['primitive_actions']
                accounted.extend(actions)
                probe_count += len(actions)
                self.assertEqual(probe['cumulative_primitive_actions'], probe_count)
            accounted.extend(row.get('motion', {}).get('primitive_actions', []))
        self.assertEqual(accounted, sim.actions)
        self.assertGreater(probe_count, 100)
        self.assertLessEqual(probe_count, 150)
        self.assertEqual(result['exploration_primitive_actions'], probe_count)
        self.assertEqual(result['metrics']['primitive_actions'], len(sim.actions))
        self.assertEqual(len(sim.actions), self.config['max_actions']-1)
        self.assertEqual(result['termination'], 'primitive_budget')
        self.assertEqual(controller.max_actions, self.config['max_actions']-1)
        self.assertLess(min(controller.action_limits), controller.max_actions)
        self.assertTrue(sim.closed)

    def test_probe_observation_error_restores_limit_and_keeps_actual_trajectory(self):
        FakePerception.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, 'synthetic probe observation failure'):
            self.run_episode()
        sim, controller = EpisodeSim.instances[-1], RecordedController.instances[-1]
        self.assertEqual(controller.max_actions, self.config['max_actions']-1)
        self.assertGreater(len(sim.actions), 0)
        self.assertLessEqual(len(sim.actions), self.config['max_probe_actions'])
        trajectory = json.loads((self.root/'episodes'/'synthetic'/'trajectory.json').read_text())
        self.assertEqual(trajectory['actions'], sim.actions)
        self.assertEqual(trajectory['episode_id'], 'synthetic')
        self.assertEqual(trajectory['scene_id'], 'mp3d/fixture.glb')
        self.assertTrue(trajectory['scene_path'].endswith('/fixture.glb'))
        self.assertTrue(trajectory['incomplete'])
        self.assertFalse(trajectory['stop'])
        metadata = json.loads((self.root/'episodes'/'synthetic'/'episode_metadata.json').read_text())
        self.assertEqual(metadata['episode_id'], 'synthetic')
        self.assertEqual(metadata['scene_id'], 'mp3d/fixture.glb')
        self.assertEqual(metadata['scene_path'], trajectory['scene_path'])
        self.assertEqual(metadata['trajectory_file'], 'trajectory.json')
        self.assertEqual(metadata['trace_file'], 'trace.json')
        attempt = json.loads((self.root/'episodes'/'synthetic'/'failed_attempt.json').read_text())
        self.assertEqual(attempt['primitive_actions'], len(sim.actions))
        self.assertEqual(attempt['exploration_primitive_actions'], len(sim.actions))
        self.assertEqual(attempt['error'], 'RuntimeError')
        self.assertGreater(attempt['elapsed_seconds'], 0)
        self.assertIn('interrupted stage', attempt['stage_timing_scope'].lower())
        self.assertTrue(sim.closed)

    def test_probe_pose_delta_uses_measured_original_body_frame(self):
        self.config['max_steps'] = 1
        self.run_episode()
        probe = self.trace()[0]['probe']
        self.assertTrue(probe['return']['returned'])
        self.assertAlmostEqual(probe['pose_delta']['forward_m'], 0., places=10)
        self.assertAlmostEqual(probe['pose_delta']['left_m'], 1., places=10)
        self.assertAlmostEqual(probe['pose_delta']['heading_change_degrees'], 90., places=10)

    def test_no_return_reobserves_at_new_pose_and_charges_outbound_actions(self):
        self.config['ablation_arm'] = 'E4'
        self.config['max_steps'] = 2
        result = self.run_episode()
        rows = self.trace()
        first = rows[0]
        self.assertEqual(first['probe']['return_mode'], 'continue_from_observed_pose')
        self.assertIsNone(first['probe']['return'])
        self.assertNotIn('executed_action', first)
        self.assertNotEqual(rows[1]['position'], first['position'])
        self.assertEqual(result['exploration_primitive_actions'], sum(
            len(row['probe']['outbound']['primitive_actions'])
            for row in rows if 'outbound' in row.get('probe', {})))

    def test_random_target_does_not_invoke_conflict_target_expert(self):
        class NoTargetExpertPlanner(FakePlanner):
            def exploration_region(self, evidence, decision):
                raise AssertionError('random target must not call the target expert')
        self.config['ablation_arm'] = 'E3'
        self.config['max_steps'] = 1
        self.run_episode(planner=NoTargetExpertPlanner)
        self.assertEqual(self.trace()[0]['probe']['region']['evidence'],
                         'Uniform random feasible waypoint')

    def test_all_review_arms_complete_one_cpu_simulated_step(self):
        for arm in runner.ABLATION_ARMS:
            with self.subTest(arm=arm):
                self.config['ablation_arm'] = arm
                self.config['max_steps'] = 1
                self.config['output'] = str(self.root / arm)
                result = self.run_episode()
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(result['high_level_steps'], 1)

    def test_probe_confirmed_stop_commits_verified_probe_motion(self):
        class StopAfterProbePlanner(FakePlanner):
            def waypoint(self, *args, **kwargs):
                return {'action': 'stop'} if kwargs.get('extra') else {'action': 'go'}
        self.config['max_steps'] = 1
        result = self.run_episode(planner=StopAfterProbePlanner)
        row = self.trace()[0]
        self.assertEqual(result['termination'], 'policy_stop')
        self.assertTrue(result['metrics']['stop_called'])
        self.assertEqual(row['executed_action'], 'stop')
        self.assertGreater(row['probe_commit']['motion']['displacement'], 0.)
        expected = (row['probe']['outbound']['primitive_actions'] +
                    row['probe']['return']['primitive_actions'] +
                    row['probe_commit']['motion']['primitive_actions'])
        self.assertEqual(EpisodeSim.instances[-1].actions, expected)

    def test_staged_runner_keeps_actual_probe_return_and_action_accounting(self):
        self.config['staged_perception'] = True
        self.config['max_steps'] = 1
        result = self.run_episode()
        row = self.trace()[0]
        self.assertEqual(row['observation_pipeline']['mode'], 'staged')
        self.assertEqual(row['probe']['observation_pipeline']['mode'], 'staged')
        self.assertTrue(row['probe']['return']['returned'])
        expected = row['probe']['outbound']['primitive_actions'] + row['probe']['return']['primitive_actions']
        self.assertEqual(result['exploration_primitive_actions'], len(expected))
        self.assertEqual(EpisodeSim.instances[-1].actions, expected + row['motion']['primitive_actions'])

    def test_staged_probe_error_counts_real_return_and_failed_probe_time(self):
        self.config['staged_perception'] = True
        FakePerception.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, 'synthetic probe observation failure'):
            self.run_episode()
        attempt = json.loads((self.root/'episodes'/'synthetic'/'failed_attempt.json').read_text())
        self.assertTrue(attempt['interrupted_probe_return']['returned'])
        self.assertGreater(attempt['completed_stage_seconds']['probe'], 0.)
        self.assertGreater(attempt['completed_stage_seconds']['waypoints'], 0.)
        self.assertGreaterEqual(attempt['elapsed_seconds'], attempt['elapsed_before_cleanup_seconds'])
        self.assertEqual(attempt['exploration_primitive_actions'], len(EpisodeSim.instances[-1].actions))

    def test_failed_return_probe_and_step_exclude_trace_persistence(self):
        clock = [0.]
        class FailedReturnController(RecordedController):
            def return_probe(inner, *args):
                result = super().return_probe(*args)
                clock[0] += 2.
                result['returned'] = False
                return result
        actual_write = runner.write_json
        def slow_write(path, value):
            actual_write(path, value)
            if Path(path).name == 'trace.json':
                clock[0] += 10.
        self.config.update(max_steps=1, staged_perception=True)
        with patch.object(runner.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(runner, 'write_json', side_effect=slow_write):
            result = self.run_episode(FailedReturnController)
        self.assertTrue(self.trace()[0]['probe_return_failed'])
        self.assertEqual(self.trace()[0]['seconds'], 2.)
        self.assertEqual(result['timing']['probe'], 2.)
        self.assertGreater(result['episode_seconds'], self.trace()[0]['seconds'])

    def test_success_is_published_only_after_cleanup_and_records_full_attempt_time(self):
        self.config.update(max_steps=1, exploration=False)
        clock, closed = [0.], []
        result_path = self.root/'episodes'/'synthetic'/'result.json'
        def close(name, seconds):
            self.assertFalse(result_path.exists(), 'Completion appeared before cleanup')
            closed.append(name); clock[0] += seconds
        with patch.object(runner.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(FakePerception, 'close', side_effect=lambda: close('perception', 3.)), \
                patch.object(FakePlanner, 'close', side_effect=lambda: close('planner', 5.)), \
                patch.object(EpisodeSim, 'close', side_effect=lambda: close('simulator', 7.)):
            result = self.run_episode()
        self.assertEqual(closed, ['perception', 'planner', 'simulator'])
        self.assertEqual(result['cleanup_seconds'], 15.)
        self.assertEqual(result['attempt_wall_seconds'], 15.)
        self.assertEqual(result['episode_seconds'], 0.)
        self.assertEqual(json.loads(result_path.read_text()), result)

    def test_cleanup_failure_cannot_leave_complete_result_and_other_resources_still_close(self):
        self.config.update(max_steps=1, exploration=False)
        error = LookupError('synthetic client cleanup failure')
        with patch.object(FakePerception, 'close', side_effect=error), \
                patch.object(FakePlanner, 'close') as planner_close:
            with self.assertRaises(LookupError) as raised:
                self.run_episode()
        self.assertIs(raised.exception, error)
        planner_close.assert_called_once()
        self.assertTrue(EpisodeSim.instances[-1].closed)
        result = json.loads((self.root/'episodes'/'synthetic'/'result.json').read_text())
        failure = json.loads((self.root/'episodes'/'synthetic'/'failed_attempt.json').read_text())
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['phase'], 'cleanup')
        self.assertEqual(failure['cleanup_errors'], [{'resource': 'perception', 'error': 'LookupError'}])

    def test_cleanup_failure_preserves_original_rollout_error(self):
        FakePerception.fail_at = 1
        with patch.object(FakePerception, 'close', side_effect=LookupError('secondary cleanup error')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic probe observation failure'):
                self.run_episode()
        failure = json.loads((self.root/'episodes'/'synthetic'/'failed_attempt.json').read_text())
        self.assertEqual(failure['error'], 'RuntimeError')
        self.assertEqual(failure['cleanup_errors'][0]['error'], 'LookupError')
        self.assertTrue(EpisodeSim.instances[-1].closed)

    def test_eight_sub_5cm_normal_moves_end_without_stop(self):
        self.config['exploration'] = False
        ScriptedMotionController.displacements = [.04]*40
        result = self.run_episode(ScriptedMotionController)
        self.assertEqual(result['termination'], 'stagnation_budget')
        self.assertEqual(result['high_level_steps'], 8)
        self.assertEqual(result['metrics']['primitive_actions'], 8)
        self.assertFalse(result['metrics']['stop_called'])

    def test_5cm_progress_resets_stagnation_and_zero_disables_guard(self):
        self.config['exploration'] = False
        ScriptedMotionController.displacements = [.04]*7+[.05]+[.04]*8
        result = self.run_episode(ScriptedMotionController)
        self.assertEqual(result['termination'], 'stagnation_budget')
        self.assertEqual(result['high_level_steps'], 16)
        self.config.update(max_steps=12, max_stalled_steps=0)
        ScriptedMotionController.displacements = [.04]*12
        result = self.run_episode(ScriptedMotionController)
        self.assertEqual(result['termination'], 'high_level_budget')
        self.assertEqual(result['high_level_steps'], 12)


if __name__ == '__main__':
    unittest.main()
