"""Controller/evaluator regressions; run with python -m unittest discover -s tests."""
import math
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from spatialvln.controller import Controller, depth_obstacles, front_corridor_blocked, wrap
from spatialvln.evaluation import evaluate


def depth_at_heights(*heights):
    """Sparse 90-degree metric depth measurements of surfaces at known heights."""
    depth = np.zeros((256, 256), dtype=np.float32)
    for index, height in enumerate(heights):
        depth[240, 128+2*index] = (1.25-height)*128/(240-128)
    return depth


class FakeSim:
    """An odometry-only planar simulator with a guarded evaluator backend."""

    def __init__(self, heading=0.0):
        self.position = np.array([1.0, 0.0, -2.0])
        self.heading = heading
        self.positions = [self.position.tolist()]
        self.actions = []
        self.path_length = 0.0
        self.eval_allowed = False
        self.block_forward = False
        self.depth_value = 10.0

    @property
    def sim(self):
        if not self.eval_allowed:
            raise AssertionError('Privileged simulator backend accessed during policy rollout')
        return types.SimpleNamespace(pathfinder=self)

    def find_path(self, path):
        path.geodesic_distance = float(np.linalg.norm(path.requested_start-path.requested_end))
        return True

    def pose(self):
        return self.position.copy(), self.heading

    def observe_front_depth(self):
        return np.full((32, 32), self.depth_value, dtype=np.float32)

    def step(self, action):
        previous = self.position.copy()
        collision = False
        if action == 'turn_left':
            self.heading = wrap(self.heading + math.radians(15))
        elif action == 'turn_right':
            self.heading = wrap(self.heading - math.radians(15))
        elif action == 'move_forward':
            collision = self.block_forward
            if not collision:
                self.position += 0.25*np.array([-math.sin(self.heading), 0., -math.cos(self.heading)])
        else:
            raise ValueError(action)
        self.actions.append(action)
        self.positions.append(self.position.tolist())
        self.path_length += float(np.linalg.norm(self.position-previous))
        return collision


class ControllerGeometryTests(unittest.TestCase):
    def test_physical_probe_return_reverses_mixed_turns(self):
        sim = FakeSim(heading=math.radians(67))
        controller = Controller(sim)
        origin, origin_heading = sim.pose()
        outbound = ['turn_left', 'turn_left', 'move_forward', 'move_forward',
                    'turn_right', 'move_forward']
        for action in outbound:
            sim.step(action)
        report = controller.return_probe(origin, origin_heading, outbound)
        self.assertTrue(report['returned'])
        self.assertLess(report['position_error'], 1e-10)
        self.assertLess(report['heading_error_degrees'], 1e-10)
        self.assertAlmostEqual(sim.path_length, 1.5)
        self.assertEqual(len(sim.actions), 2*len(outbound)+24)
        self.assertEqual(len(sim.positions), len(sim.actions)+1)

    def test_failed_physical_return_is_reported_without_teleporting(self):
        sim = FakeSim()
        origin, heading = sim.pose()
        outbound = ['move_forward']*4
        for action in outbound:
            sim.step(action)
        sim.block_forward = True
        report = Controller(sim).return_probe(origin, heading, outbound)
        self.assertFalse(report['returned'])
        self.assertAlmostEqual(report['position_error'], 1.0)
        self.assertAlmostEqual(sim.path_length, 1.0)

    def test_execute_preserves_return_reserve_during_turns(self):
        sim = FakeSim()
        controller = Controller(sim, max_actions=30)
        controller.execute({'bearing': math.pi, 'distance': 1.0}, reserve=25)
        self.assertEqual(controller.remaining, 25)
        self.assertEqual(sim.path_length, 0.0)

    def test_depth_obstacle_blocks_motion(self):
        sim = FakeSim()
        sim.depth_value = 0.2
        report = Controller(sim).execute({'bearing': 0., 'distance': 2.0})
        self.assertTrue(report['depth_blocked'])
        self.assertFalse(sim.actions)

    def test_zero_waypoint_distance_does_not_move(self):
        sim = FakeSim()
        Controller(sim).execute({'bearing': 0., 'distance': 0.})
        self.assertFalse(sim.actions)

    def test_backprojection_sees_low_obstacle_below_old_safety_band(self):
        depth = np.full((256, 256), 10., np.float32)
        depth[230:256, 116:140] = .7
        self.assertTrue((depth[int(256*.35):int(256*.70)] == 10.).all())
        points = depth_obstacles(depth)
        near = points[points[:, 0] < 1.]
        self.assertGreater(len(near), 0)
        self.assertTrue(np.allclose(near[:, 0], .7))
        self.assertLess(float(np.max(np.abs(near[:, 1]))), .1)

    def test_collision_feedback_records_near_attempt_and_changes_heading(self):
        sim = FakeSim()
        sim.block_forward = True
        motion = Controller(sim).execute({'bearing': 0., 'distance': 2.})
        self.assertEqual(motion['collision_count'], 2)
        blocked = motion['blocked_directions']
        self.assertEqual(len(blocked), 2)
        for item in blocked:
            self.assertAlmostEqual(float(np.linalg.norm(np.array(item['attempted_position'])-
                                                       np.array(item['position']))), .25)
        self.assertGreaterEqual(abs(wrap(blocked[1]['heading']-blocked[0]['heading'])), math.radians(22))

    def test_reversible_probe_dynamically_reserves_every_inverse_action(self):
        sim = FakeSim()
        origin, heading = sim.pose()
        controller = Controller(sim, max_actions=40)
        motion = controller.execute({'bearing': 0., 'distance': 10.}, reversible=True)
        self.assertGreaterEqual(controller.remaining, len(motion['primitive_actions'])+24)
        report = controller.return_probe(origin, heading, motion['primitive_actions'])
        self.assertTrue(report['returned'])
        self.assertLessEqual(len(sim.actions), 40)

    def test_recent_depth_points_follow_odometry_when_low_obstacle_leaves_view(self):
        sim = FakeSim()
        controller = Controller(sim)
        depth = np.full((256, 256), 10., np.float32)
        depth[230:256, 126:130] = .7
        position, heading = sim.pose()
        controller._local_obstacles(depth, position, heading)
        position[2] -= .5
        recent = controller._local_obstacles(np.full_like(depth, 10.), position, 0.)
        self.assertTrue(np.any(np.abs(recent[:, 0]-.2) < 1e-5))
        rotated = controller._local_obstacles(np.full_like(depth, 10.), position, math.pi/2)
        self.assertTrue(np.any(np.abs(rotated[:, 1]+.2) < 1e-5))

    def test_post_turn_safety_ignores_cached_obstacle_behind_robot(self):
        sim = FakeSim()
        controller = Controller(sim)
        depth = np.full((256, 256), 10., np.float32)
        depth[230:256, 126:130] = .7
        position, heading = sim.pose()
        controller._local_obstacles(depth, position, heading)
        position[2] -= 1.
        recent = controller._local_obstacles(np.full_like(depth, 10.), position, heading)
        self.assertTrue((recent[:, 0] < 0).all())
        self.assertFalse(front_corridor_blocked(recent, controller.clearance))
        self.assertTrue(front_corridor_blocked(np.array([[.2, 0.]]), controller.clearance))

    def test_18cm_step_is_within_configured_robot_capability(self):
        depth = depth_at_heights(.18)
        self.assertEqual(depth_obstacles(depth).shape, (0, 2))
        sim = FakeSim()
        controller = Controller(sim)
        position, heading = sim.pose()
        points = controller._local_obstacles(depth, position, heading)
        self.assertFalse(front_corridor_blocked(points, controller.clearance))
        self.assertEqual(controller.metadata['max_step_height_m'], .20)

    def test_23cm_step_remains_an_obstacle(self):
        depth = depth_at_heights(.23)
        self.assertEqual(depth_obstacles(depth).shape, (1, 2))
        sim = FakeSim()
        controller = Controller(sim)
        position, heading = sim.pose()
        controller._local_obstacles(depth, position, heading)
        position[2] -= float(depth[240, 128])-.2
        nearby = controller._local_obstacles(np.zeros_like(depth), position, heading)
        self.assertTrue(front_corridor_blocked(nearby, controller.clearance))

    def test_45cm_bench_remains_an_obstacle(self):
        depth = depth_at_heights(.45)
        self.assertEqual(depth_obstacles(depth).shape, (1, 2))
        sim = FakeSim()
        controller = Controller(sim)
        position, heading = sim.pose()
        controller._local_obstacles(depth, position, heading)
        position[2] -= float(depth[240, 128])-.2
        nearby = controller._local_obstacles(np.zeros_like(depth), position, heading)
        self.assertTrue(front_corridor_blocked(nearby, controller.clearance))

    def test_cached_world_height_is_reclassified_after_18cm_ascent(self):
        sim = FakeSim()
        controller = Controller(sim)
        position, heading = sim.pose()
        depth = depth_at_heights(.36, .45)
        initial = controller._local_obstacles(depth, position, heading)
        self.assertEqual(len(initial), 2)
        self.assertEqual(controller._obstacle_frames[0].shape, (2, 3))
        position[1] += .18
        raised = controller._local_obstacles(np.zeros_like(depth), position, heading)
        # The old 36 cm surface is now an 18 cm step; the bench remains 27 cm high.
        self.assertEqual(len(raised), 1)
        self.assertAlmostEqual(float(raised[0, 0]), float(depth[240, 130]), places=6)
        position[1] -= .18
        descended = controller._local_obstacles(np.zeros_like(depth), position, heading)
        self.assertEqual(len(descended), 2)

    def test_step_height_tolerance_is_only_one_millimetre(self):
        points = depth_obstacles(depth_at_heights(.20, .2005, .202))
        self.assertEqual(len(points), 1)
        self.assertEqual(len(depth_obstacles(depth_at_heights(.18), max_step_height=.15)), 1)


class EvaluatorBoundaryTests(unittest.TestCase):
    def test_goal_is_only_read_by_post_rollout_evaluator_and_stop_is_required(self):
        sim = FakeSim()
        origin, _ = sim.pose()
        Controller(sim).execute({'bearing': 0., 'distance': 1.0})
        # Policy completed with a backend that would have rejected any oracle call.
        endpoint, _ = sim.pose()
        episode = {'start_position': origin, 'goals': [{'position': endpoint}]}
        sim.eval_allowed = True
        fake_habitat = types.SimpleNamespace(ShortestPath=types.SimpleNamespace)
        with patch.dict(sys.modules, {'habitat_sim': fake_habitat}):
            no_stop = evaluate(sim, episode, stopped=False)
            stopped = evaluate(sim, episode, stopped=True)
        self.assertEqual(no_stop['success'], 0.)
        self.assertEqual(no_stop['spl'], 0.)
        self.assertEqual(stopped['success'], 1.)
        self.assertAlmostEqual(stopped['spl'], 1.)
        self.assertEqual(stopped['primitive_actions'], len(sim.actions)+1)

    def test_ndtw_retains_backtracks_and_removes_only_consecutive_duplicates(self):
        sim = FakeSim()
        sim.positions = [[0.,0.,0.], [0.,0.,0.], [1.,0.,0.],
                         [1.,0.,0.], [0.,0.,0.], [2.,0.,0.]]
        sim.path_length = 4.0
        sim.eval_allowed = True
        episode = {'start_position': sim.positions[0],
                   'goals': [{'position': sim.positions[-1]}]}
        reference = [[0.,0.,0.], [1.,0.,0.], [2.,0.,0.]]
        fake_habitat = types.SimpleNamespace(ShortestPath=types.SimpleNamespace)
        with patch.dict(sys.modules, {'habitat_sim': fake_habitat}):
            result = evaluate(sim, episode, stopped=True, reference=reference)
        self.assertAlmostEqual(result['ndtw'], math.exp(-1./9.))
        self.assertAlmostEqual(result['spl'], 0.5)


if __name__ == '__main__':
    unittest.main()
