import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from spatialvln.mrt import (ACTION_NAMES, LocalDQNPolicy, LocalGrid, MapWaypointSampler,
                            SamplingConfig, build_local_dqn, fused_local_map,
                            local_training_reward, semantic_reliability, waypoint_score_map)


class MRTGeometryTests(unittest.TestCase):
    def test_semantic_threshold_is_strict_and_counts_associated_sectors(self):
        confidence = [[.5, .9], [.6, .8], [float('nan'), .8]]
        np.testing.assert_array_equal(semantic_reliability(confidence, .5, 2),
                                      [False, True, False])

    def test_score_equation_navigability_gate_and_positive_left_bins(self):
        grid = LocalGrid((5, 5), 1.)
        nav = np.ones(grid.shape, dtype=bool)
        nav[0, 2] = False
        confidence = [[.6, .7], [.5, .8], [float('nan'), .9], [.8, .9]]
        score = waypoint_score_map(nav, grid, confidence, lambda_sem=2., delta_n=2)
        self.assertEqual(score[0, 2], 0.)  # blocked even with reliable semantics
        self.assertEqual(score[1, 2], 3.)  # forward
        self.assertEqual(score[2, 1], 1.)  # left
        self.assertEqual(score[3, 2], 1.)  # back
        self.assertEqual(score[2, 3], 3.)  # right

    def test_clip_preserves_direction_and_handles_noncentral_robot(self):
        grid = LocalGrid((7, 9), .5, (2, 3))
        self.assertAlmostEqual(grid.clip_goal(10., 0.)[0], 1.)
        self.assertAlmostEqual(grid.clip_goal(10., math.pi/2)[0], 1.5)
        self.assertAlmostEqual(grid.clip_goal(10., -math.pi/2)[0], 2.5)
        rho, alpha = grid.clip_goal(10., math.pi/4)
        self.assertAlmostEqual(rho, math.sqrt(2))
        self.assertEqual(alpha, math.pi/4)
        self.assertEqual(grid.clip_goal(.4, .2), (.4, .2))

    def test_directional_fill_preserves_all_feasible_sectors(self):
        grid = LocalGrid((61, 61), .1)
        cfg = SamplingConfig(primary_count=1, max_distance=2., target_distance=1.5)
        candidates = MapWaypointSampler(cfg).sample(np.zeros(grid.shape), grid, np.ones((12, 2)))
        self.assertEqual({c['angular_bin'] for c in candidates}, set(range(12)))
        self.assertEqual(len(candidates), 12)
        self.assertTrue(all(c['clearance'] >= cfg.robot_radius+cfg.safety_margin for c in candidates))

    def test_unknown_and_disconnected_cells_never_become_candidates(self):
        grid = LocalGrid((41, 41), .1)
        occupancy = np.zeros(grid.shape)
        occupancy[:, 12] = 1  # wall disconnects the left side
        occupancy[:5, :] = -1
        candidates = MapWaypointSampler().sample(occupancy, grid, np.ones(12))
        self.assertTrue(candidates)
        self.assertTrue(all(c['cell'][1] > 12 for c in candidates))
        self.assertTrue(all(occupancy[tuple(c['cell'])] == 0 for c in candidates))
        occupancy[grid.robot_cell] = 1
        self.assertEqual(MapWaypointSampler().sample(occupancy, grid, np.ones(12)), [])

    def test_depth_fusion_uses_height_and_retains_original_goal(self):
        grid = LocalGrid((5, 5), 1.)
        occupancy = np.zeros(grid.shape)
        occupancy[4, 4] = -1
        points = [[1., 0., .5], [-1., 0., .05], [0., 1., 2.], [100., 0., .5]]
        layers, goal = fused_local_map(occupancy, points, grid, [10., math.pi/4])
        self.assertEqual(layers.shape, (3, 5, 5))
        self.assertEqual(layers[0, 1, 2], 1.)
        self.assertEqual(layers[0, 3, 2], 0.)
        self.assertEqual(layers[0, 2, 1], 0.)
        self.assertEqual(layers[0, 4, 4], 1.)
        self.assertEqual(layers[1, 2, 2], 1.)
        self.assertEqual(layers[2, 0, 0], 1.)
        self.assertEqual(goal[0], 10.)
        self.assertAlmostEqual(float(goal[1]), math.pi/4, places=6)

    def test_invalid_geometric_inputs_fail(self):
        with self.assertRaises(ValueError):
            LocalGrid((5, 5), 0.)
        with self.assertRaises(ValueError):
            LocalGrid((5, 5), 1.).clip_goal(-1., 0.)
        with self.assertRaises(ValueError):
            waypoint_score_map(np.full((5, 5), .5), LocalGrid((5, 5), 1.), [1.])


class MRTDQNInterfaceTests(unittest.TestCase):
    def test_missing_checkpoint_never_deploys_random_weights(self):
        with self.assertRaisesRegex(FileNotFoundError, 'trained local DQN'):
            LocalDQNPolicy(None)

    def test_untrained_checkpoint_is_rejected(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'untrained.pt'
            torch.save({'architecture': LocalDQNPolicy.ARCHITECTURE,
                        'training_metadata': {'trained': False}}, path)
            with self.assertRaisesRegex(ValueError, 'completed training'):
                LocalDQNPolicy(path)

    def test_untrained_network_shape_for_future_training_only(self):
        import torch
        torch.set_num_threads(1)
        network = build_local_dqn()
        with torch.no_grad():
            q = network(torch.zeros(2, 3, 64, 64), torch.tensor([[5., .5], [1., -1.]]))
        self.assertEqual(tuple(q.shape), (2, len(ACTION_NAMES)))
        self.assertTrue(torch.isfinite(q).all())

    def test_training_reward_interface_has_progress_and_terminal_events(self):
        reward, terminal = local_training_reward(2., 1.5)
        self.assertAlmostEqual(reward, .49)
        self.assertFalse(terminal)
        reward, terminal = local_training_reward(1., 0., reached=True)
        self.assertAlmostEqual(reward, 5.99)
        self.assertTrue(terminal)
        reward, terminal = local_training_reward(1., 1., collided=True)
        self.assertAlmostEqual(reward, -2.01)
        self.assertTrue(terminal)


if __name__ == '__main__':
    unittest.main()
