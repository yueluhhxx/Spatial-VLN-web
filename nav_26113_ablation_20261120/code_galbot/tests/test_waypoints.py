"""Regression checks for the CWP/Habitat angle convention and periodic NMS."""
import math
import unittest

import numpy as np

from spatialvln.waypoints import heatmap_candidates


class CandidateDecodingTest(unittest.TestCase):
    def test_clockwise_prediction_becomes_left_positive_sensor_bearing(self):
        heatmap = np.zeros((120, 12))
        heatmap[90, 7] = 1.0  # 270 degrees clockwise = 90 degrees left
        candidate = heatmap_candidates(heatmap)[0]
        self.assertAlmostEqual(candidate["bearing"], math.pi / 2)
        self.assertEqual(candidate["view_index"], 3)
        self.assertEqual(candidate["distance"], 2.0)

    def test_nms_wraps_angle_but_not_distance_axis(self):
        heatmap = np.zeros((120, 12))
        heatmap[119, 2] = 0.8
        heatmap[1, 2] = 0.7  # same direction across the panorama seam
        heatmap[119, 11] = 0.6  # sufficiently far in distance; not circular
        candidates = heatmap_candidates(heatmap)
        self.assertEqual(len(candidates), 2)
        self.assertEqual([c["distance"] for c in candidates], [0.75, 3.0])

    def test_empty_and_invalid_probability_maps(self):
        self.assertEqual(heatmap_candidates(np.zeros((120, 12))), [])
        with self.assertRaises(ValueError):
            heatmap_candidates(np.zeros((12, 120)))
        with self.assertRaises(ValueError):
            heatmap_candidates(np.full((120, 12), np.nan))


if __name__ == "__main__":
    unittest.main()
