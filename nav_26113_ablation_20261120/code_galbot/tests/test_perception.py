"""Perception contract and geometry tests, requiring no learned checkpoints."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spatialvln.perception import (SpatialPerception, depth_to_rgb,
                                   observed_polar_grid, opening_evidence, regional_panoramas)


class Descriptor:
    identity = "test-descriptor"
    def __init__(self):
        self.calls = 0
    def describe(self, images, prompt):
        self.calls += 1
        return ["Visible room." for _ in images]


class Tagger:
    identity = "test-tagger"
    def tag(self, images):
        return [["door"] for _ in images]


class Detector:
    def detect(self, images):
        return [[{"box": [.4, .1, .6, .9], "confidence": .9}] for _ in images]


class TestPerception(unittest.TestCase):
    def test_region_stitch_order_preserves_camera_bearings(self):
        rgb = np.stack([np.full((48, 48, 3), i, np.uint8) for i in range(12)])
        front = np.asarray(regional_panoramas(rgb)[0])
        self.assertEqual(list(front[0, [0, front.shape[1]//2, -1], 0]), [1, 0, 11])

    def test_depth_encoding_is_millimetres(self):
        rgb = np.asarray(depth_to_rgb(np.array([[0, 1, 3.75]], np.float32)))
        recovered = rgb[..., 0].astype(int)//4*1024 + rgb[..., 1].astype(int)//8*32 + rgb[..., 2].astype(int)//8
        # Red stores high bits; green stores the following five bits.
        self.assertEqual(list(recovered[0]), [0, 1000, 3750])

    def test_grid_does_not_assume_invalid_or_unobserved_space_is_free(self):
        depth = np.full((12, 48, 48), 2.0, np.float32)
        depth[1] = 0
        grid, clearance = observed_polar_grid(depth)
        self.assertEqual(grid.shape, (120, 12))
        self.assertTrue(grid[:20, 0].all())
        self.assertFalse(grid[40:, 0].any())
        self.assertFalse(grid[:, 1].any())

    def test_opening_requires_two_observed_edges_and_metric_passage_width(self):
        depth = np.full((12, 256, 256), 2, np.float32)
        depth[0, :, 95:161] = 4
        opening = opening_evidence(depth)
        self.assertEqual(len(opening), 1)
        self.assertEqual(opening[0]["view_index"], 0)
        self.assertGreater(opening[0]["width"], .5)
        # An image border is not a measured doorway jamb.
        depth[0, :, :161] = 4
        self.assertEqual(opening_evidence(depth), [])

    def test_flat_wall_never_verifies_a_semantic_door_and_exact_cache_reuses(self):
        rgb = np.zeros((12, 48, 48, 3), np.uint8)
        depth = np.full((12, 48, 48), 2, np.float32)
        with tempfile.TemporaryDirectory() as directory:
            descriptor = Descriptor()
            perception = SpatialPerception(descriptor=descriptor, tagger=Tagger(), detector=Detector(),
                                           cache_path=Path(directory)/"cache.sqlite")
            result = perception.observe(rgb, depth)
            self.assertEqual(len(result["views"]), 12)
            self.assertEqual(len(result["regions"]), 4)
            self.assertTrue(result["doors"])
            self.assertTrue(all(d["state"] == "unknown" for d in result["doors"]))
            self.assertTrue(all(not d["connected_region_evidence"] for d in result["doors"]))
            calls = descriptor.calls
            perception.observe(rgb, depth)
            self.assertEqual(descriptor.calls, calls)


if __name__ == "__main__":
    unittest.main()
