#!/usr/bin/env python3
"""Exercise real MP3D RGB-D sensing, yaw convention and primitive motion."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatialvln.simulator import Simulation
from spatialvln.controller import Controller


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/raid/data/episodes/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz')
    parser.add_argument('--scenes-root', default='/raid/data/scene_dataset')
    parser.add_argument('--output', default='/raid/data/lu_ckpt/spatialvln/smoke')
    parser.add_argument('--gpu-id', type=int, default=4)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.dataset, 'rt') as handle:
        episode = json.load(handle)['episodes'][0]
    started = time.perf_counter()
    with Simulation(Path(args.scenes_root) / episode['scene_id'], gpu_id=args.gpu_id) as sim:
        sim.reset(episode['start_position'], episode['start_rotation'])
        position0, heading0 = sim.pose()
        observed = time.perf_counter()
        rgb, depth = sim.observe()
        observation_seconds = time.perf_counter() - observed
        assert rgb.shape == (12, 256, 256, 3) and rgb.dtype == np.uint8
        assert depth.shape == (12, 256, 256) and depth.dtype == np.float32
        assert np.isfinite(depth).all() and float(np.max(depth)) > 0
        assert float(np.std(rgb)) > 1
        sim.step('turn_left')
        sim.step('turn_left')
        position1, heading1 = sim.pose()
        yaw_delta = math.atan2(math.sin(heading1-heading0), math.cos(heading1-heading0))
        assert abs(yaw_delta-math.pi/6) < 1e-5, yaw_delta
        assert np.allclose(position0, position1)
        rgb_left, depth_left = sim.observe()
        depth_error = float(np.abs(depth_left[0] - depth[1]).mean())
        rgb_error = float(np.abs(rgb_left[0].astype(float) - rgb[1].astype(float)).mean())
        assert depth_error < 0.01, depth_error
        assert rgb_error < 2.0, rgb_error
        collision = sim.step('move_forward')
        assert sim.primitive_actions == 3
        assert 0 <= sim.path_length < 0.4
        sim.reset(episode['start_position'], episode['start_rotation'])
        origin, origin_heading = sim.pose()
        controller = Controller(sim, max_actions=100)
        probe = controller.execute({'bearing': math.pi/6, 'distance': 0.5}, reserve=40)
        returned = controller.return_probe(origin, origin_heading, probe['primitive_actions'])
        assert returned['returned'], returned
        front_started = time.perf_counter()
        forward_depth = sim.observe_front_depth()
        front_depth_seconds = time.perf_counter()-front_started
        assert forward_depth.shape == (256, 256)
        np.savez_compressed(output / 'rgbd.npz', rgb=rgb, depth=depth)
        from PIL import Image
        Image.fromarray(np.concatenate(list(rgb), axis=1)).save(output / 'panorama.png')
        result = {
            'episode_id': str(episode['episode_id']), 'scene_id': episode['scene_id'],
            'rgb_shape': list(rgb.shape), 'depth_shape': list(depth.shape),
            'depth_range_m': [float(depth.min()), float(depth.max())],
            'observation_seconds': observation_seconds,
            'yaw_delta_degrees': math.degrees(yaw_delta),
            'rotation_equivalence_depth_mae_m': depth_error,
            'rotation_equivalence_rgb_mae': rgb_error,
            'primitive_actions': sim.primitive_actions,
            'path_length_m': sim.path_length, 'forward_collision': collision,
            'physical_probe': probe, 'physical_return': returned,
            'front_depth_seconds': front_depth_seconds,
            'total_seconds': time.perf_counter()-started,
        }
    (output / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
