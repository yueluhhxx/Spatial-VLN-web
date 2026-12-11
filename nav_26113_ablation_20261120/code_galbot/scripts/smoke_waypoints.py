#!/usr/bin/env python3
"""Real sensor/CWP/controller smoke; does not evaluate navigation success."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatialvln.controller import Controller, wrap
from spatialvln.simulator import Simulation
from spatialvln.waypoints import WaypointPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/raid/data/episodes/R2R_VLNCE_v1-3_preprocessed/val_seen/val_seen.json.gz')
    parser.add_argument('--episode-id', default='137')
    parser.add_argument('--scene-root', default='/raid/data/scene_dataset')
    parser.add_argument('--output', default='/raid/data/lu_ckpt/spatialvln/smoke_waypoints')
    parser.add_argument('--gpu', type=int, default=5)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--controller', choices=['legacy', 'depth_steer'], default='depth_steer')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.dataset, 'rt') as handle:
        records = json.load(handle)['episodes']
    # Extract only dataset start state. Instructions, goals, reference paths and
    # shortest-path metadata are never accessed by this geometric integration test.
    starts = [{key: record[key] for key in ('episode_id', 'scene_id', 'start_position', 'start_rotation')}
              for record in records if str(record['episode_id']) == args.episode_id]
    del records
    if len(starts) != 1:
        raise ValueError('Expected exactly one dataset start state for the requested episode')
    start = starts[0]
    import torch
    torch.set_num_threads(1)
    device = 'cuda:{}'.format(args.gpu)
    total_start = time.perf_counter()
    model_start = time.perf_counter()
    predictor = WaypointPredictor(device=device)
    torch.cuda.synchronize(args.gpu)
    model_init_seconds = time.perf_counter()-model_start
    rows = []
    sim_start = time.perf_counter()
    with Simulation(Path(args.scene_root)/start['scene_id'], gpu_id=args.gpu) as sim:
        simulator_init_seconds = time.perf_counter()-sim_start
        sim.reset(start['start_position'], start['start_rotation'])
        controller = Controller(sim, max_actions=300, strategy=args.controller)
        for step in range(args.steps):
            position, heading = sim.pose()
            t = time.perf_counter()
            rgb, depth = sim.observe()
            observation_seconds = time.perf_counter()-t
            t = time.perf_counter()
            candidates = predictor.predict(rgb, depth)
            torch.cuda.synchronize(args.gpu)
            prediction_seconds = time.perf_counter()-t
            if not candidates:
                raise RuntimeError('CWP produced no candidates in the real sensor smoke')
            selected = max(candidates, key=lambda candidate: candidate['score'])
            t = time.perf_counter()
            motion = controller.execute(selected)
            execution_seconds = time.perf_counter()-t
            end_position, end_heading = sim.pose()
            expected_turn = (motion['primitive_actions'].count('turn_left')-
                             motion['primitive_actions'].count('turn_right'))*math.radians(15)
            actual_turn = wrap(end_heading-heading)
            assert abs(wrap(actual_turn-expected_turn)) < 1e-4
            assert len(sim.actions) <= controller.max_actions
            np.savez_compressed(output/'step_{:02d}_rgbd.npz'.format(step), rgb=rgb, depth=depth)
            from PIL import Image
            Image.fromarray(np.concatenate(list(rgb), axis=1)).save(output/'step_{:02d}_panorama.png'.format(step))
            row = {'step': step, 'position_before': position.tolist(),
                   'heading_before_degrees': math.degrees(heading),
                   'position_after': end_position.tolist(),
                   'heading_after_degrees': math.degrees(end_heading),
                   'actual_delta_xyz': (end_position-position).tolist(),
                   'candidates': candidates, 'selected': selected, 'motion': motion,
                   'quantized_turn_error_degrees': math.degrees(wrap(actual_turn-expected_turn)),
                   'seconds': {'observation': observation_seconds, 'prediction': prediction_seconds,
                               'execution': execution_seconds}}
            rows.append(row)
            print(json.dumps({'step': step, 'bearing_degrees': math.degrees(selected['bearing']),
                              'view_index': selected['view_index'], 'requested_distance': selected['distance'],
                              'motion': motion, 'seconds': row['seconds']}), flush=True)
        result = {'test': 'real_rgbd_pretrained_cwp_primitive_controller', 'episode_id': args.episode_id,
                  'scene_id': start['scene_id'], 'steps': rows,
                  'model_init_seconds': model_init_seconds, 'simulator_init_seconds': simulator_init_seconds,
                  'path_length_m': sim.path_length, 'collision_count': sim.collision_count,
                  'primitive_actions': sim.primitive_actions, 'waypoint_backend': predictor.metadata,
                  'total_seconds': time.perf_counter()-total_start,
                  'navigation_success_evaluated': False}
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        (output/'trajectory.json').write_text(json.dumps({'positions': sim.positions, 'actions': sim.actions}, indent=2)+'\n')
    del predictor
    torch.cuda.empty_cache()
    print(json.dumps({key: result[key] for key in ('path_length_m', 'collision_count', 'primitive_actions',
                                                  'total_seconds', 'navigation_success_evaluated')}, indent=2))


if __name__ == '__main__':
    main()
