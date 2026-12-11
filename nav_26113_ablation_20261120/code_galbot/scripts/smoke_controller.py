#!/usr/bin/env python3
"""Compare local controls on fixed commands; not a navigation-success evaluation."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatialvln.simulator import Simulation
from spatialvln.controller import Controller


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/raid/data/episodes/R2R_VLNCE_v1-3_preprocessed/val_seen/val_seen.json.gz')
    parser.add_argument('--episode-id', default='137')
    parser.add_argument('--trace', default='/raid/data/lu_ckpt/spatialvln/runs/dev1_smoke_v2/episodes/137/trace.json')
    parser.add_argument('--output', default='/raid/data/lu_ckpt/spatialvln/smoke_controller')
    parser.add_argument('--gpu', type=int, default=5)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.dataset, 'rt') as handle:
        records = json.load(handle)['episodes']
    start = next({key: row[key] for key in ('scene_id', 'start_position', 'start_rotation')}
                 for row in records if str(row['episode_id']) == args.episode_id)
    del records
    trace = json.loads(Path(args.trace).read_text())
    waypoints = [next(candidate for candidate in row['candidates'] if candidate['id'] == row['executed_action'])
                 for row in trace[:3]]
    results = {}
    with Simulation(Path('/raid/data/scene_dataset')/start['scene_id'], gpu_id=args.gpu) as sim:
        for strategy in ('legacy', 'depth_steer'):
            sim.reset(start['start_position'], start['start_rotation'])
            controller = Controller(sim, max_actions=200, strategy=strategy)
            rows = []
            for index, waypoint in enumerate(waypoints):
                before = time.perf_counter()
                motion = controller.execute(waypoint)
                row = {'step': index, 'motion': motion, 'seconds': time.perf_counter()-before}
                rows.append(row)
                print(json.dumps({'strategy': strategy, **row}), flush=True)
            results[strategy] = {'steps': rows, 'path_length': sim.path_length,
                                 'collisions': sim.collision_count, 'actions': len(sim.actions),
                                 'positions': sim.positions, 'controller': controller.metadata}
    results['note'] = ('Same start and fixed three relative waypoint commands; no goal/reference '
                       'or navigation success evaluation. Different trajectories yield different later poses.')
    (output/'comparison.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
