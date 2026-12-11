"""Privileged benchmark values are used ONLY after the policy rollout ends."""
import math
import json
from pathlib import Path
import numpy as np


def evaluate(sim, episode, stopped, reference=None, diagnostics_path=None):
    import habitat_sim

    def distance(a, b):
        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(a, dtype=np.float32)
        path.requested_end = np.asarray(b, dtype=np.float32)
        if not sim.sim.pathfinder.find_path(path):
            return float("inf")
        return float(path.geodesic_distance)

    goal = episode["goals"][0]["position"]
    trajectory = sim.positions
    distances = [distance(p, goal) for p in trajectory]
    shortest = distance(episode["start_position"], goal)
    if not np.isfinite(distances).all() or not math.isfinite(shortest):
        raise RuntimeError("Evaluation geometry has a disconnected goal; trajectory retained as an explicit evaluation error")
    length = float(sim.path_length)
    success = bool(stopped and distances[-1] < 3.0)
    endpoint_success = bool(distances[-1] <= 3.0)
    result = {"success": float(success), "oracle_success": float(min(distances) < 3.0),
              "navigation_error": distances[-1], "trajectory_length": length,
              "shortest_path_length": shortest,
              "spl": float(success)*shortest/max(shortest,length,1e-8),
              "endpoint_success_le3": float(endpoint_success),
              "endpoint_spl_le3": float(endpoint_success)*shortest/max(shortest,length,1e-8),
              "stop_called": bool(stopped), "primitive_actions": len(sim.actions)+int(stopped)}
    if reference:
        # Match habitat_extensions NDTW (FDTW=True): Euclidean distances,
        # fastdtw's default radius, and exactly equal consecutive poses removed.
        pred = [trajectory[0]]
        for p in trajectory[1:]:
            if not np.array_equal(np.asarray(p), np.asarray(pred[-1])):
                pred.append(p)
        from fastdtw import fastdtw
        dtw_distance = fastdtw(pred, reference,
                              dist=lambda p,q: np.linalg.norm(np.asarray(p)-np.asarray(q)))[0]
        result["ndtw"] = math.exp(-float(dtw_distance)/(len(reference)*3.0))
        result["sdtw"] = result["ndtw"]*float(success)
    if diagnostics_path is not None:
        # Evaluator-only, after rollout. Index k means the pose after exactly k
        # physical primitives; the initial pose is index 0 and STOP adds no pose.
        if len(distances) != len(sim.actions)+1:
            raise ValueError("Evaluation diagnostics require one initial pose plus every primitive pose")
        diagnostics = {
            "scope": "post_rollout_evaluation_only",
            "distance_metric": "Habitat-Sim geodesic distance to episode.goals[0].position in metres",
            "index_scope": "Index 0 is the initial pose; index k follows k physical primitive actions. STOP adds no pose.",
            "geodesic_distances_m": distances,
            "minimum_distance_m": min(distances),
            "terminal_distance_m": distances[-1],
            "first_le3_action_index": next((i for i, value in enumerate(distances) if value <= 3.0), None),
            "threshold_m": 3.0,
            "endpoint_rule": "terminal_distance_m <= 3.0, independent of STOP",
            "legacy_success_rule": "terminal_distance_m < 3.0 and STOP",
            "stop_called": bool(stopped),
            "physical_primitive_actions": len(sim.actions),
        }
        path = Path(diagnostics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+".tmp")
        temporary.write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n")
        temporary.replace(path)
    return result
