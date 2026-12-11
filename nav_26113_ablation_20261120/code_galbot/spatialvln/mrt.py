"""Portable MRT geometry and an explicitly checkpoint-gated local DQN.

No robot driver or pretrained real-world policy is bundled. Geometry follows
paper.tex's MRT equations. Sampling tie breaks, CNN architecture and reward
coefficients are explicit engineering choices because the paper omits them.
Coordinates are robot-centred: x forward, y left, z up; array rows increase
backwards and columns increase rightwards. Angles are radians, positive left.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label


@dataclass(frozen=True)
class LocalGrid:
    shape: Tuple[int, int]
    resolution: float
    robot_cell: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if len(self.shape) != 2 or min(self.shape) < 3 or self.resolution <= 0:
            raise ValueError('Grid requires H,W >= 3 and a positive resolution')
        if self.robot_cell is None:
            object.__setattr__(self, 'robot_cell', (self.shape[0]//2, self.shape[1]//2))
        if not (0 <= self.robot_cell[0] < self.shape[0] and
                0 <= self.robot_cell[1] < self.shape[1]):
            raise ValueError('Robot cell lies outside the local map')

    def coordinates(self):
        row, col = np.indices(self.shape)
        x = (self.robot_cell[0]-row)*self.resolution
        y = (self.robot_cell[1]-col)*self.resolution
        return x, y

    def cell(self, forward, left):
        row = int(round(self.robot_cell[0]-forward/self.resolution))
        col = int(round(self.robot_cell[1]-left/self.resolution))
        return row, col

    def angular_bins(self, count):
        if count < 1:
            raise ValueError('At least one angular bin is required')
        x, y = self.coordinates()
        width = 2*math.pi/count
        return (np.floor((np.arctan2(y, x)+width/2) / width).astype(int) % count)

    def clip_goal(self, rho, alpha):
        """Clip a ray to the rectangle of valid cell centres, retaining direction."""
        if not np.isfinite([rho, alpha]).all() or rho < 0:
            raise ValueError('Goal requires finite nonnegative distance and bearing')
        dr, dc = -math.cos(alpha), -math.sin(alpha)
        limits = []
        for origin, direction, size in zip(self.robot_cell, (dr, dc), self.shape):
            if direction > 1e-12:
                limits.append((size-1-origin)*self.resolution/direction)
            elif direction < -1e-12:
                limits.append(-origin*self.resolution/direction)
        rho_max = min(limits)
        return min(float(rho), rho_max), float(alpha)


def semantic_reliability(confidences, delta_s=0.5, delta_n=1):
    """One row per angular bin; columns are associated PSP sector confidences."""
    values = np.asarray(confidences, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] == 0 or delta_n < 1:
        raise ValueError('Expected nonempty [angular_bin, associated_sector] confidences')
    if not 0 <= delta_s <= 1:
        raise ValueError('Semantic confidence threshold must lie in [0,1]')
    finite = values[np.isfinite(values)]
    if ((finite < 0) | (finite > 1)).any():
        raise ValueError('Confidence values must lie in [0,1]; NaN means unavailable')
    return ((np.isfinite(values) & (values > delta_s)).sum(axis=1) >= delta_n)


def waypoint_score_map(navigable, grid, confidences, lambda_sem=1.0,
                       delta_s=0.5, delta_n=1):
    """Exact MRT score: r_nav * (1 + lambda_sem * s_sem)."""
    nav = np.asarray(navigable)
    if nav.shape != grid.shape or not np.isin(nav, [0, 1]).all():
        raise ValueError('Navigability must be a binary array matching the grid')
    if not np.isfinite(lambda_sem) or lambda_sem < 0:
        raise ValueError('lambda_sem must be finite and nonnegative')
    reliable = semantic_reliability(confidences, delta_s, delta_n)
    semantic = reliable[grid.angular_bins(len(reliable))]
    return nav.astype(np.float32)*(1+float(lambda_sem)*semantic.astype(np.float32))


@dataclass(frozen=True)
class SamplingConfig:
    robot_radius: float = 0.18
    safety_margin: float = 0.08
    min_distance: float = 0.5
    max_distance: float = 3.0
    target_distance: float = 1.5
    merge_distance: float = 0.4
    primary_count: int = 8
    lambda_sem: float = 1.0
    delta_s: float = 0.5
    delta_n: int = 1


class MapWaypointSampler:
    """Deterministic score-first sampling, spatial suppression, directional fill.

    Occupancy values are 0 free, 1 occupied and -1 unknown. Unknown and map edges
    block clearance. Candidate cells must connect to the robot in the inflated
    four-connected free-space map; no global map or unseen geometry is used.
    """
    def __init__(self, config=None):
        self.config = config or SamplingConfig()
        cfg = self.config
        if (min(cfg.robot_radius, cfg.safety_margin, cfg.min_distance,
                cfg.merge_distance) < 0 or cfg.max_distance < cfg.min_distance or
                cfg.primary_count < 0):
            raise ValueError('Invalid waypoint sampling geometry')

    def sample(self, occupancy, grid, confidences):
        occupancy = np.asarray(occupancy)
        if occupancy.shape != grid.shape or not np.isin(occupancy, [-1, 0, 1]).all():
            raise ValueError('Occupancy must match the grid and use -1/0/1 values')
        cfg = self.config
        free = occupancy == 0
        clearance = distance_transform_edt(np.pad(free, 1, constant_values=False))[1:-1, 1:-1]
        # EDT measures centre-to-centre distances. Subtract half a cell diagonal
        # so the clearance bound conservatively covers occupied cell extents.
        clearance = np.maximum(0., clearance*grid.resolution-grid.resolution/math.sqrt(2))
        safe = free & (clearance >= cfg.robot_radius+cfg.safety_margin)
        components, _ = label(safe)
        component = int(components[grid.robot_cell])
        if component == 0:
            return []
        navigable = safe & (components == component)
        scores = waypoint_score_map(navigable, grid, confidences, cfg.lambda_sem,
                                    cfg.delta_s, cfg.delta_n)
        count = len(semantic_reliability(confidences, cfg.delta_s, cfg.delta_n))
        bins = grid.angular_bins(count)
        x, y = grid.coordinates()
        distance = np.hypot(x, y)
        feasible = navigable & (distance >= cfg.min_distance) & (distance <= cfg.max_distance)
        cells = [tuple(p) for p in np.argwhere(feasible)]
        cells.sort(key=lambda p: (-float(scores[p]), abs(float(distance[p])-cfg.target_distance),
                                  -float(clearance[p]), p[0], p[1]))
        selected = []
        for p in cells:
            if len(selected) >= cfg.primary_count:
                break
            if all(math.hypot(x[p]-x[q], y[p]-y[q]) >= cfg.merge_distance for q in selected):
                selected.append(p)
        # Coverage fill is allowed to exceed primary_count and merge_distance:
        # otherwise suppression near an angular boundary could erase a direction.
        covered = {int(bins[p]) for p in selected}
        for p in cells:
            sector = int(bins[p])
            if sector not in covered:
                selected.append(p)
                covered.add(sector)
        return [dict(id='mrt_{}'.format(i), distance=float(distance[p]),
                     bearing=float(math.atan2(y[p], x[p])), cell=list(p),
                     score=float(scores[p]), clearance=float(clearance[p]),
                     angular_bin=int(bins[p])) for i, p in enumerate(selected)]


def fused_local_map(occupancy, depth_points, grid, goal, obstacle_height=(0.10, 1.50)):
    """Construct [depth-enhanced obstacle, robot-position, waypoint-goal] layers.

    depth_points are measured body-frame XYZ points (forward,left,up) in metres.
    The map is conservative: depth adds obstacles and never clears occupancy or
    unknown cells. The original continuous goal remains unchanged for the DQN.
    """
    occupancy = np.asarray(occupancy)
    if occupancy.shape != grid.shape or not np.isin(occupancy, [-1, 0, 1]).all():
        raise ValueError('Occupancy must match the grid and use -1/0/1 values')
    points = np.asarray(depth_points, dtype=np.float64)
    if points.size == 0:
        points = np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('depth_points must have shape [N,3]')
    if obstacle_height[0] >= obstacle_height[1]:
        raise ValueError('Obstacle height interval must be increasing')
    layers = np.zeros((3,)+grid.shape, dtype=np.float32)
    layers[0] = occupancy != 0
    valid = np.isfinite(points).all(axis=1)
    valid &= (points[:, 2] >= obstacle_height[0]) & (points[:, 2] <= obstacle_height[1])
    for point in points[valid]:
        cell = grid.cell(point[0], point[1])
        if 0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]:
            layers[(0,)+cell] = 1.
    layers[(1,)+grid.robot_cell] = 1.
    rho, alpha = map(float, goal)
    clipped_rho, clipped_alpha = grid.clip_goal(rho, alpha)
    goal_cell = grid.cell(clipped_rho*math.cos(clipped_alpha),
                          clipped_rho*math.sin(clipped_alpha))
    layers[(2,)+goal_cell] = 1.
    return layers, np.array([rho, alpha], dtype=np.float32)


ACTION_NAMES = ('forward_left', 'forward', 'forward_right', 'rotate_left', 'rotate_right')


def build_local_dqn():
    """Untrained network constructor for training code, never a deployed policy."""
    import torch
    from torch import nn

    class LocalDQN(nn.Module):
        def __init__(self):
            super().__init__()
            self.map_encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                nn.Linear(64*4*4, 256), nn.ReLU())
            self.goal_encoder = nn.Sequential(nn.Linear(2, 32), nn.ReLU())
            self.q_head = nn.Sequential(nn.Linear(288, 128), nn.ReLU(),
                                        nn.Linear(128, len(ACTION_NAMES)))

        def forward(self, spatial_map, continuous_goal):
            if spatial_map.ndim != 4 or spatial_map.shape[1] != 3:
                raise ValueError('DQN map input must be [batch,3,H,W]')
            if continuous_goal.shape != (spatial_map.shape[0], 2):
                raise ValueError('DQN goal input must be [batch,2]')
            return self.q_head(torch.cat((self.map_encoder(spatial_map),
                                          self.goal_encoder(continuous_goal)), dim=1))
    return LocalDQN()


class LocalDQNPolicy:
    """Inference requires an explicitly trained, compatible checkpoint.

    Outputs are action names only. Velocity magnitudes, safety interlocks and
    actual robot commands belong to a robot-specific adapter not provided here.
    """
    ARCHITECTURE = 'spatialvln_mrt_cnn_goal_v1'

    def __init__(self, checkpoint, device='cpu'):
        import torch

        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError('MRT requires a trained local DQN checkpoint; none is bundled')
        data = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        if not isinstance(data, dict) or data.get('architecture') != self.ARCHITECTURE:
            raise ValueError('MRT checkpoint architecture is missing or incompatible')
        metadata = data.get('training_metadata', {})
        if not isinstance(metadata, dict) or metadata.get('trained') is not True:
            raise ValueError('MRT checkpoint must explicitly declare completed training')
        if tuple(data.get('action_names', ())) != ACTION_NAMES:
            raise ValueError('MRT checkpoint action ordering is incompatible')
        if not isinstance(data.get('model_state_dict'), dict) or not data['model_state_dict']:
            raise ValueError('MRT checkpoint contains no learned model_state_dict weights')
        self.model = build_local_dqn()
        self.model.load_state_dict(data['model_state_dict'], strict=True)
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def select_action(self, spatial_map, continuous_goal):
        import torch

        spatial_map = np.asarray(spatial_map, dtype=np.float32)
        goal = np.asarray(continuous_goal, dtype=np.float32)
        if not np.isfinite(spatial_map).all() or not np.isfinite(goal).all():
            raise ValueError('DQN inputs must be finite')
        with torch.inference_mode():
            q = self.model(torch.as_tensor(spatial_map[None], device=self.device),
                           torch.as_tensor(goal[None], device=self.device))
        return ACTION_NAMES[int(q.argmax(dim=1).item())]


@dataclass(frozen=True)
class LocalRewardConfig:
    progress_weight: float = 1.0
    arrival_reward: float = 5.0
    collision_penalty: float = 2.0
    step_penalty: float = 0.01


def local_training_reward(previous_distance, current_distance, reached=False,
                          collided=False, timed_out=False, config=None):
    """Proposed training interface; these coefficients are not specified in paper.tex."""
    config = config or LocalRewardConfig()
    if not np.isfinite([previous_distance, current_distance]).all() or min(previous_distance, current_distance) < 0:
        raise ValueError('Reward distances must be finite and nonnegative')
    reward = config.progress_weight*(previous_distance-current_distance)-config.step_penalty
    reward += config.arrival_reward*bool(reached)-config.collision_penalty*bool(collided)
    return float(reward), bool(reached or collided or timed_out)
