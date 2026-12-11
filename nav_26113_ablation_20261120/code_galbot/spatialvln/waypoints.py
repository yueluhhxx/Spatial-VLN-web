"""Frozen RGB-D candidate waypoint predictor from Hong et al. (CVPR 2022).

The public interface accepts only current sensor arrays. It cannot query scene
geometry, the navigation mesh, instruction goals, or reference trajectories.
Input views are counter-clockwise: 0, 30, ..., 330 degrees (positive = left).
All returned bearings use the same convention and lie in [-pi, pi).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import List, Dict

import numpy as np


DEFAULT_WEIGHTS = Path(os.environ.get(
    "SPATIALVLN_WAYPOINT_WEIGHTS",
    "/raid/data/lu_ckpt/spatialvln/models/waypoint",
))


def wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def heatmap_candidates(heatmap: np.ndarray, max_candidates: int = 5) -> List[Dict]:
    """Periodic NMS on the 120-angle by 12-distance CWP probability map.

    CWP predicts clockwise 3-degree bins and 0.25m distance bins. Suppression
    uses a five-angular-bin and seven-distance-bin radius, matching the axes
    of the original ``sigma=(7,5)`` call. Unlike the old utility, integer row
    indices and circular ANGLE distance are used, including across 0/360 deg.
    """
    probabilities = np.asarray(heatmap, dtype=np.float64)
    if probabilities.shape != (120, 12):
        raise ValueError("Waypoint heatmap must have shape (120, 12)")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Waypoint heatmap must contain finite nonnegative probabilities")
    remaining = probabilities.copy()
    angle_rows = np.arange(120)[:, None]
    distance_cols = np.arange(12)[None, :]
    result = []
    for _ in range(max_candidates):
        angle_bin, distance_bin = np.unravel_index(np.argmax(remaining), remaining.shape)
        if remaining[angle_bin, distance_bin] <= 0:
            break
        bearing = wrap_angle(-angle_bin * 2 * math.pi / 120)
        # Keep the original representative-view tie convention (15-degree ties).
        view_index = (12 - ((int(angle_bin) + 5) // 10)) % 12
        result.append({
            "id": "wp%d" % len(result),
            "bearing": bearing,
            "distance": float((distance_bin + 1) * 0.25),
            "view_index": int(view_index),
            "score": float(probabilities[angle_bin, distance_bin]),
            "source": "pretrained_rgbd_cwp",
        })
        delta = np.abs(angle_rows - angle_bin)
        angular_distance = np.minimum(delta, 120 - delta)
        suppressed = (angular_distance <= 5) & (np.abs(distance_cols - distance_bin) <= 7)
        remaining[suppressed] = 0
    return result


class WaypointPredictor:
    """Inference-only RGB-D CWP, with explicit required checkpoint paths.

    No weights are downloaded implicitly and missing/incompatible weights are
    errors. RGB is resized to 224x224; depth to 256x256, divided by its 10m
    Habitat training range. Models remain frozen and in evaluation mode.
    """
    def __init__(self, device="cuda:0", weights_dir=None, max_candidates=5):
        import torch
        from gym import spaces
        from torchvision import models
        from habitat_baselines.rl.ddppo.policy import resnet
        from habitat_baselines.rl.ddppo.policy.resnet_policy import ResNetEncoder
        from waypoint_prediction.TRM_net import BinaryDistPredictor_TRM

        self.torch = torch
        self.device = torch.device(device)
        self.weights_dir = Path(weights_dir or DEFAULT_WEIGHTS)
        self.max_candidates = int(max_candidates)
        files = {
            "predictor": self.weights_dir / "check_val_best_avg_wayscore",
            "depth": self.weights_dir / "gibson-2plus-resnet50.pth",
            "rgb": self.weights_dir / "resnet50-0676ba61.pth",
        }
        for name, path in files.items():
            if not path.is_file():
                raise FileNotFoundError("Required %s checkpoint is missing: %s" % (name, path))

        try:
            rgb_model = models.resnet50(weights=None)
        except TypeError:  # torchvision 0.8 in the Habitat 0.1.7 environment
            rgb_model = models.resnet50(pretrained=False)
        rgb_model.load_state_dict(torch.load(str(files["rgb"]), map_location="cpu"), strict=True)
        self.rgb_encoder = torch.nn.Sequential(*list(rgb_model.children())[:-2])
        del rgb_model

        observation_space = spaces.Dict({
            "depth": spaces.Box(low=0.0, high=1.0, shape=(256, 256, 1), dtype=np.float32),
        })
        self.depth_encoder = ResNetEncoder(
            observation_space, baseplanes=32, ngroups=16,
            make_backbone=resnet.resnet50, normalize_visual_inputs=False,
        )
        checkpoint = torch.load(str(files["depth"]), map_location="cpu")
        depth_state = {}
        for name, value in checkpoint["state_dict"].items():
            if ".visual_encoder." in name:
                depth_state[name.split(".visual_encoder.", 1)[1]] = value
        self.depth_encoder.load_state_dict(depth_state, strict=True)
        del checkpoint, depth_state

        self.predictor = BinaryDistPredictor_TRM(device=self.device)
        checkpoint = torch.load(str(files["predictor"]), map_location="cpu")
        predictor_state = checkpoint["predictor"]["state_dict"]
        self.predictor.load_state_dict(predictor_state, strict=True)
        del checkpoint, predictor_state

        for model in (self.rgb_encoder, self.depth_encoder, self.predictor):
            model.requires_grad_(False)
            model.eval().to(self.device)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.metadata = {
            "backend": "Hong2022_RGBD_CWP",
            "input_views": 12,
            "hfov_degrees": 90,
            "angle_bins": 120,
            "distance_bins": 12,
            "distance_resolution_m": 0.25,
            "max_candidates": self.max_candidates,
            "nms": "circular_angle_radius_5_distance_radius_7",
            "weights": {name: str(path) for name, path in files.items()},
        }

    def predict(self, rgb_views, depth_views) -> List[Dict]:
        import torch.nn.functional as F

        rgb = np.asarray(rgb_views)
        depth = np.asarray(depth_views, dtype=np.float32)
        if rgb.ndim != 4 or rgb.shape[0] != 12 or rgb.shape[-1] != 3:
            raise ValueError("RGB input must be [12,H,W,3]")
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 3 or depth.shape[0] != 12:
            raise ValueError("Metric depth input must be [12,H,W]")
        if rgb.dtype != np.uint8:
            raise ValueError("RGB input must be uint8, with values in [0,255]")
        if not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError("Depth input must be finite and nonnegative in meters")
        torch = self.torch
        with torch.no_grad():
            # CWP training uses clockwise panorama order; sensor API is left-positive.
            order = [0] + list(range(11, 0, -1))
            rgb_t = torch.as_tensor(rgb[order].copy(), device=self.device).permute(0, 3, 1, 2).float() / 255.0
            rgb_t = F.interpolate(rgb_t, size=(224, 224), mode="bilinear", align_corners=False)
            rgb_t = (rgb_t - self._mean) / self._std
            depth_t = torch.as_tensor(depth[order].copy(), device=self.device).unsqueeze(1)
            depth_t = F.interpolate(depth_t, size=(256, 256), mode="nearest").clamp(0, 10) / 10.0
            rgb_features = self.rgb_encoder(rgb_t)
            depth_features = self.depth_encoder({"depth": depth_t.permute(0, 2, 3, 1)})
            if tuple(rgb_features.shape[1:]) != (2048, 7, 7):
                raise RuntimeError("Unexpected RGB encoder shape: %s" % (tuple(rgb_features.shape),))
            if tuple(depth_features.shape[1:]) != (128, 4, 4):
                raise RuntimeError("Unexpected depth encoder shape: %s" % (tuple(depth_features.shape),))
            logits = self.predictor(rgb_features, depth_features)
            heatmap = torch.softmax(logits.reshape(-1), dim=0).reshape(120, 12).cpu().numpy()
        return heatmap_candidates(heatmap, self.max_candidates)

    __call__ = predict
