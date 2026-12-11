"""RGB-D only Habitat-Sim adapter for continuous VLN evaluation.

The adapter exposes only current RGB-D observations, odometry and discrete
collision-aware controls. Goal coordinates, reference routes, semantic labels
and navigation-mesh queries are deliberately absent from its policy interface.
"""
from pathlib import Path
from typing import List, Tuple
import math

import numpy as np


class Simulation:
    """One process owns one simulator; do not share its OpenGL context in threads.

    Views are ordered 0, 30, ..., 330 degrees counterclockwise (left) relative to
    the agent. Depth is optical-axis distance in metres, clipped to [0, 10].
    Heading zero faces world -Z; positive heading turns left toward world -X.
    """

    def __init__(self, scene_path, gpu_id=4, resolution=256, sensor_height=1.25,
                 step_size=0.25, turn_angle=15.0, seed=0):
        import habitat_sim

        scene_path = Path(scene_path).resolve()
        if not scene_path.is_file():
            raise FileNotFoundError(str(scene_path))
        self.resolution = int(resolution)
        self.step_size = float(step_size)
        self.turn_angle = float(turn_angle)
        self.scene_path = str(scene_path)
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id = self.scene_path
        cfg.gpu_device_id = int(gpu_id)
        cfg.enable_physics = False
        cfg.allow_sliding = True
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.radius = 0.1
        agent_cfg.height = 1.5
        sensors = []
        for index in range(12):
            for modality, sensor_type in (("rgb", habitat_sim.SensorType.COLOR),
                                          ("depth", habitat_sim.SensorType.DEPTH)):
                spec = habitat_sim.SensorSpec()
                spec.uuid = "{}_{}".format(modality, index)
                spec.sensor_type = sensor_type
                spec.resolution = [self.resolution, self.resolution]
                spec.position = [0.0, float(sensor_height), 0.0]
                spec.orientation = [0.0, math.radians(30 * index), 0.0]
                spec.parameters["hfov"] = "90"
                sensors.append(spec)
        agent_cfg.sensor_specifications = sensors
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec(
                "move_forward", habitat_sim.agent.ActuationSpec(amount=self.step_size)),
            "turn_left": habitat_sim.agent.ActionSpec(
                "turn_left", habitat_sim.agent.ActuationSpec(amount=self.turn_angle)),
            "turn_right": habitat_sim.agent.ActionSpec(
                "turn_right", habitat_sim.agent.ActuationSpec(amount=self.turn_angle)),
        }
        self._sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))
        # Evaluator-only access; the navigation policy receives observations and
        # odometry, never this backend or its pathfinder.
        self.sim = self._sim
        self._sim.seed(int(seed))
        if not self._sim.pathfinder.is_loaded:
            self._sim.close()
            raise RuntimeError("Scene has no usable navigation mesh: " + self.scene_path)
        self._agent = self._sim.get_agent(0)
        self.primitive_actions = 0
        self.path_length = 0.0
        self.collision_count = 0
        self.trajectory: List[List[float]] = []
        self.positions = self.trajectory
        self.actions: List[str] = []
        self._closed = False

    def reset(self, start_position, start_rotation):
        """Set the dataset-provided start pose; rotation coefficients are xyzw."""
        import habitat_sim
        from habitat_sim.utils.common import quat_from_coeffs

        position = np.asarray(start_position, dtype=np.float32)
        rotation = np.asarray(start_rotation, dtype=np.float32)
        if position.shape != (3,) or rotation.shape != (4,):
            raise ValueError("Expected xyz start position and xyzw start rotation")
        state = habitat_sim.AgentState()
        state.position = position
        state.rotation = quat_from_coeffs(rotation)
        self._agent.set_state(state, reset_sensors=True)
        self.primitive_actions = 0
        self.path_length = 0.0
        self.collision_count = 0
        self.actions = []
        self.trajectory = [position.astype(float).tolist()]
        self.positions = self.trajectory

    def observe(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render 12 co-located cameras without moving the agent."""
        observations = self._sim.get_sensor_observations()
        rgb = np.stack([observations["rgb_{}".format(i)][..., :3] for i in range(12)])
        depth = np.stack([observations["depth_{}".format(i)] for i in range(12)])
        depth = np.clip(np.nan_to_num(depth, nan=0.0, posinf=10.0, neginf=0.0), 0, 10)
        return rgb.astype(np.uint8, copy=False), depth.astype(np.float32, copy=False)

    def observe_front_depth(self) -> np.ndarray:
        """Render only the forward depth camera for primitive safety checks."""
        sensor = self._sim._sensors["depth_0"]
        sensor.draw_observation()
        depth = sensor.get_observation()
        return np.clip(np.nan_to_num(depth, nan=0.0, posinf=10.0, neginf=0.0),
                       0, 10).astype(np.float32, copy=False)

    def pose(self) -> Tuple[np.ndarray, float]:
        """Return current xyz odometry and global heading in radians."""
        from habitat_sim.utils.common import quat_rotate_vector

        state = self._agent.get_state()
        forward = quat_rotate_vector(state.rotation, np.array([0.0, 0.0, -1.0]))
        return np.asarray(state.position, dtype=np.float64).copy(), math.atan2(-forward[0], -forward[2])

    def step(self, action: str) -> bool:
        """Execute one collision-filtered primitive and return its collision flag.

        Agent.act uses the simulator's installed navigation-mesh collision filter.
        Calling it directly avoids rendering all 24 cameras after every primitive;
        a panorama is rendered only when the policy requests observe(). Physics is
        disabled for the static MP3D scenes, so no physics advance is necessary.
        """
        if action not in ("move_forward", "turn_left", "turn_right"):
            raise ValueError("Unsupported primitive action: " + str(action))
        before, _ = self.pose()
        collision = bool(self._agent.act(action))
        after, _ = self.pose()
        self.primitive_actions += 1
        self.collision_count += int(collision)
        self.path_length += float(np.linalg.norm(after - before))
        self.trajectory.append(after.tolist())
        self.actions.append(action)
        return collision

    def close(self):
        if not self._closed:
            self._sim.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
