"""Primitive-action controller with odometry-only physical return for CSE."""
import math
import numpy as np


def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


def depth_points(depth, sensor_height=1.25, hfov_degrees=90., stride=2):
    """Backproject measured pixels to forward/left/height above the robot base."""
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    rows, cols = np.mgrid[0:height:stride, 0:width:stride]
    forward = depth[::stride, ::stride]
    focal = (width/2.) / math.tan(math.radians(hfov_degrees/2.))
    left = (width/2.-cols)*forward/focal
    elevation = sensor_height+(height/2.-rows)*forward/focal
    valid = np.isfinite(forward) & (forward > .02)
    return np.column_stack((forward[valid], left[valid], elevation[valid]))


def depth_obstacles(depth, sensor_height=1.25, hfov_degrees=90., stride=2,
                    max_step_height=.20, height_tolerance=.001):
    """Return forward/left points above the robot's configured step capability.

    The 1 mm tolerance only accommodates numeric error at the height boundary.
    This is a conservative near-field obstacle filter, not a staircase planner.
    No navigation mesh, semantic labels, goal metadata or unobserved map is used.
    """
    points = depth_points(depth, sensor_height, hfov_degrees, stride)
    valid = (points[:, 2] > max_step_height+height_tolerance) & (points[:, 2] <= 1.5)
    return points[valid, :2]


def front_corridor_blocked(points, clearance, step_size=.25):
    """A measured obstacle behind the body cannot block a forward primitive."""
    return bool(len(points) and np.any((points[:, 0] >= 0) &
                (points[:, 0] < step_size+clearance) & (np.abs(points[:, 1]) < clearance)))


class Controller:
    def __init__(self, sim, max_actions=500, safety_margin=0.3, strategy='depth_steer',
                 robot_radius=0.1, obstacle_margin=0.04, max_step_height=.20):
        self.sim, self.max_actions, self.safety_margin = sim, max_actions, safety_margin
        if strategy not in ('depth_steer', 'legacy'):
            raise ValueError('Unknown local controller strategy: '+str(strategy))
        self.strategy = strategy
        self.clearance = float(robot_radius+obstacle_margin)
        self.max_step_height = float(max_step_height)
        if not math.isfinite(self.max_step_height) or self.max_step_height < 0:
            raise ValueError('max_step_height must be a finite nonnegative height in metres')
        self.step_height_tolerance = .001
        self.blocked_directions = []
        self._obstacle_frames = []
        self.metadata = {'strategy': strategy, 'robot_radius_m': robot_radius,
                         'obstacle_margin_m': obstacle_margin, 'sensor_height_m': 1.25,
                         'max_step_height_m': self.max_step_height,
                         'step_height_tolerance_m': self.step_height_tolerance,
                         'obstacle_height_m': [self.max_step_height+self.step_height_tolerance, 1.5],
                         'obstacle_height_lower_bound_exclusive': True,
                         'max_local_steering_degrees': 45,
                         'recent_depth_frames': 8, 'local_obstacle_radius_m': 3.,
                         'obstacle_cache_coordinates': 'world_xyz',
                         'uses': 'current/recent observed metric depth and odometry only'}

    @property
    def remaining(self):
        return self.max_actions-len(self.sim.actions)

    def _act(self, action):
        if self.remaining <= 0:
            return True
        return self.sim.step(action)

    def turn(self, angle, reserve=0):
        count = round(abs(wrap(angle))/math.radians(15))
        action = "turn_left" if wrap(angle) > 0 else "turn_right"
        for _ in range(min(count, max(0, self.remaining-reserve))):
            self._act(action)

    def execute(self, waypoint, reserve=0, reversible=False):
        if self.strategy == 'legacy':
            return self._execute_legacy(waypoint, reserve)
        return self._execute_depth_steer(waypoint, reserve, reversible)

    def _front_depth(self):
        if hasattr(self.sim, 'observe_front_depth'):
            return self.sim.observe_front_depth()
        return self.sim.observe()[1][0]

    def _local_obstacles(self, front, position, heading):
        points = depth_points(front)
        points = points[np.linalg.norm(points[:, :2], axis=1) <= 3.]
        sine, cosine = math.sin(heading), math.cos(heading)
        if len(points):
            world = np.column_stack((position[0]-sine*points[:,0]-cosine*points[:,1],
                                     position[1]+points[:,2],
                                     position[2]-cosine*points[:,0]+sine*points[:,1]))
            _, indices = np.unique(np.rint(world/.04).astype(int), axis=0, return_index=True)
            world = world[indices]
        else:
            world = np.empty((0, 3))
        self._obstacle_frames.append(world)
        self._obstacle_frames = self._obstacle_frames[-8:]
        # Low furniture can leave the forward camera's vertical field of view
        # when approached. Keep measured XYZ, so every query reclassifies height
        # relative to the current feet after the robot ascends or descends.
        world = np.concatenate(self._obstacle_frames)
        offsets = world-position
        valid = ((np.linalg.norm(offsets[:, [0, 2]], axis=1) <= 3.) &
                 (offsets[:, 1] > self.max_step_height+self.step_height_tolerance) &
                 (offsets[:, 1] <= 1.5))
        offsets = offsets[valid]
        return np.column_stack((-sine*offsets[:,0]-cosine*offsets[:,2],
                                -cosine*offsets[:,0]+sine*offsets[:,2]))

    def _execute_depth_steer(self, waypoint, reserve, reversible):
        start, heading = self.sim.pose()
        index, path_before = len(self.sim.actions), self.sim.path_length
        distance = max(0., float(waypoint['distance']))
        target_heading = heading+float(waypoint['bearing'])
        target = start+np.array([-math.sin(target_heading)*distance, 0., -math.cos(target_heading)*distance])
        turn_count = round(abs(wrap(waypoint['bearing']))/math.radians(15))
        # Bounded local correction, not a route planner. Detours are charged in
        # exactly the same primitive-action/path-length budget as forward motion.
        action_limit = turn_count+min(48, 4*math.ceil(distance/.25)+8)
        travel_limit = 1.5*distance+.5
        collision_count, depth_blocked, steering_turns = 0, False, 0
        rejected = []

        def available():
            used = len(self.sim.actions)-index
            required = max(reserve, used+24 if reversible else 0)
            return min(self.remaining-required, action_limit-used)

        # Face the requested waypoint first, then use only the current depth.
        initial_action = 'turn_left' if wrap(waypoint['bearing']) > 0 else 'turn_right'
        for _ in range(turn_count):
            if available() < (2 if reversible else 1):
                break
            self._act(initial_action)
        while available() > 0 and self.sim.path_length-path_before < travel_limit:
            position, current_heading = self.sim.pose()
            delta = target-position
            remaining_distance = float(np.linalg.norm(delta[[0, 2]]))
            if remaining_distance <= .18 or distance <= 0:
                break
            goal_angle = wrap(math.atan2(-delta[0], -delta[2])-current_heading)
            front = self._front_depth()
            if not np.any(np.isfinite(front) & (front > .02)):
                depth_blocked = True
                break
            obstacles = self._local_obstacles(front, position, current_heading)
            desired = np.array([math.cos(goal_angle), math.sin(goal_angle)])*remaining_distance
            feasible = []
            for degrees in (0, -15, 15, -30, 30, -45, 45):
                angle = math.radians(degrees)
                direction = np.array([math.cos(angle), math.sin(angle)])
                if abs(wrap(angle-goal_angle)) >= math.radians(80):
                    continue
                turns = abs(degrees)//15
                # Each extra probe action also needs one reserved inverse action.
                if available() < (turns+1)*(2 if reversible else 1):
                    continue
                blocked = any(np.linalg.norm(position[[0,2]]-np.asarray(item['position'])[[0,2]]) < .4 and
                              abs(wrap(current_heading+angle-item['heading'])) < math.radians(22)
                              for item in self.blocked_directions[-12:])
                if blocked:
                    continue
                free_distance = 10.
                if len(obstacles):
                    along = obstacles@direction
                    lateral = obstacles[:, 1]*direction[0]-obstacles[:, 0]*direction[1]
                    # A circular robot swept along the ray meets this inflated
                    # corridor. Pixels behind the current centre cannot block it.
                    in_corridor = (along >= 0) & (np.abs(lateral) < self.clearance)
                    if in_corridor.any():
                        free_distance = max(0., float(along[in_corridor].min())-self.clearance)
                if free_distance < .25:
                    continue
                # Require this primitive to make metric progress to the original
                # local waypoint; a longer horizon favours a clear side of a bench.
                one_step_progress = remaining_distance-float(np.linalg.norm(desired-.25*direction))
                if one_step_progress <= .005:
                    continue
                horizon = min(1.0, remaining_distance, free_distance)
                progress = remaining_distance-float(np.linalg.norm(desired-horizon*direction))
                score = progress-.015*turns
                feasible.append((score, -turns, angle))
            if not feasible:
                depth_blocked = True
                break
            angle = max(feasible)[2]
            turns = round(abs(angle)/math.radians(15))
            turn_action = 'turn_left' if angle > 0 else 'turn_right'
            for _ in range(turns):
                if available() <= 0:
                    break
                self._act(turn_action)
                steering_turns += 1
            if available() <= 0:
                break
            old, executed_heading = self.sim.pose()
            attempted = old+np.array([-math.sin(executed_heading)*.25, 0., -math.cos(executed_heading)*.25])
            if turns:
                # A steered camera reveals previously unseen side pixels. Check
                # the newly observed swept corridor before committing translation.
                newly_visible = self._local_obstacles(self._front_depth(), old, executed_heading)
                unsafe = front_corridor_blocked(newly_visible, self.clearance)
                if unsafe:
                    item = {'position': old.tolist(), 'heading': float(executed_heading),
                            'attempted_position': attempted.tolist(), 'reason': 'observed_depth_obstacle'}
                    self.blocked_directions.append(item)
                    rejected.append(item)
                    continue
            collision = bool(self._act('move_forward'))
            new, _ = self.sim.pose()
            if collision or np.linalg.norm(new-old) < .05:
                collision_count += 1
                item = {'position': old.tolist(), 'heading': float(executed_heading),
                        'attempted_position': attempted.tolist()}
                self.blocked_directions.append(item)
                rejected.append(item)
                if collision_count >= 2:
                    break
        end, end_heading = self.sim.pose()
        return {'requested_distance': waypoint['distance'],
                'requested_bearing_degrees': round(math.degrees(waypoint['bearing']), 1),
                'actual_distance': round(self.sim.path_length-path_before, 3),
                'displacement': round(float(np.linalg.norm(end-start)), 3),
                'heading_change_degrees': round(math.degrees(wrap(end_heading-heading)), 1),
                'collision': bool(collision_count), 'collision_count': collision_count,
                'depth_blocked': depth_blocked, 'blocked_directions': rejected,
                'remaining_target_distance': round(float(np.linalg.norm((target-end)[[0,2]])), 3),
                'local_steering_actions': steering_turns, 'strategy': self.strategy,
                'primitive_actions': self.sim.actions[index:]}

    def _execute_legacy(self, waypoint, reserve=0):
        start, heading = self.sim.pose()
        idx = len(self.sim.actions)
        before = self.sim.path_length
        self.turn(waypoint["bearing"], reserve=reserve)
        collision, depth_blocked = False, False
        for _ in range(max(0, round(waypoint["distance"]/0.25))):
            if self.remaining <= reserve:
                break
            if hasattr(self.sim, "observe_front_depth"):
                front = self.sim.observe_front_depth()
            else:
                _, depth = self.sim.observe()
                front = depth[0]
            h, w = front.shape[:2]
            # Narrow robot-width column at body height; positive finite metric depth.
            band = front[int(h*.35):int(h*.70), int(w*.43):int(w*.57)]
            valid = band[np.isfinite(band) & (band > 0.02)]
            if not valid.size or float(np.percentile(valid, 10)) < self.safety_margin:
                depth_blocked = True
                break
            old, _ = self.sim.pose()
            collision = bool(self._act("move_forward"))
            new, _ = self.sim.pose()
            if collision or np.linalg.norm(new-old) < 0.05:
                collision = True
                break
        end, end_heading = self.sim.pose()
        return {"requested_distance": waypoint["distance"],
                "requested_bearing_degrees": round(math.degrees(waypoint["bearing"]), 1),
                "actual_distance": round(self.sim.path_length-before, 3),
                "displacement": round(float(np.linalg.norm(end-start)), 3),
                "heading_change_degrees": round(math.degrees(wrap(end_heading-heading)), 1),
                "collision": collision, "depth_blocked": depth_blocked,
                "primitive_actions": self.sim.actions[idx:]}

    def return_probe(self, origin, origin_heading, outbound_actions):
        """Reverse the executed primitives; no reset, teleport, map or shortest path."""
        idx = len(self.sim.actions)
        before = self.sim.path_length
        self.turn(math.pi)
        inverse = {"turn_left": "turn_right", "turn_right": "turn_left",
                   "move_forward": "move_forward"}
        for action in reversed(outbound_actions):
            if self.remaining <= 12:
                break
            self._act(inverse[action])
        self.turn(math.pi)
        pos, heading = self.sim.pose()
        error = float(np.linalg.norm(pos-origin))
        heading_error = abs(wrap(heading-origin_heading))
        return {"returned": error <= 0.3 and heading_error <= math.radians(8),
                "position_error": error, "heading_error_degrees": math.degrees(heading_error),
                "path_length": self.sim.path_length-before,
                "primitive_actions": self.sim.actions[idx:]}
