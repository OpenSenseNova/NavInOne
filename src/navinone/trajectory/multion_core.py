# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""MultiON object placement and the region DFS rollout."""

from dataclasses import dataclass
import math
from pathlib import Path

import habitat_sim
from habitat_sim.utils.common import quat_from_coeffs, quat_rotate_vector, quat_to_coeffs
import magnum as mn
import numpy as np

from navinone.data_generation.multion_adapter import digest
from navinone.trajectory.common import compute_yaw_angle_diff, compute_yaw_to_target, get_navmesh_from_finder
from navinone.trajectory.dfs_generation import DFSState, generate_region_path_via_dfs

VIEWS = ("down_left", "down_front", "down_right")
ACTION_NAMES = {"stop": "FOUND", "move_forward": "MOVE_FORWARD",
                "turn_left": "TURN_LEFT", "turn_right": "TURN_RIGHT"}


@dataclass
class Config:
    package: str = "3_ON_REAL_val"
    split: str = "train"
    scene: str = "00829-QaLdnwvtxbs"
    episode_id: str = "0"
    object_root: str = "data/multion/multion_real_objects"
    planner: str = "both"
    gpu_id: int = 0
    seed: int = 100
    max_steps: int = 2500
    forward_step: float = 0.25
    turn_angle: float = 30.0
    sensor_height: float = 1.5
    agent_height: float = 1.5
    agent_radius: float = 0.1
    hfov: float = 79.0
    side_yaw: float = 60.0
    down_pitch: float = 45.0
    render_size: int = 512
    save_size: int = 512
    contrast: float = 1.0
    success_distance: float = 0.25
    success_angle: float = 60.0
    waypoint_radius: float = 0.25
    fps: int = 5


class TaskState:
    """Training FOUND (<0.25m); explicit historical rules are validation-only."""

    def __init__(self, num_goals, max_steps=2500, success_distance=0.25, inclusive=False):
        if num_goals < 1 or max_steps < 1:
            raise ValueError("Positive goal count and action budget required")
        self.num_goals = num_goals
        self.max_steps = max_steps
        self.goal_index = 0
        self.steps = 0
        self.done = False
        self.success = False
        self.failure_reason = None
        self.success_distance = success_distance
        self.inclusive = inclusive

    @classmethod
    def for_saved_config(cls, num_goals, config):
        """Recognize old task semantics without modifying saved metadata/hashes."""
        if (config.render_size, config.save_size, config.contrast, config.success_distance) == (512, 512, 1.0, 0.25):
            return cls(num_goals, config.max_steps)
        if (config.render_size == 256 and config.save_size == 512
                and config.contrast in (1.0, 1.5) and config.success_distance == 1.0):
            return cls(num_goals, config.max_steps, success_distance=1.0, inclusive=True)
        raise ValueError("Unrecognized historical rendering/task rules")

    def advance(self, action, distance):
        if self.done:
            raise RuntimeError("Cannot act after episode termination")
        if action not in ACTION_NAMES:
            raise ValueError(f"Unknown action: {action}")
        self.steps += 1
        found = action == "stop"
        within = distance <= self.success_distance if self.inclusive else distance < self.success_distance
        sub_success = found and math.isfinite(distance) and within
        if found:
            if sub_success:
                self.goal_index += 1
                self.success = self.goal_index == self.num_goals
                self.done = self.success
            else:
                self.done = True
                self.failure_reason = "wrong_found"
        if self.steps >= self.max_steps and not self.done:
            self.done = True
            self.failure_reason = "max_steps"
        return {"found": found, "sub_success": sub_success,
                "goal_index_after": self.goal_index, "episode_over": self.done,
                "success": self.success, "failure_reason": self.failure_reason}

def view_definitions(config):
    """Observation order; negative pitch looks down about each camera's local X."""
    yaws = (config.side_yaw, 0.0, -config.side_yaw)
    pitches = (-config.down_pitch,) * 3
    return [{"name": name, "yaw_deg": yaw, "pitch_deg": pitch}
            for name, yaw, pitch in zip(VIEWS, yaws, pitches)]

def render_goal_reached(distance, yaw_error, config):
    return distance < config.success_distance and yaw_error < config.success_angle


def geometry_digest(vertices):
    # JSON hash explicitly captures triangle ordering as well as coordinates.
    return digest(vertices.tolist())

def dfs_waypoints(graph, state, start, goal):
    """Use LH-VLN's region DFS search, without its runtime repair/fallback paths."""
    path, _ = generate_region_path_via_dfs(graph, start, goal, dfs_state=state)
    if not path:
        raise RuntimeError("Region DFS found no path; no planner fallback is allowed")
    waypoints = []
    for rid in path[1:-1]:
        centers = graph.navmesh_verts[graph._region_tri_map[rid]].mean(axis=1)
        center = graph._region_centroids[rid]
        # Pick an actual triangle interior, not a possibly off-mesh room centroid.
        idx = int(np.argmin(np.sum((centers - center) ** 2, axis=1)))
        waypoints.append(centers[idx].tolist())
    waypoints.append(list(goal))
    return path, waypoints


def geodesic(finder, start, goal):
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(goal, dtype=np.float32)
    if not finder.find_path(path) or not math.isfinite(path.geodesic_distance):
        raise RuntimeError(f"Unreachable source coordinate: {start} -> {goal}")
    return float(path.geodesic_distance)

def make_sensor_specs(config):
    """Three simultaneous RGB cameras, all looking down 45 degrees."""
    sensors = []
    for view in view_definitions(config):
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid = view["name"]
        sensor.sensor_type = habitat_sim.SensorType.COLOR
        sensor.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sensor.resolution = [config.render_size, config.render_size]
        sensor.position = mn.Vector3(0.0, config.sensor_height, 0.0)
        # Habitat composes yaw then local pitch: all three cameras look down 45°,
        # including the left/right pair. Specs also survive agent pose resets.
        sensor.orientation = mn.Vector3(math.radians(view["pitch_deg"]),
                                        math.radians(view["yaw_deg"]), 0.0)
        sensor.hfov = config.hfov
        sensors.append(sensor)
    return sensors

class MultiONEnvironment:
    """Minimal offline adapter for the pinned official object and FOUND rules."""

    def __init__(self, config, episode, category_ids, inputs):
        self.config = config
        self.episode = episode
        self.state = TaskState(len(episode["goals"]), config.max_steps)
        sim_config = habitat_sim.SimulatorConfiguration()
        sim_config.scene_id = inputs["scene_path"]
        sim_config.gpu_device_id = config.gpu_id
        sim_config.enable_physics = False
        sim_config.allow_sliding = True
        sim_config.random_seed = config.seed
        agent_config = habitat_sim.agent.AgentConfiguration()
        agent_config.height = config.agent_height
        agent_config.radius = config.agent_radius
        agent_config.sensor_specifications = make_sensor_specs(config)
        agent_config.action_space = {
            name: habitat_sim.agent.ActionSpec(name, habitat_sim.agent.ActuationSpec(amount=amount))
            for name, amount in (("move_forward", config.forward_step),
                                 ("turn_left", config.turn_angle), ("turn_right", config.turn_angle))
        }
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_config, [agent_config]))
        try:
            if not self.sim.pathfinder.load_nav_mesh(inputs["navmesh_path"]):
                raise RuntimeError("Cannot load selected source NavMesh")
            self.sim.seed(config.seed)
            self.object_placement = self._place_objects(category_ids, inputs)
            state = habitat_sim.AgentState()
            state.position = np.asarray(episode["start_position"], dtype=np.float32)
            state.rotation = quat_from_coeffs(np.asarray(episode["start_rotation"], dtype=np.float32))
            self.agent = self.sim.initialize_agent(0, state)
            # No initial action and no teleporting/snapping of source coordinates.
            if not np.allclose(self.agent.get_state().position, episode["start_position"], atol=1e-6):
                raise RuntimeError("Simulator changed the source start position")
            runtime_vertices, _, _ = get_navmesh_from_finder(self.sim.pathfinder)
            if geometry_digest(runtime_vertices) != inputs["region_provenance"]["geometry_sha256"]:
                raise RuntimeError("Runtime NavMesh changed after placing objects")
        except BaseException:
            self.sim.close()
            raise

    def _place_objects(self, category_ids, inputs):
        manager = self.sim.get_rigid_object_manager()
        manager.remove_all_objects()
        templates = self.sim.get_object_template_manager()
        # This mirrors official MultiObjectNavigationTask.reset: template defaults,
        # source translations and category IDs offset by one. No physics stepping.
        templates.load_configs(str(Path(self.config.object_root)), True)
        placement = []
        for role in ("goals", "distractors"):
            for index, goal in enumerate(self.episode[role]):
                category = goal["object_category"]
                handles = [h for h in templates.get_template_handles(category)
                           if Path(h).name == Path(inputs["templates"][category]).name]
                if len(handles) != 1:
                    raise ValueError(f"Expected one exact object template for {category}: {handles}")
                obj = manager.add_object_by_template_handle(handles[0])
                if obj is None:
                    raise RuntimeError(f"Cannot insert object: {category}")
                obj.semantic_id = int(category_ids[category]) + 1
                obj.translation = np.asarray(goal["position"], dtype=np.float32)
                if not np.allclose(obj.translation, goal["position"], atol=1e-6):
                    raise RuntimeError(f"Object placement changed: {category}")
                placement.append({"role": role, "index": index, "category": category,
                                  "position": list(obj.translation), "semantic_id": obj.semantic_id,
                                  "rotation_xyzw": list(obj.rotation.vector) + [float(obj.rotation.scalar)],
                                  "template": handles[0]})
        return placement

    def pose(self):
        state = self.agent.get_state()
        forward = quat_rotate_vector(state.rotation, np.array([0.0, 0.0, -1.0]))
        heading = float(np.degrees(np.arctan2(forward[0], forward[2])))
        return {"position": [float(v) for v in state.position],
                "rotation_xyzw": [float(v) for v in quat_to_coeffs(state.rotation)],
                "yaw_deg": heading}

    def distance(self, goal):
        return geodesic(self.sim.pathfinder, self.agent.get_state().position, goal)

    def heading_error(self, goal):
        pose = self.pose()
        if np.linalg.norm((np.asarray(goal) - pose["position"])[[0, 2]]) < 1e-7:
            return 0.0, 0.0
        target = compute_yaw_to_target(pose["position"], goal)
        delta = (target - pose["yaw_deg"] + 180.0) % 360.0 - 180.0
        return compute_yaw_angle_diff(pose["yaw_deg"], target), delta

    def step(self, action):
        if self.state.done:
            raise RuntimeError("Action after episode end")
        before = self.pose()
        goal_index = self.state.goal_index
        goal = self.episode["goals"][goal_index]["position"]
        if action == "stop":
            # Official FOUND returns current-pose observations, with no movement.
            observations = self.sim.get_sensor_observations()
        else:
            observations = self.sim.step(action)
        distance = self.distance(goal)
        yaw_error, _ = self.heading_error(goal)
        event = self.state.advance(action, distance)
        return observations, {"step": self.state.steps - 1, "action": action,
                              "environment_action": ACTION_NAMES[action],
                              "goal_index": goal_index, "pose_before": before,
                              "pose_after": self.pose(), "geodesic_distance": distance,
                              "yaw_error_deg": yaw_error, **event}

    def close(self):
        self.sim.close()

def execute_planner(env, graph, planner, record, plans):
    """Navigate in source coordinates, keeping one DFS state across all goals."""
    dfs_state = DFSState()
    cfg = env.config
    for goal_index, goal in enumerate(env.episode["goals"]):
        if env.state.done:
            break
        target = goal["position"]
        start = env.pose()["position"]
        visited_before = sorted(dfs_state.visited)
        if planner == "region_dfs":
            region_path, waypoints = dfs_waypoints(graph, dfs_state, start, target)
        else:
            region_path, waypoints = [], [target]
        # All selected DFS waypoints must be on the original NavMesh and reachable.
        previous = start
        for point in waypoints:
            if not env.sim.pathfinder.is_navigable(np.asarray(point, dtype=np.float32)):
                raise RuntimeError(f"Off-mesh DFS waypoint: {point}")
            geodesic(env.sim.pathfinder, previous, point)
            previous = point
        plans.append({"goal_index": goal_index, "region_path": region_path,
                      "waypoints": waypoints, "visited_before": visited_before,
                      "visited_after_search": sorted(dfs_state.visited)})
        print(f"[{planner}] goal {goal_index + 1}: {goal['object_category']}; "
              f"region path={region_path}; waypoints={len(waypoints)}", flush=True)
        for waypoint_index, waypoint in enumerate(waypoints):
            final = waypoint_index == len(waypoints) - 1
            radius = (getattr(env, "final_follower_radius", 0.95 * cfg.success_distance)
                      if final else cfg.waypoint_radius)
            follower = habitat_sim.nav.GreedyGeodesicFollower(
                pathfinder=env.sim.pathfinder, agent=env.agent, goal_radius=radius,
                stop_key="stop", forward_key="move_forward", left_key="turn_left",
                right_key="turn_right",
            )
            while not env.state.done and env.state.goal_index == goal_index:
                distance = env.distance(target)
                error, delta = env.heading_error(target)
                if render_goal_reached(distance, error, cfg):
                    action = "stop"
                elif distance < cfg.success_distance:
                    action = "turn_left" if delta > 0 else "turn_right"
                elif not final and env.distance(waypoint) < radius:
                    break
                else:
                    action = follower.next_action_along(np.asarray(waypoint, dtype=np.float32))
                    if action in (None, "stop"):
                        raise RuntimeError("Follower stopped outside the required waypoint/goal threshold")
                observations, event = env.step(action)
                record(observations, event)
                if event["sub_success"]:
                    print(f"[{planner}] FOUND goal {goal_index + 1} at step {event['step']}: "
                          f"distance={event['geodesic_distance']:.3f}m, "
                          f"yaw={event['yaw_error_deg']:.1f}deg", flush=True)
            if env.state.done or env.state.goal_index != goal_index:
                break
