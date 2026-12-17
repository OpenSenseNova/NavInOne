# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Isolated Habitat bridge; official placements, LH-VLN stop progression."""

from __future__ import annotations

import json
import io
import math
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from navinone._runtime.simulators.base_bridge import BaseBridge
from navinone._runtime.communication.socket_channel import SocketChannel
from navinone._runtime.tasks.multion.state import ACTIONS, EpisodeState


class MultiONBridge(BaseBridge):
    sim = None

    def __init__(self, workspace, simulator_kwargs=None):
        super().__init__(workspace, simulator_kwargs)
        self._image_cache = None
        self._listener = self._connection = None
        self.save_images = self.simulator_kwargs.get("save_images", True)
        if not isinstance(self.save_images, bool):
            raise ValueError("save_images must be a boolean")
        if not self.save_images and not self.simulator_kwargs.get("agentic_mode"):
            raise ValueError("save_images=false requires MultiON agentic_mode")

    def run(self):
        if self.save_images:
            return super().run()
        # The private IPC workspace contains only a socket and status metadata;
        # image bytes never pass through command/response JSON files.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(self.workspace / "bridge.sock"))
            listener.listen(1)
            listener.settimeout(self.idle_timeout)
            self._listener = listener
            try:
                super().run()
            finally:
                if self._connection is not None:
                    self._connection.close()
                self._listener = self._connection = None
                self.close()

    def _receive_command(self):
        if self._listener is None:
            return super()._receive_command()
        if self._connection is None:
            sock, _ = self._listener.accept()
            self._connection = SocketChannel(sock)
        return self._connection.recv(deadline=time.monotonic() + self.idle_timeout)

    def _send_response(self, response):
        if self._connection is None:
            return super()._send_response(response)
        self._connection.send(response, deadline=time.monotonic() + self.idle_timeout)

    def _clear_image_cache(self):
        if self._image_cache is not None:
            self._image_cache.cleanup()
            self._image_cache = None

    @property
    def native_png_observations(self):
        # Missing in old saved run configs: preserve their original rendering.
        return (self.simulator_kwargs.get("agentic_mode", False)
                and self.simulator_kwargs.get("native_png_observations", False))

    def _create_env(self, reset_config, simulator_kwargs):
        return object()

    def _on_reset(self, env, reset_config):
        # All consumers have finished the previous episode before reset.
        self._clear_image_cache()
        import habitat_sim
        from habitat_sim.utils.common import quat_from_coeffs

        if self.sim is not None:
            self.sim.close()
            self.sim = None
        self.episode = json.loads(reset_config["episode"])
        cfg = self.simulator_kwargs
        scene_id = Path(self.episode["scene_id"])
        scene = Path(cfg["scene_root"]) / scene_id.parent.name / scene_id.name
        mesh = scene.with_suffix(".navmesh")
        for path in (scene, mesh):
            if not path.is_file():
                raise FileNotFoundError(path)
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = str(scene)
        sim_cfg.gpu_device_id = int(cfg.get("_assigned_gpu_id", 0))
        sim_cfg.enable_physics = False
        sim_cfg.allow_sliding = True
        sim_cfg.random_seed = 100
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.height, agent_cfg.radius = 1.5, 0.1
        sensors = []
        for name, yaw in (("left", 60), ("front", 0), ("right", -60)):
            sensor = habitat_sim.CameraSensorSpec()
            sensor.uuid = name
            sensor.sensor_type = habitat_sim.SensorType.COLOR
            sensor.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
            size = 512 if self.native_png_observations else 256
            sensor.resolution = [size, size]
            sensor.position = [0.0, 1.5, 0.0]
            sensor.orientation = [math.radians(-45), math.radians(yaw), 0.0]
            sensor.hfov = 79
            sensors.append(sensor)
        if self.native_png_observations:
            # Same-region QA uses the separate LH-VLN Spot panorama camera,
            # not the downward-looking MultiON navigation camera.
            sensor = habitat_sim.CameraSensorSpec()
            sensor.uuid = "panorama"
            sensor.sensor_type = habitat_sim.SensorType.COLOR
            sensor.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
            sensor.resolution = [512, 512]
            sensor.position = [0.0, 0.5, 0.0]
            sensor.orientation = [0.0, 0.0, 0.0]
            sensor.hfov = 90
            sensors.append(sensor)
        agent_cfg.sensor_specifications = sensors
        agent_cfg.action_space = {
            name: habitat_sim.agent.ActionSpec(name, habitat_sim.agent.ActuationSpec(amount=amount))
            for name, amount in (("move_forward", 0.25), ("turn_left", 30), ("turn_right", 30))}
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        try:
            if not self.sim.pathfinder.load_nav_mesh(str(mesh)):
                raise RuntimeError(f"Cannot load {mesh}")
            settings = self.sim.pathfinder.nav_mesh_settings
            if not np.isclose(settings.agent_height, 1.5) or not np.isclose(settings.agent_radius, 0.1):
                raise ValueError("Source NavMesh agent dimensions must be 1.5 m / 0.1 m")
            self.sim.seed(100)
            self._place_objects()
            start = habitat_sim.AgentState()
            start.position = np.asarray(self.episode["start_position"], dtype=np.float32)
            start.rotation = quat_from_coeffs(self.episode["start_rotation"])
            self.agent = self.sim.initialize_agent(0, start)
            goals = [g["position"] for g in self.episode["goals"]]
            self.goals = goals
            self._paper_full = sum(self._geodesic(a, b) for a, b in zip(
                [self.episode["start_position"], *goals], goals))
            self._paper_last_goal = self.episode["start_position"]
            self._paper_subset = self._paper_traveled = self._paper_at_last_stop = 0.0
            # Source points may sit just outside the walkable surface. Keep
            # their original positions and let geodesic queries check reachability.
            gt_steps = self._reference_steps()
            distances = [self._distance(goal) for goal in goals]
            self.state = EpisodeState(distances, gt_steps, int(cfg.get("max_steps", 2500)),
                                      float(cfg.get("success_distance", 1.0)),
                                      cfg.get("subtask_max_steps"))
            return self.sim.get_sensor_observations()
        except BaseException:
            self.sim.close()
            self.sim = None
            raise

    def _place_objects(self):
        kind = self.episode["objects_type"].lower()
        root = Path(self.simulator_kwargs["object_root"]) / f"multion_{kind}_objects"
        templates = self.sim.get_object_template_manager()
        objects = self.sim.get_rigid_object_manager()
        templates.load_configs(str(root), True)
        for goal in self.episode["goals"] + self.episode.get("distractors", []):
            category = goal["object_category"]
            expected = f"{category}.object_config.json"
            handles = [h for h in templates.get_template_handles(category) if Path(h).name == expected]
            if len(handles) != 1:
                raise ValueError(f"Expected one exact template for {category}: {handles}")
            obj = objects.add_object_by_template_handle(handles[0])
            if obj is None:
                raise RuntimeError(f"Cannot place {category}")
            obj.semantic_id = int(self.episode["category_ids"][category]) + 1
            obj.translation = np.asarray(goal["position"], dtype=np.float32)

    def _distance(self, goal):
        return self._geodesic(self.agent.get_state().position, goal)

    def _geodesic(self, start, goal):
        import habitat_sim
        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(start, dtype=np.float32)
        path.requested_end = np.asarray(goal, dtype=np.float32)
        if not self.sim.pathfinder.find_path(path) or not math.isfinite(path.geodesic_distance):
            raise RuntimeError("Target is unreachable on source NavMesh")
        return float(path.geodesic_distance)

    def _reference_steps(self):
        """LH-VLN needs reference action counts, absent from MultiON annotations.

        Compute a deterministic greedy reference through all goals (including
        turns and one stop per goal), without rendering or exposing it to the
        policy. Restore the exact initial pose and sensor states afterwards.
        """
        import habitat_sim
        initial = self.agent.get_state()
        threshold = float(self.simulator_kwargs.get("success_distance", 1.0))
        follower = habitat_sim.GreedyGeodesicFollower(
            self.sim.pathfinder, self.agent, goal_radius=threshold,
            stop_key="stop", forward_key="move_forward", left_key="turn_left", right_key="turn_right")
        counts = []
        try:
            for goal in self.goals:
                actions = follower.find_path(np.asarray(goal, dtype=np.float32))
                if not actions or actions[-1] != "stop":
                    raise RuntimeError("Reference path must end with stop")
                for action in actions[:-1]:
                    self.agent.act(action)
                if self._distance(goal) > threshold:
                    raise RuntimeError("Reference path did not reach the goal")
                counts.append(len(actions))
            return counts
        finally:
            self.agent.set_state(initial, reset_sensors=False)

    def _on_step(self, env, action_text):
        if action_text not in ACTIONS or self.state.done:
            raise ValueError(f"Invalid action or episode ended: {action_text}")
        before = self.agent.get_state().position.copy()
        if action_text == "stop":
            obs = self.sim.get_sensor_observations()
        else:
            obs = self.sim.step(action_text)
        stage = self.state.stage
        distance = self._distance(self.goals[stage])
        self._paper_traveled += math.dist(before, self.agent.get_state().position)
        advanced = self.state.advance(action_text, distance)
        if advanced and self.state.successes[stage]:
            self._paper_subset += self._geodesic(self._paper_last_goal, self.goals[stage])
            self._paper_last_goal = self.goals[stage]
            self._paper_at_last_stop = self._paper_traveled
        if advanced and not self.state.done:
            self.state.begin(self._distance(self.goals[self.state.stage]))
        if self.state.done:
            # Unattempted targets fail; retain real final errors, and mark them
            # invalid for TAR instead of reporting fictitious approach credit.
            for i, attempted in enumerate(self.state.attempted):
                if not attempted:
                    self.state.errors[i] = self._distance(self.goals[i])
        collision = action_text == "move_forward" and np.linalg.norm(
            self.agent.get_state().position - before) < 1e-5
        info = self.state.info()
        info["paper_path_lengths"] = [self._paper_full, self._paper_traveled,
                                       self._paper_subset, self._paper_at_last_stop]
        # Feedback acknowledges the action only, never reveals GT success/distance.
        info.update(last_action_success=float(not collision),
                    feedback=("Stopped; proceed to the next target." if action_text == "stop"
                              else "Target step limit reached; proceed to the next target.") if advanced else
                    ("Movement blocked." if collision else "Action executed."))
        return obs, 0.0, self.state.done, info

    def _extract_image(self, obs):
        return obs["front"][:, :, :3]

    def _extract_images(self, obs):
        from PIL import Image, ImageEnhance
        images = {}
        for name in ("left", "front", "right"):
            image = Image.fromarray(obs[name]).convert("RGB")
            if self.native_png_observations:
                if image.size != (512, 512):
                    raise ValueError("Native PNG observations require a 512 x 512 sensor")
            else:
                image = ImageEnhance.Contrast(image).enhance(1.5)
                image = image.resize((512, 512), Image.Resampling.BICUBIC)
            images[name] = np.asarray(image)
        return images

    def _extract_info(self, info):
        if self.simulator_kwargs.get("subtask_mode"):
            info = {**info, "subtask_index": self.state.stage,
                    "subtask_instruction": "" if self.state.done else
                    self.episode["info"]["subtask_instructions"][self.state.stage]}
        return {key: json.dumps(value) if isinstance(value, list) else value
                for key, value in info.items()}

    def _save_named_image(self, image_array, name):
        if not self.simulator_kwargs.get("agentic_mode"):
            return super()._save_named_image(image_array, name)
        from PIL import Image
        directory = Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        if self.save_images:
            directory.mkdir(parents=True, exist_ok=True)
        suffix = "png" if self.native_png_observations else "jpg"
        path = directory / f"step_{self.step_count:04d}_{name}.{suffix}"
        image = Image.fromarray(image_array).convert("RGB")
        if self.native_png_observations:
            return self._publish_image(image, path, "PNG")
        else:
            return self._publish_image(
                image, path, "JPEG", quality=95, subsampling=0,
                optimize=False, progressive=False,
            )

    def _publish_image(self, image, archive_path, image_format, **save_kwargs):
        """Archive every frame, but optionally serve same-node readers locally.

        Atomic rename on the shared mount does not guarantee immediate read
        visibility. Keep a private per-episode copy for all navigation, judge
        and panorama consumers; basenames still resolve in the saved trajectory.
        """
        if not self.save_images:
            from navinone._runtime.core.image import MemoryImage
            buffer = io.BytesIO()
            image.save(buffer, format=image_format, **save_kwargs)
            return MemoryImage(archive_path.name, buffer.getvalue())
        read_path = archive_path
        if (self.simulator_kwargs.get("agentic_mode", False)
                and self.simulator_kwargs.get("local_image_cache", False)):
            if self._image_cache is None:
                # Runner owns the root so forced shutdown can reclaim it;
                self._image_cache = tempfile.TemporaryDirectory(
                    prefix="easi-multion-images-",
                    dir=os.environ.get("EASI_BRIDGE_CACHE_DIR"))
            read_path = Path(self._image_cache.name) / archive_path.name
            self._save_image_atomically(image, read_path, image_format, **save_kwargs)
        # Do not acknowledge a frame if its archival write failed.
        self._save_image_atomically(image, archive_path, image_format, **save_kwargs)
        return str(read_path)

    @staticmethod
    def _save_image_atomically(image, path, image_format, **save_kwargs):
        """Publish only closed, flushed images to the separate policy process."""
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                image.save(stream, format=image_format, **save_kwargs)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            # Successful replace already consumes the temporary path. Never
            # stat/unlink it afterwards: shared-FS metadata can be stale.
            # Cleanup must also preserve the original write/publish error.
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _make_response(self, obs, reward=0.0, done=False, info=None):
        response = super()._make_response(obs, reward, done, info)
        if self.simulator_kwargs.get("agentic_mode"):
            state = self.agent.get_state()
            q = state.rotation
            yaw = math.atan2(2 * (q.w*q.y + q.x*q.z), 1 - 2 * (q.y*q.y + q.x*q.x))
            response["observation"]["agent_pose"] = [*map(float, state.position), yaw, 0.0, 0.0]
            # The model plans from the full instruction. Only the execution
            # stage is exposed, never annotated subtask text or GT regions.
            response["observation"]["metadata"]["subtask_stage"] = str(self.state.stage)
        return response

    def tool_capture_panorama(self, num_views=12, yaw_step_deg=30.0, reset_yaw=True):
        """Free scan; restore body and every sensor even if capture fails."""
        from PIL import Image
        if self.sim is None or self.state.done:
            raise RuntimeError("Panorama requires an active MultiON episode")
        if num_views != 12 or yaw_step_deg != 30.0 or not reset_yaw:
            raise ValueError("MultiON requires a restored 12 x 30 degree panorama")
        initial = self.agent.get_state()
        directory = Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        if self.save_images:
            directory.mkdir(parents=True, exist_ok=True)
        paths = []
        try:
            if self.native_png_observations:
                import habitat_sim
                scan = habitat_sim.AgentState()
                scan.position = initial.position.copy()
                # Default AgentState has identity rotation and no sensor poses.
                self.agent.set_state(scan, reset_sensors=True)
                obs = self.sim.get_sensor_observations()
            for i in range(num_views):
                if not self.native_png_observations:
                    obs = self.sim.step("turn_right")
                path = directory / f"step_{self.step_count:04d}_pano_{i:02d}_front.png"
                view = "panorama" if self.native_png_observations else "front"
                image = Image.fromarray(obs[view])
                if self.native_png_observations:
                    image = image.convert("RGB")
                read_path = self._publish_image(image, path, "PNG")
                paths.append({"front": read_path})
                if self.native_png_observations:
                    obs = self.sim.step("turn_left")
        finally:
            self.agent.set_state(initial, reset_sensors=False)
        return {"panorama_paths": paths, "step_count_delta": 0}

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        try:
            super().close()
        finally:
            self._clear_image_cache()


if __name__ == "__main__":
    MultiONBridge.main()
