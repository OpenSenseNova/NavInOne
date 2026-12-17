# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""LHPR-VLN bridge — wraps vendored SceneSimulator via BaseBridge.

This script runs inside the easi_habitat_sim_v0_3_0 conda env (Python 3.9).
Communicates with parent process via filesystem IPC.

Key difference from other bridges: creates a NEW SceneSimulator per episode
(Habitat-Sim ties one Simulator instance to one scene). The bridge calls
self.env.close() and recreates on each reset.

Usage:
    python bridge.py --workspace outputs/.cache/tmp/example [--data-dir data] [--simulator-kwargs '{}']
"""
from __future__ import annotations

import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

_repo_root = Path(__file__).resolve().parents[3]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from navinone._runtime.simulators.image_bridge import ImageBridge
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


class LHPRVLNBridge(ImageBridge):
    """BaseBridge wrapper for LHPR-VLN SceneSimulator.

    Unlike other bridges, this creates a new SceneSimulator per episode
    because Habitat-Sim binds one simulator instance to one scene file.
    """

    _scene_sim = None  # The vendored SceneSimulator (recreated per episode)
    _prev_position = None  # For collision detection
    _region_map = None  # RegionMap for GT region lookup (per episode; None = disabled)

    def _create_env(self, reset_config, simulator_kwargs):
        """Called once on first reset. We store simulator_kwargs and return
        a placeholder — the real SceneSimulator is created in _on_reset()."""
        # Store config for _on_reset to use
        self._sim_kwargs = simulator_kwargs
        return object()  # placeholder — _on_reset creates the real sim

    def _on_reset(self, env, reset_config):
        """Create a new SceneSimulator for this episode's scene."""
        from navinone._runtime.tasks.lhpr_vln.vendor.scene_simulator import SceneSimulator

        # Close previous simulator if any
        if self._scene_sim is not None:
            self._scene_sim.close()
            self._scene_sim = None

        data_dir = reset_config.get("data_dir") or self._sim_kwargs.get("data_dir", "")
        scene_base_path = str(Path(data_dir) / "hm3d") + "/"
        scene_dataset_path = str(Path(data_dir) / "hm3d" / "hm3d_annotated_basis.scene_dataset_config.json")

        # Parse episode data from reset_config
        targets = json.loads(reset_config["targets"]) if isinstance(reset_config["targets"], str) else reset_config["targets"]
        regions = json.loads(reset_config["regions"]) if isinstance(reset_config["regions"], str) else reset_config["regions"]
        fixed_objects_raw = reset_config.get("fixed_objects", [])
        if isinstance(fixed_objects_raw, str):
            fixed_objects = json.loads(fixed_objects_raw)
        else:
            fixed_objects = fixed_objects_raw or []
        # ``rooms`` is per-episode (room labels for each subtask, e.g.
        # ["Bedroom","Office","Office"]). Used by target_region_mode=
        # 'same_region_name' for lenient region matching. Optional —
        # empty list is fine when target_region_mode='single_region'.
        rooms_raw = reset_config.get("rooms")
        if isinstance(rooms_raw, str):
            rooms = json.loads(rooms_raw)
        else:
            rooms = rooms_raw or []
        gt_step = json.loads(reset_config.get("gt_step", "[]")) if isinstance(reset_config.get("gt_step"), str) else reset_config.get("gt_step")

        # Optional spawn pose. Per-subtask rows provide both fields; current
        # long-horizon rows provide start_pos and the task supplies yaw=180.
        # When no position is available, SceneSimulator samples a random
        # navigable point.
        start_pos_raw = reset_config.get("start_pos")
        if isinstance(start_pos_raw, str):
            start_pos = json.loads(start_pos_raw) if start_pos_raw else None
        else:
            start_pos = start_pos_raw
        start_yaw_raw = reset_config.get("start_yaw")
        if isinstance(start_yaw_raw, str):
            start_yaw = float(start_yaw_raw) if start_yaw_raw else None
        elif start_yaw_raw is not None:
            start_yaw = float(start_yaw_raw)
        else:
            start_yaw = None

        device = self._sim_kwargs.get("device", "cpu")
        if device == "gpu":
            gpu_device_id = self._sim_kwargs.get("_assigned_gpu_id", 0)
        else:
            gpu_device_id = -1
        max_steps = self._sim_kwargs.get("max_steps", 500)
        width = self._sim_kwargs.get("screen_width", 512)
        height = self._sim_kwargs.get("screen_height", 512)
        success_distance = self._sim_kwargs.get("success_distance", 0.25)
        forward_step_size = self._sim_kwargs.get("forward_step_size", 0.25)
        turn_angle = self._sim_kwargs.get("turn_angle", 30.0)
        sensors = self._sim_kwargs.get("sensors", None)
        # Task-level (not per-episode) — strict vs lenient region matching.
        target_region_mode = self._sim_kwargs.get(
            "target_region_mode", "single_region",
        )
        # Task-level (not per-episode) — env-grounded subtask progression.
        # When True, the simulator advances a subtask as soon as the agent
        # reaches the target (no `stop` needed) and skips too-far `stop`s.
        sim_env_stop_feedback = bool(
            self._sim_kwargs.get("sim_env_stop_feedback", False)
        )
        self._fixed_object_success = bool(
            self._sim_kwargs.get("fixed_object_success", True)
        )

        self._scene_sim = SceneSimulator(
            scene_id=reset_config["scene_id"],
            robot=reset_config.get("robot", "spot"),
            targets=targets,
            regions=regions,
            instruction=reset_config.get("instruction", ""),
            gt_step=gt_step if gt_step else None,
            scene_base_path=scene_base_path,
            scene_dataset_path=scene_dataset_path,
            gpu_device_id=gpu_device_id,
            success_distance=success_distance,
            max_steps=max_steps,
            width=width,
            height=height,
            forward_step_size=forward_step_size,
            turn_angle=turn_angle,
            sensors=sensors,
            rooms=rooms,
            fixed_objects=fixed_objects,
            target_region_mode=target_region_mode,
            start_pos=start_pos,
            start_yaw=start_yaw,
            sim_env_stop_feedback=sim_env_stop_feedback,
        )

        # SceneSimulator.__init__ already captured the initial observation
        # (via its own internal ``sim.step("move_forward")``) and populated
        # ``self.info``. Returning those directly matches fantasy-vln's
        # behaviour — fantasy's agent loop uses ``task_sim.observations`` as
        # the very first input without calling ``actor()`` beforehand.
        # Previously we called ``actor("move_forward")`` here, which applied
        # an EXTRA translation (another 0.25 m in the agent's facing
        # direction) before the first agent action, shifting the starting
        # pose by one forward step relative to fantasy.
        sim_info = self._scene_sim.info or {}
        self._prev_position = sim_info.get("agent_position")

        # GT region lookup (for the spatial-memory task variant). Enabled only
        # when ``region_segmentation_dir`` is configured. Loads this scene's
        # lhvln navmesh + region_segmentation.json; on any failure RegionMap is
        # None and every position resolves to "unknown" (graceful degradation).
        self._region_map = None
        region_dir = self._sim_kwargs.get("region_segmentation_dir")
        if region_dir:
            # Fail loudly on a misconfigured root (vs the per-scene graceful
            # degradation in RegionMap.from_scene): a non-existent directory is a
            # config error, not a scene that happens to lack its navmesh.
            if not Path(region_dir).is_dir():
                raise ValueError(
                    f"region_segmentation_dir does not exist: {region_dir!r}. "
                    "Set it to your dfs_vln_traj_gen scene_outputs root "
                    "(containing <scene_id>/<scene_id>.lhvln.navmesh and "
                    "<scene_id>/region_segmentation.json) in the task YAML."
                )
            from navinone._runtime.tasks.lhpr_vln.vendor.navmesh_region import RegionMap
            self._region_map = RegionMap.from_scene(
                region_dir, reset_config["scene_id"],
            )

        self._scene_sim.set_fixed_object_evaluator(
            self._evaluate_fixed_object
            if self._fixed_object_success
            else None
        )

        return self._scene_sim.observations

    def _on_step(self, env, action_text):
        """Step the SceneSimulator and return (obs, reward, done, info)."""
        # Capture position before action for collision detection
        pre_pos = self._prev_position
        # Capture stage before the action so we can tell whether this step
        # crossed a subtask boundary. In sim_env_stop_feedback mode the stage
        # can advance on a non-stop action (env-grounded completion); in the
        # default flow it advances only on an explicit `stop`.
        prev_stage = self._scene_sim.stage

        obs, done, info = self._scene_sim.actor(action_text)
        episode_over = self._scene_sim.episode_over
        advanced = self._scene_sim.stage > prev_stage

        # Get current position
        sim_info = self._scene_sim.info or {}
        cur_pos = sim_info.get("agent_position")

        # Detect collision: move_forward with no position change
        collided = False
        if action_text == "move_forward" and pre_pos is not None and cur_pos is not None:
            collided = all(
                abs(float(a) - float(b)) < 1e-4
                for a, b in zip(pre_pos, cur_pos)
            )

        self._prev_position = cur_pos

        # Build info dict with subtask state
        step_info = self._build_step_info(
            done, episode_over, action_text, collided, advanced,
        )
        return obs, 0.0, episode_over, step_info

    @staticmethod
    def _normalise_region_label(value: str | None) -> str:
        value = str(value or "").strip().lower()
        value = re.sub(r"^(?:tie\s*:\s*)", "", value)
        return re.sub(r"\s+", " ", value)

    @classmethod
    def _fixed_region_matches_current(
        cls, current_region: str | None, fixed_region: str | None,
    ) -> bool:
        current = cls._normalise_region_label(current_region)
        fixed = cls._normalise_region_label(fixed_region)
        if not current or not fixed:
            return False
        if current == fixed or fixed in current:
            return True
        # Fixed labels can themselves contain a compound room expression.
        parts = [
            cls._normalise_region_label(part)
            for part in re.split(r"\s*(?:&|/|\band\b|,)\s*", fixed)
        ]
        return any(part and part in current for part in parts)

    @staticmethod
    def _fixed_region_name(value: str | None) -> str:
        return re.sub(r"^region\s*\d+\s*:\s*", "", str(value or ""), flags=re.I)

    def _evaluate_fixed_object(
        self, execution_stage: int, position, need_distance: bool = False,
    ) -> tuple[bool, float]:
        """Return the fixed-object predicate and distance for one pose."""
        sim = self._scene_sim
        gt_index = sim.gt_index_for_execution_stage(execution_stage)
        if gt_index is None or gt_index >= len(sim.fixed_objects):
            return False, math.inf
        fixed = sim.fixed_objects[gt_index]
        if not isinstance(fixed, (list, tuple)) or len(fixed) < 2:
            return False, math.inf
        object_name = str(fixed[0])
        fixed_region = self._fixed_region_name(fixed[1])
        if position is None or self._region_map is None:
            return False, math.inf
        # Geodesic distance cannot be less than straight-line distance. Avoid
        # RegionMap triangle lookup and pathfinding for the overwhelmingly
        # common poses that cannot possibly satisfy the oracle threshold.
        euclidean_distance = sim.euclidean_distance_to_object_name(
            position, object_name,
        )
        if not need_distance and euclidean_distance >= sim.success_distance:
            return False, math.inf

        _, current_region = self._region_map.region_info_at(position)
        if not self._fixed_region_matches_current(current_region, fixed_region):
            return False, math.inf
        distance = sim.geodesic_distance_to_object_name(position, object_name)
        return distance < sim.success_distance, distance

    def _build_step_info(self, all_done: bool, episode_over: bool,
                         action: str = "", collided: bool = False,
                         advanced: bool = False) -> dict:
        """Build info dict with subtask completion state for metrics."""
        sim = self._scene_sim
        results = sim.return_results()

        task_success = 1.0 if all(sim.successes) else 0.0
        geo_dis = sim.info.get("geo_dis", -1)

        # Build feedback reporting action outcome only
        # (subtask progress/distance is shown separately in Environmental Feedback)
        if advanced:
            # A subtask boundary was crossed this step — either an explicit
            # `stop` (default flow) or an env-grounded auto-advance
            # (sim_env_stop_feedback mode). sim.stage has already advanced, so
            # check success of the previous subtask via sim.successes[stage-1]
            # instead of geo_dis (sim.info now reflects the NEXT subtask).
            # In default mode `advanced` <=> `action == "stop"`, so this branch
            # is byte-for-byte equivalent to the original stop handling.
            prev_stage = sim.stage - 1
            gt_index = sim.gt_index_for_execution_stage(prev_stage)
            if gt_index is None:
                feedback = "Additional planned subtask completed (not GT-scored)."
            elif sim.successes[gt_index]:
                feedback = (
                    "Subtask completed successfully "
                    f"(single_region={sim._last_single_region_reached}, "
                    f"fixed_object={sim._last_fixed_object_reached})."
                )
            else:
                feedback = f"Stop failed: too far from target ({geo_dis:.1f}m away, need < {sim.success_distance}m)."
        elif action == "stop":
            # sim_env_stop_feedback mode only: a `stop` that did NOT advance
            # means the agent is still too far, so the simulator skipped it.
            # Report it as a no-op and keep the agent navigating — never an
            # error / episode termination.
            feedback = (
                f"Not at the target yet ({geo_dis:.1f}m away, need < "
                f"{sim.success_distance}m). Stop ignored; keep navigating."
            )
        elif collided:
            feedback = "Blocked: move_forward hit an obstacle, position unchanged. Try turning."
        elif episode_over and all_done:
            feedback = "All subtasks completed. Navigation finished."
        elif episode_over:
            feedback = (
                f"Maximum steps reached ({sim.stage}/"
                f"{getattr(sim, 'execution_target_num', sim.target_num)} "
                "planned subtasks completed)."
            )
        else:
            feedback = "OK"

        return {
            "task_success": task_success,
            "feedback": feedback,
            # 0.0 when the simulator physically rejected the action (e.g.
            # move_forward against a wall). Read by the runner to power
            # NavReActAgent's invalid-action streak fallback. Stop failures
            # are NOT classified as last-action-success=False because the
            # action itself executed — only the goal location was wrong.
            "last_action_success": 0.0 if collided else 1.0,
            "subtask_stage": float(sim.stage),
            "subtask_total": float(
                getattr(sim, "execution_target_num", sim.target_num)
            ),
            "current_geo_distance": float(sim.info.get("geo_dis", -1)),
            "current_single_region_reached": bool(
                getattr(sim, "_last_single_region_reached", False)
            ),
            "current_fixed_object_reached": bool(
                getattr(sim, "_last_fixed_object_reached", False)
            ),
            "current_fixed_object_distance": (
                float(sim._last_fixed_object_distance)
                if math.isfinite(getattr(sim, "_last_fixed_object_distance", math.inf))
                else None
            ),
            "current_effective_distance": (
                float(sim._last_effective_distance)
                if math.isfinite(getattr(sim, "_last_effective_distance", math.inf))
                else None
            ),
            # Serialized arrays for evaluate_episode to read at episode end
            "subtask_successes": json.dumps([int(s) for s in results["successes"]]),
            "subtask_oracle_successes": json.dumps([int(s) for s in results["oracle_successes"]]),
            "subtask_single_region_successes": json.dumps(
                [int(s) for s in results["single_region_successes"]]
            ),
            "subtask_single_region_oracle_successes": json.dumps(
                [int(s) for s in results["single_region_oracle_successes"]]
            ),
            "subtask_fixed_object_successes": json.dumps(
                [int(s) for s in results["fixed_object_successes"]]
            ),
            "subtask_fixed_object_oracle_successes": json.dumps(
                [int(s) for s in results["fixed_object_oracle_successes"]]
            ),
            "subtask_nav_errors": json.dumps(results["navigation_errors"]),
            "subtask_single_region_nav_errors": json.dumps(
                results["single_region_navigation_errors"]
            ),
            "subtask_fixed_object_nav_errors": json.dumps([
                value if math.isfinite(value) else None
                for value in results["fixed_object_navigation_errors"]
            ]),
            "subtask_nav_steps": json.dumps(results["navigation_steps"]),
            "gt_steps": json.dumps(results["gt_step"] or []),
            "gt_paths": json.dumps(results["gt_path"]),
        }

    def _extract_image(self, obs):
        """Return front RGB view as the primary observation image."""
        if "color_sensor_f" in obs:
            return obs["color_sensor_f"][:, :, :3]  # RGBA -> RGB
        # Fallback to any available RGB sensor
        for key in ("color_sensor_l", "color_sensor_r"):
            if key in obs:
                return obs[key][:, :, :3]
        return None

    def _make_response(self, obs, reward=0.0, done=False, info=None):
        """Override to save 3 separate RGB views and pass paths in metadata.

        Saves: step_NNNN_left.png, step_NNNN_front.png, step_NNNN_right.png
        Front is the primary rgb_path; left/right paths go in metadata.
        """
        from navinone._runtime.communication.schemas import make_observation_response

        save_dir = Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        save_dir.mkdir(parents=True, exist_ok=True)

        from PIL import Image

        # When ``save_rgba`` is set in simulator_configs, keep the full
        # 4-channel sensor output so training-distribution-faithful
        # prompt builders (e.g. enhanced_sft) can round-trip RGBA data.
        save_rgba = bool(self._sim_kwargs.get("save_rgba", False))

        # Optional bridge-side image enhancement (contrast + resize), applied
        # BEFORE writing to disk. Mirrors fantasy-vln's ``display_env`` so the
        # PNG on disk matches what fantasy saves. Paired with the baseline
        # ``LHPRVLNSFTPromptBuilder`` (no extra in-prompt transform) the
        # model receives pixel-identical input to fantasy's pipeline.
        enhance_images = bool(self._sim_kwargs.get("enhance_images", False))
        enhance_contrast = float(self._sim_kwargs.get("enhance_contrast", 1.5))
        enhance_resize_to = int(self._sim_kwargs.get("enhance_resize_to", 366))
        observation_format = self._sim_kwargs.get("observation_image_format", "PNG").upper()
        if observation_format not in {"PNG", "JPEG"}:
            raise ValueError("observation_image_format must be PNG or JPEG")
        if observation_format == "JPEG" and save_rgba:
            raise ValueError("JPEG observations require save_rgba=false")

        if enhance_images:
            from PIL import ImageEnhance  # noqa: F401 — imported lazily

        paths = {}
        for view_name, sensor_key in [("left", "color_sensor_l"),
                                       ("front", "color_sensor_f"),
                                       ("right", "color_sensor_r")]:
            if sensor_key not in obs:
                continue
            arr = obs[sensor_key]
            if not save_rgba:
                arr = arr[:, :, :3]
            mode = "RGBA" if save_rgba and arr.shape[2] == 4 else "RGB"
            img = Image.fromarray(arr, mode=mode)

            if enhance_images:
                from PIL import ImageEnhance
                if enhance_contrast != 1.0:
                    img = ImageEnhance.Contrast(img).enhance(enhance_contrast)
                if enhance_resize_to:
                    img = img.resize((enhance_resize_to, enhance_resize_to))

            suffix = "jpg" if observation_format == "JPEG" else "png"
            path = save_dir / ("step_%04d_%s.%s" % (self.step_count, view_name, suffix))
            if observation_format == "JPEG":
                # 261023 joint training: native RGB JPEG, quality 95, no chroma
                # subsampling. Panoramas remain lossless PNG independently.
                reference = self._publish_image(
                    img, path, "JPEG", quality=95, subsampling=0,
                    optimize=False, progressive=False,
                )
            else:
                reference = self._publish_image(img, path)
            paths[view_name] = reference

        # Save depth images when present
        depth_paths = {}
        for view_name, sensor_key in [("left", "depth_sensor_l"),
                                       ("front", "depth_sensor_f"),
                                       ("right", "depth_sensor_r")]:
            if sensor_key not in obs:
                continue
            depth = obs[sensor_key]
            clipped = np.clip(depth, 0, 10.0)
            depth_uint16 = (clipped / 10.0 * 65535).astype(np.uint16)
            # Squeeze to 2D if needed (H, W, 1) -> (H, W)
            if depth_uint16.ndim == 3:
                depth_uint16 = depth_uint16[:, :, 0]
            path = save_dir / ("step_%04d_%s_depth.png" % (self.step_count, view_name))
            depth_paths[view_name] = self._publish_image(Image.fromarray(depth_uint16), path)

        clean_info = self._extract_info(info or {})
        clean_info["step"] = str(self.step_count)

        # Build metadata with image paths + environmental feedback for prompt builder
        metadata = {
            "step": str(self.step_count),
        }
        if "left" in paths:
            metadata["left_rgb_path"] = paths["left"]
        if "front" in paths:
            metadata["front_rgb_path"] = paths["front"]
        if "right" in paths:
            metadata["right_rgb_path"] = paths["right"]
        if "front" in depth_paths:
            metadata["front_depth_path"] = depth_paths["front"]
        if "left" in depth_paths:
            metadata["left_depth_path"] = depth_paths["left"]
        if "right" in depth_paths:
            metadata["right_depth_path"] = depth_paths["right"]

        # Expose environmental feedback in metadata so the prompt builder can use it
        sim = self._scene_sim
        if sim is not None:
            sim_info = sim.info or {}
            metadata["subtask_stage"] = str(float(sim.stage))
            metadata["subtask_total"] = str(float(sim.target_num))
            metadata["current_geo_distance"] = str(float(sim_info.get("geo_dis", -1)))
            # Success threshold (geo_dis < success_distance == "at target"). Purely
            # additive; lets the subtask-judge agent score its predictions against
            # the env's own success criterion without duplicating the threshold.
            metadata["success_distance"] = str(float(sim.success_distance))
            metadata["current_target"] = str(sim_info.get("target", ""))
            # Agent position/rotation
            pos = sim_info.get("agent_position")
            if pos is not None:
                metadata["agent_position"] = json.dumps([float(x) for x in pos])
                # GT region identity/name at the current position
                # (spatial-memory task). Only present when RegionMap was
                # successfully built at reset.
                if self._region_map is not None:
                    gt_region_id, gt_region_name = (
                        self._region_map.region_info_at(pos)
                    )
                    metadata["current_region"] = gt_region_name
                    metadata["gt_region_name"] = gt_region_name
                    if gt_region_id is not None:
                        metadata["gt_region_id"] = str(gt_region_id)
                    metadata["scene_id"] = str(self._scene_sim.scene_id)
            rot = sim_info.get("agent_rotation")
            if rot is not None:
                metadata["agent_rotation"] = json.dumps([float(rot.w), float(rot.x), float(rot.y), float(rot.z)])
            # Target coordinate
            coord = sim_info.get("target_coord")
            if coord is not None:
                metadata["target_coordinate"] = json.dumps([float(x) for x in coord])

        # Build agent_pose from sim info. Layout: [x, y, z, yaw_rad, 0, 0].
        # yaw_rad = rotation about Habitat's +Y axis, recovered from the
        # agent's quaternion via atan2(2(wy+xz), 1-2(y^2+x^2)) (standard
        # quat->yaw for Y-up frames; pitch/roll assumed ~0 since the agent
        # stays upright). Downstream scripts read agent_pose[3] to chain
        # start_yaw across subtasks.
        agent_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if sim is not None:
            sim_info = sim.info or {}
            pos = sim_info.get("agent_position")
            rot = sim_info.get("agent_rotation")
            yaw_rad = 0.0
            if rot is not None:
                import math as _math
                w, x, y, z = float(rot.w), float(rot.x), float(rot.y), float(rot.z)
                yaw_rad = _math.atan2(2.0 * (w * y + x * z),
                                      1.0 - 2.0 * (y * y + x * x))
            if pos is not None:
                agent_pose = [float(pos[0]), float(pos[1]), float(pos[2]),
                              yaw_rad, 0.0, 0.0]

        # Use front as primary rgb_path, fall back to any available view
        primary_rgb = paths.get("front") or paths.get("left") or paths.get("right") or ""

        return make_observation_response(
            rgb_path=primary_rgb,
            agent_pose=agent_pose,
            metadata=metadata,
            reward=reward,
            done=done,
            info=clean_info,
        )

    def _extract_info(self, info):
        """Pass through our pre-built info dict.
        All values are already int/float/str/bool."""
        return {k: v for k, v in info.items()
                if isinstance(v, (int, float, str, bool))}

    # --- Tool callbacks ---

    def tool_set_planned_subtasks(self, subtasks: list[str]) -> dict:
        """Align model-planned stages to GT targets without changing scoring."""
        if self._scene_sim is None:
            raise RuntimeError(
                "set_planned_subtasks called before SceneSimulator reset"
            )
        self._scene_sim.set_planned_subtasks(subtasks)
        return {
            "planned_subtasks": self._scene_sim.execution_target_num,
            "gt_subtasks": self._scene_sim.target_num,
            "gt_alignment": self._scene_sim.execution_gt_indices,
        }

    def tool_next_geodesic_action(self, target: list[float]) -> str:
        """Ask habitat-sim's ``GreedyGeodesicFollower`` for the next
        navigation action toward ``target`` (a 3-vector world position).

        The follower instance lives on ``SceneSimulator.follower`` and is
        constructed at episode reset with:
          - ``goal_radius=success_distance`` (same threshold the bridge
            uses for nav success), and
          - action keys ``stop`` / ``move_forward`` / ``turn_left`` /
            ``turn_right`` (mapping straight to lhpr_vln's action space).

        Returns one of those action strings. On planner failure (target
        off-mesh, unreachable, etc. — raises ``GreedyFollowerError`` or
        a base ``Exception``), we return ``"stop"`` so the agent
        gracefully ends the episode.

        Exposed as a tool callback so the EASI main process (which doesn't
        have ``habitat_sim`` installed) can invoke it via the IPC channel.
        See ``easi/agents/habitat_greedy/agent.py`` for the call site.
        """
        import numpy as np

        sim = self._scene_sim
        if sim is None:
            raise RuntimeError(
                "tool_next_geodesic_action called before SceneSimulator was "
                "initialised; make sure reset() ran first."
            )

        try:
            target_vec = np.array(target, dtype=np.float32)
        except (TypeError, ValueError) as e:
            logger.debug(
                "tool_next_geodesic_action: bad target %r (%s); returning 'stop'",
                target, e,
            )
            return "stop"

        try:
            action = sim.follower.next_action_along(target_vec)
        except Exception as e:  # noqa: BLE001 — follower raises a few error types
            logger.debug(
                "GreedyGeodesicFollower.next_action_along failed (%s) "
                "for target=%s; returning 'stop'",
                e, target,
            )
            return "stop"

        # Follower may return None when no further action is needed; coerce.
        return action or "stop"

    def tool_capture_panorama(
        self,
        num_views: int = 12,
        yaw_step_deg: float = 30.0,
        reset_yaw: bool = True,
    ) -> dict:
        """Capture a panorama by rotating in place and collecting 3 views per step.

        With ``panorama_training_aligned``, capture from identity yaw before
        each left turn, matching training's yaw_000 through yaw_330 images.
        Restore the complete original pose even if capture fails, without
        entering SceneSimulator.actor or changing its episode bookkeeping.

        Otherwise mirrors agent4vln's ``HabitatAgent.capture_panorama`` after the
        upstream commit ``0f85c74`` ("fix bug: panorama turn step compute
        error"): the panorama scan does NOT count toward
        ``scene_simulator.step`` / ``max_step``. We save the counter, run
        the loop, then restore. Net cost to the agent's step budget = 0.

        Args:
            num_views: number of yaw steps (12 × 30deg = 360deg full wrap).
            yaw_step_deg: degrees per step. Used only when residual yaw
                must be added (e.g. num_views * yaw_step_deg < 360).
                Otherwise the configured ``turn_angle`` controls the rotation.
            reset_yaw: when ``True`` and the loop does not naturally wrap
                360deg (i.e. ``num_views * configured_turn_angle != 360``),
                emit residual ``turn_right`` actions so the agent ends at
                the original yaw.

        Returns a dict with::

            {
                "panorama_paths": [
                    {"front": "...png", "left": "...png", "right": "...png"},
                    ... (num_views entries)
                ],
                "step_count_delta": 0,   # always 0 after the upstream fix
            }
        """
        sim = self._scene_sim
        if sim is None:
            raise RuntimeError(
                "tool_capture_panorama called before SceneSimulator was initialised; "
                "make sure reset() ran first."
            )

        save_dir = (
            Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        )
        save_dir.mkdir(parents=True, exist_ok=True)

        save_rgba = bool(self._sim_kwargs.get("save_rgba", False))
        # Panorama captures default to RAW (no contrast/resize) so eval matches
        # the data-generation pipeline, where ``*_panorama_capture.py`` writes
        # frames straight to disk via ``imageio.imwrite``. This is intentionally
        # decoupled from ``enhance_images`` (which governs single-step views);
        # set ``enhance_panorama: true`` to opt panoramas into the same
        # contrast+resize transform.
        enhance_panorama = bool(self._sim_kwargs.get("enhance_panorama", False))
        panorama_front_only = bool(
            self._sim_kwargs.get("panorama_front_only", False)
        )
        enhance_contrast = float(self._sim_kwargs.get("enhance_contrast", 1.5))
        enhance_resize_to = int(self._sim_kwargs.get("enhance_resize_to", 366))
        image_options = dict(
            save_dir=save_dir,
            save_rgba=save_rgba,
            enhance=enhance_panorama,
            enhance_contrast=enhance_contrast,
            enhance_resize_to=enhance_resize_to,
            front_only=panorama_front_only,
        )
        if self._sim_kwargs.get("panorama_training_aligned", False):
            return self._capture_training_panorama(
                num_views, yaw_step_deg, reset_yaw, **image_options,
            )

        # ── upstream fix 0f85c74: panorama is free w.r.t. max_step budget.
        # Save the step counter, reset to 0 so the in-loop max_step check
        # in scene_simulator.actor() can never trip from a panorama, then
        # restore at the end. Net delta = 0.
        saved_step = int(getattr(sim, "step", 0))
        # A panorama is a free, in-place rotation scan that must not change
        # subtask state. In sim_env_stop_feedback mode an in-place actor() call
        # could otherwise auto-advance the stage if the agent is already within
        # success_distance, so disable env-grounded progression for the scan.
        saved_stop_feedback = bool(getattr(sim, "sim_env_stop_feedback", False))
        try:
            sim.step = 0
            sim.sim_env_stop_feedback = False

            panorama_paths: list[dict[str, str]] = []
            for i in range(num_views):
                obs, _done, _info = sim.actor("turn_right")
                if self._sim_kwargs.get("panorama_sensor_height") is not None:
                    obs = self._panorama_observations_at_height(
                        float(self._sim_kwargs["panorama_sensor_height"]),
                    )
                views = self._save_panorama_views(
                    obs=obs, pano_index=i, **image_options,
                )
                panorama_paths.append(views)

            # Optional residual rotation: snap back to the original yaw when
            # the loop did not naturally wrap 360deg. Same save/restore
            # window — these residual turns also don't cost step budget.
            configured_turn = float(self._sim_kwargs.get("turn_angle", 30.0))
            if reset_yaw:
                covered_deg = num_views * configured_turn
                wrap_remainder = covered_deg % 360.0
                if wrap_remainder > 1e-3:
                    residual_deg = (360.0 - wrap_remainder) % 360.0
                    residual_turns = int(round(residual_deg / configured_turn))
                    for _ in range(residual_turns):
                        sim.actor("turn_right")
        finally:
            sim.step = saved_step
            sim.sim_env_stop_feedback = saved_stop_feedback

        return {
            "panorama_paths": panorama_paths,
            "step_count_delta": 0,
        }

    def _capture_training_panorama(
        self, num_views: int, yaw_step_deg: float, reset_yaw: bool,
        **image_options,
    ) -> dict:
        """Match region_capture._capture_panorama's absolute yaw ordering."""
        import habitat_sim

        configured_turn = float(self._sim_kwargs.get("turn_angle", 30.0))
        if (num_views != 12 or yaw_step_deg != 30.0
                or configured_turn != 30.0 or not reset_yaw):
            raise ValueError(
                "Training-aligned LHVLN requires a restored 12 x 30 degree "
                "panorama with turn_angle=30"
            )

        sim = self._scene_sim
        original = sim.agent.get_state()
        panorama_paths = []
        try:
            scan = habitat_sim.AgentState()
            scan.position = original.position.copy()
            # Default AgentState has identity rotation; reset all sensors to
            # their configured, level camera orientations at this world yaw.
            sim.agent.set_state(scan, reset_sensors=True)
            height = self._sim_kwargs.get("panorama_sensor_height")
            if height is not None:
                scan = sim.agent.get_state()
                for name in ("color_sensor_f", "color_sensor_l", "color_sensor_r"):
                    if name in scan.sensor_states:
                        scan.sensor_states[name].position[1] = original.position[1] + float(height)
                sim.agent.set_state(scan, reset_sensors=False, infer_sensor_states=False)

            obs = sim.sim.get_sensor_observations()
            for i in range(num_views):
                panorama_paths.append(self._save_panorama_views(
                    obs=obs, pano_index=i, **image_options,
                ))
                # Bypass actor(): scans must not update scoring, stages,
                # cached navigation observations, or the episode step budget.
                obs = sim.sim.step("turn_left")
        finally:
            sim.agent.set_state(original, reset_sensors=False, infer_sensor_states=False)

        return {"panorama_paths": panorama_paths, "step_count_delta": 0}

    def _panorama_observations_at_height(self, height: float) -> dict:
        """Render at the training panorama height without moving the robot.

        LHVLN's regenerated same-region data uses a 0.5 m Spot camera for
        both robot types. Navigation keeps the episode's original cameras.
        """
        sim = self._scene_sim
        original = sim.agent.get_state()
        panorama_state = copy.deepcopy(original)
        for name in ("color_sensor_f", "color_sensor_l", "color_sensor_r"):
            if name in panorama_state.sensor_states:
                panorama_state.sensor_states[name].position[1] = original.position[1] + height
        try:
            sim.agent.set_state(panorama_state, reset_sensors=False, infer_sensor_states=False)
            return sim.sim.get_sensor_observations()
        finally:
            sim.agent.set_state(original, reset_sensors=False, infer_sensor_states=False)

    def _save_panorama_views(
        self, *,
        obs: dict,
        save_dir: Path,
        pano_index: int,
        save_rgba: bool,
        enhance: bool,
        enhance_contrast: float,
        enhance_resize_to: int,
        front_only: bool = False,
    ) -> dict[str, str]:
        """Save panorama views from one yaw step and return their paths.

        ``enhance`` is the panorama-specific toggle (``enhance_panorama`` in
        simulator_configs); it is deliberately separate from the single-step
        ``enhance_images`` flag so panoramas can stay raw by default. When
        ``front_only`` is enabled, left/right arrays are never converted or
        written, matching the 12-front-view same-region training format.
        """
        from PIL import Image

        if enhance:
            from PIL import ImageEnhance  # noqa: F401 — imported lazily

        out: dict[str, str] = {}
        view_sensors = (
            ("left", "color_sensor_l"),
            ("front", "color_sensor_f"),
            ("right", "color_sensor_r"),
        )
        if front_only:
            view_sensors = (("front", "color_sensor_f"),)
        for view_name, sensor_key in view_sensors:
            if sensor_key not in obs:
                continue
            arr = obs[sensor_key]
            if not save_rgba:
                arr = arr[:, :, :3]
            mode = "RGBA" if save_rgba and arr.shape[2] == 4 else "RGB"
            img = Image.fromarray(arr, mode=mode)
            if enhance:
                from PIL import ImageEnhance
                if enhance_contrast != 1.0:
                    img = ImageEnhance.Contrast(img).enhance(enhance_contrast)
                if enhance_resize_to:
                    img = img.resize((enhance_resize_to, enhance_resize_to))
            path = save_dir / (
                "step_%04d_pano_%02d_%s.png" % (self.step_count, pano_index, view_name)
            )
            out[view_name] = self._publish_image(img, path)
        return out

    def close(self):
        """Close the SceneSimulator."""
        if self._scene_sim is not None:
            self._scene_sim.close()
            self._scene_sim = None
        self._region_map = None
        super().close()


if __name__ == "__main__":
    LHPRVLNBridge.main()
