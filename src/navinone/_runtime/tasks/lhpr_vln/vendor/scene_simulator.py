# Adapted for NavInOne from the LHPR-VLN evaluation implementation.
"""Habitat-Sim SceneSimulator for LHPR-VLN.

Vendored from LH-VLN/habitat_base/simulation.py with parameterization.
Original creates a new habitat_sim.Simulator per episode, computes geodesic
distances, and tracks multi-subtask stage/success/oracle state.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable

import habitat_sim
import numpy as np

from .scene_config import make_cfg, make_setting

logger = logging.getLogger(__name__)

# Valid values for the ``target_region_mode`` constructor arg. Mirrors
# upstream lhvln's --target_region_mode flag (see docs/artifacts/lhvln_diff.md
# patch 2/3). Single-source-of-truth so YAML parsing + tests can import it.
VALID_TARGET_REGION_MODES = ("single_region", "same_region_name")


class SceneSimulator:
    def __init__(
        self,
        *,
        scene_id: str,
        robot: str,
        targets: list[str],
        regions: list[str],
        instruction: str,
        gt_step: list[int] | None = None,
        scene_base_path: str,
        scene_dataset_path: str,
        gpu_device_id: int = 0,
        success_distance: float = 1.0,
        max_steps: int = 500,
        width: int = 512,
        height: int = 512,
        forward_step_size: float = 0.25,
        turn_angle: float = 30.0,
        sensors: dict | None = None,
        rooms: list[str] | None = None,
        fixed_objects: list[list[str]] | None = None,
        target_region_mode: str = "single_region",
        start_pos: list[float] | None = None,
        start_yaw: float | None = None,
        sim_env_stop_feedback: bool = False,
    ):
        if target_region_mode not in VALID_TARGET_REGION_MODES:
            raise ValueError(
                f"Unknown target_region_mode {target_region_mode!r}. "
                f"Expected one of: {VALID_TARGET_REGION_MODES}"
            )
        self.scene_id = scene_id
        self.robot = robot
        self.targets = targets
        self.regions = regions
        self.rooms = list(rooms) if rooms else []
        self.fixed_objects = list(fixed_objects) if fixed_objects else []
        self.target_region_mode = target_region_mode
        # Env-grounded subtask progression. When True, the simulator (not the
        # agent's `stop` token) decides when a subtask is complete: the stage
        # advances iff the agent is within success_distance of the current
        # target, regardless of the action. An explicit `stop` while still too
        # far is treated as a no-op (skipped). Default False preserves the
        # original stop-driven behaviour byte-for-byte. See
        # docs/lhpr_vln_sim_env_stop_feedback.md.
        self.sim_env_stop_feedback = sim_env_stop_feedback
        # One-shot warning latch (per-instance). Lets us surface
        # dataset-vs-habitat name mismatches in same_region_name mode
        # without flooding the log on every region check.
        self._warned_name_fallback = False
        self.instruction = instruction
        self.success_distance = success_distance
        self.max_steps = max_steps

        # Resolve scene path: IDs < 800 -> train/, >= 800 -> val/
        split = "train/" if int(scene_id[:5]) < 800 else "val/"
        scene_path = scene_base_path + split + scene_id

        # Init simulator
        sim_settings = make_setting(scene_path, scene_dataset_path, robot, width, height, sensors)
        cfg = make_cfg(sim_settings, gpu_device_id, forward_step_size, turn_angle)
        self.sim = habitat_sim.Simulator(cfg)
        self.sim_settings = sim_settings

        # Pathfinder
        self.pathfinder = self.sim.pathfinder
        self.agent = self.sim.initialize_agent(sim_settings["default_agent"])

        # Start pose. Honour an explicit start_pos + start_yaw. Per-subtask
        # rows provide both directly; long-horizon rows may rely on the task
        # adapter to supply the conventional default yaw=180. Otherwise sample
        # a random navigable point.
        agent_state = habitat_sim.AgentState()
        if start_pos is not None and start_yaw is not None:
            agent_state.position = np.array(start_pos, dtype=np.float32)
            # Upstream lhvln (LH-VLN/utils/agent.py:78) writes
            #   yaw = math.degrees(start_yaw - 180)
            # which is a unit bug: euler_angles_to_rotation_matrix expects
            # radians but `math.degrees` converts radians -> degrees. The
            # stored start_yaw is in degrees (initial yaw=180 in
            # nav_gen/habitat_base/simulation.py, ±30° increments), so the
            # correct conversion is math.radians, not math.degrees.
            yaw_rad = math.radians(float(start_yaw) - 180.0)
            agent_state.rotation = _yaw_to_quaternion(yaw_rad)
        else:
            sample_navigable_point = self.pathfinder.get_random_navigable_point()
            agent_state.position = sample_navigable_point - np.array([0, 0, -0.25])
        self.agent.set_state(agent_state)

        # Greedy geodesic follower (for GT path computation)
        self.follower = habitat_sim.nav.GreedyGeodesicFollower(
            pathfinder=self.pathfinder,
            agent=self.agent,
            goal_radius=success_distance,
            stop_key="stop",
            forward_key="move_forward",
            left_key="turn_left",
            right_key="turn_right",
        )

        # Initial observation
        self.observations = self.sim.step("move_forward")

        # Subtask tracking.
        # ``self.step`` counts actor() calls including the implicit initial
        # ``sim.step("move_forward")`` above, so after N calls into ``actor()``
        # the counter is N. Historically this was -1 and the first ``actor``
        # call short-circuited to bump it to 0; that absorbed one agent action
        # without bookkeeping and caused the max_step timeout branch to never
        # fire under the standard runner loop (see docs/superpowers/plans/
        # 2026-04-22-lhpr-vln-step-offbyone.md).
        self.step = 0
        self.stage = 0
        self.target_num = len(targets)
        # Number of model-planned stages to execute. The agent publishes the
        # real count after its first split call; until then preserve the old
        # one-execution-stage-per-GT-target behaviour.
        self.execution_target_num = self.target_num
        self.execution_gt_indices: list[int | None] = list(
            range(self.target_num)
        )
        self._tail_steps_accounted = False
        self._nav_result_gt_indices: list[int] = []
        self._gt_path_indices: list[int] = [0] if self.target_num else []
        self.nav_steps = []
        # Keep the two success predicates separate while preserving the
        # historical public arrays as their logical OR.  The bridge installs
        # the optional fixed-object evaluator after its RegionMap is loaded.
        self.single_region_successes = [False] * self.target_num
        self.single_region_oracle_successes = [False] * self.target_num
        self.fixed_object_successes = [False] * self.target_num
        self.fixed_object_oracle_successes = [False] * self.target_num
        self.successes = [False] * self.target_num
        self.oracle_successes = [False] * self.target_num
        self.single_region_nav_errors = []
        self.fixed_object_nav_errors = []
        self.nav_errors = []
        self._fixed_object_evaluator: (
            Callable[[int, list[float], bool], tuple[bool, float]] | None
        ) = None
        self._last_single_region_reached = False
        self._last_fixed_object_reached = False
        self._last_fixed_object_distance = math.inf
        self._last_effective_distance = self.info["geo_dis"] if hasattr(self, "info") else math.inf

        self.info = self._get_info()
        self.gt_step = gt_step
        self.gt_path = [self.info["geo_dis"]]

        self.done = False
        self.episode_over = False

    def set_fixed_object_evaluator(
        self,
        evaluator: Callable[[int, list[float], bool], tuple[bool, float]] | None,
    ) -> None:
        """Install the bridge-owned fixed-object position evaluator.

        The evaluator returns ``(reached, distance)`` for an execution stage.
        Keeping RegionMap lookup in the bridge avoids coupling this vendored
        simulator to evaluator-side region-segmentation assets.
        """
        self._fixed_object_evaluator = evaluator

    def _ensure_success_channels(self) -> None:
        """Populate split metric channels for lightweight legacy fixtures."""
        n = getattr(self, "target_num", len(self.targets))
        if not hasattr(self, "single_region_successes"):
            self.single_region_successes = list(self.successes)
        if not hasattr(self, "single_region_oracle_successes"):
            self.single_region_oracle_successes = list(self.oracle_successes)
        if not hasattr(self, "fixed_object_successes"):
            self.fixed_object_successes = [False] * n
        if not hasattr(self, "fixed_object_oracle_successes"):
            self.fixed_object_oracle_successes = [False] * n
        if not hasattr(self, "single_region_nav_errors"):
            self.single_region_nav_errors = list(self.nav_errors)
        if not hasattr(self, "fixed_object_nav_errors"):
            self.fixed_object_nav_errors = [math.inf] * len(self.nav_errors)

    def _fixed_object_state(
        self, execution_stage: int, position, need_distance: bool,
    ) -> tuple[bool, float]:
        evaluator = getattr(self, "_fixed_object_evaluator", None)
        if evaluator is None or position is None:
            return False, math.inf
        reached, distance = evaluator(
            execution_stage, position, need_distance,
        )
        distance = float(distance)
        return bool(reached), distance

    def set_planned_subtasks(self, subtasks: list[str]) -> None:
        """Align model-planned stages to GT targets by object mention.

        Each GT target can match at most one planned subtask. Missing GT
        targets remain false; unmatched/duplicate model subtasks execute as
        unscored stages. This avoids positional shifts when the model omits a
        middle GT target.
        """
        if not isinstance(subtasks, list) or not subtasks:
            raise ValueError("planned subtasks must be a non-empty list")
        if self.step != 0 or self.stage != 0:
            raise RuntimeError(
                "planned subtasks must be set before the first sim action"
            )
        self.execution_gt_indices = self._align_planned_subtasks(subtasks)
        self.execution_target_num = len(subtasks)

        # The reset observation was prepared before the model plan existed and
        # therefore described GT target 0. Refresh the scoring state so the
        # first action is evaluated against the semantically matched target.
        self.info = self._get_info()
        self.gt_path = []
        self._gt_path_indices = []
        gt_index = self.gt_index_for_execution_stage(0)
        if gt_index is not None:
            self.gt_path.append(self.info["geo_dis"])
            self._gt_path_indices.append(gt_index)

    @staticmethod
    def _normalise_match_text(value: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))

    @classmethod
    def _room_match_aliases(cls, value: str | None) -> list[str]:
        """Return normalised room phrases usable for plan/GT alignment."""
        if not value:
            return []
        raw = re.sub(r"^(?:int|tie)\s*:\s*", "", str(value), flags=re.I)
        parts = re.split(r"\s*(?:&|/|\band\b)\s*", raw, flags=re.I)
        aliases = [cls._normalise_match_text(part) for part in parts]
        return [alias for alias in aliases if alias]

    def _align_planned_subtasks(self, subtasks: list[str]) -> list[int | None]:
        target_names = [self._normalise_match_text(t) for t in self.targets]
        alignment: list[int | None] = []
        last_matched_gt_index = -1
        for subtask in subtasks:
            text = f" {self._normalise_match_text(subtask)} "
            candidates = [
                idx for idx in range(last_matched_gt_index + 1, self.target_num)
                if target_names[idx]
                and f" {target_names[idx]} " in text
            ]
            if not candidates:
                alignment.append(None)
                continue

            # Room names are optional but take priority when present in the
            # model subtask. This disambiguates repeated objects such as a
            # Kitchen table followed by a Living-room table. If the model did
            # not mention a known room, retain the monotonic object-only
            # fallback instead of turning an otherwise valid stage unscored.
            room_matched = []
            for idx in candidates:
                rooms = getattr(self, "rooms", [])
                room = rooms[idx] if idx < len(rooms) else None
                aliases = self._room_match_aliases(room)
                if any(f" {alias} " in text for alias in aliases):
                    room_matched.append(idx)
            if room_matched:
                candidates = room_matched

            # Prefer the most specific object phrase (e.g. "dining table"
            # over "table"), then the earlier GT target for determinism.
            matched = max(
                candidates, key=lambda idx: (len(target_names[idx]), -idx),
            )
            alignment.append(matched)
            last_matched_gt_index = matched
        return alignment

    def gt_index_for_execution_stage(self, stage: int) -> int | None:
        mapping = getattr(self, "execution_gt_indices", None)
        if mapping is not None and 0 <= stage < len(mapping):
            return mapping[stage]
        target_num = getattr(self, "target_num", len(self.targets))
        return stage if 0 <= stage < target_num else None

    def actor(self, action: str):
        """Perform one action. Returns (observations, done, info).

        Every call (including the first) goes through the full
        step-increment → info-refresh → oracle/stop/max-step pipeline.
        No ``step == -1`` short-circuit: dropping it fixed a silent bug
        where a first-action stop was ignored AND made the max_step
        timeout branch fire reliably under the standard runner loop.
        """
        self._ensure_success_channels()
        execution_stage = self.stage

        if action != "stop":
            self.observations = self.sim.step(action)

        self.step += 1
        self.info = self._get_info()

        gt_index = self.gt_index_for_execution_stage(self.stage)
        scored_stage = gt_index is not None
        single_region_reached = (
            scored_stage
            and self.info["geo_dis"] < self.success_distance
        )
        fixed_object_reached, fixed_object_distance = self._fixed_object_state(
            execution_stage,
            self.info.get("agent_position"),
            action == "stop" or self.step >= self.max_steps,
        )
        reached = single_region_reached or fixed_object_reached
        effective_distance = min(
            float(self.info["geo_dis"]), fixed_object_distance,
        )
        self._last_single_region_reached = single_region_reached
        self._last_fixed_object_reached = fixed_object_reached
        self._last_fixed_object_distance = fixed_object_distance
        self._last_effective_distance = effective_distance

        if single_region_reached:
            self.single_region_oracle_successes[gt_index] = True
        if fixed_object_reached:
            self.fixed_object_oracle_successes[gt_index] = True
        if reached:
            self.oracle_successes[gt_index] = True

        # Decide whether this action crosses a subtask boundary.
        #   default mode               -> only an explicit `stop` advances
        #   sim_env_stop_feedback mode -> the environment advances iff the
        #                                 agent has reached the target, and a
        #                                 too-far `stop` is skipped (no-op).
        # The getattr fallback keeps object.__new__ test fixtures working.
        if not scored_stage:
            # Extra model-planned stages have no GT geometry. They still run
            # the normal agent navigation/judge loop and finish on `stop`, but
            # never create or modify GT success entries.
            advance = action == "stop"
        elif getattr(self, "sim_env_stop_feedback", False):
            advance = reached
        else:
            advance = action == "stop"

        if advance:
            if scored_stage:
                if single_region_reached:
                    self.single_region_successes[gt_index] = True
                if fixed_object_reached:
                    self.fixed_object_successes[gt_index] = True
                if reached:
                    self.successes[gt_index] = True
                self.single_region_nav_errors.append(self.info["geo_dis"])
                self.fixed_object_nav_errors.append(fixed_object_distance)
                self.nav_errors.append(effective_distance)
                if not hasattr(self, "_nav_result_gt_indices"):
                    self._nav_result_gt_indices = []
                self._nav_result_gt_indices.append(gt_index)

                if not self.nav_steps:
                    self.nav_steps.append(self.step)
                else:
                    self.nav_steps.append(self.step - sum(self.nav_steps))

            self.stage += 1
            execution_target_num = getattr(
                self, "execution_target_num", self.target_num,
            )
            if self.stage >= execution_target_num:
                self._account_unscored_tail_steps()
                self.done = True
                self.episode_over = True
                return self.observations, self.done, self.info

            self.info = self._get_info()
            next_gt_index = self.gt_index_for_execution_stage(self.stage)
            if next_gt_index is not None:
                self.gt_path.append(self.info["geo_dis"])
                if not hasattr(self, "_gt_path_indices"):
                    self._gt_path_indices = []
                self._gt_path_indices.append(next_gt_index)

        if self.step >= self.max_steps:
            self.episode_over = True
            if self.gt_index_for_execution_stage(self.stage) is None:
                self._account_unscored_tail_steps()
            else:
                if not self.nav_steps:
                    self.nav_steps.append(self.step)
                else:
                    self.nav_steps.append(self.step - sum(self.nav_steps))
                self.single_region_nav_errors.append(self.info["geo_dis"])
                self.fixed_object_nav_errors.append(fixed_object_distance)
                self.nav_errors.append(effective_distance)
                if not hasattr(self, "_nav_result_gt_indices"):
                    self._nav_result_gt_indices = []
                current_gt_index = self.gt_index_for_execution_stage(self.stage)
                if current_gt_index is not None:
                    self._nav_result_gt_indices.append(current_gt_index)

        return self.observations, self.done, self.info

    def get_front_rgb(self) -> np.ndarray:
        """Return front RGB as H x W x 3 uint8 numpy array."""
        rgba = self.observations["color_sensor_f"]
        return rgba[:, :, :3]  # drop alpha channel

    def _get_info(self) -> dict:
        """Return info about current state relative to current target."""
        gt_index = self.gt_index_for_execution_stage(self.stage)
        if gt_index is None:
            position, rotation = self._return_state()
            return {
                "target": "",
                "agent_position": position,
                "agent_rotation": rotation,
                "geo_dis": math.inf,
            }
        obj_target = self.targets[gt_index]
        coord_list = self._get_coord(obj_target, target_index=gt_index)
        if not coord_list:
            position, rotation = self._return_state()
            return {
                "target": obj_target,
                "agent_position": position,
                "agent_rotation": rotation,
                "geo_dis": math.inf,
            }
        snap_coord_list = [self.pathfinder.snap_point(c) for c in coord_list]
        geo_dis, snap_coord = self._geodesic_distance(snap_coord_list)
        position, rotation = self._return_state()
        return {
            "target": obj_target,
            "target_coord": snap_coord,
            "agent_position": position,
            "agent_rotation": rotation,
            "geo_dis": geo_dis,
        }

    def _account_unscored_tail_steps(self) -> None:
        """Charge extra planned-stage actions to total GT path steps once."""
        if getattr(self, "_tail_steps_accounted", False):
            return
        tail_steps = self.step - sum(self.nav_steps)
        if tail_steps > 0 and self.nav_steps:
            self.nav_steps[-1] += tail_steps
        self._tail_steps_accounted = True

    @staticmethod
    def _normalize_region_name(name: str | None) -> str | None:
        """Strip 'INT: ' prefix, lowercase, strip whitespace. None-safe."""
        if name is None:
            return None
        parts = name.split(": ", 1)
        name = parts[1] if len(parts) == 2 else name
        normalised = name.strip().lower()
        return normalised or None

    def _region_matches_target(self, region, target_index: int | None = None) -> bool:
        """Decide if ``region`` matches the current subtask's target region.

        Mode ``single_region`` (default): exact ``region.id`` match against
        ``self.regions[self.stage]`` — the strict, original behaviour.

        Mode ``same_region_name``: lenient match — ANY region whose
        normalised room name equals ``self.rooms[self.stage]``. Falls
        back to id-match (and logs once per instance) when the room
        info is unavailable — defensive guarantee that lenient mode is
        never STRICTLY less permissive than single_region.
        """
        if target_index is None:
            target_index = self.gt_index_for_execution_stage(self.stage)
        if target_index is None:
            return False
        region_id = self.regions[target_index]

        if self.target_region_mode == "single_region":
            return region.id[1:] == region_id

        # same_region_name branch
        target_room_raw = (
            self.rooms[target_index] if target_index < len(self.rooms) else None
        )
        target_room = self._normalize_region_name(target_room_raw)
        if not target_room:
            self._maybe_warn_fallback(target_room_raw, None, target_index)
            return region.id[1:] == region_id

        region_name_raw = None
        cat = getattr(region, "category", None)
        if cat is not None:
            cat_name = getattr(cat, "name", None)
            region_name_raw = cat_name() if callable(cat_name) else cat_name
        region_name = self._normalize_region_name(region_name_raw)

        if not region_name:
            self._maybe_warn_fallback(
                target_room_raw, region_name_raw, target_index,
            )
            return region.id[1:] == region_id

        return region_name == target_room

    def _maybe_warn_fallback(
        self, target_room_raw, region_name_raw, target_index: int,
    ) -> None:
        """Log ONCE per SceneSimulator when same_region_name falls back to id-match.

        Likely cause: dataset 'rooms' field vs habitat-sim region.category.name()
        mismatch. Surfaces the silent-no-op failure mode where lenient mode
        silently behaves like strict mode.
        """
        if self._warned_name_fallback:
            return
        self._warned_name_fallback = True
        logger.warning(
            "target_region_mode='same_region_name' falling back to id-match "
            "for stage %d (target_room=%r, region_name=%r). "
            "Likely cause: dataset 'rooms' vs habitat-sim region.category.name() mismatch.",
            target_index, target_room_raw, region_name_raw,
        )

    def _get_coord(
        self, obj_target: str, target_index: int | None = None,
    ) -> list:
        """Return coordinate list for target object in its specified region.

        ``obj_target`` MUST equal ``self.targets[self.stage]`` — region
        selection is stage-driven, so a mismatched obj would silently
        search the wrong region. The assert catches future caller bugs
        (avoids the Hyrum's-Law trap where some half-correct caller
        relies on a vestigial arg).
        """
        if target_index is None:
            target_index = self.gt_index_for_execution_stage(self.stage)
        assert target_index is not None
        assert obj_target == self.targets[target_index], (
            f"obj_target {obj_target!r} does not match current stage's "
            f"target {self.targets[target_index]!r}"
        )
        scene = self.sim.semantic_scene
        coord_list = []
        for region in scene.regions:
            if not self._region_matches_target(region, target_index):
                continue
            for obj in region.objects:
                if obj.category.name() == obj_target:
                    coord_list.append(obj.aabb.center)
        return coord_list

    def _geodesic_distance(self, position_b_list) -> tuple[float, list]:
        """Compute min geodesic distance from agent to any position in list."""
        position_a, _ = self._return_state()
        geo_dis = math.inf
        coord = position_b_list[0]
        for position_b in position_b_list:
            path = habitat_sim.nav.ShortestPath()
            path.requested_end = np.array(position_b, dtype=np.float32)
            path.requested_start = np.array(position_a, dtype=np.float32)
            if self.pathfinder.find_path(path):
                if path.geodesic_distance < geo_dis:
                    geo_dis = path.geodesic_distance
                    coord = position_b
        return geo_dis, coord

    def geodesic_distance_to_object_name(
        self, position, object_name: str,
    ) -> float:
        """Return the nearest geodesic distance to any named scene object.

        This deliberately searches all semantic regions.  The optional fixed
        object success rule applies the fixed/GT region constraint separately,
        allowing composite annotated regions to contain the fixed target room.
        """
        coords = self.object_coordinates_by_name(object_name)
        if not coords:
            return math.inf
        start = np.asarray(position, dtype=np.float32)
        best = math.inf
        for target in coords:
            path = habitat_sim.nav.ShortestPath()
            path.requested_start = start
            path.requested_end = np.asarray(target, dtype=np.float32)
            if self.pathfinder.find_path(path):
                best = min(best, path.geodesic_distance)
        return best

    def object_coordinates_by_name(self, object_name: str) -> list:
        """Return cached semantic-object centers for one category name."""
        if not object_name:
            return []
        cache = getattr(self, "_object_coordinates_cache", None)
        if cache is None:
            cache = {}
            self._object_coordinates_cache = cache
        if object_name not in cache:
            coords = []
            for region in self.sim.semantic_scene.regions:
                for obj in region.objects:
                    try:
                        if obj.category.name() == object_name:
                            coords.append(np.asarray(obj.aabb.center, dtype=np.float32))
                    except Exception:
                        continue
            cache[object_name] = coords
        return cache[object_name]

    def euclidean_distance_to_object_name(
        self, position, object_name: str,
    ) -> float:
        """Cheap lower bound used before RegionMap/geodesic fixed scoring."""
        coords = self.object_coordinates_by_name(object_name)
        if not coords:
            return math.inf
        start = np.asarray(position, dtype=np.float32)
        return min(float(np.linalg.norm(start - target)) for target in coords)

    def _return_state(self):
        agent_state = self.agent.get_state()
        return agent_state.position, agent_state.rotation

    def return_results(self) -> dict:
        """Return complete episode results for metrics computation."""
        self._ensure_success_channels()
        navigation_steps = self._align_gt_results(
            self.nav_steps,
            getattr(self, "_nav_result_gt_indices", None),
            0,
        )
        navigation_errors = self._align_gt_results(
            self.nav_errors,
            getattr(self, "_nav_result_gt_indices", None),
            0.0,
        )
        single_region_navigation_errors = self._align_gt_results(
            self.single_region_nav_errors,
            getattr(self, "_nav_result_gt_indices", None),
            0.0,
        )
        fixed_object_navigation_errors = self._align_gt_results(
            self.fixed_object_nav_errors,
            getattr(self, "_nav_result_gt_indices", None),
            math.inf,
        )
        gt_path = self._align_gt_results(
            self.gt_path,
            getattr(self, "_gt_path_indices", None),
            0.0,
        )
        return {
            "successes": self.successes,
            "oracle_successes": self.oracle_successes,
            "single_region_successes": self.single_region_successes,
            "single_region_oracle_successes": self.single_region_oracle_successes,
            "fixed_object_successes": self.fixed_object_successes,
            "fixed_object_oracle_successes": self.fixed_object_oracle_successes,
            "navigation_steps": navigation_steps,
            "navigation_errors": navigation_errors,
            "single_region_navigation_errors": single_region_navigation_errors,
            "fixed_object_navigation_errors": fixed_object_navigation_errors,
            "gt_step": getattr(self, "gt_step", None),
            "gt_path": gt_path,
        }

    def _align_gt_results(self, values, indices, default):
        """Return GT-indexed metric values for a semantically aligned plan."""
        if indices is None or len(indices) != len(values):
            return values
        aligned = [default] * getattr(self, "target_num", len(self.targets))
        for gt_index, value in zip(indices, values):
            aligned[gt_index] = value
        return aligned

    def close(self):
        self.sim.close()


def _yaw_to_quaternion(yaw_rad: float):
    """Build a habitat-compatible quaternion for a yaw rotation about the Y axis.

    Habitat-Sim uses a Y-up coordinate convention: agent's "up" is +Y,
    forward is -Z by default. The yaw axis (turning left/right while
    standing upright) is therefore +Y. A quaternion rotation by angle θ
    about the Y axis is (w, x, y, z) = (cos(θ/2), 0, sin(θ/2), 0).

    NOTE — diverges from upstream lhvln (LH-VLN/utils/agent.py:79):
    upstream uses ``euler_angles_to_rotation_matrix([0, 0, yaw])`` with
    a ZYX convention, which produces a Z-axis rotation. In Habitat-Sim's
    Y-up frame that's a roll (tipping the agent sideways), not a yaw —
    the agent comes out lying on its side. Upstream masks this with the
    independent ``math.degrees(start_yaw - 180)`` unit bug (we use the
    corrected ``math.radians`` version), so their rotation is
    effectively randomised modulo 2π, sometimes happening to land near
    upright. We rotate about Y directly so the agent stays upright and
    faces the intended yaw.
    """
    import quaternion as _q

    half = yaw_rad / 2.0
    cw = math.cos(half)
    sy = math.sin(half)
    return _q.quaternion(cw, 0.0, sy, 0.0)
