# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""LHPR-VLN task for EASI.

Adapts the LHPR-VLN benchmark to EASI's task interface.
Episodes are loaded from preprocessed JSONL files (data/{split}.jsonl)
with custom split names (val, test, unseen_val, unseen_test).
Each episode contains 2-4 sequential navigation subtasks in HM3D scenes.

Metrics:
- Per-episode: task_success, oracle_success, spl, navigation_error,
  isr, csr, cgt, tar (computed per-episode for result.json)
- Aggregate: All 8 official metrics + contest_score
  (using vendored NavigationMetrics)
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from navinone._runtime.core.base_task import BaseTask
from navinone._runtime.core.episode import EpisodeRecord, StepResult
from navinone._runtime.tasks.lhpr_vln.actions import get_action_space
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


class LHPRVLNTask(BaseTask):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._thread_context = threading.local()

    def _build_action_space(self) -> list[str]:
        return get_action_space()

    def _load_episodes_from_hf(self, dataset_config: dict) -> list[dict]:
        data_dir = self.download_dataset()
        path = Path(dataset_config["episode_file"])
        with path.open() as stream:
            return [{**json.loads(line), "_data_dir": str(data_dir)}
                    for line in stream if line.strip()]

    def get_task_yaml_path(self) -> Path:
        return Path(__file__).parent / "_base.yaml"

    def get_bridge_script_path(self) -> Path:
        return Path(__file__).parent / "bridge.py"

    def get_instruction(self, episode: dict) -> str:
        return episode.get("instruction", self.name)

    def format_reset_config(self, episode: dict) -> dict:
        """Map LHPR-VLN episode dict to bridge reset config.

        Episode keys come from the preprocessed JSONL (lowercase):
            id, instruction, scene, robot, objects, regions, rooms,
            gt_steps, subtask_list, num_targets, batch

        Per-subtask splits carry start_pos + start_yaw to spawn the agent at a
        mid-trajectory pose (so a single st_task can be evaluated in
        isolation). Long-horizon splits may carry only start_pos; their
        missing yaw defaults to 180 degrees, matching the trajectory-generation
        convention. Episodes without start_pos still use a random navigable
        point in the bridge.
        """
        self._thread_context.episode = episode
        config = {
            "episode_id": episode.get("id", "unknown"),
            "scene_id": episode["scene"],
            "robot": episode.get("robot", "spot"),
            "instruction": episode.get("instruction", ""),
            "targets": episode["objects"],
            "regions": episode["regions"],
            # Canonical object/region labels from fixed_lhvln_episode_task.
            # The bridge uses these only for the optional fixed-object stop
            # success rule; the original targets/regions remain unchanged.
            "fixed_objects": episode.get("Fixed object", []),
            # ``rooms`` is required when target_region_mode='same_region_name'
            # so the SceneSimulator can match region.category.name() against
            # the dataset's room labels. Default [] for splits without rooms.
            "rooms": episode.get("rooms", []),
            "gt_step": episode.get("gt_steps", []),
            "data_dir": episode.get("_data_dir", ""),
        }
        start_pos = episode.get("start_pos")
        start_yaw = episode.get("start_yaw")
        if start_pos is not None:
            config["start_pos"] = start_pos
            config["start_yaw"] = 180.0 if start_yaw is None else start_yaw
        return config

    def on_episode_reset(self, observation, agent) -> None:
        del observation

        smg_config = self._config.get("spatial_memory") or {}
        if not smg_config.get("inherit_gt_trajectory_smg"):
            return
        if not hasattr(agent, "set_initial_spatial_memory"):
            return

        episode = getattr(self._thread_context, "episode", None)
        if not episode:
            return

        graph = self._load_initial_spatial_memory_graph(episode, smg_config)
        if graph is not None and len(graph.regions) >= 2:
            agent.set_initial_spatial_memory(graph)

    def _load_initial_spatial_memory_graph(
        self, episode: dict, smg_config: dict,
    ):
        trajectory_root = smg_config.get("trajectory_root")
        trajectory_relpath = episode.get("gt_trajectory_relpath")
        gt_start = episode.get("gt_start")
        if not trajectory_root or not trajectory_relpath or gt_start is None:
            return None

        memory_path = (
            Path(trajectory_root) / str(trajectory_relpath) / "spatial_memory.json"
        )
        if not memory_path.is_file():
            logger.warning("GT spatial memory file not found: %s", memory_path)
            return None

        snapshots = json.loads(memory_path.read_text())
        snapshot = self._select_spatial_memory_snapshot(snapshots, int(gt_start))
        if snapshot is None:
            return None

        from navinone._runtime.agents.vlnagent.spatial_memory_graph import SpatialMemoryGraph

        return SpatialMemoryGraph.from_snapshot(snapshot)

    @staticmethod
    def _select_spatial_memory_snapshot(
        snapshots: list[dict], step: int,
    ) -> dict | None:
        best = None
        for snapshot in snapshots:
            if int(snapshot["step"]) <= step:
                best = snapshot
            else:
                break
        return best

    def evaluate_episode(
        self, episode: dict, trajectory: list[StepResult]
    ) -> dict[str, float]:
        """Compute per-episode metrics from subtask completion data.

        Reads serialized subtask arrays from the last step's info dict.
        Returns metrics for result.json AND data for aggregate_results().
        """
        if not trajectory:
            return self._empty_metrics()

        last = trajectory[-1]
        info = last.info

        # Parse subtask arrays from the last step's info
        successes = json.loads(info.get("subtask_successes", "[]"))
        oracle_successes = json.loads(info.get("subtask_oracle_successes", "[]"))
        nav_errors = json.loads(info.get("subtask_nav_errors", "[]"))
        nav_steps = json.loads(info.get("subtask_nav_steps", "[]"))
        gt_steps = json.loads(info.get("gt_steps", "[]"))
        gt_paths = json.loads(info.get("gt_paths", "[]"))

        # Overall success: all subtasks succeeded
        task_success = 1.0 if successes and all(s == 1 for s in successes) else 0.0
        oracle_success = 1.0 if oracle_successes and all(s == 1 for s in oracle_successes) else 0.0

        # SPL: success * (gt_total / max(gt_total, actual_total))
        total_gt = sum(gt_steps) if gt_steps else 0
        total_actual = sum(nav_steps) if nav_steps else 0
        spl = task_success * (total_gt / max(total_gt, total_actual)) if total_actual > 0 else 0.0

        # Navigation error: avg geodesic distance at stop across subtasks
        ne = sum(nav_errors) / len(nav_errors) if nav_errors else 0.0

        return {
            "task_success": task_success,
            "oracle_success": oracle_success,
            "spl": spl,
            "navigation_error": ne,
            "num_steps": float(len(trajectory)),
            "num_subtasks": float(len(successes)),
            "subtasks_completed": float(sum(successes)),
            # Store raw arrays as JSON strings for aggregate_results
            "_subtask_successes": json.dumps(successes),
            "_subtask_oracle_successes": json.dumps(oracle_successes),
            "_subtask_nav_errors": json.dumps(nav_errors),
            "_subtask_nav_steps": json.dumps(nav_steps),
            "_gt_steps": json.dumps(gt_steps),
            "_gt_paths": json.dumps(gt_paths),
        }

    def aggregate_results(self, records: list[EpisodeRecord]) -> dict:
        """Compute all 8 LHPR-VLN metrics using vendored NavigationMetrics.

        Returns nested dict grouped by robot type:
        - base: all episodes
        - spot: Spot robot episodes only
        - stretch: Stretch robot episodes only

        Metric definitions (from CVPR-25 paper):
        - SR, OSR, SPL, NE, ISR, CSR, CGT, TAR, contest_score
        """
        if not records:
            return {}

        # Group records by robot type
        groups: dict[str, list[EpisodeRecord]] = {}
        for r in records:
            robot = r.episode.get("robot", "spot")
            groups.setdefault(robot, []).append(r)

        output: dict = {}

        # Base group: all episodes
        base = self._compute_group_metrics(records)
        base["num_episodes"] = len(records)
        base["success_rate"] = base["SR"]
        base.update(self._compute_step_stats(records))
        output["base"] = base

        # Per-robot groups
        for robot_type, group_records in sorted(groups.items()):
            group = self._compute_group_metrics(group_records)
            group["num_episodes"] = len(group_records)
            group.update(self._compute_step_stats(group_records))
            output[robot_type] = group

        # Secondary subtask-completion judge accuracy (only present when the
        # nav_react_subtask_judge agent ran). Sum the per-episode confusion
        # counts and recompute run-level accuracy/precision/recall.
        judge = self._compute_judge_metrics(records)
        if judge is not None:
            output["subtask_judge"] = judge

        return output

    @staticmethod
    def _compute_judge_metrics(
        records: list[EpisodeRecord]
    ) -> dict[str, float] | None:
        """Aggregate per-episode subtask-judge confusion counts run-wide.

        Returns None when no record carries judge stats, so non-judge runs are
        unaffected. Positive class == judged complete; ground truth ==
        "stopping here would be a success" (geo_dis < success_distance).
        """
        episodes_with_judge = 0
        calls = scored = tp = fp = tn = fn = 0
        for r in records:
            er = r.episode_results
            if "judge_scored" not in er:
                continue
            episodes_with_judge += 1
            calls += int(er.get("judge_calls", 0))
            scored += int(er.get("judge_scored", 0))
            tp += int(er.get("judge_tp", 0))
            fp += int(er.get("judge_fp", 0))
            tn += int(er.get("judge_tn", 0))
            fn += int(er.get("judge_fn", 0))

        if episodes_with_judge == 0:
            return None

        accuracy = (tp + tn) / scored if scored else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        return {
            "episodes_with_judge": episodes_with_judge,
            "judge_calls": calls,
            "judge_scored": scored,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }

    def _compute_group_metrics(
        self, records: list[EpisodeRecord]
    ) -> dict[str, float]:
        """Compute LHPR-VLN metrics for a group of records."""
        from navinone._runtime.tasks.lhpr_vln.vendor.metrics import NavigationMetrics

        metrics = NavigationMetrics()

        for r in records:
            er = r.episode_results
            successes = self._load_subtask_array(er, "_subtask_successes")
            has_subtask_results = bool(successes)
            # A failed episode has no final bridge observation, so its result
            # does not contain the serialized subtask arrays.  Recover the
            # expected count from the input episode and count every missing
            # subtask as failed.  Otherwise SR includes the episode while ISR
            # silently drops it from its subtask denominator.
            expected_count = len(successes) or self._expected_subtask_count(r.episode)
            successes = self._pad_subtask_array(successes, expected_count, 0)
            oracle_successes = self._pad_subtask_array(
                self._load_subtask_array(er, "_subtask_oracle_successes"),
                expected_count,
                0,
            )
            nav_errors = self._pad_subtask_array(
                self._load_subtask_array(er, "_subtask_nav_errors"),
                expected_count,
                0.0,
            )
            nav_steps = self._pad_subtask_array(
                self._load_subtask_array(er, "_subtask_nav_steps"),
                expected_count,
                0.0,
            )
            gt_steps = self._pad_subtask_array(
                self._load_subtask_array(er, "_gt_steps")
                or self._episode_subtask_array(r.episode, "gt_steps"),
                expected_count,
                1.0,
            )
            gt_paths = self._pad_subtask_array(
                self._load_subtask_array(er, "_gt_paths"),
                expected_count,
                0.0,
            )

            success = 1 if successes and all(s == 1 for s in successes) else 0
            oracle_success = 1 if oracle_successes and all(s == 1 for s in oracle_successes) else 0
            total_gt = sum(gt_steps) if gt_steps else 0
            total_actual = sum(nav_steps) if nav_steps else 0
            avg_ne = sum(nav_errors) / len(nav_errors) if nav_errors else 0.0

            metrics.add_sample(
                success=success,
                gt_step=total_gt,
                path_step=total_actual,
                oracle_success=oracle_success,
                navigation_error=avg_ne,
                subtask_successes=successes,
                subtask_path_step=gt_steps,
                gt_length=gt_paths,
                error_length=nav_errors,
                subtask_valid=[has_subtask_results] * expected_count,
            )

        result = metrics.compute()

        tar = result.get("tar", 0)
        isr = result.get("independent_success_rate", 0)
        csr = result.get("conditional_success_rate", 0)
        cgt = result.get("conditional_path_length", 0)
        contest_score = 0.4 * tar + 0.2 * isr + 0.2 * csr + 0.2 * cgt

        return {
            "SR": round(result["success_rate"], 4),
            "OSR": round(result["oracle_success_rate"], 4),
            "SPL": round(result["spl"], 4),
            "NE": round(result["navigation_error"], 4),
            "ISR": round(result["independent_success_rate"], 4),
            "CSR": round(result["conditional_success_rate"], 4),
            "CGT": round(result["conditional_path_length"], 4),
            "TAR": round(result["tar"], 4),
            "contest_score": round(contest_score, 4),
        }

    @staticmethod
    def _load_subtask_array(episode_results: dict, key: str) -> list:
        """Decode a serialized subtask array, treating missing data as empty."""
        raw = episode_results.get(key, "[]")
        if not raw:
            return []
        if isinstance(raw, list):
            return raw
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return []
        return value if isinstance(value, list) else []

    @staticmethod
    def _episode_subtask_array(episode: dict, key: str) -> list:
        value = episode.get(key, [])
        return value if isinstance(value, list) else []

    @classmethod
    def _expected_subtask_count(cls, episode: dict) -> int:
        """Return the number of subtasks encoded by an input episode."""
        for key in ("subtask_list", "gt_steps", "objects", "regions"):
            value = cls._episode_subtask_array(episode, key)
            if value:
                return len(value)
        # Keep malformed/minimal episodes measurable as one failed task.
        return 1

    @staticmethod
    def _pad_subtask_array(values: list, count: int, default) -> list:
        """Align a subtask array to the episode count without changing values."""
        if len(values) >= count:
            return values[:count]
        return values + [default] * (count - len(values))

    @staticmethod
    def _compute_step_stats(records: list[EpisodeRecord]) -> dict[str, float]:
        """Compute step count statistics across episodes."""
        steps = [r.episode_results.get("num_steps", 0) for r in records]
        if not steps:
            return {"avg_steps": 0.0, "median_steps": 0.0, "max_steps_reached": 0}
        sorted_steps = sorted(steps)
        return {
            "avg_steps": round(sum(steps) / len(steps), 1),
            "median_steps": round(sorted_steps[len(sorted_steps) // 2], 1),
            "max_steps_reached": sum(1 for s in steps if s >= 500),
        }

    def _empty_metrics(self) -> dict[str, float]:
        return {
            "task_success": 0.0,
            "oracle_success": 0.0,
            "spl": 0.0,
            "navigation_error": 0.0,
            "num_steps": 0.0,
            "num_subtasks": 0.0,
            "subtasks_completed": 0.0,
            "_subtask_successes": "[]",
            "_subtask_oracle_successes": "[]",
            "_subtask_nav_errors": "[]",
            "_subtask_nav_steps": "[]",
            "_gt_steps": "[]",
            "_gt_paths": "[]",
        }

    def _get_builtin_episodes(self) -> list[dict]:
        """Minimal episodes for testing without dataset download."""
        return [
            {
                "id": "test_0",
                "instruction": "Find the chair in the living room, then find the table in the kitchen.",
                "scene": "00384-ceJTwFNjqCt",
                "robot": "spot",
                "objects": ["chair", "table"],
                "regions": ["3", "5"],
                "rooms": ["living room", "kitchen"],
                "gt_steps": [40, 55],
                "subtask_list": ["Move_to('chair_3')", "Move_to('table_5')"],
                "num_targets": 2,
                "batch": "builtin",
            },
        ]
