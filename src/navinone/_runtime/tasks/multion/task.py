# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Load MultiON instruction shards and report paper metrics."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from navinone._runtime.core.base_task import BaseTask
from navinone._runtime.tasks.multion.paper_metrics import paper_scores
from navinone._runtime.tasks.multion.state import ACTIONS


class MultiONTask(BaseTask):
    def get_task_yaml_path(self):
        return Path(__file__).with_name("multion_3on_real_val.yaml")

    def get_bridge_script_path(self):
        return Path(__file__).with_name("bridge.py")

    def _build_action_space(self):
        return list(ACTIONS)

    def _load_episodes_from_hf(self, dataset_config):
        root = self.download_dataset()
        package = dataset_config["package"]
        split = dataset_config["split"]
        directory = root / package / split
        files = sorted((directory / "content").glob("*.json.gz"))
        if not files:
            raise FileNotFoundError(f"No MultiON shards in {directory}")
        overlay_file = Path("data/navinone_spatial/tasks/test/multion") / f"{self.name.lower()}.json"
        overlay = json.loads(overlay_file.read_text()) if overlay_file.exists() else {}
        episodes, keys = [], set()
        for path in files:
            with gzip.open(path, "rt") as stream:
                data = json.load(stream)
            for episode in data["episodes"]:
                key = f"{Path(episode['scene_id']).parent.name}__{episode['episode_id']}"
                inline = episode.get("info", {}).get("instruction")
                if overlay and key not in overlay:
                    raise ValueError(f"Missing instruction overlay for {key}")
                if inline and key in overlay and inline != overlay[key]:
                    raise ValueError(f"Inline and overlay instructions differ for {key}")
                instruction = overlay.get(key, inline)
                if not instruction:
                    raise ValueError(f"Missing full instruction: {path}")
                if self.simulator_configs.get("subtask_mode"):
                    subtasks = episode.get("info", {}).get("subtask_instructions")
                    if (not isinstance(subtasks, list) or len(subtasks) != len(episode["goals"])
                            or any(not isinstance(s, str) or not s.strip() for s in subtasks)):
                        raise ValueError(f"Expected one instruction per goal: {path}")
                if key in keys:
                    raise ValueError(f"Duplicate episode: {key}")
                keys.add(key)
                episodes.append({**episode, "id": key, "instruction": instruction,
                                 "category_ids": data["category_to_task_category_id"],
                                 "objects_type": package.split("_")[2]})
        if overlay and overlay.keys() != keys:
            raise ValueError("Instruction overlay does not match the episode IDs")
        return episodes

    def get_instruction(self, episode):
        return episode["instruction"]

    def format_reset_config(self, episode):
        return {"episode": json.dumps(episode), "episode_id": episode["id"]}

    def evaluate_episode(self, episode, trajectory):
        info = trajectory[-1].info if trajectory else {}
        n = len(episode["goals"])
        arrays = {}
        defaults = {"subtask_successes": 0, "subtask_oracle_successes": 0,
                    "subtask_nav_errors": 0.0, "subtask_nav_steps": 0,
                    "subtask_attempted": False, "gt_steps": 1, "gt_paths": 0.0}
        for key, default in defaults.items():
            values = info.get(key, [])
            if isinstance(values, str):
                values = json.loads(values)
            arrays[key] = (list(values) + [default] * n)[:n]
        distances = info.get("paper_path_lengths", [0.0] * 4)
        if isinstance(distances, str):
            distances = json.loads(distances)
        if trajectory and any(arrays["subtask_successes"]) and "paper_path_lengths" not in info:
            raise ValueError("Missing trajectory lengths for MultiON paper scoring")
        scores = paper_scores(arrays["subtask_successes"], *distances)
        steps = sum(arrays["subtask_nav_steps"])
        return {"task_success": scores["SR"], "spl": scores["SPL"],
                "progress": scores["Progress"], "ppl": scores["PPL"],
                "num_steps": steps, "num_subtasks": n,
                "subtasks_completed": sum(arrays["subtask_successes"]),
                **{key: json.dumps(value) for key, value in arrays.items()}}

    def aggregate_results(self, records):
        if not records:
            return {}
        scores = [record.episode_results if "progress" in record.episode_results
                  else self.evaluate_episode(record.episode, []) for record in records]
        keys = {"SR": "task_success", "Progress": "progress", "SPL": "spl", "PPL": "ppl"}
        means = {label: sum(s[key] for s in scores) / len(scores) for label, key in keys.items()}
        return {"base": {**means, "num_episodes": len(scores), "success_rate": means["SR"]}}
