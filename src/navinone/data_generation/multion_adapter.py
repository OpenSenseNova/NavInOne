# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Read-only MultiON adaptation to the existing agentic QA conventions."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re

from navinone.data_generation.categories import CATEGORY_NAMES
from navinone.data_generation.gen_agentic_nav_qa import (
    build_user_prompt, get_spatial_memory_text_at_step, vln_action_complexity,
)
from navinone.data_generation.gen_agentic_region_detection_qa import build_region_prompt, is_compound_region
from navinone.data_generation.gen_agentic_subtask_judge_qa import (
    build_prompt as judge_prompt, oversample, select_end_indices,
)
from navinone.data_generation.gen_agentic_subtask_split_qa import build_plan_prompt, clean_atomic_subtask_text
from navinone.data_generation.utils import AGENTIC_SYSTEM_PROMPT, make_qa_entry, sample_evenly

VERSION = "multion_qa_v1"
VIEWS = ("down_left", "down_front", "down_right")
SPLITS = ("train", "val", "minival")
QA_TYPES = ("nav", "subtask_split", "subtask_judge", "region_detection", "same_region_judge")
ACTIONS = {"move_forward": "<|forward|>", "turn_left": "<|left|>",
           "turn_right": "<|right|>", "stop": "<|stop|>"}
ENV_ACTIONS = {"move_forward": "MOVE_FORWARD", "turn_left": "TURN_LEFT",
               "turn_right": "TURN_RIGHT", "stop": "FOUND"}
DEFAULTS = {"window_size": 5, "nav_history": 20, "nav_augmentation": True,
            "region_history": 10, "judge_history": 5, "judge_positives": 3,
            "judge_negatives": 10, "judge_skip_edge": 2, "balance_pos_neg": True,
            "panorama_images": 12, "panorama_negative_positive_ratio": 10.0}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_index(path, profile=None):
    rows, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        identity = row["identity"]
        if (len(identity) != 4 or not all(isinstance(v, str) for v in identity)
                or not re.fullmatch(r"[35]_ON_(REAL|CYL)_(train|val|minival)", identity[0])
                or not re.fullmatch(r"\d{5}-[A-Za-z0-9]+", identity[1])
                or not identity[2].isdigit()
                or identity[3] not in ("shortest_path", "region_dfs")):
            raise ValueError(f"Invalid MultiON identity: {identity}")
        key = tuple(identity)
        if key in seen or row["state"] not in ("complete", "reused_complete"):
            raise ValueError(f"Duplicate/incomplete index member: {identity}")
        if profile == "all" and identity[3] != "shortest_path":
            raise ValueError("The all profile accepts shortest_path only")
        if not re.fullmatch(r"[a-f0-9]{64}", row["trajectory_sha256"]):
            raise ValueError(f"Missing metadata hash: {identity}")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("Empty trajectory index")
    if profile == "annotated":
        for row in rows:
            for planner in ("shortest_path", "region_dfs"):
                if (*row["identity"][:3], planner) not in seen:
                    raise ValueError(f"Missing planner pair: {row['identity']}")
    return sorted(rows, key=lambda r: (r["identity"][0], r["identity"][1],
                                       int(r["identity"][2]), r["identity"][3]))


def task_shard(root, package, scene):
    split = package.rsplit("_", 1)[1]
    candidates = [Path(root) / package / "content" / f"{scene}.json.gz",
                  Path(root) / package / split / "content" / f"{scene}.json.gz"]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one task shard: {package}/{scene}")
    return found[0]


def read_tasks(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        episodes = json.load(handle)["episodes"]
    result = {str(e["episode_id"]): e for e in episodes}
    if len(result) != len(episodes):
        raise ValueError(f"Duplicate episode ID: {path}")
    return result


def trajectory_key(row):
    return digest(row["identity"])


def load_trajectory(row, episode=None, check_images=True):
    directory = Path(row["destination"]).resolve(strict=True)
    path = directory / "trajectory.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["trajectory_sha256"]:
        raise ValueError(f"Trajectory hash mismatch: {path}")
    meta = json.loads(raw)
    identity = row["identity"]
    cfg = meta["config"]
    if ([cfg["package"], cfg["scene"], str(cfg["episode_id"]), meta["planner"]] != identity
            or not meta["success"]):
        raise ValueError(f"Trajectory identity/success mismatch: {identity}")
    source = meta["source_episode"]
    if episode is not None and source != episode:
        raise ValueError(f"Source task differs from final task shard: {identity}")
    n_goals = int(identity[0][0])
    if (len(source["goals"]) != n_goals
            or len(source["info"]["subtask_instructions"]) != n_goals
            or not source["info"]["instruction"].strip()):
        raise ValueError(f"Invalid instructions/goals: {identity}")
    observations = meta["observations"]
    if ([o["step"] for o in observations] != list(range(-1, len(observations) - 1))
            or len(observations) != meta["num_environment_actions"] + 1
            or observations[0]["environment_action"] is not None
            or observations[0]["found"]):
        raise ValueError(f"Invalid observation/action prefix: {identity}")
    goal = 0
    for obs in observations[1:]:
        action = obs["action"]
        if (action not in ACTIONS or ENV_ACTIONS[action] != obs["environment_action"]
                or obs["goal_index"] != goal):
            raise ValueError(f"Invalid action/goal order: {identity}, {obs['step']}")
        if action == "stop":
            if not obs["found"] or not obs["sub_success"]:
                raise ValueError(f"Unsuccessful FOUND: {identity}, {obs['step']}")
            goal += 1
        if obs["goal_index_after"] != goal:
            raise ValueError(f"Invalid goal transition: {identity}")
    if goal != n_goals or not observations[-1]["episode_over"]:
        raise ValueError(f"Incomplete goals: {identity}")
    checked = {}
    resolved = []
    for obs in observations:
        images = []
        for view in VIEWS:
            record = obs["images"][view]
            rel = Path(record["path"])
            if (rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 2
                    or rel.stem != view or rel.suffix not in (".jpg", ".png")
                    or int(rel.parts[0].split("_", 1)[0]) != obs["step"]
                    or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
                raise ValueError(f"Invalid image reference: {identity}, {record}")
            parent = directory / rel.parent
            if check_images and parent not in checked:
                if parent.is_symlink():
                    raise ValueError(f"Unexpected image directory symlink: {parent}")
                with os.scandir(parent) as entries:
                    checked[parent] = {e.name for e in entries if e.is_file(follow_symlinks=False)}
            if check_images and rel.name not in checked[parent]:
                raise FileNotFoundError(parent / rel.name)
            images.append(str(directory / rel))
        resolved.append(images)
    meta["_identity"] = identity
    meta["_split"] = identity[0].rsplit("_", 1)[1]
    meta["_images"] = resolved
    return meta


def extra(meta, **kwargs):
    return {"data_format": "multion", "scene_id": meta["_identity"][1],
            "source_identity": meta["_identity"], "split": meta["_split"],
            "planner": meta["planner"], **kwargs}


def entry(template, prompt, answer, **kwargs):
    result = make_qa_entry(template, prompt, answer, system_prompt=AGENTIC_SYSTEM_PROMPT, **kwargs)
    images = result.get("image", result.get("images", []))
    if prompt.count("<image>") != len(images):
        raise ValueError("Image-placeholder count mismatch")
    return result


def goal_bounds(meta):
    start = 0
    for obs in meta["observations"][1:]:
        if obs["action"] == "stop":
            yield obs["goal_index"], start, obs["step"]
            start = obs["step"] + 1


def windows(meta, offset=0):
    for goal, first, last in goal_bounds(meta):
        cursor = first + offset
        while cursor <= last:
            end = min(cursor + DEFAULTS["window_size"] - 1, last)
            yield goal, first + offset, cursor, end
            cursor = end + 1


def nav_entries(meta, template, snapshots=()):
    images, seen = meta["_images"], set()
    max_history = DEFAULTS["nav_history"]
    for offset in range(DEFAULTS["window_size"]):
        for goal, history_start, start, end in windows(meta, offset):
            history = [views[1] for views in images[history_start:start]]
            if len(history) > max_history:
                recent = max_history // 2
                history = sample_evenly(history[:-recent], max_history - recent) + history[-recent:]
            actions = "".join(ACTIONS[o["action"]] for o in meta["observations"][start + 1:end + 2])
            if offset and "<|stop|>" not in actions and vln_action_complexity(actions, window_size=5) <= 0.7:
                continue
            prompt = build_user_prompt(
                meta["source_episode"]["info"]["subtask_instructions"][goal], len(history),
                max_history, goal, DEFAULTS["window_size"],
                spatial_memory_text=get_spatial_memory_text_at_step(snapshots, start - 1),
                is_subtask=True,
            )
            result = entry(template, prompt, f"<action>{actions}</action>",
                           images=history + images[start],
                           future_images=[v[1] for v in images[start + 1:end + 2]],
                           extra=extra(meta, subtask_id=goal, observation_step=start - 1,
                                       action_start=start, action_end=end))
            signature = digest(result)
            if signature not in seen:
                seen.add(signature)
                yield result


def split_entry(meta, template):
    info = meta["source_episode"]["info"]
    answer = ", ".join(clean_atomic_subtask_text(s) for s in info["subtask_instructions"])
    result = entry(template, build_plan_prompt(info["instruction"]), answer,
                   extra=extra(meta))
    result.pop("planner")
    result["source_identity"] = meta["_identity"][:3]
    return result


def judge_entries(meta, template, seed):
    rng = random.Random(int(digest([seed, meta["_identity"]]), 16))
    action_images = meta["_images"][1:]
    for goal, first, last in goal_bounds(meta):
        pos, neg = select_end_indices(last, first, DEFAULTS["judge_positives"],
                                     DEFAULTS["judge_negatives"], DEFAULTS["judge_skip_edge"], False, rng)
        target = CATEGORY_NAMES[meta["source_episode"]["goals"][goal]["object_category"]]
        groups = []
        for indices, label in ((pos, True), (neg, False)):
            group = []
            for end in indices:
                views = action_images[max(0, end - DEFAULTS["judge_history"] + 1):end + 1]
                # The LH-VLN judge prompt explicitly orders each step front/left/right.
                ordered = [p for v in views for p in (v[1], v[0], v[2])]
                prompt = judge_prompt(meta["source_episode"]["info"]["subtask_instructions"][goal], len(views))
                group.append(entry(template, prompt, f"{target}, {'yes' if label else 'no'}",
                                   images=ordered, extra=extra(meta, label=label, target_object=target,
                                   subtask_id=goal, observation_step=end, label_source="stop_window_weak_supervision")))
            groups.append(group)
        if all(groups):
            size = max(map(len, groups))
            groups = [oversample(g, size) for g in groups]
        for group in groups:
            yield from group


def region_entries(meta, template, regions, counters):
    if [r["step"] for r in regions] != [o["step"] for o in meta["observations"]]:
        raise ValueError("Region/observation steps differ")
    images = meta["_images"]
    for goal, first, start, end in windows(meta):
        region = regions[start]
        name = region["region_name"]
        if name.strip().lower() in ("unknown", "unknown room", "unknown area") or is_compound_region(name):
            counters["filtered_region_windows"] += 1
            continue
        history = [v[1] for v in images[max(first, start - DEFAULTS["region_history"]):start]]
        yield entry(template, build_region_prompt(len(history), DEFAULTS["region_history"]), name,
                    images=history + images[start], future_images=[v[1] for v in images[start + 1:end + 2]],
                    extra=extra(meta, region_id=region["region_id"], observation_step=start - 1,
                                subtask_id=goal))
