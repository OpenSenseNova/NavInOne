# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate agentic navigation action QA (sliding-window) JSONL data.

For every successful trajectory this emits, per sliding window, a sample whose
prompt carries the (sampled) visual history plus the current left/front/right
observations, and whose answer is the next ``window_size`` action tokens.
When augmentation is enabled, offsets 0 through ``window_size - 1`` are
applied independently inside every subtask. Exact duplicate entries are
discarded before they are written.
"""

import re
import os
import sys
import json
import argparse
from functools import partial
from tqdm import tqdm
from math import log2
from typing import List, Optional, Tuple, Dict
from collections import defaultdict
from multiprocessing import Pool

# Allow running both as a module (``python -m train_jsonl_gen.gen_agentic_nav_qa``)
# and as a plain script from the ``vln_data_gen`` directory.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navinone.data_generation.utils import (
    AGENTIC_SYSTEM_PROMPT,
    DEFAULT_JSONL_OUTPUT_DIR,
    SPLITS,
    build_output_path,
    collect_trajectories_from_scene,
    current_timestamp,
    make_qa_entry,
    merge_worker_files,
    build_vlnce_spatial_memory,
    cleanup_temp_dir,
    make_temp_dir,
    sample_evenly,
    sample_subset,
    scene_id_to_split,
    lhvln_scene_split,
    split_from_path,
    str_to_action,
    subtask_text,
    resolve_data_format,
    resolve_config_value,
    resolve_step_image_path,
    validate_data_format,
    validate_generation_args,
)

TASK_NAME = "agentic_nav_qa"


def vln_action_complexity(seq_str: str, alpha: float = 0.5, window_size=5) -> float:
    actions = ("forward", "left", "right", "stop")
    toks = [m.group(1).lower() for m in re.finditer(r"<\|([a-z]+)\|?>", seq_str)]
    if any(t not in actions for t in toks):
        raise ValueError
    if len(toks) > window_size:
        raise ValueError
    if "stop" in toks:
        if toks[-1] != "stop" or toks.count("stop") != 1:
            raise ValueError
    else:
        if len(toks) != window_size:
            raise ValueError
    n, K = len(toks), 4
    counts = defaultdict(lambda: {a: 0 for a in actions})
    L, ctx = 0.0, "<BOS>"
    for a in toks:
        table = counts[ctx]
        total = sum(table.values())
        p = (table[a] + alpha) / (total + alpha * K)
        L -= log2(p)
        counts[ctx][a] += 1
        ctx = a
    s = max(0.0, min(1.0, L / (n * log2(K))))
    s *= n / (n + 2)
    idx = len(toks) - 1 if toks[-1] == "stop" else len(toks)
    trans = max(0, idx - 1)
    changes = sum(1 for i in range(1, idx) if toks[i] != toks[i - 1])
    r = changes / trans if trans > 0 else 0.0
    return max(0.0, min(1.0, 0.6 * s + 0.4 * r))


def snapshot_to_memory_text(snapshot: Dict) -> str:
    """从 spatial_memory.json 快照 dict 生成记忆文本。
    逻辑与 SpatialMemoryGraph.to_memory_text() 完全一致，无需引入外部依赖。
    """
    regions = {int(k): v for k, v in snapshot["regions"].items()}
    adjacent_list = {int(k): [int(x) for x in v]
                     for k, v in snapshot["adjacent_list"].items()}
    current_region_id = int(snapshot["current_region_id"])
    trajectory = [int(x) for x in snapshot["trajectory"]]

    def region_label(rid: int) -> str:
        name = regions[rid]["name"] if rid in regions else f"<deleted:{rid}>"
        return f"[{rid}] {name}"

    cur_label = region_label(current_region_id)
    neighbors = adjacent_list.get(current_region_id, [])
    neighbor_str = (", ".join(region_label(n) for n in neighbors)
                    if neighbors else "none")

    map_lines = []
    for rid in sorted(regions):
        adj = adjacent_list.get(rid, [])
        adj_str = ", ".join(region_label(n) for n in adj) if adj else "none"
        here = "  <- you are here" if rid == current_region_id else ""
        map_lines.append(f"  {region_label(rid):<28} -> {adj_str}{here}")

    history_parts: List[Tuple[str, int]] = []
    for rid in trajectory:
        name = regions[rid]["name"] if rid in regions else f"<deleted:{rid}>"
        if history_parts and history_parts[-1][0] == name:
            history_parts[-1] = (name, history_parts[-1][1] + 1)
        else:
            history_parts.append((name, 1))
    history_str = " -> ".join(
        name if count == 1 else f"{name}(x{count})"
        for name, count in history_parts
    )

    return (
        "[Spatial Memory]\n"
        f"Current: {cur_label}\n"
        f"Neighbors: {neighbor_str}\n"
        "\n"
        f"Explored Map ({len(regions)} regions):\n"
        + "\n".join(map_lines)
        + "\n\n"
        f"Walk history: {history_str}"
    )


def get_spatial_memory_text_at_step(snapshots: List[Dict], step: int) -> str:
    """返回 act_idx=step 时有效的记忆文本。

    快照按 step 升序排列，查找满足 snapshot["step"] <= step 的最新快照。
    若无满足条件的快照，返回空字符串（prompt 不含记忆段）。
    """
    best: Optional[Dict] = None
    for snap in snapshots:
        if snap["step"] <= step:
            best = snap
        else:
            break
    if best is None:
        return ""
    return snapshot_to_memory_text(best)


def build_common_prompt(
    user_instruction: str,
    history_count: int,
    max_his_image_num: int,
    spatial_memory_text: str = "",
) -> str:
    lines = [
        "You are an autonomous navigation robot. You will get a task with historical pictures and current pictures you see."
    ]
    if history_count > 0:
        lines.append(
            f"# Your historical pictures are: {'<image>' * history_count} "
            f"(at most {max_his_image_num} frames; first half evenly sampled from earlier history, "
            f"last half consecutive recent frames, no duplicates)"
        )
    lines.append("# Your current observations are left side: <image>, front side: <image>, right side: <image>")
    lines.append(f"# Your mission is: {user_instruction}")
    if spatial_memory_text:
        lines.append(f"# Spatial Memory:\n{spatial_memory_text}")
    return "\n".join(lines)


def use_single_stage_nav_suffix(data_format: str) -> bool:
    """VLN-CE and OVON have one goal; LH-VLN full missions keep the PS."""
    return data_format in ("vlnce", "ovon")


def build_nav_suffix(
    stop_count: int,
    window_size: int,
    is_subtask: bool = False,
    single_stage: bool = False,
) -> str:
    base = (
        f"Based on this information, you need to decide your next {window_size} actions, "
        "which could involve <|left|>,<|right|>,<|forward|>. "
        "If you finish your mission, output <|stop|>."
    )
    if is_subtask or single_stage:
        return base + " <|NAV|>"
    return (
        base + "\n"
        "PS: The mission is complex. You may infer several sub-tasks within the mission, "
        "and output <|stop|> when a sub-task is achieved. "
        f"So far, you have output <|stop|> {stop_count} times. "
        "Historical information reflects progress up to the current subgoal. <|NAV|>"
    )


def build_user_prompt(
    user_instruction: str,
    history_count: int,
    max_his_image_num: int,
    stop_count: int,
    window_size: int,
    spatial_memory_text: str = "",
    is_subtask: bool = False,
    single_stage: bool = False,
) -> str:
    return (
        build_common_prompt(user_instruction, history_count, max_his_image_num, spatial_memory_text)
        + "\n"
        + build_nav_suffix(
            stop_count, window_size,
            is_subtask=is_subtask,
            single_stage=single_stage,
        )
    )


def process_single_trajectory(args_tuple: Tuple) -> Tuple[str, int]:
    """Process a single trajectory and write directly to temp files. Returns (split, count)."""
    (abs_traj_dir, template, max_his_image_num, window_size,
     data_augmentation, temp_dir, worker_id,
     use_spatial_memory, split_by_subtask, data_format, *image_options) = args_tuple
    image_extension = image_options[0] if image_options else "auto"

    task_config_path = os.path.join(abs_traj_dir, "task.json")
    if os.path.isfile(task_config_path):
        with open(task_config_path, "r", encoding="utf-8") as f:
            task_config = json.load(f)
        task_instruction = task_config["Fixed task instruction"]
        subtasks = task_config["Subtask instruction"]
        scene_id, split = lhvln_scene_split(task_config)
    else:
        # VLN-CE episode metadata has one language instruction and no LH-VLN
        # subtask list. Treat the complete episode as one navigation task.
        metadata_path = os.path.join(abs_traj_dir, "trajectory.json")
        with open(metadata_path, "r", encoding="utf-8") as f:
            task_config = json.load(f)
        task_instruction = task_config.get("instruction", "")
        subtasks = [task_instruction] if task_instruction else []
        # ``trajectory.json`` stores a Habitat scene path (``mp3d/<scan>/...``),
        # so use the episode's parent directory for the numeric split id.
        scene_name = os.path.basename(os.path.dirname(abs_traj_dir))
        scene_id = scene_name
        split = split_from_path(abs_traj_dir, scene_name)
    assert task_instruction, f"empty navigation instruction in {abs_traj_dir}"
    assert subtasks, f"empty subtask list in {abs_traj_dir}"

    # 加载空间记忆快照（如启用）
    spatial_memory_snapshots: List[Dict] = []
    if use_spatial_memory:
        memory_path = os.path.join(abs_traj_dir, "spatial_memory.json")
        if os.path.isfile(memory_path):
            with open(memory_path, "r", encoding="utf-8") as mf:
                spatial_memory_snapshots = json.load(mf)
        elif data_format in ("vlnce", "ovon"):
            spatial_memory_snapshots = build_vlnce_spatial_memory(task_config.get("steps", []))
            if not spatial_memory_snapshots and data_format == "vlnce":
                raise ValueError(
                    f"VLN-CE trajectory has no usable region annotations: {abs_traj_dir}"
                )
        else:
            raise FileNotFoundError(
                f"spatial_memory.json not found for LH-VLN trajectory: {abs_traj_dir}"
            )

    action_dirs = []
    for entry in os.scandir(abs_traj_dir):
        name = entry.name
        if not entry.is_dir():
            continue
        match = re.match(r"^(-?\d+)_", name)
        if match:
            action_dirs.append((int(match.group(1)), name))

    assert len(action_dirs) > 0

    action_dirs.sort(key=lambda x: x[0])

    num_rounds = window_size if data_augmentation else 1

    # Open temp file for this worker and split
    temp_file = os.path.join(temp_dir, f"{split}_{worker_id}.jsonl")
    count = 0
    seen_entries = set()

    def observation_images(step_path: str) -> List[str]:
        return [
            resolve_step_image_path(step_path, view, image_extension)
            for view in ("left", "front", "right")
        ]

    def combine_history_and_observation(
        history_frames: List[str], current_observation: List[str]
    ) -> List[str]:
        if len(history_frames) <= max_his_image_num:
            return history_frames + current_observation

        recent_count = max_his_image_num // 2
        sampled_count = max_his_image_num - recent_count
        recent_frames = history_frames[-recent_count:]
        earlier_frames = history_frames[:-recent_count]
        sampled_frames = sample_evenly(earlier_frames, sampled_count)
        return sampled_frames + recent_frames + current_observation

    with open(temp_file, "a", encoding="utf-8") as f:
        for k in range(num_rounds):
            full_history: List[str] = []
            images: List[str] = []
            action_list: List[str] = []
            future_images: List[str] = []
            act_num = 0
            stop_count = 0
            current_subtask_idx = 0
            window_start_act: Optional[int] = None
            offset_remaining = k

            for act_idx, act_str in action_dirs:
                act_path = os.path.join(abs_traj_dir, act_str)

                # Negative-indexed directories store the observation before
                # the first real action. They are context only, never labels.
                if act_idx < 0:
                    images = observation_images(act_path)
                    continue

                act = str_to_action(act_str)

                # Reapply offset k after every stop so each subtask has its own
                # five distinct starting positions.
                if offset_remaining > 0:
                    images = observation_images(act_path)
                    offset_remaining -= 1
                    if act == "<|stop|>":
                        stop_count += 1
                        full_history = []
                        offset_remaining = k
                        if split_by_subtask:
                            current_subtask_idx += 1
                    continue

                act_num += 1
                if act_num == 1:
                    window_start_act = act_idx
                action_list.append(act)
                future_images.append(resolve_step_image_path(act_path, "front", image_extension))

                if act_num == window_size or act == "<|stop|>":
                    assert stop_count <= 3
                    assert act_num == len(future_images)

                    images = combine_history_and_observation(
                        full_history, images[-3:]
                    )
                    history_count = max(0, len(images) - 3)
                    spatial_memory_text = ""
                    if use_spatial_memory and window_start_act is not None:
                        spatial_memory_text = get_spatial_memory_text_at_step(
                            spatial_memory_snapshots, window_start_act - 1
                        )
                    active_instruction = (
                        subtask_text(subtasks[current_subtask_idx])
                        if split_by_subtask else task_instruction
                    )
                    usr_prompt = build_user_prompt(
                        user_instruction=active_instruction,
                        history_count=history_count,
                        max_his_image_num=max_his_image_num,
                        stop_count=stop_count,
                        window_size=window_size,
                        spatial_memory_text=spatial_memory_text,
                        is_subtask=split_by_subtask,
                        single_stage=use_single_stage_nav_suffix(data_format),
                    )
                    gt_acts = "".join(action_list)
                    data = make_qa_entry(
                        template,
                        usr_prompt,
                        f"<action>{gt_acts}</action>",
                        images=images,
                        future_images=future_images,
                        extra={"scene_id": scene_id, "data_format": data_format},
                        system_prompt=AGENTIC_SYSTEM_PROMPT,
                    )

                    should_write = (
                        k == 0
                        or vln_action_complexity(
                            gt_acts, window_size=window_size
                        ) > 0.7
                        or "<|stop|>" in gt_acts
                    )
                    serialized = json.dumps(data, ensure_ascii=False)
                    if should_write and serialized not in seen_entries:
                        f.write(serialized + "\n")
                        seen_entries.add(serialized)
                        count += 1

                    # Update full history with the observation before this
                    # window and all predicted observations except the last.
                    if len(images) >= 2:
                        full_history.append(images[-2])
                    full_history.extend(future_images[:-1])

                    if act == "<|stop|>":
                        stop_count += 1
                        full_history = []
                        offset_remaining = k
                        if split_by_subtask:
                            current_subtask_idx += 1

                    images = observation_images(act_path)
                    act_num = 0
                    action_list = []
                    future_images = []
                    window_start_act = None

    return (split, count)


def generate_swift_dataset(args):
    template = args.template
    task_name = getattr(args, "task_name", TASK_NAME)
    base_dir = os.path.abspath(args.base_dir)
    print(f"Validating {args.data_format} trajectory layout...", flush=True)
    validate_data_format(base_dir, args.data_format)
    max_his_image_num = args.max_his_image_num
    window_size = args.window_size
    data_augmentation = args.data_augmentation
    sample_ratio = args.sample_ratio
    output_dir = args.output_dir
    num_workers = args.num_workers
    use_spatial_memory = args.use_spatial_memory
    split_by_subtask = args.split_by_subtask

    os.makedirs(output_dir, exist_ok=True)
    timestamp = current_timestamp()

    # Feature tags embedded in output filenames, before the split suffix.
    output_tags = [
        f"his{max_his_image_num}",
        "aug" if data_augmentation else "noaug",
    ]
    if use_spatial_memory:
        output_tags.append("sm")
    if split_by_subtask:
        output_tags.append("subtask")

    if not 0. < sample_ratio <= 1.:
        raise ValueError("sample_ratio must be in the range (0, 1]")

    # Collect all trajectory paths first for progress bar (parallelized)
    print("Collecting trajectories...")
    scene_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    scene_paths = [os.path.join(base_dir, scene) for scene in scene_dirs]

    with Pool(num_workers) as pool:
        scene_results = list(tqdm(
            pool.imap(partial(
                collect_trajectories_from_scene,
                data_format=args.data_format,
                deduplicate_vlnce=False,
            ), scene_paths),
            total=len(scene_paths),
            desc="Scanning scenes",
            unit="scene"
        ))

    all_trajectories = [traj for scene_trajs in scene_results for traj in scene_trajs]
    if not all_trajectories:
        raise ValueError(f"No usable {args.data_format} trajectories found under {base_dir}")
    if sample_ratio < 1.0:
        all_trajectories = sample_subset(all_trajectories, sample_ratio, seed=args.seed)
    print(f"Found {len(all_trajectories)} trajectories")
    temp_dir = make_temp_dir(output_dir, "agentic_nav")

    # Prepare arguments for parallel processing - assign worker IDs
    process_args = []
    for idx, traj in enumerate(all_trajectories):
        worker_id = idx
        process_args.append((traj, template, max_his_image_num, window_size,
                             data_augmentation, temp_dir, worker_id,
                             use_spatial_memory, split_by_subtask,
                             args.data_format, getattr(args, "image_extension", "auto")))

    # Process trajectories in parallel - each worker writes to its own temp file
    print(f"Processing with {num_workers} workers...")
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_trajectory, process_args, chunksize=10),
            total=len(process_args),
            desc="Processing trajectories",
            unit="traj"
        ))

    # Merge per-worker temp files into the final, count-stamped output files.
    print("Merging output files...")
    for split in SPLITS:
        merged_tmp = os.path.join(temp_dir, f".{split}_merged.jsonl")
        expected_count = sum(count for result_split, count in results if result_split == split)
        count = merge_worker_files(temp_dir, split, len(process_args), merged_tmp, expected_count)
        if count == 0:
            print(f"  {split}: no samples; skipped output")
            continue
        output_file = build_output_path(
            output_dir, task_name, split, count, timestamp, tags=output_tags
        )
        os.replace(merged_tmp, output_file)
        print(f"  {split}: {count} samples -> {output_file}")

    cleanup_temp_dir(temp_dir)
    print("Done!")


def debug_single_trajectory(args):
    """Debug mode: process a single trajectory and print detailed info."""
    template = args.template
    traj_dir = args.debug_traj
    max_his_image_num = args.max_his_image_num
    window_size = args.window_size
    data_augmentation = args.data_augmentation
    output_dir = args.output_dir
    use_spatial_memory = args.use_spatial_memory
    split_by_subtask = args.split_by_subtask
    print("=== DEBUG MODE: Single Trajectory ===")
    print(f"Trajectory: {traj_dir}")
    print(f"Template: {template}")
    print(f"Max history images: {max_his_image_num}")
    print(f"Window size: {window_size}")
    print(f"Data augmentation: {data_augmentation}")
    print(f"Use spatial memory: {use_spatial_memory}")
    print(f"Split by subtask: {split_by_subtask}")
    print()

    temp_dir = make_temp_dir(output_dir, "agentic_nav_debug")

    args_tuple = (traj_dir, template, max_his_image_num, window_size,
                  data_augmentation, temp_dir, 0,
                  use_spatial_memory, split_by_subtask, args.data_format,
                  getattr(args, "image_extension", "auto"))

    print("Processing trajectory...")
    split, count = process_single_trajectory(args_tuple)

    print("\nResults:")
    print(f"  Split: {split}")
    print(f"  Samples generated: {count}")

    temp_file = os.path.join(temp_dir, f"{split}_0.jsonl")
    if os.path.exists(temp_file):
        output_file = os.path.join(output_dir, f"debug_{template}_{split}.jsonl")

        with open(temp_file, "r", encoding="utf-8") as inf:
            lines = [line for line in inf if line.strip()]

        if lines:
            with open(output_file, "w", encoding="utf-8") as outf:
                outf.writelines(lines)

            print(f"  Output: {output_file}")
            print("\nFirst sample preview:")
            first_sample = json.loads(lines[0])
            print(f"  - Images count: {len(first_sample.get('image', first_sample.get('images', [])))}")
            print(f"  - Future images count: {len(first_sample.get('future_image', first_sample.get('future_images', [])))}")
            if template == "internvl":
                prompt_message = next(item for item in first_sample["conversations"] if item["from"] == "human")
                answer_message = next(item for item in first_sample["conversations"] if item["from"] == "gpt")
                print(f"  - Prompt length: {len(prompt_message['value'])}")
                print(f"  - Answer: {answer_message['value']}")
            else:
                prompt_message = next(item for item in first_sample["messages"] if item["role"] == "user")
                answer_message = next(item for item in first_sample["messages"] if item["role"] == "assistant")
                print(f"  - Prompt length: {len(prompt_message['content'])}")
                print(f"  - Answer: {answer_message['content']}")

        os.remove(temp_file)

    cleanup_temp_dir(temp_dir)
    print("\nDebug complete!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate sliding-window navigation-action JSONL for LH-VLN, "
            "VLN-CE, or OVON trajectories (default benchmark: lhvln)."
        )
    )
    parser.add_argument(
        "--config", default=None,
        help="Optional YAML file; jsonl_generation values are used after explicit CLI values."
    )
    parser.add_argument(
        "--data_format", choices=("lhvln", "vlnce", "ovon"), default=None,
        help="Input benchmark (lhvln, vlnce, or ovon; CLI overrides YAML)."
    )
    parser.add_argument(
        "--template", default="internvl", choices=["internvl", "qwen"],
        help="Output conversation schema (default: internvl)."
    )
    parser.add_argument(
        "--base_dir", default=None,
        help="Trajectory root: LH-VLN task scenes or VLN-CE split/scene/episode_* directories."
    )
    parser.add_argument("--image_extension", choices=("auto", "png", "jpg", "jpeg"), default="auto",
                        help="Known trajectory image extension; auto detects existing files.")
    parser.add_argument(
        "--max_his_image_num", type=int, default=20,
        help="Maximum historical frames retained per sample (default: 20)."
    )
    parser.add_argument(
        "--window_size", type=int, default=5,
        help="Maximum number of future actions in one sample (default: 5)."
    )
    parser.add_argument(
        "--data_augmentation", action=argparse.BooleanOptionalAction, default=True,
        help="Use each sliding-window offset (default: enabled)."
    )
    parser.add_argument(
        "--sample_ratio", type=float, default=1.0,
        help="Fraction of trajectories to process, in (0, 1] (default: 1.0)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for trajectory sampling (default: 42)."
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Destination for generated JSONL files."
    )
    parser.add_argument(
        "--num_workers", type=int, default=16,
        help="Number of worker processes (default: 16)."
    )
    parser.add_argument(
        "--debug_traj", default=None,
        help="Process one LH-VLN trial or VLN-CE episode directory instead of the full root."
    )
    parser.add_argument(
        "--use_spatial_memory", action="store_true",
        help="Add spatial-memory text; VLN-CE builds it from trajectory steps."
    )
    parser.add_argument(
        "--split_by_subtask", action="store_true",
        help="Use LH-VLN per-subtask instructions and reset history at stop boundaries; ignored for VLN-CE."
    )
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.data_format = resolve_data_format(args.data_format, args.config, default="lhvln")
    base_default = (
        "outputs/r2r_trajectories/train" if args.data_format == "vlnce"
        else ("outputs/ovon_trajectories/train" if args.data_format == "ovon"
              else "outputs/trajectories")
    )
    args.base_dir = resolve_config_value(args.base_dir, args.config, "base_dir", base_default)
    args.output_dir = resolve_config_value(args.output_dir, args.config, "output_dir", DEFAULT_JSONL_OUTPUT_DIR)
    try:
        validate_generation_args(
            data_format=args.data_format,
            sample_ratio=args.sample_ratio,
            num_workers=args.num_workers,
            window_size=args.window_size,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_his_image_num < 0:
        parser.error("max_his_image_num must be non-negative")
    if args.data_format in ("vlnce", "ovon"):
        args.split_by_subtask = False

    return args


if __name__ == "__main__":
    args = parse_args()
    if args.debug_traj:
        debug_single_trajectory(args)
    else:
        generate_swift_dataset(args)
