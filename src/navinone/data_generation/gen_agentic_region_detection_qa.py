# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate region-detection QA JSONL data.

For every successful trajectory this emits, per sliding window, a sample asking
for the semantic region name at the start of the window. ``unknown`` and
compound regions are filtered out by default.
"""

import re
import os
import sys
import json
import argparse
from functools import partial
from tqdm import tqdm
from typing import List, Optional, Tuple
from multiprocessing import Pool

# Allow running both as a module and as a plain script from ``vln_data_gen``.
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
    cleanup_temp_dir,
    make_temp_dir,
    sample_subset,
    scene_id_to_split,
    lhvln_scene_split,
    split_from_path,
    str_to_action,
    resolve_data_format,
    resolve_config_value,
    resolve_step_image_path,
    validate_data_format,
    validate_generation_args,
)

TASK_NAME = "agentic_region_detection_qa"


def is_compound_region(region: str) -> bool:
    """Return True if the region label combines multiple areas (e.g. 'bedroom/bathroom')."""
    r = region.strip().lower()
    return "/" in r or "&" in r or " and " in r or "," in r or "composite area" in r


def build_region_prompt(history_count: int, max_his_image_num: int) -> str:
    """Prompt template dedicated to the region-detection task."""
    lines = []
    if history_count > 0:
        lines.append(
            f"Recent observations ({max_his_image_num} frames max): {'<image>' * history_count}"
        )
    lines.append("Current observations — left: <image>, front: <image>, right: <image>")
    lines.append("What is the name of the semantic region you are currently in? Output the region name only.")
    return "\n".join(lines)


def process_single_trajectory_region(args_tuple: Tuple) -> Tuple[str, int]:
    """Process a single trajectory for region detection task. Returns (split, count)."""
    (abs_traj_dir, template, max_his_image_num, window_size,
     data_augmentation, temp_dir, worker_id, filter_regions, data_format, *image_options) = args_tuple
    image_extension = image_options[0] if image_options else "auto"

    task_config_path = os.path.join(abs_traj_dir, "task.json")
    if os.path.isfile(task_config_path):
        with open(task_config_path, "r", encoding="utf-8") as f:
            task_config = json.load(f)
        scene_id, split = lhvln_scene_split(task_config)
        # Get per-step region list from all LH-VLN trials.
        trial_regions = [r for trial in task_config["trial"].values() for r in trial["region"]]
    else:
        # VLN-CE stores the region label alongside each trajectory step.
        metadata_path = os.path.join(abs_traj_dir, "trajectory.json")
        with open(metadata_path, "r", encoding="utf-8") as f:
            task_config = json.load(f)
        scene_name = os.path.basename(os.path.dirname(abs_traj_dir))
        scene_id = scene_name
        split = split_from_path(abs_traj_dir, scene_name)
        trial_regions = [str(step.get("region_name", "unknown")) for step in task_config.get("steps", [])]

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

    # ``trial_regions`` is parallel to the sorted step directories, including
    # the negative-indexed initial observation.  Keep the positional mapping
    # explicit so a window is labelled with its own start region, not the
    # preceding step's region.
    assert len(trial_regions) == len(action_dirs), (
        f"Region/step length mismatch in {abs_traj_dir}: "
        f"{len(trial_regions)} regions vs {len(action_dirs)} step dirs"
    )

    num_rounds = window_size if data_augmentation else 1
    temp_file = os.path.join(temp_dir, f"{split}_{worker_id}.jsonl")
    count = 0

    with open(temp_file, "a", encoding="utf-8") as f:
        for k in range(num_rounds):
            full_history: List[str] = []
            images: List[str] = []
            action_list: List[str] = []
            future_images: List[str] = []
            act_num = 0
            stop_count = 0
            window_first_pos = None  # sorted position of first action in current window

            for pos, (act_idx, act_str) in enumerate(action_dirs):
                act_path = os.path.join(abs_traj_dir, act_str)

                if act_idx <= k - 1:
                    if act_idx == k - 1:
                        images = [
                            resolve_step_image_path(act_path, view, image_extension)
                            for view in ("left", "front", "right")
                        ]
                    continue

                act = str_to_action(act_str)
                act_num += 1

                if act_num == 1:
                    window_first_pos = pos  # track first action's sorted position

                action_list.append(act)
                future_images.append(resolve_step_image_path(act_path, "front", image_extension))

                if act_num == window_size or act == "<|stop|>":
                    assert stop_count <= 3
                    assert act_num == len(future_images)

                    # Keep only the most recent max_his_image_num frames (no even sampling)
                    recent_history = full_history[-max_his_image_num:]
                    images = recent_history + images[-3:]

                    history_count = max(0, len(images) - 3)

                    # Region at the start of current window
                    region_idx = window_first_pos if window_first_pos is not None else 0
                    current_region = trial_regions[region_idx]

                    region_lower = current_region.strip().lower()
                    should_filter_region = filter_regions and (
                        region_lower in ("unknown", "unknown room", "unknown area")
                        or is_compound_region(current_region)
                    )

                    if not should_filter_region:
                        usr_prompt = build_region_prompt(history_count, max_his_image_num)
                        region_answer = current_region

                        data = make_qa_entry(
                            template, usr_prompt, region_answer,
                            images=images, future_images=future_images,
                            extra={"scene_id": scene_id, "data_format": data_format},
                            system_prompt=AGENTIC_SYSTEM_PROMPT,
                        )

                        # No complexity filter for region detection — always write
                        f.write(json.dumps(data, ensure_ascii=False) + "\n")
                        count += 1

                    # Update full history
                    if len(images) >= 2:
                        full_history.append(images[-2])  # front image of current obs
                    full_history.extend(future_images[:-1])

                    if act == "<|stop|>":
                        stop_count += 1
                        full_history = []

                    # Prepare current observation for next window
                    images = [
                        resolve_step_image_path(act_path, view, image_extension)
                        for view in ("left", "front", "right")
                    ]
                    act_num = 0
                    action_list = []
                    future_images = []
                    window_first_pos = None

    return (split, count)


def generate_region_dataset(args):
    template = args.template
    base_dir = os.path.abspath(args.base_dir)
    validate_data_format(base_dir, args.data_format)
    max_his_image_num = args.max_his_image_num
    window_size = args.window_size
    data_augmentation = args.data_augmentation
    sample_ratio = args.sample_ratio
    output_dir = args.output_dir
    num_workers = args.num_workers
    filter_regions = args.filter_regions

    os.makedirs(output_dir, exist_ok=True)
    timestamp = current_timestamp()

    validate_generation_args(
        data_format=args.data_format,
        sample_ratio=sample_ratio,
        num_workers=num_workers,
        window_size=window_size,
    )

    print("Collecting trajectories...")
    scene_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    scene_paths = [os.path.join(base_dir, scene) for scene in scene_dirs]

    with Pool(num_workers) as pool:
        scene_results = list(tqdm(
            pool.imap(partial(
                collect_trajectories_from_scene,
                data_format=args.data_format,
                deduplicate_vlnce=args.data_format == "vlnce",
            ), scene_paths),
            total=len(scene_paths),
            desc="Scanning scenes",
            unit="scene",
        ))

    all_trajectories = [traj for scene_trajs in scene_results for traj in scene_trajs]
    if not all_trajectories:
        raise ValueError(f"No usable {args.data_format} trajectories found under {base_dir}")
    print(f"Found {len(all_trajectories)} trajectories")

    if sample_ratio < 1.:
        all_trajectories = sample_subset(all_trajectories, sample_ratio, seed=args.seed)
        print(f"Sampled {len(all_trajectories)} trajectories (ratio={sample_ratio})")
    temp_dir = make_temp_dir(output_dir, "region_detection")

    process_args = []
    for idx, traj in enumerate(all_trajectories):
        worker_id = idx
        process_args.append((traj, template, max_his_image_num, window_size,
                             data_augmentation, temp_dir, worker_id, filter_regions,
                             args.data_format, getattr(args, "image_extension", "auto")))

    print(f"Processing with {num_workers} workers...")
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_trajectory_region, process_args, chunksize=10),
            total=len(process_args),
            desc="Processing trajectories",
            unit="traj",
        ))

    print("Merging output files...")
    for split in SPLITS:
        merged_tmp = os.path.join(temp_dir, f".{split}_merged.jsonl")
        expected_count = sum(count for result_split, count in results if result_split == split)
        count = merge_worker_files(temp_dir, split, len(process_args), merged_tmp, expected_count)
        if count == 0:
            print(f"  {split}: no samples; skipped output")
            continue
        output_file = build_output_path(output_dir, TASK_NAME, split, count, timestamp)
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
    filter_regions = args.filter_regions

    print("=== DEBUG MODE: Region Detection ===")
    print(f"Trajectory: {traj_dir}")
    print(f"Template: {template}")
    print(f"Max history images: {max_his_image_num}")
    print(f"Window size: {window_size}")
    print(f"Data augmentation: {data_augmentation}")
    print(f"Filter unknown/compound regions: {filter_regions}")
    print()

    os.makedirs(output_dir, exist_ok=True)
    temp_dir = make_temp_dir(output_dir, "region_detection_debug")

    args_tuple = (traj_dir, template, max_his_image_num, window_size,
                  data_augmentation, temp_dir, 0, filter_regions, args.data_format,
                  getattr(args, "image_extension", "auto"))

    print("Processing trajectory...")
    split, count = process_single_trajectory_region(args_tuple)

    print("\nResults:")
    print(f"  Split: {split}")
    print(f"  Samples generated: {count}")

    temp_file = os.path.join(temp_dir, f"{split}_0.jsonl")
    if os.path.exists(temp_file):
        output_file = os.path.join(output_dir, f"debug_{template}_region_{split}.jsonl")

        with open(temp_file, "r", encoding="utf-8") as inf:
            lines = [line for line in inf if line.strip()]

        if lines:
            with open(output_file, "w", encoding="utf-8") as outf:
                outf.writelines(lines)

            print(f"  Output: {output_file}")
            print("\nFirst sample preview:")
            first_sample = json.loads(lines[0])
            print(f"  - Images count: {len(first_sample.get('image', first_sample.get('images', [])))}")
            if template == "internvl":
                prompt_message = next(item for item in first_sample["conversations"] if item["from"] == "human")
                answer_message = next(item for item in first_sample["conversations"] if item["from"] == "gpt")
                print(f"  - Prompt:\n{prompt_message['value']}")
                print(f"  - Answer: {answer_message['value']}")
            else:
                prompt_message = next(item for item in first_sample["messages"] if item["role"] == "user")
                answer_message = next(item for item in first_sample["messages"] if item["role"] == "assistant")
                print(f"  - Prompt:\n{prompt_message['content']}")
                print(f"  - Answer: {answer_message['content']}")

        os.remove(temp_file)

    cleanup_temp_dir(temp_dir)
    print("\nDebug complete!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate region-name QA JSONL from LH-VLN trials or VLN-CE "
            "episode steps (default benchmark: lhvln)."
        )
    )
    parser.add_argument("--config", default=None,
                        help="Optional YAML file; explicit CLI values take precedence.")
    parser.add_argument("--data_format", choices=("lhvln", "vlnce", "ovon"), default=None,
                        help="Input benchmark (default: lhvln).")
    parser.add_argument("--template", default="internvl", choices=["internvl", "qwen"],
                        help="Output conversation schema (default: internvl).")
    parser.add_argument("--base_dir", default=None,
                        help="LH-VLN trajectory root or VLN-CE split/scene/episode root.")
    parser.add_argument("--image_extension", choices=("auto", "png", "jpg", "jpeg"), default="auto",
                        help="Known trajectory image extension; auto detects existing files.")
    parser.add_argument("--max_his_image_num", type=int, default=10,
                        help="Maximum historical frames per sample (default: 10).")
    parser.add_argument("--window_size", type=int, default=5,
                        help="Maximum actions per sliding window (default: 5).")
    parser.add_argument("--data_augmentation", action="store_true",
                        help="Generate one sample for each starting offset (default: disabled).")
    parser.add_argument("--sample_ratio", type=float, default=1.0,
                        help="Fraction of trajectories to process, in (0, 1] (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for trajectory sampling (default: 42).")
    parser.add_argument("--output_dir", default=None,
                        help="Destination for generated JSONL files.")
    parser.add_argument("--num_workers", type=int, default=12,
                        help="Number of worker processes (default: 12).")
    parser.add_argument("--debug_traj", default=None,
                        help="Process one LH-VLN trial or VLN-CE episode directory.")
    parser.add_argument("--no_filter_regions", dest="filter_regions", action="store_false", default=True,
                        help="Keep unknown and compound region labels (default: filter them).")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.data_format = resolve_data_format(args.data_format, args.config, default="lhvln")
    base_default = (
        "outputs/r2r_trajectories/train"
        if args.data_format in ("vlnce", "ovon")
        else "outputs/trajectories"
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
    return args


if __name__ == "__main__":
    args = parse_args()

    if args.debug_traj:
        debug_single_trajectory(args)
    else:
        generate_region_dataset(args)
