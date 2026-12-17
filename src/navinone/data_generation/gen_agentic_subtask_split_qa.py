# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate subtask-split (planning) JSONL training data for Agentic_NavModel.

Each episode's long-horizon task instruction becomes the prompt; the answer is
the comma-separated list of its subgoal texts. Text-only QA (no images).
"""

import os
import sys
import gzip
import json
import argparse
from multiprocessing import Pool
from typing import List, Tuple
from tqdm import tqdm

# Allow running both as a module and as a plain script from ``vln_data_gen``.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navinone.data_generation.utils import (
    AGENTIC_SYSTEM_PROMPT,
    DEFAULT_JSONL_OUTPUT_DIR,
    SPLITS,
    build_output_path,
    current_timestamp,
    make_qa_entry,
    parse_scene_id,
    scene_id_to_split,
    split_from_path,
    subtask_text,
    write_entries,
    resolve_data_format,
    resolve_config_value,
    validate_data_format,
    validate_generation_args,
)

TASK_NAME = "agentic_subtask_split_qa"


def clean_atomic_subtask_text(item: str) -> str:
    """Trim separator punctuation/whitespace from one atomic subtask.

    Internal spaces are part of the natural-language instruction and must be
    preserved; only leading/trailing whitespace and periods are removed before
    the subtasks are joined with the generator's comma separator.
    """
    return str(subtask_text(item)).strip(" .")


# Training-time planning prompt. Keep it in sync with
# Agentic_NavModel.prepare_planing_prompt() in the inference repository.
PLAN_PROMPT_TEMPLATE = """You are an autonomous navigation planner. Given a long-horizon task, decompose it into a sequence of navigation subgoals.

Rules:
- Produce one subgoal per distinct (location, object) pair — i.e. one subgoal per single object to find or manipulate at a single location.
- Write each subgoal as a complete, natural navigation instruction that clearly states where to go and what to do.
- A task like "take X from A to B" must be split into two subgoals: one for picking up X at A, one for placing X at B.
- If the task names two or more objects at the same location in one sentence (e.g. "go to the living room to find the desk and clock"), split it into one subgoal per object, each restating the full location.
- If the same object name appears at different locations, keep each occurrence as its own subgoal tied to its own location — never merge subgoals across different locations.
- Example — "Bring the lamp from the office to the shelf in the hallway, then fetch the vase from the shelf." → "Navigate to the office and pick up the lamp, go to the hallway and place the lamp on the shelf, look for the vase on the shelf in the hallway."
- Output all subgoals on a single line, separated by commas, with no additional explanation.

Task: [global_instruction]"""

VLNCE_PLAN_PROMPT_TEMPLATE = """You are an autonomous navigation planner. The following task is single-stage and must not be decomposed.
Return the task as exactly one complete navigation subgoal, with no explanation and no additional subgoals.

Task: [global_instruction]"""


def build_plan_prompt(task_instruction: str) -> str:
    return PLAN_PROMPT_TEMPLATE.replace("[global_instruction]", task_instruction)


def build_vlnce_plan_prompt(task_instruction: str) -> str:
    return VLNCE_PLAN_PROMPT_TEMPLATE.replace("[global_instruction]", task_instruction)


def process_gz_file(args_tuple: Tuple) -> List[Tuple[str, str]]:
    """Load one gz file, return list of (split, serialised_entry) tuples."""
    gz_path, template = args_tuple

    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)

    results: List[Tuple[str, str]] = []
    for episode in data.values():
        lh_task = episode["lh_task"]
        fixed_task_instruction = lh_task["Fixed task instruction"]
        subtasks_raw = lh_task["Subtask instruction"]
        scene = lh_task["Scene"]
        assert fixed_task_instruction, f"'Fixed task instruction' is empty in {gz_path}"
        assert subtasks_raw, f"'Subtask instruction' is empty in {gz_path}"
        assert scene, f"'Scene' is empty in {gz_path}"

        scene_id = parse_scene_id(scene)
        split = scene_id_to_split(scene_id)

        q = build_plan_prompt(fixed_task_instruction)
        subtask_texts = [clean_atomic_subtask_text(st) for st in subtasks_raw]
        assert all(subtask_texts), f"Empty subtask instruction for scene {scene} in {gz_path}"
        a = ", ".join(subtask_texts)

        entry = make_qa_entry(
            template, q, a,
            extra={"scene_id": scene_id},
            system_prompt=AGENTIC_SYSTEM_PROMPT,
        )
        results.append((split, json.dumps(entry, ensure_ascii=False)))

    return results


def generate_vlnce_dataset(args: argparse.Namespace) -> None:
    """Generate a one-subgoal planning sample per successful VLN-CE episode."""
    base_dir = os.path.abspath(args.base_dir)
    validate_data_format(base_dir, "vlnce")
    split_data: dict[str, list] = {"train": [], "val": [], "test": []}
    for scene_name in sorted(os.listdir(base_dir)):
        scene_path = os.path.join(base_dir, scene_name)
        if not os.path.isdir(scene_path):
            continue
        split = split_from_path(base_dir, scene_name)
        for episode_name in sorted(os.listdir(scene_path)):
            episode_dir = os.path.join(scene_path, episode_name)
            metadata_path = os.path.join(episode_dir, "trajectory.json")
            if not episode_name.startswith("episode_") or not os.path.isfile(metadata_path):
                continue
            with open(metadata_path, encoding="utf-8") as handle:
                metadata = json.load(handle)
            if not metadata.get("success", True) or not metadata.get("instruction"):
                continue
            instruction = str(metadata["instruction"])
            entry = make_qa_entry(
                args.template, build_vlnce_plan_prompt(instruction), instruction,
                extra={"scene_id": scene_name, "data_format": "vlnce"},
                system_prompt=AGENTIC_SYSTEM_PROMPT,
            )
            split_data[split].append(json.dumps(entry, ensure_ascii=False))

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = current_timestamp()
    for split in SPLITS:
        entries = split_data[split]
        out_file = build_output_path(args.output_dir, TASK_NAME, split, len(entries), timestamp)
        count = write_entries(out_file, entries)
        if count:
            print(f"  {split}: {count} samples -> {out_file}")
        else:
            print(f"  {split}: no samples; skipped output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate text-only subtask planning JSONL for LH-VLN or VLN-CE "
            "(default benchmark: lhvln)."
        )
    )
    parser.add_argument(
        "--template", type=str, default="internvl", choices=["internvl", "qwen"],
        help="Output conversation schema (default: internvl)."
    )
    parser.add_argument("--config", default=None,
                        help="Optional YAML file; explicit CLI values take precedence.")
    parser.add_argument("--data_format", choices=("lhvln", "vlnce"), default=None,
                        help="Input benchmark (default: lhvln).")
    parser.add_argument(
        "--gz_dir", default=None,
        help="LH-VLN directory containing batch_*.json.gz files (ignored for VLN-CE)."
    )
    parser.add_argument("--base_dir", default=None,
                        help="VLN-CE split/scene/episode root (used only for --data_format=vlnce).")
    parser.add_argument(
        "--output_dir", default=None,
        help="Destination for generated JSONL files."
    )
    parser.add_argument(
        "--num_workers", type=int, default=16,
        help="Number of parallel workers for LH-VLN gzip loading (default: 16)."
    )
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.data_format = resolve_data_format(args.data_format, args.config, default="lhvln")
    args.gz_dir = resolve_config_value(args.gz_dir, args.config, "episode_task_dir", "data/fixed_lhvln_episode_task")
    base_default = (
        "outputs/r2r_trajectories/train"
        if args.data_format == "vlnce"
        else "outputs/trajectories"
    )
    args.base_dir = resolve_config_value(args.base_dir, args.config, "base_dir", base_default)
    args.output_dir = resolve_config_value(args.output_dir, args.config, "output_dir", DEFAULT_JSONL_OUTPUT_DIR)
    try:
        validate_generation_args(data_format=args.data_format, num_workers=args.num_workers)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)

    if args.data_format == "vlnce":
        generate_vlnce_dataset(args)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = current_timestamp()

    if not os.path.isdir(args.gz_dir):
        raise FileNotFoundError(f"LH-VLN episode-task directory not found: {args.gz_dir}")
    gz_files = sorted(f for f in os.listdir(args.gz_dir) if f.endswith(".json.gz"))
    if not gz_files:
        raise ValueError(f"No .json.gz files found in {args.gz_dir}")

    print(f"Found {len(gz_files)} gz file(s): {gz_files}")

    process_args = [
        (os.path.join(args.gz_dir, f), args.template)
        for f in gz_files
    ]

    split_data: dict[str, list] = {"train": [], "val": [], "test": []}

    with Pool(args.num_workers) as pool:
        file_results = list(tqdm(
            pool.imap(process_gz_file, process_args),
            total=len(process_args),
            desc="Processing gz files",
            unit="file",
        ))

    for file_result in file_results:
        for split, entry in file_result:
            split_data[split].append(entry)

    print("Writing output files...")
    for split in SPLITS:
        entries = split_data[split]
        out_file = build_output_path(args.output_dir, TASK_NAME, split, len(entries), timestamp)
        count = write_entries(out_file, entries)
        if count:
            print(f"  {split}: {count} samples -> {out_file}")
        else:
            print(f"  {split}: no samples; skipped output")

    print("Done!")


if __name__ == "__main__":
    main()
