# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate subtask target-object judgement QA JSONL data.

For each subtask the model is shown the subtask text plus the agent's recent
observations and must name the target object and say whether it is visible.
Positives are the stop step (plus adjacent steps); negatives are earlier,
not-yet-finished steps of the same trajectory.
"""

import os
import sys
import json
import random
import argparse
from math import ceil
from tqdm import tqdm
from multiprocessing import Pool
from typing import List, Tuple, Dict, Optional

# Allow running both as a module and as a plain script from ``vln_data_gen``.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navinone.data_generation.utils import (
    AGENTIC_SYSTEM_PROMPT,
    DEFAULT_JSONL_OUTPUT_DIR,
    SPLITS,
    build_output_path,
    cleanup_temp_dir,
    current_timestamp,
    make_qa_entry,
    make_temp_dir,
    merge_worker_files,
    parse_scene_id,
    scene_id_to_split,
    split_from_path,
    subtask_text,
    resolve_data_format,
    resolve_config_value,
    resolve_step_image_path,
    validate_data_format,
    validate_generation_args,
)

TASK_NAME = "agentic_subtask_judge_qa"


PROMPT_TEMPLATE = (
    "You are given a navigation subtask and the agent's recent observations.\n"
    "Subtask: {subtask_text}\n"
    "The observations cover {num_steps} consecutive timesteps, ordered from earliest "
    "to latest. Each timestep has three views (front, left, right): {image_tokens}\n"
    "First, identify the target object from the subtask description. "
    "Then, determine whether the target object is visible in any of the given images. "
    'Answer with the object name and "yes" or "no".'
)

VLNCE_COMPLETION_PROMPT_TEMPLATE = (
    "You are given a single-stage navigation instruction and the agent's recent observations.\n"
    "Navigation instruction: {instruction}\n"
    "The observations cover {num_steps} consecutive timesteps, ordered from earliest "
    "to latest. Each timestep has three views (front, left, right): {image_tokens}\n"
    "Has the agent completed the navigation instruction at the latest timestep? "
    'Answer with "yes" or "no" only.'
)

STEP_IMAGE_NAMES = ("front.png", "left.png", "right.png")


def collect_task_jsons(base_dir: str, scene_dir_name: str, data_format: str) -> List[Tuple[dict, str]]:
    """Load LH-VLN task/trial pairs or VLN-CE episode metadata."""
    scene_path = os.path.join(base_dir, scene_dir_name)
    results: List[Tuple[dict, str]] = []
    if not os.path.isdir(scene_path):
        return results
    for task_name in sorted(os.listdir(scene_path)):
        task_path = os.path.join(scene_path, task_name)
        if data_format in ("vlnce", "ovon") and task_name.startswith("episode_"):
            metadata_path = os.path.join(task_path, "trajectory.json")
            if os.path.isfile(metadata_path):
                with open(metadata_path, encoding="utf-8") as f:
                    metadata = json.load(f)
                if metadata.get("success", True):
                    # VLN-CE keeps the instruction-completion template.
                    # OVON is a single LH-VLN-style object subtask.
                    if data_format == "vlnce":
                        metadata["_vlnce"] = True
                    else:
                        metadata["_ovon"] = True
                    results.append((metadata, task_path))
            continue
        if data_format in ("vlnce", "ovon") or not os.path.isdir(task_path) or not task_name.startswith("task_"):
            continue
        found_json: Optional[str] = None
        found_trial_dir: Optional[str] = None
        for status_dir in sorted(os.listdir(task_path)):
            status_path = os.path.join(task_path, status_dir)
            if not os.path.isdir(status_path):
                continue
            for trial_name in sorted(os.listdir(status_path)):
                tj = os.path.join(status_path, trial_name, "task.json")
                if os.path.isfile(tj):
                    found_json = tj
                    found_trial_dir = os.path.join(status_path, trial_name)
                    break
            if found_json:
                break
        if found_json and found_trial_dir:
            with open(found_json, encoding="utf-8") as f:
                results.append((json.load(f), found_trial_dir))
    return results


def build_vlnce_entries(
    metadata: dict, episode_dir: str, template: str, num_history: int,
    num_negatives: int, num_positives: int, skip_edge_samples: int,
    random_negatives: bool, balance_pos_neg: bool, scene_id: int,
    rng: random.Random, *, data_format: str = "vlnce", image_extension: str = "auto",
) -> List[dict]:
    """Create stop/non-stop judgement samples for a VLN-CE episode.

    VLN-CE has no LH-VLN object/subtask annotations.  Its only unambiguous
    completion signal is the generated ``*_stop`` action, so the target is the
    episode instruction and the label means whether the episode is complete.
    """
    sorted_dirs = list_trial_step_dirs(episode_dir)
    if not sorted_dirs:
        return []
    stop_indices = [i for i, path in enumerate(sorted_dirs)
                    if os.path.basename(path).split("_", 1)[1].startswith("stop")]
    if not stop_indices:
        return []
    stop_idx = stop_indices[-1]
    pos_indices = [stop_idx]
    candidates = list(range(max(0, stop_idx - skip_edge_samples)))
    if random_negatives:
        neg_indices = sorted(rng.sample(candidates, min(num_negatives, len(candidates))))
    else:
        neg_indices = candidates[-num_negatives:] if num_negatives > 0 else []
    instruction = metadata.get("instruction", "Navigate to the goal")
    entries: List[dict] = []
    for end_idx, label in [(i, True) for i in pos_indices] + [(i, False) for i in neg_indices]:
        hist = get_history_dirs(sorted_dirs, sorted_dirs[end_idx], num_history)
        prompt = VLNCE_COMPLETION_PROMPT_TEMPLATE.format(
            instruction=instruction,
            num_steps=len(hist),
            image_tokens="<image>" * (len(hist) * len(STEP_IMAGE_NAMES)),
        )
        entries.append(make_qa_entry(
            template, prompt, "yes" if label else "no",
            images=get_history_images(hist, image_extension),
            extra={
                "scene_id": scene_id,
                "label": label,
                "data_format": data_format,
            },
            system_prompt=AGENTIC_SYSTEM_PROMPT,
        ))
    if balance_pos_neg:
        positives = [e for e in entries if e["label"]]
        negatives = [e for e in entries if not e["label"]]
        target = max(len(positives), len(negatives))
        entries = oversample(positives, target) + oversample(negatives, target)
    return entries


def build_ovon_entries(
    metadata: dict, episode_dir: str, template: str, num_history: int,
    num_negatives: int, num_positives: int, skip_edge_samples: int,
    random_negatives: bool, balance_pos_neg: bool, scene_id: int,
    rng: random.Random, *, image_extension: str = "auto",
) -> List[dict]:
    """Create LH-VLN object-visible judge samples for a single OVON episode.

    OVON has one object-goal instruction and one final ``*_stop`` (no
    ``_stop_for_{object}`` dirs). Reuse the LH-VLN prompt, ``{object}, yes/no``
    answers, and ``select_end_indices`` window; do not use the VLN-CE
    instruction-completion template.
    """
    sorted_dirs = list_trial_step_dirs(episode_dir)
    if not sorted_dirs:
        return []
    stop_indices = [
        i for i, path in enumerate(sorted_dirs)
        if os.path.basename(path).split("_", 1)[1].startswith("stop")
    ]
    if not stop_indices:
        return []
    instruction = (metadata.get("instruction") or "").strip()
    target_name = (metadata.get("object_category") or "").strip()
    if not instruction or not target_name:
        return []

    pos_indices, neg_indices = select_end_indices(
        stop_indices[-1], 0, num_positives, num_negatives,
        skip_edge_samples, random_negatives, rng,
    )

    def make_entry(end_idx: int, label: bool) -> dict:
        hist = get_history_dirs(sorted_dirs, sorted_dirs[end_idx], num_history)
        return build_entry(
            template, build_prompt(instruction, len(hist)),
            get_history_images(hist, image_extension), target_name, label,
            scene_id, 0,
        )

    pos_entries = [make_entry(idx, True) for idx in pos_indices]
    neg_entries = [make_entry(idx, False) for idx in neg_indices]
    if balance_pos_neg and pos_entries and neg_entries:
        target = max(len(pos_entries), len(neg_entries))
        pos_entries = oversample(pos_entries, target)
        neg_entries = oversample(neg_entries, target)
    return pos_entries + neg_entries


def find_subtask_last_step_dir(
    trial_dir: str, object_name: str, occurrence: int
) -> Optional[str]:
    """Return the occurrence-th completion stop directory for object_name.

    Scans trial_dir for directories named '{step}_stop_for_{object_name}',
    ignores the initial-state step (-1), sorts by step number, and returns
    the occurrence-th result. This is robust to gt_step being the
    achievement step rather than the actual stop step.
    """
    suffix = f"_for_{object_name}"
    stops: List[Tuple[int, str]] = []
    for entry in os.listdir(trial_dir):
        if not entry.endswith(suffix):
            continue
        # prefix: '{step}_stop', '{step}_move_forward', etc.
        prefix = entry[: -len(suffix)]
        if not prefix.endswith("_stop"):
            continue
        step_str = prefix[: -len("_stop")]
        step_num = int(step_str)
        if step_num < 0:  # skip initial-state entry
            continue
        path = os.path.join(trial_dir, entry)
        if os.path.isdir(path):
            stops.append((step_num, path))
    stops.sort()
    return stops[occurrence][1] if occurrence < len(stops) else None


def get_step_images(step_dir: str, image_extension: str = "auto") -> List[str]:
    return [resolve_step_image_path(step_dir, name.rsplit(".", 1)[0], image_extension)
            for name in STEP_IMAGE_NAMES]


def list_trial_step_dirs(trial_dir: str) -> List[str]:
    """All action step dirs (step >= 0) in trial_dir, sorted by step number."""
    steps: List[Tuple[int, str]] = []
    for entry in os.scandir(trial_dir):
        path = entry.path
        if not entry.is_dir():
            continue
        step_num = int(entry.name.split("_", 1)[0])  # name: '{step}_{action}_for_{object}'
        if step_num >= 0:
            steps.append((step_num, path))
    steps.sort()
    return [p for _, p in steps]


def get_history_dirs(
    sorted_dirs: List[str], stop_dir: str, num_history: int
) -> List[str]:
    """Up to num_history timestep dirs ending at stop_dir, chronological order."""
    idx = sorted_dirs.index(stop_dir)
    return sorted_dirs[max(0, idx - num_history + 1): idx + 1]


def get_history_images(history_dirs: List[str], image_extension: str = "auto") -> List[str]:
    images: List[str] = []
    for step_dir in history_dirs:
        images.extend(get_step_images(step_dir, image_extension))
    return images


def build_prompt(subtask_text: str, num_steps: int) -> str:
    return PROMPT_TEMPLATE.format(
        subtask_text=subtask_text,
        num_steps=num_steps,
        image_tokens="<image>" * (num_steps * len(STEP_IMAGE_NAMES)),
    )


def build_entry(
    template: str,
    prompt: str,
    images: List[str],
    target_object: str,
    label: bool,
    scene_id: int,
    subtask_id: int,
) -> dict:
    answer = f"{target_object}, {'yes' if label else 'no'}"
    return make_qa_entry(
        template, prompt, answer,
        images=images,
        extra={
            "scene_id": scene_id,
            "label": label,
            "target_object": target_object,
            "subtask_id": subtask_id,
        },
        system_prompt=AGENTIC_SYSTEM_PROMPT,
    )


def select_end_indices(
    stop_idx: int,
    lower_bound: int,
    num_positives: int,
    num_negatives: int,
    skip_edge_samples: int,
    random_negatives: bool,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Pick the end-step indices for positive and negative samples.

    Positives are the stop step plus up to ``num_positives - 1`` adjacent
    preceding steps (clamped to ``lower_bound`` so they never bleed into an
    earlier subtask). Negatives are drawn from the steps strictly before the
    positive block (where the subtask is not yet finished): either the
    ``num_negatives`` steps closest to the positives, or a random subset.

    ``skip_edge_samples`` carves out a gap of unreliable steps straddling the
    positive/negative boundary: the ``skip_edge_samples`` steps closest to the
    boundary are dropped from both classes, split as evenly as possible
    (the negative side keeps the extra step for odd values). For example,
    with negatives [n1..n11] then positives [p12, p13, p14] and
    ``skip_edge_samples=2``, both n11 and p12 are removed.
    """
    pos_skip = skip_edge_samples // 2
    neg_skip = skip_edge_samples - pos_skip

    pos_start = max(lower_bound, stop_idx - num_positives + 1)
    # Drop positives closest to the negative boundary.
    pos_indices = list(range(pos_start + pos_skip, stop_idx + 1))

    # Negatives live strictly before pos_start, excluding the neg_skip steps
    # closest to the boundary (the edge band).
    candidates = list(range(0, max(0, pos_start - neg_skip)))
    if num_negatives <= 0 or not candidates:
        neg_indices: List[int] = []
    elif random_negatives:
        neg_indices = sorted(rng.sample(candidates, min(num_negatives, len(candidates))))
    else:  # the steps temporally closest to the positive block
        neg_indices = candidates[-num_negatives:]
    return pos_indices, neg_indices


def oversample(entries: list, target: int) -> list:
    """Cycle through ``entries`` (preserving order) until it reaches ``target``."""
    if not entries:
        return entries
    out = list(entries)
    i = 0
    while len(out) < target:
        out.append(entries[i % len(entries)])
        i += 1
    return out


def process_single_scene(args_tuple: Tuple, task_data=None, split_override=None) -> Dict[str, int]:
    (
        scene_dir_name, base_dir, template,
        num_negatives, num_positives, num_history,
        skip_edge_samples, random_negatives, balance_pos_neg,
        sample_ratio, worker_id, temp_dir, seed,
        data_format, *image_options,
    ) = args_tuple
    image_extension = image_options[0] if image_options else "auto"

    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    scene_id = parse_scene_id(scene_dir_name)
    cur_split = split_from_path(base_dir, scene_dir_name)
    if split_override is not None:
        if split_override not in SPLITS:
            raise ValueError(f"Invalid split override: {split_override}")
        cur_split = split_override

    if task_data is None:
        task_data = collect_task_jsons(base_dir, scene_dir_name, data_format)

    rng = random.Random(seed + scene_id)

    if sample_ratio < 1.0:
        k = max(1, ceil(len(task_data) * sample_ratio))
        task_data = rng.sample(task_data, min(k, len(task_data)))

    entries_by_split: Dict[str, list] = {"train": [], "val": [], "test": []}

    # VLN-CE episodes use instruction-level stop labels rather than object
    # subtask markers.  Handle them separately and leave LH-VLN processing
    # below unchanged.
    vlnce_data = [(meta, path) for meta, path in task_data if meta.get("_vlnce")]
    if vlnce_data:
        for metadata, episode_dir in vlnce_data:
            entries_by_split[cur_split].extend(build_vlnce_entries(
                metadata, episode_dir, template, num_history,
                num_negatives, num_positives, skip_edge_samples,
                random_negatives, balance_pos_neg, scene_id, rng,
                data_format=data_format, image_extension=image_extension,
            ))
        task_data = [(meta, path) for meta, path in task_data if not meta.get("_vlnce")]

    # OVON is one object-goal subtask: LH-VLN object-visible prompt, one stop.
    ovon_data = [(meta, path) for meta, path in task_data if meta.get("_ovon")]
    if ovon_data:
        for metadata, episode_dir in ovon_data:
            entries_by_split[cur_split].extend(build_ovon_entries(
                metadata, episode_dir, template, num_history,
                num_negatives, num_positives, skip_edge_samples,
                random_negatives, balance_pos_neg, scene_id, rng,
                image_extension=image_extension,
            ))
        task_data = [(meta, path) for meta, path in task_data if not meta.get("_ovon")]

    # Pass 1: resolve every subtask's stop step within its own trajectory.
    task_records = []
    for task_json, trial_dir in task_data:
        subtasks = task_json["Subtask instruction"]
        objects = task_json["Object"]
        assert subtasks, f"'Subtask instruction' is empty in {trial_dir}"
        assert objects, f"'Object' is empty in {trial_dir}"
        assert len(subtasks) == len(objects), (
            f"'Subtask instruction' and 'Object' length mismatch in {trial_dir}"
        )

        sorted_dirs = list_trial_step_dirs(trial_dir)
        stop_idx_list: List[int] = []
        occurrence_count: Dict[str, int] = {}
        for obj in objects:
            occ = occurrence_count.get(obj, 0)
            step_dir = find_subtask_last_step_dir(trial_dir, obj, occ)
            occurrence_count[obj] = occ + 1
            assert step_dir is not None, (
                f"No stop dir found for object {obj!r} (occurrence {occ}) in {trial_dir}"
            )
            stop_idx_list.append(sorted_dirs.index(step_dir))

        task_records.append({
            "subtasks": subtasks,
            "objects": objects,
            "sorted_dirs": sorted_dirs,
            "stop_idx_list": stop_idx_list,
        })

    # Pass 2: each subtask yields positives (the stop step plus adjacent steps)
    # and negatives (earlier, not-yet-finished steps in the same trajectory).
    for record in task_records:
        subtasks = record["subtasks"]
        objects = record["objects"]
        sorted_dirs = record["sorted_dirs"]
        stop_idx_list = record["stop_idx_list"]

        for i, (subtask, target_name) in enumerate(zip(subtasks, objects)):
            text = subtask_text(subtask)
            assert text and target_name, f"Empty subtask text or target object at index {i}"
            stop_idx = stop_idx_list[i]

            # Positives must not reach back into an earlier subtask's steps.
            lower_bound = 0
            for j, s in enumerate(stop_idx_list):
                if j != i and s < stop_idx:
                    lower_bound = max(lower_bound, s + 1)

            pos_indices, neg_indices = select_end_indices(
                stop_idx, lower_bound, num_positives, num_negatives,
                skip_edge_samples, random_negatives, rng,
            )

            def make_entry(end_idx: int, label: bool) -> dict:
                hist = get_history_dirs(sorted_dirs, sorted_dirs[end_idx], num_history)
                return build_entry(
                    template, build_prompt(text, len(hist)),
                    get_history_images(hist, image_extension), target_name, label,
                    scene_id, i,
                )

            pos_entries = [make_entry(idx, True) for idx in pos_indices]
            neg_entries = [make_entry(idx, False) for idx in neg_indices]

            if balance_pos_neg and pos_entries and neg_entries:
                target = max(len(pos_entries), len(neg_entries))
                pos_entries = oversample(pos_entries, target)
                neg_entries = oversample(neg_entries, target)

            entries_by_split[cur_split].extend(pos_entries)
            entries_by_split[cur_split].extend(neg_entries)

    for split_name, entries in entries_by_split.items():
        if not entries:
            continue
        temp_file = os.path.join(temp_dir, f"{split_name}_{worker_id}.jsonl")
        with open(temp_file, "a", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        split_counts[split_name] += len(entries)

    return split_counts


def generate_dataset(args) -> None:
    base_dir = os.path.abspath(args.base_dir)
    validate_data_format(base_dir, args.data_format)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    timestamp = current_timestamp()

    temp_dir = make_temp_dir(output_dir, "subtask_judge")

    if args.debug_scene:
        scene_dirs = [args.debug_scene]
    else:
        scene_dirs = sorted([
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
            and not d.startswith(".")
            and (
                d[:5].isdigit()
                or any(name.startswith(("episode_", "task_"))
                       for name in os.listdir(os.path.join(base_dir, d)))
            )
        ])

    print(f"Found {len(scene_dirs)} scenes in {base_dir}")

    process_args = [
        (
            scene_dir, base_dir, args.template,
            args.num_negatives, args.num_positives, args.num_history,
            args.skip_edge_samples, args.random_negatives, args.balance_pos_neg,
            args.sample_ratio, idx, temp_dir, args.seed,
            args.data_format, getattr(args, "image_extension", "auto"),
        )
        for idx, scene_dir in enumerate(scene_dirs)
    ]

    with Pool(args.num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_scene, process_args, chunksize=1),
            total=len(process_args),
            desc="Processing scenes",
            unit="scene",
        ))

    tags = [
        f"neg{args.num_negatives}",
        f"pos{args.num_positives}",
        f"skip{args.skip_edge_samples}",
        "nobalance" if not args.balance_pos_neg else "",
    ]

    for split in SPLITS:
        merged_tmp = os.path.join(temp_dir, f".{split}_merged.jsonl")
        expected_count = sum(counts[split] for counts in results)
        count = merge_worker_files(temp_dir, split, len(process_args), merged_tmp, expected_count)
        if count == 0:
            print(f"[{split:5s}] no samples; skipped output")
            continue
        output_file = build_output_path(
            output_dir, TASK_NAME, split, count, timestamp, tags=tags
        )
        os.replace(merged_tmp, output_file)
        print(f"[{split:5s}] {count:6d} entries → {output_file}")

    cleanup_temp_dir(temp_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate completion-judgement QA JSONL for LH-VLN subtasks or "
            "VLN-CE episode stop states (default benchmark: lhvln)."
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
    parser.add_argument("--num_negatives", type=int, default=10,
                        help="Negative entries per subtask or before the VLN-CE final stop (default: 10).")
    parser.add_argument("--num_positives", type=int, default=None,
                        help="Positive entries per completion window (default: 3; VLN-CE keeps one final-stop sample).")
    parser.add_argument("--skip_edge_samples", type=int, default=2,
                        help="LH-VLN boundary steps omitted from both classes (default: 2); ignored for VLN-CE.")
    parser.add_argument("--random_negatives", action="store_true",
                        help="Randomize negative-step selection; default selects temporal hard negatives.")
    parser.add_argument("--no_balance_pos_neg", dest="balance_pos_neg", action="store_false", default=True,
                        help="Disable 1:1 minority oversampling (default: balancing enabled).")
    parser.add_argument("--num_history", type=int, default=5,
                        help="Recent timesteps retained per sample, three views each (default: 5).")
    parser.add_argument("--output_dir", default=None,
                        help="Destination for generated JSONL files.")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="Number of worker processes (default: 16).")
    parser.add_argument("--sample_ratio", type=float, default=1.0,
                        help="Fraction of tasks per scene, in (0, 1] (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling (default: 42).")
    parser.add_argument("--debug_scene", default=None,
                        help="Process one scene directory instead of the complete root.")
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
    if args.num_positives is None:
        args.num_positives = 1 if args.data_format == "vlnce" else 3
    if args.data_format == "vlnce" and args.num_positives != 1:
        parser.error("--num_positives must be 1 for --data_format=vlnce")
    try:
        validate_generation_args(
            data_format=args.data_format,
            sample_ratio=args.sample_ratio,
            num_workers=args.num_workers,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.num_negatives < 0 or args.num_positives < 1 or args.num_history < 1:
        parser.error("num_negatives must be >= 0, num_positives and num_history must be >= 1")
    if args.skip_edge_samples < 0:
        parser.error("skip_edge_samples must be non-negative")
    return args


def main(argv=None) -> None:
    generate_dataset(parse_args(argv))


if __name__ == "__main__":
    main()
