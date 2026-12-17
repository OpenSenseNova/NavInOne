# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate same-region judgement QA JSONL data.

Given two groups of panoramic images sampled from an indoor scene, the model
must answer whether both groups come from the same semantic region. Positive
pairs are drawn within a region; negatives pair distinct regions of the same
category.
"""

import os
import re
import sys
import json
import random
import argparse
from math import ceil
from pathlib import Path
from tqdm import tqdm
from itertools import combinations
from multiprocessing import Pool
from typing import List, Tuple, Dict, Union, Iterable, Set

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
    sample_evenly,
    split_from_path,
    resolve_data_format,
    resolve_config_value,
    validate_data_format,
    validate_generation_args,
)

TASK_NAME = "agentic_same_region_judge_qa"


def collect_scene_names_from_trajectory_dirs(
    trajectory_dirs: Iterable[str],
    data_format: str = "vlnce",
) -> Set[str]:
    """Return scene names represented by the selected benchmark's data.

    A generated VLN-CE trajectory tree is laid out as either
    ``<split>/<scene>/episode_*/trajectory.json`` or
    ``<scene>/episode_*/trajectory.json`` when ``<split>`` is already the
    selected root.  LH-VLN stores successful trajectories below
    ``<scene>/*/success/*/task.json``.  Looking for the metadata file instead
    of merely listing directories avoids admitting incomplete scene dirs.  A
    VLN-CE dataset root with a ``train`` child is narrowed to that child.
    """
    if data_format not in {"lhvln", "vlnce", "ovon"}:
        raise ValueError(f"Unsupported data format: {data_format!r}")
    scene_names: Set[str] = set()
    for trajectory_dir in trajectory_dirs:
        root = Path(trajectory_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Trajectory directory not found: {root}")
        if data_format in {"vlnce", "ovon"}:
            # If a dataset root is supplied instead of its split directory,
            # keep the whitelist train-only by preferring its ``train`` child.
            scan_root = root
            train_root = root / "train"
            if root.name.lower() not in {"train", "training"} and train_root.is_dir():
                scan_root = train_root
            for metadata_path in scan_root.glob("*/episode_*/trajectory.json"):
                episode_dir = metadata_path.parent
                if episode_dir.name.startswith("episode_") and episode_dir.parent.is_dir():
                    scene_names.add(episode_dir.parent.name)
        else:
            for scene_dir in root.iterdir():
                if not scene_dir.is_dir():
                    continue
                if any(scene_dir.glob("*/success/*/task.json")):
                    scene_names.add(scene_dir.name)
    return scene_names


def load_scene_filter_file(filter_file: str) -> Set[str]:
    """Load one scene name per line from an explicit whitelist file."""
    path = Path(filter_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Scene filter file not found: {path}")
    scene_names: Set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            name = line.split("#", 1)[0].strip()
            if name:
                scene_names.add(name)
    return scene_names


def resolve_scene_filter(args, data_format: str) -> Union[Set[str], None]:
    """Resolve the scene whitelist used before panorama processing.

    An explicit scene file is intersected with the union of trajectory roots.
    When no explicit source is supplied, the selected benchmark automatically
    uses its ``--base_dir``; this prevents
    panorama scenes without matching training trajectories from leaking into
    the JSONL run.
    """
    filters: List[Set[str]] = []
    filter_file = getattr(args, "scene_filter_file", None)
    if filter_file:
        filters.append(load_scene_filter_file(filter_file))

    base_dir = getattr(args, "base_dir", None)
    if base_dir:
        trajectory_dirs = [base_dir] + list(getattr(args, "additional_base_dir", []) or [])
        scene_names = collect_scene_names_from_trajectory_dirs(
            trajectory_dirs, data_format=data_format
        )
        if not scene_names:
            raise ValueError(
                f"No {data_format} training trajectories found under {trajectory_dirs}"
            )
        filters.append(scene_names)

    if not filters:
        return None
    allowed = set(filters[0])
    for scene_names in filters[1:]:
        allowed.intersection_update(scene_names)
    return allowed


def get_region_category(region_name: str) -> str:
    """Extract the category from a region directory name, case-insensitively.

    Strips leading/trailing numeric indices (e.g. 'bedroom_0' -> 'bedroom',
    '0_bedroom' -> 'bedroom', 'bedroom' -> 'bedroom').
    """
    name = re.sub(r'_\d+$', '', region_name)
    name = re.sub(r'^\d+_', '', name)
    return name.lower()


def select_yaw_images(sample_dir: str, n: int) -> List[str]:
    all_yaws = [os.path.join(sample_dir, f"yaw_{a:03d}.png") for a in range(0, 360, 30)]
    return sample_evenly(all_yaws, n)


def build_prompt(n_per_group: int, data_format: str = "lhvln") -> str:
    tokens_a = "<image>" * n_per_group
    tokens_b = "<image>" * n_per_group
    if data_format == "vlnce":
        return (
            "You are given two groups of panoramic observations from a VLN-CE indoor environment.\n"
            f"Observation A: {tokens_a}\n"
            f"Observation B: {tokens_b}\n"
            'Were these observations captured in the same semantic region? Answer with "yes" or "no".'
        )
    return (
        "You are given two groups of panoramic images from an indoor environment.\n"
        f"Group A: {tokens_a}\n"
        f"Group B: {tokens_b}\n"
        'Are these two groups of panoramic images from the same region? Answer with "yes" or "no".'
    )


def build_entry(
    template: str,
    images_a: List[str],
    images_b: List[str],
    label: bool,
    scene_id: Union[int, str],
    region_a: str,
    region_b: str,
    data_format: str = "lhvln",
    region_id_a=None,
    region_id_b=None,
) -> dict:
    prompt = build_prompt(len(images_a), data_format=data_format)
    answer = "yes" if label else "no"
    extra = {
        "scene_id": scene_id,
        "label": label,
        "region_a": region_a,
        "region_b": region_b,
    }
    if region_id_a is not None:
        extra["region_id_a"] = region_id_a
    if region_id_b is not None:
        extra["region_id_b"] = region_id_b
    if data_format == "vlnce":
        extra["data_format"] = "vlnce"
    return make_qa_entry(
        template, prompt, answer,
        images=images_a + images_b,
        extra=extra,
        system_prompt=AGENTIC_SYSTEM_PROMPT,
    )


def process_single_scene(args_tuple: Tuple) -> Tuple[str, int]:
    (scene_dir_name, panorama_dir, template, aug_images_list,
     neg_pos_ratio, seed, worker_id, temp_dir, sample_ratio, balance_pos_neg,
     data_format, split_root) = args_tuple

    scene_id = scene_dir_name if data_format == "vlnce" else parse_scene_id(scene_dir_name)
    split = split_from_path(split_root, scene_dir_name)
    scene_path = os.path.join(panorama_dir, scene_dir_name)

    # Collect region metadata and sample directories from the panorama root.
    # VLN-CE stores the stable region id in each sample's metadata.json; use it
    # as the pairing key so two regions with the same category stay distinct.
    regions: Dict[str, dict] = {}
    for region_dir_name in sorted(os.listdir(scene_path)):
        region_path = os.path.join(scene_path, region_dir_name)
        if not os.path.isdir(region_path):
            continue
        samples = []
        region_id = None
        metadata_region_name = None
        for sample_name in sorted(os.listdir(region_path)):
            sample_path = os.path.join(region_path, sample_name)
            if not sample_name.startswith("sample_") or not os.path.isdir(sample_path):
                continue
            if not os.path.isfile(os.path.join(sample_path, "yaw_000.png")):
                continue
            samples.append(sample_path)
            metadata_path = os.path.join(sample_path, "metadata.json")
            if os.path.isfile(metadata_path) and region_id is None:
                try:
                    with open(metadata_path, "r", encoding="utf-8") as handle:
                        metadata = json.load(handle)
                    region_id = metadata.get("region_id")
                    metadata_region_name = metadata.get("region_name")
                except (OSError, ValueError, TypeError):
                    pass
        if len(samples) >= 2:
            # Keep LH-VLN's directory labels unchanged.  VLN-CE uses the
            # human-readable metadata label while retaining region_id fields.
            display_name = region_dir_name
            if data_format == "vlnce" and metadata_region_name:
                display_name = str(metadata_region_name).strip()
            key = str(region_id) if region_id is not None else region_dir_name
            if key in regions:
                key = region_dir_name
            regions[key] = {
                "id": region_id if region_id is not None else key,
                "name": display_name,
                "samples": samples,
            }

    if len(regions) < 2:
        return (split, 0)

    rng = random.Random(seed + parse_scene_id(scene_dir_name))

    # Determine sample pairs once; reuse across all augmentation rounds
    pos_pairs: List[Tuple[str, str, str]] = []  # (region, s1, s2)
    for region_key, item in regions.items():
        for s1, s2 in combinations(item["samples"], 2):
            pos_pairs.append((region_key, s1, s2))

    if sample_ratio < 1.0:
        k = max(1, ceil(len(pos_pairs) * sample_ratio))
        chosen = rng.sample(range(len(pos_pairs)), k)
        pos_pairs = [pos_pairs[i] for i in sorted(chosen)]

    n_neg = ceil(len(pos_pairs) * neg_pos_ratio)
    region_names = list(regions.keys())
    # Only pair regions that share the same category (case-insensitive)
    region_pairs = [
        (r1, r2) for r1, r2 in combinations(region_names, 2)
        if get_region_category(regions[r1]["name"]) == get_region_category(regions[r2]["name"])
    ]

    neg_pairs: List[Tuple[str, str, str, str]] = []  # (r1, r2, s1, s2)
    if region_pairs and n_neg > 0:
        neg_per_pair = max(1, ceil(n_neg / len(region_pairs)))
        for r1, r2 in region_pairs:
            for _ in range(neg_per_pair):
                s1 = rng.choice(regions[r1]["samples"])
                s2 = rng.choice(regions[r2]["samples"])
                neg_pairs.append((r1, r2, s1, s2))
        rng.shuffle(neg_pairs)
        neg_pairs = neg_pairs[:n_neg]

    # Generate entries for each images_per_sample value (augmentation loop),
    # keeping positives and negatives separate so they can be balanced.
    pos_entries: List[dict] = []
    neg_entries: List[dict] = []
    for n_imgs in aug_images_list:
        for region_key, s1, s2 in pos_pairs:
            imgs_a = select_yaw_images(s1, n_imgs)
            imgs_b = select_yaw_images(s2, n_imgs)
            item = regions[region_key]
            entry_kwargs = {}
            if data_format == "vlnce":
                entry_kwargs = {"region_id_a": item["id"], "region_id_b": item["id"]}
            pos_entries.append(build_entry(
                template, imgs_a, imgs_b, True, scene_id,
                item["name"], item["name"], data_format=data_format,
                **entry_kwargs,
            ))
        for r1, r2, s1, s2 in neg_pairs:
            imgs_a = select_yaw_images(s1, n_imgs)
            imgs_b = select_yaw_images(s2, n_imgs)
            item_a, item_b = regions[r1], regions[r2]
            entry_kwargs = {}
            if data_format == "vlnce":
                entry_kwargs = {"region_id_a": item_a["id"], "region_id_b": item_b["id"]}
            neg_entries.append(build_entry(
                template, imgs_a, imgs_b, False, scene_id,
                item_a["name"], item_b["name"], data_format=data_format,
                **entry_kwargs,
            ))

    # Optionally balance to a 1:1 positive/negative ratio by duplicating
    # (oversampling with replacement) items from the minority class.
    if balance_pos_neg and pos_entries and neg_entries:
        if len(pos_entries) < len(neg_entries):
            deficit = len(neg_entries) - len(pos_entries)
            pos_entries += [rng.choice(pos_entries) for _ in range(deficit)]
        elif len(neg_entries) < len(pos_entries):
            deficit = len(pos_entries) - len(neg_entries)
            neg_entries += [rng.choice(neg_entries) for _ in range(deficit)]

    all_entries = pos_entries + neg_entries
    rng.shuffle(all_entries)

    # Write to per-worker temp file (append)
    temp_file = os.path.join(temp_dir, f"{split}_{worker_id}.jsonl")
    with open(temp_file, "a", encoding="utf-8") as f:
        for entry in all_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return (split, len(all_entries))


def generate_qa_dataset(args) -> None:
    _generate_panorama_qa_dataset(args, data_format=args.data_format, split_root=args.base_dir)


def _generate_panorama_qa_dataset(args, *, data_format: str, split_root: str) -> None:
    panorama_root = Path(args.panorama_dir).resolve()
    panorama_dir = str(panorama_root)
    output_dir = os.path.abspath(args.output_dir)

    if not panorama_root.is_dir():
        raise FileNotFoundError(f"Panorama directory not found: {panorama_dir}")

    # Keep the potentially expensive directory walk visible.  This also
    # accepts hashed VLN-CE scene ids, which are not limited to numeric names.
    scene_dirs = []
    candidates = sorted(os.listdir(panorama_dir))
    for scene_name in tqdm(candidates, desc="Scanning scenes", unit="scene"):
        scene_path = os.path.join(panorama_dir, scene_name)
        if not os.path.isdir(scene_path):
            continue
        has_sample = False
        for region_name in os.listdir(scene_path):
            region_path = os.path.join(scene_path, region_name)
            if not os.path.isdir(region_path):
                continue
            for sample_name in os.listdir(region_path):
                sample_path = os.path.join(region_path, sample_name)
                if (sample_name.startswith("sample_") and os.path.isdir(sample_path)
                        and os.path.isfile(os.path.join(sample_path, "yaw_000.png"))):
                    has_sample = True
                    break
            if has_sample:
                break
        if has_sample:
            scene_dirs.append(scene_name)

    if not scene_dirs:
        raise ValueError(
            "Expected panorama layout "
            f"<scene>/<region>/sample_*/yaw_000.png under {panorama_dir}"
        )

    allowed_scenes = resolve_scene_filter(args, data_format)
    if allowed_scenes is not None:
        discovered_scenes = set(scene_dirs)
        scene_dirs = [scene for scene in scene_dirs if scene in allowed_scenes]
        print(
            f"Scene filter selected {len(scene_dirs)} of {len(discovered_scenes)} "
            f"panorama scenes ({len(allowed_scenes)} trajectory scenes)"
        )
        if not scene_dirs:
            raise ValueError(
                "No panorama scenes matched the configured trajectory/scene filter"
            )

    os.makedirs(output_dir, exist_ok=True)
    timestamp = current_timestamp()

    AUG_IMAGES_LIST = [3, 4, 6, 12]
    aug_images_list = AUG_IMAGES_LIST if args.data_augmentation else [args.images_per_sample]

    # Preserve the historical VLN-CE filename marker; LH-VLN keeps its
    # feature tags for compatibility with existing consumers.
    if data_format == "vlnce":
        output_tags = ["vlnce"]
    else:
        output_tags = []
        if args.data_augmentation:
            output_tags.append("aug")
        output_tags.append(f"npr{args.neg_pos_ratio:g}")
        output_tags.append("bal" if args.balance_pos_neg else "nobal")

    temp_dir = make_temp_dir(output_dir, "same_region")

    if args.debug_scene:
        if args.debug_scene not in scene_dirs:
            raise FileNotFoundError(
                f"Debug scene {args.debug_scene!r} has no panorama samples under {panorama_dir}"
            )
        scene_dirs = [args.debug_scene]

    print(f"Found {len(scene_dirs)} scenes in {panorama_dir}")

    process_args = [
        (scene_dir, panorama_dir, args.template, aug_images_list,
         args.neg_pos_ratio, args.seed, idx, temp_dir, args.sample_ratio,
         args.balance_pos_neg, data_format, os.path.abspath(split_root))
        for idx, scene_dir in enumerate(scene_dirs)
    ]

    expected_counts = {split: 0 for split in SPLITS}
    with Pool(args.num_workers) as pool:
        for _split, _count in tqdm(
            pool.imap(process_single_scene, process_args, chunksize=1),
            total=len(process_args),
            desc="Processing scenes",
            unit="scene",
        ):
            # Consume each worker result so failures propagate to the parent.
            expected_counts[_split] += _count

    # Merge temp files into final, count-stamped outputs
    print("Merging output files...")
    for split in tqdm(SPLITS, desc="Merging output files", unit="split"):
        merged_tmp = os.path.join(temp_dir, f".{split}_merged.jsonl")
        count = merge_worker_files(temp_dir, split, len(process_args), merged_tmp, expected_counts[split])
        if count == 0:
            print(f"[{split:5s}] no samples; skipped output")
            continue
        output_file = build_output_path(output_dir, TASK_NAME, split, count, timestamp, tags=output_tags)
        os.replace(merged_tmp, output_file)
        print(f"[{split:5s}] {count:6d} entries → {output_file}")

    cleanup_temp_dir(temp_dir)


def generate_vlnce_qa_dataset(args) -> None:
    """Build VLN-CE same-region pairs from rendered panorama samples."""
    base_dir = os.path.abspath(args.base_dir)
    validate_data_format(base_dir, "vlnce")
    panorama_dir = os.path.abspath(args.panorama_dir)
    print(f"VLN-CE panorama source: {panorama_dir}")
    _generate_panorama_qa_dataset(args, data_format="vlnce", split_root=base_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate same/different-region QA JSONL from LH-VLN panoramas or "
            "VLN-CE observations (default benchmark: lhvln)."
        )
    )
    parser.add_argument("--config", default=None,
                        help="Optional YAML file; explicit CLI values take precedence.")
    parser.add_argument("--data_format", choices=("lhvln", "vlnce", "ovon"), default=None,
                        help="Input benchmark (default: lhvln).")
    parser.add_argument(
        "--base_dir",
        default=None,
        help="Selected benchmark's training trajectory root used for scene filtering.",
    )
    parser.add_argument(
        "--additional_base_dir", action="append", default=[],
        help="Additional trajectory root to include in the scene union; may be repeated.",
    )
    parser.add_argument(
        "--scene_filter_file",
        "--filter_file",
        default=None,
        help="Optional file containing one allowed panorama scene name per line.",
    )
    parser.add_argument("--template", default="internvl", choices=["internvl", "qwen"],
                        help="Output conversation schema (default: internvl).")
    parser.add_argument("--panorama_dir", default="outputs/region_panoramas_multi_pos",
                        help="Panorama root used by both formats: scene/region/sample_*/yaw_*.png.")
    parser.add_argument("--images_per_sample", type=int, default=12,
                        help="Yaw images per group (default: 12; ignored with augmentation).")
    parser.add_argument("--data_augmentation", action="store_true",
                        help="Generate groups with 3, 4, 6 and 12 images (default: disabled).")
    parser.add_argument("--neg_pos_ratio", type=float, default=1.0,
                        help="Negative-to-positive pair ratio (default: 1.0).")
    parser.add_argument("--balance_pos_neg", action=argparse.BooleanOptionalAction, default=True,
                        help="Oversample the minority class to 1:1 (default: enabled).")
    parser.add_argument("--output_dir", default=None,
                        help="Destination for generated JSONL files.")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="Number of worker processes (default: 16).")
    parser.add_argument("--sample_ratio", type=float, default=1.0,
                        help="Fraction of positive pairs to keep, in (0, 1] (default: 1.0).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--debug_scene", default=None,
                        help="Process one scene directory instead of the complete root.")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.data_format = resolve_data_format(args.data_format, args.config, default="lhvln")
    args.output_dir = resolve_config_value(args.output_dir, args.config, "output_dir", DEFAULT_JSONL_OUTPUT_DIR)
    base_default = (
        "outputs/r2r_trajectories/train"
        if args.data_format in ("vlnce", "ovon")
        else "outputs/trajectories"
    )
    args.base_dir = resolve_config_value(args.base_dir, args.config, "base_dir", base_default)
    try:
        validate_generation_args(
            data_format=args.data_format,
            sample_ratio=args.sample_ratio,
            num_workers=args.num_workers,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.images_per_sample < 1 or args.images_per_sample > 12:
        parser.error("images_per_sample must be in the range [1, 12]")
    if args.neg_pos_ratio < 0:
        parser.error("neg_pos_ratio must be non-negative")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.data_format == "vlnce":
        generate_vlnce_qa_dataset(args)
        return
    generate_qa_dataset(args)


if __name__ == "__main__":
    main()
