# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Shared helpers for the ``train_jsonl_gen`` JSONL generation scripts.

This module centralises the logic that the individual ``gen_*`` scripts used to
duplicate (or import from the now-removed ``prepare_jsonl_data_parallel``):

* repository-relative paths and output-file naming,
* the scene-id based train/val/test split,
* frame sampling and action-token helpers,
* trajectory collection,
* internvl/qwen QA-entry formatting,
* per-worker temp-file merging.

Paths are anchored on this file's location, so they resolve correctly
regardless of how the scripts are launched, as long as the bundled data lives
under ``vln_data_gen``.
"""

import math
import os
import random
import hashlib
import json
import shutil
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Paths and output naming
# ---------------------------------------------------------------------------

# ``train_jsonl_gen/utils.py`` -> ``train_jsonl_gen`` -> ``vln_data_gen``.
TRAIN_JSONL_GEN_DIR: Path = Path(__file__).resolve().parent
VLN_DATA_GEN_DIR: Path = Path(".")

OUTPUTS_DIR: Path = VLN_DATA_GEN_DIR / "outputs"
DATA_DIR: Path = Path("outputs/data/generation")

# Default destination for all generated JSONL files.
DEFAULT_JSONL_OUTPUT_DIR: str = str(OUTPUTS_DIR / "jsonl_files")

SPLITS = ("train", "val", "test")
DATA_FORMATS = ("lhvln", "vlnce", "ovon")

AGENTIC_SYSTEM_PROMPT = (
    "You are an agentic indoor navigation model.\n"
    "Follow the task-specific instruction and output only the requested format."
)


@lru_cache(maxsize=8192)
def _step_image_names(step_dir: str):
    """Read each observation directory once, including on shared filesystems."""
    try:
        with os.scandir(step_dir) as entries:
            return frozenset(entry.name for entry in entries if entry.is_file())
    except FileNotFoundError:
        return frozenset()


@lru_cache(maxsize=8192)
def resolve_step_image_path(step_dir: str, view: str, image_extension: str = "auto") -> str:
    """Use an existing PNG/JPEG without converting the source observation.

    Prefer PNG for compatibility with older trajectory exports. The bounded
    cache avoids repeated filesystem probes across overlapping QA windows;
    source images must remain unchanged during a generation run. If no file
    exists, retain the historical PNG path for downstream input validation.
    """
    if image_extension != "auto":
        if image_extension not in {"png", "jpg", "jpeg"}:
            raise ValueError(f"Unsupported image extension: {image_extension}")
        return os.path.join(step_dir, f"{view}.{image_extension}")
    names = _step_image_names(step_dir)
    for extension in ("png", "jpg", "jpeg"):
        name = f"{view}.{extension}"
        if name in names:
            return os.path.join(step_dir, name)
    return os.path.join(step_dir, f"{view}.png")


def current_timestamp() -> str:
    """Return a filesystem-friendly timestamp (``YYYYMMDD_HHMMSS``).

    Call once per run so all of a script's split files share one timestamp.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_output_path(
    output_dir: str,
    task_name: str,
    split: str,
    count: int,
    timestamp: str,
    tags: Optional[List[str]] = None,
) -> str:
    """Build the output JSONL path.

    Format: ``{output_dir}/{task_name}[_{tag}...]_{split}_{count}_{timestamp}.jsonl``.

    ``tags`` is an ordered list of caller-defined feature markers (e.g.
    ``["sm", "subtask"]``) inserted between ``task_name`` and ``split``. Empty
    or ``None`` entries are dropped, so callers can build the list with simple
    conditionals. The util stays task-agnostic: each script decides which tags
    its options map to.
    """
    tag_str = "".join(f"_{t}" for t in (tags or []) if t)
    return os.path.join(
        output_dir, f"{task_name}{tag_str}_{split}_{count}_{timestamp}.jsonl"
    )


# ---------------------------------------------------------------------------
# Scene-id based train/val/test split
# ---------------------------------------------------------------------------

def parse_scene_id(scene: str) -> int:
    """Parse numeric LH-VLN ids, or return a stable id for VLN-CE scans."""
    value = str(scene)
    if value[:5].isdigit():
        return int(value[:5])
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 1_000_000_000


def split_from_path(path: str, fallback_scene: Optional[str] = None) -> str:
    """Infer train/val/test from a dataset path before using numeric ids."""
    parts = [part.lower() for part in Path(os.path.abspath(path)).parts]
    for part in reversed(parts):
        if part in {"train", "training"}:
            return "train"
        if part in {"val", "valid", "validation", "val_seen", "val_unseen", "dev"}:
            return "val"
        if part in {"test", "testing"}:
            return "test"
    if fallback_scene is not None and str(fallback_scene)[:5].isdigit():
        return scene_id_to_split(int(str(fallback_scene)[:5]))
    return "train"


def validate_data_format(base_dir: str, data_format: str) -> None:
    """Fail early when the requested format does not match ``base_dir``."""
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {data_format!r}")
    root = Path(base_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"trajectory directory not found: {base_dir}")
    # Only inspect the selected format.  In particular, do not recursively
    # walk an entire VLN-CE episode tree looking for unrelated LH-VLN files.
    if data_format in ("vlnce", "ovon"):
        has_vlnce = any(
            p.name == "trajectory.json"
            for p in root.glob("*/episode_*/trajectory.json")
        )
        if not has_vlnce:
            raise ValueError(
                f"data_format={data_format} but no episode_*/trajectory.json found under {base_dir}"
            )
    else:
        has_lhvln = any(
            p.name == "task.json"
            for p in root.glob("*/**/success/*/task.json")
        )
        if not has_lhvln:
            raise ValueError(
                f"data_format=lhvln but no success trial/task.json found under {base_dir}"
            )


def validate_generation_args(
    *,
    data_format: str,
    sample_ratio: Optional[float] = None,
    num_workers: Optional[int] = None,
    window_size: Optional[int] = None,
) -> None:
    """Validate common generator arguments before starting worker pools."""
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {data_format!r}")
    if sample_ratio is not None and not 0.0 < sample_ratio <= 1.0:
        raise ValueError("sample_ratio must be in the range (0, 1]")
    if num_workers is not None and num_workers < 1:
        raise ValueError("num_workers must be at least 1")
    if window_size is not None and window_size < 1:
        raise ValueError("window_size must be at least 1")


def load_jsonl_config(config_path: Optional[str], section: str = "jsonl_generation") -> dict:
    """Load the optional YAML generation section without imposing defaults."""
    if not config_path:
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is used") from exc
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    section_data = payload.get(section, {})
    if not isinstance(section_data, dict):
        raise ValueError(f"{section} in {config_path} must be a mapping")
    return section_data


def resolve_data_format(cli_value: Optional[str], config_path: Optional[str], default: str = "lhvln") -> str:
    """Resolve CLI-over-config-over-default data format."""
    value = cli_value or load_jsonl_config(config_path).get("data_format") or default
    if value not in DATA_FORMATS:
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {value!r}")
    return value


def resolve_config_value(cli_value: Optional[str], config_path: Optional[str], key: str, default: str) -> str:
    """Resolve a path/value from CLI, then jsonl_generation YAML config."""
    if cli_value:
        return cli_value
    return str(load_jsonl_config(config_path).get(key) or default)


def make_temp_dir(output_dir: str, prefix: str) -> str:
    """Create an isolated per-run temporary directory below ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    return tempfile.mkdtemp(prefix=f".{prefix}_", dir=output_dir)


def cleanup_temp_dir(path: Optional[str]) -> None:
    """Remove a generator temporary directory when it still exists."""
    if path and os.path.isdir(path):
        shutil.rmtree(path)


def load_vlnce_episode_metadata(episode_dir: str) -> Optional[dict]:
    """Load one successful VLN-CE ``trajectory.json`` if it is usable."""
    if not os.path.basename(episode_dir).startswith("episode_"):
        return None
    metadata_path = os.path.join(episode_dir, "trajectory.json")
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return None
    if not metadata.get("success", True) or not metadata.get("instruction"):
        return None
    return metadata


def list_vlnce_step_dirs(episode_dir: str) -> List[str]:
    """Return numeric VLN-CE step directories in ascending step order."""
    steps = []
    for name in os.listdir(episode_dir):
        path = os.path.join(episode_dir, name)
        if not os.path.isdir(path):
            continue
        try:
            step = int(name.split("_", 1)[0])
        except (ValueError, IndexError):
            continue
        steps.append((step, path))
    return [path for _, path in sorted(steps)]


def build_vlnce_spatial_memory(steps: List[dict]) -> List[dict]:
    """Build spatial-memory snapshots from VLN-CE step region annotations."""
    snapshots: List[dict] = []
    rid_to_node: Dict[str, int] = {}
    regions: Dict[int, dict] = {}
    adjacent: Dict[int, List[int]] = {}
    trajectory: List[int] = []
    previous_rid = None
    current_node = None

    for step in sorted(steps, key=lambda item: int(item.get("step", 0))):
        rid = step.get("region_id")
        name = str(step.get("region_name", "unknown")).strip()
        if rid is None or name.lower() == "unknown" or rid == previous_rid:
            continue
        rid_key = str(rid)
        if rid_key not in rid_to_node:
            node = len(rid_to_node)
            rid_to_node[rid_key] = node
            regions[node] = {"name": name, "imgs": []}
            adjacent[node] = []
            if current_node is not None:
                adjacent[current_node].append(node)
                adjacent[node].append(current_node)
        current_node = rid_to_node[rid_key]
        trajectory.append(current_node)
        previous_rid = rid
        snapshots.append({
            "step": int(step.get("step", 0)),
            "regions": {str(k): dict(v) for k, v in regions.items()},
            "adjacent_list": {str(k): list(v) for k, v in adjacent.items()},
            "current_region_id": current_node,
            "trajectory": list(trajectory),
        })
    return snapshots


def subtask_text(item: str) -> str:
    """Natural-language text of a subtask entry (plain string)."""
    return item


def scene_id_to_split(scene_id: int) -> str:
    """Map a scene id to its split: train (0-699), val (700-799), test (>=800)."""
    if scene_id < 700:
        return "train"
    elif scene_id < 800:
        return "val"
    return "test"


def lhvln_scene_split(task: dict):
    """Keep legacy splits; explicit batch_train also supports MP3D expansion."""
    scene = str(task["Scene"])
    scene_id = parse_scene_id(scene)
    if str(task.get("Batch", "")).strip("/") == "batch_train":
        return scene_id, "train"
    if not scene[:5].isdigit():
        raise ValueError(f"Non-numeric LH scene requires an explicit training batch: {scene}")
    return scene_id, scene_id_to_split(scene_id)


# ---------------------------------------------------------------------------
# Frame sampling and action tokens
# ---------------------------------------------------------------------------

def sample_evenly(frames: List[str], count: int) -> List[str]:
    """Sample ``count`` frames evenly (by index) from ``frames``."""
    if count >= len(frames):
        return frames
    indices = [int(i * len(frames) / count) for i in range(count)]
    return [frames[i] for i in indices]


def sample_subset(
    strings: List[str], ratio: float, *, seed: Optional[int] = None
) -> List[str]:
    """Return a sorted random subset covering ``ratio`` of ``strings``."""
    if not isinstance(strings, list) or not all(isinstance(s, str) for s in strings):
        raise TypeError("strings must be a list of strings")
    n = len(strings)
    if n == 0:
        raise ValueError("the input strings cannot be empty")
    if not isinstance(ratio, (int, float)) or not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in the range (0, 1]")

    k = max(1, math.ceil(n * ratio))
    if seed is not None:
        rnd = random.Random(seed)
        chosen_indices = rnd.sample(range(n), k)
    else:
        chosen_indices = random.sample(range(n), k)

    chosen_indices.sort()
    return [strings[i] for i in chosen_indices]


def str_to_action(input_str: str) -> str:
    """Map a step-directory name to its action token."""
    s = input_str.lower()
    if "forward" in s:
        return "<|forward|>"
    elif "left" in s:
        return "<|left|>"
    elif "right" in s:
        return "<|right|>"
    elif "stop" in s:
        return "<|stop|>"
    else:
        raise ValueError(f"Illegal action: {input_str}")


# ---------------------------------------------------------------------------
# Trajectory collection
# ---------------------------------------------------------------------------

def collect_trajectories_from_scene(
    scene_path: str,
    data_format: Optional[str] = None,
    deduplicate_vlnce: bool = False,
) -> List[str]:
    """Collect successful LH-VLN trials and VLN-CE episode directories.

    LH-VLN uses ``task/success/trial/task.json`` while the VLN-CE generator
    writes ``episode_*/trajectory.json``.  Keeping the distinction here lets
    all JSONL producers share one scanner without changing the LH-VLN layout.
    """
    if data_format not in (None, *DATA_FORMATS):
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {data_format!r}")
    trajectories: List[str] = []
    task_dirs = [
        d for d in os.listdir(scene_path)
        if os.path.isdir(os.path.join(scene_path, d))
    ]

    # VLN-CE: each episode directory is independently consumable.  The shared
    # trajectory directory is deliberately excluded because it has no
    # language instruction and would duplicate episodes.
    seen_trajectory_ids = set()
    for episode_dir in task_dirs:
        if data_format == "lhvln":
            continue
        if not episode_dir.startswith("episode_"):
            continue
        metadata_path = os.path.join(scene_path, episode_dir, "trajectory.json")
        if not os.path.isfile(metadata_path):
            continue
        metadata = load_vlnce_episode_metadata(os.path.join(scene_path, episode_dir))
        if metadata is None:
            continue
        trajectory_id = metadata.get("trajectory_id")
        if deduplicate_vlnce and trajectory_id is not None:
            if trajectory_id in seen_trajectory_ids:
                continue
            seen_trajectory_ids.add(trajectory_id)
        trajectories.append(os.path.join(scene_path, episode_dir))

    for task_dir in task_dirs:
        if data_format in ("vlnce", "ovon"):
            continue
        if task_dir.startswith("episode_"):
            continue
        abs_task_dir = os.path.join(scene_path, task_dir)
        abs_success_path = os.path.join(abs_task_dir, "success")
        if not os.path.isdir(abs_success_path):
            continue

        traj_dirs = [
            d for d in os.listdir(abs_success_path)
            if os.path.isdir(os.path.join(abs_success_path, d))
        ]
        for traj_dir in traj_dirs:
            trajectories.append(os.path.join(abs_success_path, traj_dir))

    return trajectories


# ---------------------------------------------------------------------------
# QA entry formatting (internvl / qwen)
# ---------------------------------------------------------------------------

def make_qa_entry(
    template: str,
    prompt: str,
    answer: str,
    *,
    images: Optional[List[str]] = None,
    future_images: Optional[List[str]] = None,
    extra: Optional[Dict] = None,
    system_prompt: Optional[str] = None,
) -> dict:
    """Build one QA sample dict in the requested template format.

    ``internvl`` -> ``conversations`` (+ ``image`` / ``future_image``);
    ``qwen``     -> ``messages``      (+ ``images`` / ``future_images``).
    ``extra`` fields (e.g. ``scene_id``, ``label``) are appended in order.
    ``images`` / ``future_images`` are omitted entirely when ``None`` (for
    text-only QA).
    """
    extra = extra or {}
    if template == "internvl":
        conversations = []
        if system_prompt is not None:
            conversations.append({"from": "system", "value": system_prompt})
        conversations.extend([
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": answer},
        ])
        entry: dict = {
            "conversations": conversations,
        }
        if images is not None:
            entry["image"] = images
        if future_images is not None:
            entry["future_image"] = future_images
    else:  # qwen
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ])
        entry = {
            "messages": messages,
        }
        if images is not None:
            entry["images"] = images
        if future_images is not None:
            entry["future_images"] = future_images
    entry.update(extra)
    return entry


# ---------------------------------------------------------------------------
# Output assembly
# ---------------------------------------------------------------------------

def merge_worker_files(
    temp_dir: str, split: str, num_workers: int, dst_path: str,
    expected_count: Optional[int] = None,
) -> int:
    """Concatenate per-worker ``{split}_{worker}.jsonl`` files into ``dst_path``.

    Validate rows, counts and written bytes before removing source shards.
    """
    count = 0
    digest = hashlib.sha256()
    source_files = []
    with open(dst_path, "wb") as outf:
        for worker_id in range(num_workers):
            temp_file = os.path.join(temp_dir, f"{split}_{worker_id}.jsonl")
            if not os.path.exists(temp_file):
                continue
            with open(temp_file, "rb") as inf:
                for line_number, line in enumerate(inf, 1):
                    try:
                        json.loads(line)
                    except (ValueError, UnicodeError) as exc:
                        raise ValueError(f"Invalid JSONL in {temp_file}:{line_number}") from exc
                    outf.write(line)
                    digest.update(line)
                    count += 1
            source_files.append(temp_file)
        outf.flush()
        os.fsync(outf.fileno())
    if expected_count is not None and count != expected_count:
        raise ValueError(f"Merged {split} row count {count} != worker result count {expected_count}")
    written_digest = hashlib.sha256()
    with open(dst_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            written_digest.update(chunk)
    if written_digest.digest() != digest.digest():
        raise ValueError(f"Merged JSONL write checksum mismatch: {dst_path}")
    for temp_file in source_files:
        os.remove(temp_file)
    if count == 0:
        os.remove(dst_path)
    return count


def write_entries(dst_path: str, entries: List[str]) -> int:
    """Write already-serialised JSONL ``entries`` (one per line) to ``dst_path``.

    Returns the number of entries written.
    """
    entries = [line for line in entries if line.strip()]
    if not entries:
        return 0
    with open(dst_path, "w", encoding="utf-8") as f:
        for line in entries:
            f.write(line + "\n")
    return len(entries)
