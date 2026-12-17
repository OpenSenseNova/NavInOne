"""Public directory layout and the original sampling recipe's source names."""

from pathlib import Path

GROUPS = {
    "lhpr_vln_original": Path("original/lhpr_vln"),
    "lhpr_vln_added": Path("added/lhpr_vln"),
    "multion_original": Path("original/multion"),
    "multion_added": Path("added/multion"),
}

SOURCE_GROUP = {
    "lhvln_original": "lhpr_vln_original",
    "lhvln_extension": "lhpr_vln_added",
    "lhvln_scaling": "lhpr_vln_added",
    "multion_original": "multion_original",
    "multion_extension": "multion_added",
}
LHPR_ADDED_SHARDS = {"lhvln_extension": 0, "lhvln_scaling": 1}

PANORAMA_GROUPS = {
    "lhpr-vln_panoramas": Path("panoramas/lhpr_vln"),
    "multion_panoramas": Path("panoramas/multion"),
}


def lhpr_added_source(episode):
    if episode.startswith("exp_v1_"):
        return "lhvln_extension"
    if episode.startswith("episode_"):
        return "lhvln_scaling"
    raise ValueError(f"Unexpected added LHPR-VLN episode ID: {episode}")


def scene_dataset(scene):
    return "hm3d" if scene[:5].isdigit() else "mp3d"


def trajectory_dir(root, source):
    return root / GROUPS[SOURCE_GROUP[source]]


def qa_filename(kind):
    if kind == "same_region":
        kind = "same_region_judge"
    return f"agentic_{kind}_qa.jsonl"


def qa_path(source, kind):
    filename = qa_filename(kind)
    if source in LHPR_ADDED_SHARDS:
        shard = LHPR_ADDED_SHARDS[source]
        filename = filename.removesuffix(".jsonl") + f".part-{shard:03d}.jsonl"
    parent = PANORAMA_GROUPS[source] if source in PANORAMA_GROUPS else GROUPS[SOURCE_GROUP[source]]
    return parent / filename


# Public recipe names refer to the current QA layout. Retain the earlier
# source names internally so existing QA archives can still be consumed.
SAMPLING_SOURCES = {
    "lhpr_vln_original": "lhvln_original",
    "lhpr_vln_added_part_000": "lhvln_extension",
    "lhpr_vln_added_part_001": "lhvln_scaling",
    "multion_original": "multion_original",
    "multion_added": "multion_extension",
    "lhpr_vln_panoramas": "lhpr-vln_panoramas",
    "multion_panoramas": "multion_panoramas",
}


def sampling_qa_paths(source, kind):
    internal = SAMPLING_SOURCES[source]
    return qa_path(internal, kind), Path(internal) / qa_filename(kind)
