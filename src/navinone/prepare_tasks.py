"""Unpack the four published training task archives for trajectory generation."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from navinone.paths import work_dir

TASKS = Path("data/navinone_spatial/tasks")
MULTION_PACKAGES = {"3_ON_CYL", "3_ON_REAL", "5_ON_CYL", "5_ON_REAL"}


def read_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def path_component(value):
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"Invalid name in training archive: {value!r}")
    return value


def unpack(source, target):
    """Restore the inputs to the trajectory generators without modifying the bundle."""
    for batch, tasks in read_archive(source / "lhpr_vln_original.json.gz").items():
        write_json(target / "original/lhpr_vln" / f"{path_component(batch)}.json.gz", tasks)
    write_json(target / "added/lhpr_vln/tasks.json.gz", read_archive(source / "lhpr_vln_added.json.gz"))

    episodes = read_archive(source / "multion_original.json.gz")
    write_json(target / "original/multion/episodes.json", episodes)
    shards = defaultdict(set)
    for episode in episodes:
        package = episode["dataset"].removesuffix("_train")
        if package not in MULTION_PACKAGES:
            raise ValueError(f"Unknown MultiON package: {episode['dataset']}")
        shards[package].add(f"{path_component(episode['scene'])}.json.gz")
    write_json(target / "original/multion/shards.json", {k: sorted(v) for k, v in shards.items()})

    for package, contents in read_archive(source / "multion_added.json.gz").items():
        if not package.endswith("_train") or package.removesuffix("_train") not in MULTION_PACKAGES:
            raise ValueError(f"Unknown MultiON training package: {package}")
        split = target / "added/multion" / package / "train"
        write_json(split / "train.json.gz", contents["metadata"])
        for scene, shard in contents["scenes"].items():
            write_json(split / "content" / f"{path_component(scene)}.json.gz", shard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/data/tasks")
    args = parser.parse_args()
    out = work_dir(args.output, create=False)
    if out.exists() or out.is_symlink():
        parser.error(f"Output already exists: {out}")
    parent = work_dir(out.parent)
    with TemporaryDirectory(prefix=".training-tasks-", dir=parent) as tmp:
        stage = Path(tmp) / "tasks"
        unpack(TASKS / "train", stage)
        stage.rename(out)
    print(f"Training task inputs: {out}")


if __name__ == "__main__":
    main()
