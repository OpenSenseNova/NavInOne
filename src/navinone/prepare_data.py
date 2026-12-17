"""Build exact training remainders from a generated or downloaded QA bundle."""

import argparse
import json
from itertools import islice
from pathlib import Path
import random
import tempfile

from navinone.data_generation.layout import sampling_qa_paths
from navinone.paths import work_dir


def dataset_entry(annotation, length, repeat_time=1):
    return {
        "root": ".",
        "data_augment": False,
        "max_dynamic_patch": 1,
        "annotation": str(annotation),
        "repeat_time": repeat_time,
        "length": length,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, default=Path("outputs/data/qa"))
    parser.add_argument("--output", default="outputs/data/training-mix")
    parser.add_argument("--subset", type=int, metavar="ROWS_PER_STREAM",
                        help="Build a small unbalanced mixture from available QA files")
    args = parser.parse_args()
    if args.subset is not None and args.subset < 1:
        parser.error("--subset must be positive")
    if args.qa.is_absolute() or ".." in args.qa.parts:
        parser.error("--qa must be checkout-relative")
    result = work_dir(args.output, create=False)
    if result.exists() or result.is_symlink():
        parser.error("Choose a fresh output directory")
    result.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path("configs/train/sampling.json").read_text())
    metadata = {}

    with tempfile.TemporaryDirectory(prefix=".mix-", dir=result.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        for name, recipe in plan.items():
            qa_file, legacy_file = sampling_qa_paths(recipe["source_dataset"], recipe["kind"])
            source = args.qa / qa_file
            legacy = args.qa / legacy_file
            if not source.is_file() and legacy.is_file():
                source = legacy
            if args.subset is not None:
                if not source.is_file():
                    continue
                with source.open("rb") as inp:
                    rows = list(islice(inp, args.subset))
                if rows:
                    filename = f"{name}.jsonl"
                    (staging / filename).write_bytes(b"".join(rows))
                    metadata[name] = dataset_entry(result / filename, len(rows))
                continue
            length = recipe["source_count"]
            number = recipe["remainder_rows"]
            candidates = set(random.Random(recipe["seed"]).sample(range(length), number))
            remainder = staging / f"{name}-remainder.jsonl"
            with source.open("rb") as inp, remainder.open("wb") as out:
                count = 0
                for i, line in enumerate(inp):
                    count += 1
                    if i in candidates:
                        out.write(line)
            if count != length:
                raise ValueError(f"{source}: expected {length} rows, found {count}")
            if copies := recipe["whole_copies"]:
                metadata[f"{name}-whole"] = dataset_entry(source, length, copies)
            metadata[f"{name}-remainder"] = dataset_entry(result / remainder.name, number)
            print(f"{name}: {count:,} rows, {number:,} selected for remainder", flush=True)
        if args.subset is not None and not metadata:
            raise ValueError("No QA rows found for the subset")
        (staging / "data_mix.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(result)


if __name__ == "__main__":
    main()
