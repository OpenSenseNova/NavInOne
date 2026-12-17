# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Generate resumable MultiON QA from published indices, without editing renders."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from navinone.data_generation import multion_adapter as adapter
from navinone.data_generation.gen_agentic_same_region_judge_qa import build_entry, get_region_category
from navinone.data_generation.utils import VLN_DATA_GEN_DIR, build_vlnce_spatial_memory, parse_scene_id


def code_hashes():
    return {str(p): adapter.file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def protected_hashes():
    paths = [p for p in Path(__file__).parent.glob("*.py") if "multion" not in p.name]
    paths += list(VLN_DATA_GEN_DIR.glob("*lh*vln*.sh"))
    paths += list(VLN_DATA_GEN_DIR.glob("lhvln*.yaml"))
    for folder in ("common", "region_graph", "panorama"):
        paths += list((VLN_DATA_GEN_DIR / "traj_gen" / folder).glob("*.py"))
    return {str(p): adapter.file_hash(p) for p in sorted(paths)}


def ensure_output(path, kind):
    root = (VLN_DATA_GEN_DIR / "outputs" / kind).absolute()
    path = Path(path).absolute()
    if root.resolve() != root or path.resolve() != path or root not in path.parents:
        raise ValueError(f"Output must be a non-symlink child of {root}: {path}")
    return path


def verify_files(directory, result):
    for info in result["files"].values():
        if adapter.file_hash(directory / info["path"]) != info["sha256"]:
            raise ValueError(f"QA checkpoint hash mismatch: {directory}")


def process_group(job):
    rows, task_root, assets_dir, directory, template, seed, fingerprint = job
    directory = Path(directory)
    package, scene = rows[0]["identity"][:2]
    shard = adapter.task_shard(task_root, package, scene)
    shard_hash = adapter.file_hash(shard)
    checkpoint = directory / "complete.json"
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous["fingerprint"] != fingerprint or previous["task_sha256"] != shard_hash:
            raise ValueError(f"QA checkpoint inputs changed: {directory}")
        verify_files(directory, previous)
        return previous
    tasks = adapter.read_tasks(shard)
    if set(tasks) != {r["identity"][2] for r in rows}:
        raise ValueError(f"Task shard/index membership mismatch: {shard}")
    directory.mkdir(parents=True, exist_ok=True)
    split = package.rsplit("_", 1)[1]
    kinds = adapter.QA_TYPES[:3] + (("region_detection",) if assets_dir else ())
    handles = {k: (directory / f"{k}.jsonl").open("w", encoding="utf-8") for k in kinds}
    counts, counters, errors, completed, planned = Counter(), Counter(), [], [], set()

    def emit(kind, rows_to_write, identity):
        for ordinal, sample in enumerate(rows_to_write):
            sample["sample_id"] = adapter.digest([identity, kind, ordinal])
            handles[kind].write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
            counts[kind] += 1

    try:
        for row in rows:
            try:
                meta = adapter.load_trajectory(row, tasks[row["identity"][2]])
                regions, snapshots = None, []
                if assets_dir:
                    sidecar = Path(assets_dir) / "regions" / scene / (adapter.trajectory_key(row) + ".json")
                    if adapter.file_hash(sidecar) != row["_region_sha256"]:
                        raise ValueError(f"Region sidecar hash differs: {sidecar}")
                    asset = json.loads(sidecar.read_text())
                    if asset["trajectory_sha256"] != row["trajectory_sha256"] or asset["identity"] != row["identity"]:
                        raise ValueError(f"Region sidecar source differs: {sidecar}")
                    regions = asset["observations"]
                    snapshots = build_vlnce_spatial_memory(regions)
                emit("nav", adapter.nav_entries(meta, template, snapshots), row["identity"])
                emit("subtask_judge", adapter.judge_entries(meta, template, seed), row["identity"])
                task_id = tuple(row["identity"][:3])
                if task_id not in planned:
                    emit("subtask_split", [adapter.split_entry(meta, template)], task_id)
                    planned.add(task_id)
                if regions is not None:
                    emit("region_detection", adapter.region_entries(meta, template, regions, counters), row["identity"])
                completed.append(row["identity"])
            except Exception as exc:
                errors.append({"identity": row["identity"], "error": f"{type(exc).__name__}: {exc}"})
    finally:
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
    if adapter.file_hash(shard) != shard_hash:
        errors.append({"error": f"Task shard changed during generation: {shard}"})
    result = {"fingerprint": fingerprint, "task_shard": str(shard), "task_sha256": shard_hash,
              "completed": completed, "errors": errors, "counters": dict(counters), "files": {}}
    for kind in kinds:
        path = directory / f"{kind}.jsonl"
        result["files"][f"{split}/agentic_{kind}_qa.jsonl"] = {
            "path": path.name, "count": counts[kind], "sha256": adapter.file_hash(path)}
    adapter.write_json(directory / ("errors.json" if errors else "complete.json"), result)
    return result


def panorama_entries(scene, regions, split, template, seed):
    regions = [r for r in regions if len(r["samples"]) >= 2]
    if len(regions) < 2:
        return []
    rng = random.Random(seed + parse_scene_id(scene))
    positives = [(r, a, b) for r in regions for a, b in combinations(r["samples"], 2)]
    pairs = [(a, b) for a, b in combinations(regions, 2)
             if get_region_category(a["name"]) == get_region_category(b["name"])]
    negative_count = math.ceil(len(positives) * adapter.DEFAULTS["panorama_negative_positive_ratio"])
    negatives = []
    if pairs and negative_count:
        for a, b in pairs:
            for _ in range(math.ceil(negative_count / len(pairs))):
                negatives.append((a, b, rng.choice(a["samples"]), rng.choice(b["samples"])))
        rng.shuffle(negatives)
        negatives = negatives[:negative_count]

    def make(a, b, sa, sb, label):
        sample = build_entry(template, sa["images"], sb["images"], label, scene,
                             a["name"], b["name"], region_id_a=a["id"], region_id_b=b["id"])
        sample.update(data_format="multion", split=split, source_scene=scene)
        return sample

    pos = [make(r, r, a, b, True) for r, a, b in positives]
    neg = [make(a, b, sa, sb, False) for a, b, sa, sb in negatives]
    if pos and neg:
        if len(pos) < len(neg):
            pos += [rng.choice(pos) for _ in range(len(neg) - len(pos))]
        elif len(neg) < len(pos):
            neg += [rng.choice(neg) for _ in range(len(pos) - len(neg))]
    result = pos + neg
    rng.shuffle(result)
    return result


def _generate(args):
    output = ensure_output(args.output_dir, "multion_jsonl_files")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite published output: {output}")
    rows = adapter.read_index(args.trajectory_index, args.profile)
    assets = None
    if args.profile == "annotated":
        if not args.assets_dir:
            raise ValueError("annotated requires --assets_dir")
        assets = json.loads((Path(args.assets_dir) / "manifest.json").read_text())
        if not assets["passed"] or assets["trajectory_index_sha256"] != adapter.file_hash(args.trajectory_index):
            raise ValueError("Assets are incomplete or belong to another index")
    elif args.assets_dir:
        raise ValueError("all does not use topology assets")
    config = {"version": adapter.VERSION, "defaults": adapter.DEFAULTS, "profile": args.profile,
              "template": args.template, "seed": args.seed, "task_root": str(Path(args.task_root).resolve()),
              "trajectory_index": str(Path(args.trajectory_index).resolve()),
              "trajectory_index_sha256": adapter.file_hash(args.trajectory_index), "code": code_hashes(),
              "assets_dir": str(Path(args.assets_dir).resolve()) if args.assets_dir else None,
              "assets_manifest_sha256": adapter.file_hash(Path(args.assets_dir) / "manifest.json") if assets else None,
              "protected_sources": protected_hashes()}
    fingerprint = adapter.digest(config)
    work = output.with_name("." + output.name + ".inprogress")
    work.mkdir(parents=True, exist_ok=True)
    config_path = work / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Existing work has different inputs/code: {work}")
    adapter.write_json(config_path, config)
    grouped = defaultdict(list)
    for row in rows:
        if assets:
            row = dict(row, _region_sha256=assets["region_files"][adapter.trajectory_key(row)]["sha256"])
        grouped[tuple(row["identity"][:2])].append(row)
    jobs = [(grouped[k], config["task_root"], config["assets_dir"],
             str(work / "parts" / "__".join(k)), args.template, args.seed, fingerprint) for k in sorted(grouped)]
    started = time.monotonic()
    results, completed, errors = [], 0, []
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futures = [pool.submit(process_group, job) for job in jobs]
        for i, (future, job) in enumerate(zip(futures, jobs)):
            try:
                result = future.result()
                results.append((Path(job[3]), result))
                completed += len(result["completed"])
                errors.extend(result["errors"])
            except Exception as exc:
                errors.append({"group": job[3], "error": f"{type(exc).__name__}: {exc}"})
            status = {"phase": "generating", "groups_done": i + 1, "groups_total": len(jobs),
                      "trajectories_done": completed, "trajectories_total": len(rows),
                      "errors": len(errors), "elapsed_seconds": time.monotonic() - started}
            adapter.write_json(work / "status.json", status)
            print(json.dumps(status), flush=True)
    if config["protected_sources"] != protected_hashes() or config["code"] != code_hashes():
        errors.append({"error": "Protected sources or generator code changed"})
    if adapter.file_hash(args.trajectory_index) != config["trajectory_index_sha256"]:
        errors.append({"error": "Source trajectory index changed"})
    for _, result in results:
        if adapter.file_hash(result["task_shard"]) != result["task_sha256"]:
            errors.append({"error": f"Source task shard changed: {result['task_shard']}"})
    (work / "errors.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in errors))
    if errors or completed != len(rows):
        adapter.write_json(work / "status.json", {"phase": "failed", "trajectories_done": completed,
                                                   "errors": len(errors), "published": False})
        raise RuntimeError(f"QA not published: {len(errors)} errors; inspect {work / 'errors.jsonl'}")
    if assets:
        scene_splits = sorted({(r["identity"][1], r["identity"][0].rsplit("_", 1)[1]) for r in rows})
        for scene, split in scene_splits:
            directory = work / "parts" / f"panorama__{scene}__{split}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "same_region_judge.jsonl"
            samples = panorama_entries(scene, assets["panoramas"][scene], split, args.template, args.seed)
            with path.open("w", encoding="utf-8") as handle:
                for i, sample in enumerate(samples):
                    sample["sample_id"] = adapter.digest([scene, split, "same_region_judge", i])
                    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            result = {"files": {f"{split}/agentic_same_region_judge_qa.jsonl": {
                "path": path.name, "count": len(samples), "sha256": adapter.file_hash(path)}}}
            results.append((directory, result))
    publish = work / "dataset"
    publish.mkdir(exist_ok=True)
    summary_files = {}
    for name in sorted({n for _, result in results for n in result["files"]}):
        dst = publish / name
        dst.parent.mkdir(exist_ok=True)
        count, h = 0, hashlib.sha256()
        with dst.open("wb") as handle:
            for directory, result in results:
                if name not in result["files"]:
                    continue
                info = result["files"][name]
                part_hash = hashlib.sha256()
                part_count = 0
                with (directory / info["path"]).open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        handle.write(chunk)
                        h.update(chunk)
                        part_hash.update(chunk)
                        part_count += chunk.count(b"\n")
                if part_hash.hexdigest() != info["sha256"] or part_count != info["count"]:
                    raise ValueError(f"QA part changed: {directory / info['path']}")
                count += part_count
            handle.flush()
            os.fsync(handle.fileno())
        if adapter.file_hash(dst) != h.hexdigest():
            raise ValueError(f"Merged QA readback differs: {dst}")
        summary_files[name] = {"count": count, "sha256": h.hexdigest(), "bytes": dst.stat().st_size}
    task_count = len({tuple(r["identity"][:3]) for r in rows})
    if sum(v["count"] for k, v in summary_files.items() if k.endswith("subtask_split_qa.jsonl")) != task_count:
        raise ValueError("Subtask-split QA count differs from unique task count")
    meta_dir = publish / "_meta"
    meta_dir.mkdir(exist_ok=True)
    counters = Counter()
    for _, result in results:
        counters.update(result.get("counters", {}))
    adapter.write_json(meta_dir / "manifest.json", {**config, "fingerprint": fingerprint,
        "tasks": [{k: result[k] for k in ("task_shard", "task_sha256")} for _, result in results if "task_shard" in result]})
    summary = {"passed": True, "published": True, "tasks": task_count, "trajectories": completed,
               "files": summary_files, "filters": dict(counters), "errors": 0,
               "elapsed_seconds": time.monotonic() - started, "protected_sources_unchanged": True}
    adapter.write_json(meta_dir / "summary.json", summary)
    (meta_dir / "errors.jsonl").write_text("")
    if output.exists():
        raise FileExistsError(output)
    publish.rename(output)
    adapter.write_json(work / "status.json", {"phase": "complete", "output": str(output), **summary})
    # These are this run's verified temporary QA parts, never source data.
    shutil.rmtree(work / "parts")
    print(json.dumps({"passed": True, "output": str(output), "tasks": task_count,
                      "trajectories": completed, "qa_counts": {k: v["count"] for k, v in summary_files.items()}}), flush=True)


def generate(args):
    output = ensure_output(args.output_dir, "multion_jsonl_files")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite published output: {output}")
    work = output.with_name("." + output.name + ".inprogress")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _generate(args)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("all", "annotated"), required=True)
    p.add_argument("--task_root", type=Path, required=True)
    p.add_argument("--trajectory_index", type=Path, required=True)
    p.add_argument("--assets_dir", type=Path)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--template", choices=("internvl", "qwen"), default="internvl")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.num_workers < 1:
        raise ValueError("num_workers must be positive")
    generate(args)
