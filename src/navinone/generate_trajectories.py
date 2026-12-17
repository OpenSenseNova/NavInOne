"""Generate training trajectories and RGB observations from the published tasks."""

import argparse
from pathlib import Path

from navinone.data_generation.layout import GROUPS
from navinone.paths import configure_caches, work_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--output", default="outputs/data/generation")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--scene", help="Limit to one scene")
    parser.add_argument("--episode", help="Limit to an episode ID from the release archive")
    parser.add_argument("--panoramas", action="store_true", help="Also render same-region QA inputs")
    parser.add_argument("--limit", type=int, help="Stop after this many successful trajectories")
    args = parser.parse_args()
    if args.gpu < 0 or (args.limit is not None and args.limit < 1):
        parser.error("GPU indices must be non-negative and --limit must be positive")
    configure_caches()
    if args.panoramas:
        from navinone.trajectory.panorama import generate as panorama
    root = work_dir(args.output)
    out = work_dir(root / "trajectories" / GROUPS[args.group])
    if args.group.startswith("multion"):
        from navinone.trajectory import multion

        count = 0
        for pack, scene, item, categories in multion.task_records(args.group, args.scene, args.episode):
            folder = multion.render(pack, scene, item, categories, out, args.gpu)
            if args.panoramas:
                panorama(scene, root, args.gpu)
            count += 1
            print(f"Generated MultiON trajectory: {folder}", flush=True)
            if args.limit and count >= args.limit:
                break
        if not count:
            parser.error("No MultiON tasks matched the selection")
        return
    geometry = work_dir(root / "geometry" / "lhpr_vln")
    from navinone.trajectory.lhpr import format_task, render, task_records

    successes = 0
    for index, (batch, episode, item) in enumerate(task_records(args.group)):
        scene = item["lh_task"]["Scene"]
        if (args.scene and scene != args.scene) or (args.episode and episode != args.episode):
            continue
        if (out / scene / f"task_{index:04d}").exists():
            raise FileExistsError("Choose a new output directory for this trajectory run")
        task = format_task(batch, episode, item)
        folder = render(task, out, index, args.gpu, geometry)
        if (folder / "spatial_memory.json").is_file():
            if args.panoramas:
                panorama(scene, root, args.gpu)
            successes += 1
            print(f"Generated {episode}: {folder}", flush=True)
        if args.limit and successes >= args.limit:
            break
    if not successes:
        raise SystemExit("No successful trajectories were generated.")
    print(f"Generated {successes} trajectories.")


if __name__ == "__main__":
    main()
