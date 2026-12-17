"""Read-only MultiON task loading and Habitat trajectory recording."""

from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import habitat_sim
import numpy as np
from PIL import Image

from navinone.data_generation.multion_adapter import digest, file_hash, write_json
from navinone.prepare_tasks import read_archive
from navinone.trajectory.common import get_navmesh_from_finder, navmesh_to_navgraph
from navinone.trajectory.dfs_generation import _load_region_graph_from_json
from navinone.trajectory.lhpr import ANNOTATIONS, ARCHIVES, hm3d_split
from navinone.trajectory.multion_core import (
    Config, MultiONEnvironment, VIEWS, execute_planner, geometry_digest,
)


@lru_cache(maxsize=8)
def original_shard(path):
    data = read_archive(path)
    episodes = {str(e["episode_id"]): e for e in data["episodes"]}
    if len(episodes) != len(data["episodes"]):
        raise ValueError(f"Duplicate upstream MultiON task ID: {path}")
    return episodes, data["category_to_task_category_id"]


def task_records(group, scene=None, episode=None):
    if group == "multion_original":
        for patch in read_archive(ARCHIVES / "multion_original.json.gz"):
            pack, scene_id, eid = (patch[k] for k in ("dataset", "scene", "episode_id"))
            if (scene and scene_id != scene) or (episode and eid != episode):
                continue
            shard = Path("data/multion/data") / pack.removesuffix("_train") / "train/content" / f"{scene_id}.json.gz"
            episodes, categories = original_shard(shard)
            if eid not in episodes:
                raise ValueError(f"Missing upstream MultiON episode {pack}/{scene_id}/{eid}")
            source = episodes[eid]
            info = {**source.get("info", {}), "instruction": patch["instruction"],
                    "subtask_instructions": patch["subtask_instructions"]}
            yield pack, scene_id, {**source, "info": info}, categories
    else:
        for pack, contents in read_archive(ARCHIVES / "multion_added.json.gz").items():
            for scene_id, data in contents["scenes"].items():
                if scene and scene_id != scene:
                    continue
                for item in data["episodes"]:
                    if not episode or str(item["episode_id"]) == episode:
                        yield pack, scene_id, item, data["category_to_task_category_id"]


def scene_assets(scene):
    if scene[:5].isdigit():
        parent = hm3d_split(scene)
        name = scene.split("-", 1)[1]
        mesh = parent / f"{name}.basis.navmesh"
        model = parent / f"{name}.basis.glb"
        dataset = "hm3d"
    else:
        parent = Path("data/scenes/mp3d") / scene
        mesh = parent / f"{scene}.navmesh"
        model = parent / f"{scene}.glb"
        dataset = "mp3d"
    return model, mesh, ANNOTATIONS / dataset / scene


def load_scene(scene):
    model, mesh, annotation = scene_assets(scene)
    finder = habitat_sim.PathFinder()
    if not finder.load_nav_mesh(str(mesh)):
        raise ValueError(f"Could not load MultiON navigation mesh: {mesh}")
    vertices, _, _ = get_navmesh_from_finder(finder)
    graph = _load_region_graph_from_json(annotation, vertices)
    if set(graph.tri_to_region) != set(range(len(vertices))):
        raise ValueError(f"Region indices do not cover this navigation mesh: {scene}")
    # Check that the published indices reproduce the connections between rooms.
    adjacency = {rid: set() for rid in graph.tri_to_region.values()}
    for i, neighbors in enumerate(navmesh_to_navgraph(vertices)):
        rid = graph.tri_to_region[i]
        adjacency[rid].update(graph.tri_to_region[j] for j in neighbors if graph.tri_to_region[j] != rid)
    if any(set(graph.adjacency.get(k, ())) != v for k, v in adjacency.items()):
        raise ValueError(f"Region adjacency does not match the navigation mesh: {scene}")
    return model, mesh, graph


def render(pack, scene, episode, categories, output, gpu):
    eid = str(episode["episode_id"])
    if Path(eid).name != eid or eid in ("", ".", ".."):
        raise ValueError("Invalid MultiON episode ID")
    model, mesh, graph = load_scene(scene)
    identity = [pack, scene, eid, "region_dfs"]
    seed = int(digest(identity)[:8], 16) % (2**31)
    objects = Path("data/multion/objects") / ("multion_cyl_objects" if "_CYL_" in pack else "multion_real_objects")
    config = Config(package=pack, scene=scene, episode_id=eid, gpu_id=gpu,
                    object_root=str(objects), seed=seed, planner="region_dfs")
    inputs = {
        "scene_path": str(model), "navmesh_path": str(mesh),
        "region_provenance": {"geometry_sha256": geometry_digest(graph.navmesh_verts)},
        "templates": {name: str(objects / f"{name}.object_config.json") for name in categories},
    }
    destination = output / pack / scene / f"episode_{eid}"
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Trajectory already exists: {destination}")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix=".trajectory-", dir=parent) as tmp:
        pending = Path(tmp) / "episode"
        pending.mkdir()
        env = MultiONEnvironment(config, episode, categories, inputs)
        records, plans, labels = [], [], []
        try:
            def record(obs, event):
                step = event["step"]
                directory = pending / f"{step}_{event['action']}"
                directory.mkdir()
                images = {}
                for view in VIEWS:
                    image = Image.fromarray(obs[view][:, :, :3])
                    path = directory / f"{view}.png"
                    image.save(path, compress_level=1)
                    images[view] = {"path": str(path.relative_to(pending)), "sha256": file_hash(path)}
                rid, _ = graph.get_region_at_pos(event["pose_after"]["position"])
                name = next((r["label"] for r in graph.regions if r["id"] == rid), "unknown")
                labels.append({"step": step, "region_id": rid, "region_name": name})
                records.append({**event, "images": images})

            pose = env.pose()
            record(env.sim.get_sensor_observations(), {
                "step": -1, "action": "stop", "environment_action": None, "goal_index": 0,
                "goal_index_after": 0, "pose_before": pose, "pose_after": pose,
                "found": False, "sub_success": False, "episode_over": False,
            })
            execute_planner(env, graph, config.planner, record, plans)
            if not env.state.success:
                raise RuntimeError(f"MultiON rollout did not reach every goal: {identity}")
        finally:
            env.close()
        meta = {
            "config": asdict(config), "planner": config.planner, "source_episode": episode,
            "observations": records, "success": True, "plans": plans,
            "num_environment_actions": len(records)-1,
        }
        write_json(pending / "trajectory.json", meta)
        sha = file_hash(pending / "trajectory.json")
        write_json(pending / "regions.json", {"identity": identity, "trajectory_sha256": sha,
                                              "observations": labels})
        pending.rename(destination)
    index = output / "trajectory_index.jsonl"
    with index.open("a") as stream:
        stream.write(json.dumps({"identity": identity, "state": "complete",
                                 "trajectory_sha256": sha, "destination": str(destination)}) + "\n")
    return destination
