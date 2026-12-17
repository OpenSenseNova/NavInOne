"""Adapt LHPR-VLN task archives and Habitat observations to the region DFS planner."""

from copy import deepcopy
import math
from pathlib import Path
import re
from types import SimpleNamespace

import habitat_sim
from habitat_sim.utils.common import quat_from_coeffs
import numpy as np
from PIL import Image

from navinone._runtime.tasks.lhpr_vln.vendor.scene_config import make_cfg, make_setting
from navinone.data_generation.layout import LHPR_ADDED_SHARDS, lhpr_added_source
from navinone.prepare_tasks import read_archive

HM3D = Path("data/scenes/hm3d")
ANNOTATIONS = Path("data/navinone_spatial/region_topology")
ARCHIVES = Path("data/navinone_spatial/tasks/train")


def task_records(group):
    if group == "lhpr_vln_original":
        for batch, episodes in read_archive(ARCHIVES / "lhpr_vln_original.json.gz").items():
            for episode, item in episodes.items():
                yield batch, episode, item
    else:
        added = {source: [] for source in LHPR_ADDED_SHARDS}
        for episode, item in read_archive(ARCHIVES / "lhpr_vln_added.json.gz").items():
            added[lhpr_added_source(episode)].append(("batch_train", episode, item))
        # Preserve each source's original episode order in the shared directory.
        for records in added.values():
            yield from records


def format_task(batch, episode, item):
    from navinone.trajectory.dfs_generation import _build_subtask_prompts

    task = deepcopy(item["lh_task"])
    targets = [re.fullmatch(r"Move_to\('(.+)_(\d+)'\)", s)
               for s in task["Subtask list"] if s.startswith("Move_to(")]
    if not targets or any(target is None for target in targets):
        raise ValueError(f"Missing object/region targets in {episode}")
    task["Room"] = [obj[1].split(": ", 1)[-1] for obj in task["Object"]]
    task["Object"] = [target[1] for target in targets]
    task["Region"] = [target[2] for target in targets]
    task["Batch"] = "/" + batch
    task["Episode"] = episode
    task["Subtask prompts"] = _build_subtask_prompts(task, item["st_task"])
    return task


def hm3d_split(scene):
    for split in ("train", "val"):
        folder = HM3D / split / scene
        if folder.is_dir():
            return folder
    raise FileNotFoundError(f"Missing upstream HM3D asset for {scene}")


def save_views(observations, action, save_path, step, object_name):
    directory = Path(save_path) / "temp" / f"{step}_{action}_for_{object_name.replace('/', '')}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, suffix in (("left", "l"), ("front", "f"), ("right", "r")):
        rgb = Image.fromarray(observations[f"color_sensor_{suffix}"][:, :, :3])
        rgb.save(directory / f"{name}.jpg", quality=95, subsampling=0)


class Scene:
    """Small simulator interface used by the recorded region DFS planner."""

    def __init__(self, task, args):
        self.scene_id = task["Scene"]
        self.dataset = "hm3d" if self.scene_id[:5].isdigit() else "mp3d"
        if self.dataset == "hm3d":
            model = hm3d_split(self.scene_id)
            scene_config = str(HM3D / "hm3d_annotated_basis.scene_dataset_config.json")
        else:
            model = Path("data/scenes/mp3d") / self.scene_id / f"{self.scene_id}.glb"
            scene_config = None
        settings = make_setting(str(model), scene_config, task["Robot"],
                                sensors={"rgb": ["left", "front", "right"]})
        if scene_config is None:
            settings.pop("scene_dataset", None)
        self.sim = habitat_sim.Simulator(make_cfg(settings, gpu_device_id=args.gpu_id))
        try:
            self.pathfinder = self.sim.pathfinder
            self.agent = self.sim.get_agent(0)
            self.follower = habitat_sim.nav.GreedyGeodesicFollower(
                self.pathfinder, self.agent, goal_radius=args.success_dis,
                stop_key="stop", forward_key="move_forward", left_key="turn_left",
                right_key="turn_right",
            )
        except BaseException:
            self.sim.close()
            raise

    def set_state(self, position, rotation):
        state = habitat_sim.AgentState()
        state.position = position
        state.rotation = quat_from_coeffs(np.asarray([*rotation[1:], rotation[0]], dtype=np.float32))
        self.agent.set_state(state)
        self.observations = self.sim.get_sensor_observations()

    def target_position(self, task, index, name, region_id):
        from navinone.trajectory.common import get_snap_pos_for_obj_in_region

        targets = task.get("Target semantic ids")
        if targets is None:
            return get_snap_pos_for_obj_in_region(self, name, region_id)
        target = str(targets[index])
        for region in self.sim.semantic_scene.regions:
            if region is None:
                continue
            for obj in region.objects:
                if obj is not None and str(obj.id).rsplit("_", 1)[-1] == target:
                    point = np.asarray(self.pathfinder.snap_point(obj.aabb.center), dtype=np.float32)
                    if np.isfinite(point).all():
                        return point
                    raise ValueError(f"Semantic target is not on the navigation mesh: {target}")
        raise ValueError(f"Semantic target not found in {self.scene_id}: {target}")

    def geodesic_distance(self, destinations):
        start = np.asarray(self.agent.get_state().position, dtype=np.float32)
        best = (math.inf, destinations[0])
        for destination in destinations:
            path = habitat_sim.nav.ShortestPath()
            path.requested_start = start
            path.requested_end = np.asarray(destination, dtype=np.float32)
            if self.pathfinder.find_path(path) and path.geodesic_distance < best[0]:
                best = (path.geodesic_distance, destination)
        return best


def render(task, output, index, gpu_id, geometry):
    from navinone.trajectory.dfs_generation import run_task

    scene = task["Scene"]
    scene_work = geometry / scene
    scene_work.mkdir(parents=True, exist_ok=True)
    link = scene_work / "region_segmentation.json"
    if not link.exists():
        # The planner only reads annotations; generated navmeshes are cached separately.
        link.write_bytes((ANNOTATIONS / ("hm3d" if scene[:5].isdigit() else "mp3d") / scene / link.name).read_bytes())
    args = SimpleNamespace(
        gpu_id=gpu_id, success_dis=0.25, max_step=2500, mode="region",
        scene_outputs_dir=geometry, topo=False, recompute_navmesh=False,
    )
    run_task(task, args, str(output), render_video=False, task_index=index)
    return output / scene / f"task_{index:04d}" / "success" / "trial_1"
