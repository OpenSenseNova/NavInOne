# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""Capture spatial QA panoramas with the training region sampler."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import habitat_sim
import numpy as np
from PIL import Image

from navinone._runtime.tasks.lhpr_vln.vendor.scene_config import make_cfg, make_setting
from navinone.paths import work_dir
from navinone.trajectory.common import load_navmesh
from navinone.trajectory.lhpr import ANNOTATIONS, HM3D, hm3d_split

TURN_STEP_DEG = 30
TOTAL_TURNS = 12
PANORAMA_STEPS = frozenset(range(TOTAL_TURNS))

def _region_perimeter_edges(mesh_ids: list, navmesh_verts: np.ndarray) -> list:
    """Return the region's perimeter edges as (A, B) pairs of (3,) float arrays.

    An edge is on the perimeter when exactly one triangle of the region uses it,
    i.e. it borders another region, an unsegmented triangle, or the outer navmesh
    boundary. Edges shared by two same-region triangles are interior and excluded.
    The perimeter is what bounds the maximum inscribed circle of the region.
    """
    edge_count: dict = {}
    edge_pts: dict = {}
    for tid in mesh_ids:
        v = navmesh_verts[tid]   # (3, 3)
        for i in range(3):
            a = v[i]
            b = v[(i + 1) % 3]
            ka = tuple(np.round(a, 3))
            kb = tuple(np.round(b, 3))
            key = (ka, kb) if ka <= kb else (kb, ka)
            edge_count[key] = edge_count.get(key, 0) + 1
            if key not in edge_pts:
                edge_pts[key] = (a.astype(np.float64), b.astype(np.float64))
    return [edge_pts[k] for k, c in edge_count.items() if c == 1]

def _min_dist_to_edges(P: np.ndarray,
                       edges_A: np.ndarray,
                       edges_B: np.ndarray) -> float:
    """Minimum point-to-segment distance from P to any edge (A[i], B[i]).

    Args:
        P      : (3,) query point
        edges_A: (N, 3) segment start points
        edges_B: (N, 3) segment end points
    """
    AB = edges_B - edges_A                    # (N, 3)
    AP = P[np.newaxis] - edges_A              # (N, 3)
    ab2 = np.einsum('ij,ij->i', AB, AB)       # (N,)
    ab2 = np.where(ab2 < 1e-12, 1e-12, ab2)
    t   = np.einsum('ij,ij->i', AP, AB) / ab2
    t   = np.clip(t, 0.0, 1.0)
    closest = edges_A + t[:, np.newaxis] * AB  # (N, 3)
    dists   = np.linalg.norm(P[np.newaxis] - closest, axis=1)
    return float(dists.min())

def _triangle_area(v: np.ndarray) -> float:
    """Area of triangle with vertices v (shape (3, 3))."""
    return 0.5 * float(np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0])))

def _xz_in_any_triangle(p_xz: np.ndarray, tris_xz: np.ndarray, eps: float = 1e-6) -> bool:
    """True if the XZ point lies inside any triangle of tris_xz (shape (M, 3, 2))."""
    for tri in tris_xz:
        a, b, c = tri
        v0 = b - a
        v1 = c - a
        v2 = p_xz - a
        den = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(den) < 1e-12:
            continue
        v = (v2[0] * v1[1] - v2[1] * v1[0]) / den
        w = (v0[0] * v2[1] - v0[1] * v2[0]) / den
        u = 1.0 - v - w
        if u >= -eps and v >= -eps and w >= -eps:
            return True
    return False

def _region_sampling_context(
    mesh_ids: list,
    navmesh_verts: np.ndarray,
    rng: np.random.Generator,
):
    """Build the shared geometry needed to sample points inside a region.

    Returns ``(A_arr, B_arr, tris_xz, sample_point)`` where ``A_arr``/``B_arr``
    are the perimeter segment endpoints, ``tris_xz`` the region footprint, and
    ``sample_point()`` draws one area-weighted uniform point on the region
    surface.  Returns None for degenerate regions (no perimeter / zero area).
    """
    perim = _region_perimeter_edges(mesh_ids, navmesh_verts)
    if not perim:
        return None

    A_arr = np.array([e[0] for e in perim], dtype=np.float64)
    B_arr = np.array([e[1] for e in perim], dtype=np.float64)

    tris    = navmesh_verts[mesh_ids].astype(np.float64)   # (M, 3, 3)
    tris_xz = tris[:, :, [0, 2]]                           # (M, 3, 2)
    areas   = np.array([_triangle_area(t) for t in tris], dtype=np.float64)
    total_area = areas.sum()
    if total_area < 1e-12:
        return None
    weights = areas / total_area

    def _sample_point() -> np.ndarray:
        idx = int(rng.choice(len(tris), p=weights))
        v   = tris[idx]
        # Uniform barycentric sampling (Osada et al. 2002)
        r1 = float(np.sqrt(rng.random()))
        r2 = float(rng.random())
        return (1 - r1) * v[0] + r1 * (1 - r2) * v[1] + r1 * r2 * v[2]

    return A_arr, B_arr, tris_xz, _sample_point

def _sample_region_positions(
    mesh_ids: list,
    navmesh_verts: np.ndarray,
    finder,
    rng: np.random.Generator,
    n_samples: int,
    n_candidates: int = 4000,
    min_clearance: float = 0.3,
) -> list:
    """Return up to ``n_samples`` well-spread navigable positions in a region.

    Candidates are drawn area-weighted over the region surface, then filtered to
    those with at least ``min_clearance`` metres to the region perimeter (so the
    agent is not spawned against a wall).  Positions are selected from the
    survivors by farthest-point sampling: the first is the roomiest candidate
    (≈ the maximum-inscribed-circle centre), and each subsequent one maximises
    its distance to the already-chosen set.

    Farthest-point selection rather than plain clearance ranking is what makes
    the scans actually different: the highest-clearance candidates in a room all
    sit on its medial axis, so ranking by clearance alone returns several nearly
    identical viewpoints.

    When too few candidates clear ``min_clearance`` (a narrow region such as a
    hallway), the filter falls back to the roomiest quarter of candidates.

    Returns a list of length 0..n_samples — shorter when the region cannot fit
    that many distinct navigable positions.
    """
    ctx = _region_sampling_context(mesh_ids, navmesh_verts, rng)
    if ctx is None:
        return []
    A_arr, B_arr, _tris_xz, _sample_point = ctx

    pts = np.array([_sample_point() for _ in range(n_candidates)], dtype=np.float64)
    clearance = np.array([_min_dist_to_edges(p, A_arr, B_arr) for p in pts])

    keep = clearance >= min_clearance
    if int(keep.sum()) < n_samples:
        # Region too tight for the nominal clearance floor; keep the roomiest
        # quarter so narrow regions still yield samples.
        keep = clearance >= np.quantile(clearance, 0.75)
    pts, clearance = pts[keep], clearance[keep]
    if len(pts) == 0:
        return []

    chosen: list = []
    # Distance from every candidate to the nearest already-chosen position.
    min_dist = np.full(len(pts), np.inf)
    exhausted = np.zeros(len(pts), dtype=bool)

    while len(chosen) < n_samples:
        # First pick maximises clearance; later picks maximise spread.
        score = (clearance if not chosen else min_dist).astype(np.float64).copy()
        score[exhausted] = -np.inf

        snapped = None
        while True:
            idx = int(np.argmax(score))
            if not np.isfinite(score[idx]):
                return chosen          # every candidate tried
            cand = np.asarray(
                finder.snap_point(pts[idx].astype(np.float32)), dtype=np.float64)
            exhausted[idx] = True
            score[idx] = -np.inf
            if not np.all(np.isfinite(cand)) or not finder.is_navigable(cand):
                continue
            # Snapping can collapse distinct candidates onto the same navmesh
            # point; drop the duplicate rather than emit two identical scans.
            if any(np.linalg.norm(cand - c) < 1e-2 for c in chosen):
                continue
            snapped = cand
            break

        chosen.append(snapped)
        min_dist = np.minimum(min_dist, np.linalg.norm(pts - snapped, axis=1))

    return chosen

def _capture_panorama(
    sim, agent, position: np.ndarray,
    panorama_steps: frozenset = PANORAMA_STEPS,
) -> dict:
    """Teleport agent to position, spin 360°, return front-camera RGB images.

    Returns {yaw_deg: img, ...} where each image is a (H, W, 3) uint8 ndarray
    and keys are relative yaw offsets (degrees) from the initial facing direction.
    Only the front camera (offset=0°) is captured; left/right cameras are ignored.

    Args:
        panorama_steps: set of rotation-step indices (0–11) at which to capture.
    """
    import habitat_sim

    state          = habitat_sim.AgentState()
    state.position = position.astype(np.float32)
    agent.set_state(state)

    panorama: dict[int, np.ndarray] = {}
    current_rel_yaw = 0

    # Capture initial observation (step k=0), then spin 12 times.
    obs = sim.get_sensor_observations()
    for k in range(TOTAL_TURNS):
        if k in panorama_steps:
            rgba = obs['color_sensor_f']    # (H, W, 4)
            panorama[current_rel_yaw] = rgba[:, :, :3].copy()

        obs = sim.step('turn_left')         # rotate 30°; obs is AFTER rotation
        current_rel_yaw = (current_rel_yaw + TURN_STEP_DEG) % 360

    return panorama

def _sanitize_name(s: str) -> str:
    for ch in ('/', '\\', ':', '*', '?', '"', '<', '>', '|', ' '):
        s = s.replace(ch, '_')
    return s.strip('_')[:80]
def generate(scene, root, gpu, samples=4):
    """Capture 12 aligned views at each sampled position in each region."""
    is_hm3d = scene[:5].isdigit()
    dataset = "hm3d" if is_hm3d else "mp3d"
    if is_hm3d:
        model = hm3d_split(scene)
        mesh = model / f"{scene.split('-', 1)[1]}.basis.navmesh"
        cached = root / "geometry/lhpr_vln" / scene / f"{scene}.lhvln.navmesh"
        if cached.is_file():
            mesh = cached
        config = str(HM3D / "hm3d_annotated_basis.scene_dataset_config.json")
    else:
        model = Path("data/scenes/mp3d") / scene / f"{scene}.glb"
        mesh = model.with_suffix(".navmesh")
        config = None
    regions = json.loads((ANNOTATIONS / dataset / scene / "region_segmentation.json").read_text())["regions"]
    output = root / "panoramas" / dataset / scene
    if output.is_dir() and any(output.glob("*/sample_*/metadata.json")):
        return
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a fresh panorama directory: {output}")
    parent = work_dir(output.parent)
    verts, _, _ = load_navmesh(str(mesh))
    settings = make_setting(str(model), config, "spot", sensors={"rgb": ["front"]})
    if config is None:
        settings.pop("scene_dataset", None)
    sim = habitat_sim.Simulator(make_cfg(settings, gpu_device_id=gpu))
    try:
        if not sim.pathfinder.load_nav_mesh(str(mesh)):
            raise ValueError(f"Could not load panorama mesh: {mesh}")
        agent = sim.get_agent(0)
        with TemporaryDirectory(prefix=".panorama-", dir=parent) as tmp:
            stage = Path(tmp) / "scene"
            for key, region in sorted(regions.items(), key=lambda entry: int(entry[0])):
                positions = _sample_region_positions(
                    region["mesh_ids"], verts, sim.pathfinder,
                    np.random.default_rng([42, int(key)]), samples,
                )
                for i, position in enumerate(positions):
                    folder = stage / f"{key}_{_sanitize_name(region['name'])}" / f"sample_{i:03d}"
                    folder.mkdir(parents=True, exist_ok=True)
                    images = _capture_panorama(sim, agent, position)
                    for yaw, image in images.items():
                        Image.fromarray(image).save(folder / f"yaw_{yaw:03d}.png", compress_level=1)
                    (folder / "metadata.json").write_text(json.dumps({
                        "scene_id": scene, "region_id": key, "region_name": region["name"],
                        "position": position.tolist(), "panorama_yaws_deg": sorted(images),
                        "sample_index": i,
                    }) + "\n")
            if not stage.is_dir():
                raise ValueError(f"No valid panorama positions in {scene}")
            stage.rename(output)
    finally:
        sim.close()
