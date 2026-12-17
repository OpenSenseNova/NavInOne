# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Navmesh → region-name lookup, vendored for the LHPR-VLN bridge.

This module runs **inside the habitat_sim conda env** (the bridge subprocess),
so ``habitat_sim`` is importable here even though the EASI host process has no
``habitat_sim``. It maps a 3D world position to the ground-truth region name
(e.g. "bedroom", "staircase") used by the GT Spatial Memory Graph task.

Two pieces are copied verbatim (numpy-only) from
``dfs_vln_traj_gen/utils.py`` so the behaviour matches the trajectory-gen
pipeline that produced ``region_segmentation.json``:

* ``load_navmesh`` — read a recast ``.navmesh`` into ``(T, 3, 3)`` triangle
  vertices via habitat's ``PathFinder``.
* ``pos_to_triangle_id`` — robust pos → triangle index (XZ point-in-triangle
  with interpolated-height disambiguation, plus a true nearest-triangle
  fallback).

IMPORTANT: the triangle ids in ``region_segmentation.json`` (the ``mesh_ids``
lists) are only valid against the *exact* ``<scene_id>.lhvln.navmesh`` that was
used to build them (recomputed with agent_height=1.5, radius=0.1,
cell_size=0.05). That navmesh — NOT the simulator's default pathfinder navmesh —
must be the one loaded here, or the triangle numbering will not line up.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


def load_navmesh(navmesh_path: str):
    """Load a recast navmesh into ``(T, 3, 3)`` triangle vertices.

    Vendored from ``dfs_vln_traj_gen/utils.py:load_navmesh``. Uses habitat's
    ``PathFinder`` (imported lazily so this module is importable for unit tests
    that only touch the pure-numpy helpers).
    """
    from habitat_sim.nav import PathFinder

    finder = PathFinder()
    finder.load_nav_mesh(navmesh_path)
    verts = finder.build_navmesh_vertices()
    verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3, 3)
    return verts


def pos_to_triangle_id(pos, navmesh_verts: np.ndarray, eps: float = 1e-6) -> int:
    """Return the triangle index in ``navmesh_verts`` best matching a 3D point.

    Vendored verbatim from ``dfs_vln_traj_gen/utils.py:pos_to_triangle_id``
    (pure numpy). Logic:
      1. Project triangles + point to the XZ plane, robust point-in-triangle.
      2. Among containing triangles, pick the one whose interpolated surface Y
         at (x, z) is closest to the point's Y (resolves stacked floors/slopes).
      3. If none contain the point, fall back to the true nearest 3D triangle.
    """
    pos = np.asarray(pos, dtype=np.float64)
    tris = np.asarray(navmesh_verts, dtype=np.float64)

    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError(f"navmesh_verts must have shape (T, 3, 3), got {tris.shape}")

    p = pos
    px, py, pz = p
    q = np.array([px, pz], dtype=np.float64)  # XZ projection

    # ---------- helpers ----------
    def cross2(a: np.ndarray, b: np.ndarray) -> float:
        return a[0] * b[1] - a[1] * b[0]

    def barycentric_2d(q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
        v0 = b - a
        v1 = c - a
        v2 = q - a
        den = cross2(v0, v1)
        if abs(den) < eps:
            return 0.0, 0.0, 0.0, False
        v = cross2(v2, v1) / den
        w = cross2(v0, v2) / den
        u = 1.0 - v - w
        return u, v, w, True

    def point_segment_distance_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        denom = np.dot(ab, ab)
        if denom < eps:
            return float(np.dot(p - a, p - a))
        t = np.dot(p - a, ab) / denom
        t = np.clip(t, 0.0, 1.0)
        proj = a + t * ab
        d = p - proj
        return float(np.dot(d, d))

    def point_triangle_distance_sq(p: np.ndarray, tri: np.ndarray) -> float:
        a, b, c = tri
        ab = b - a
        ac = c - a
        ap = p - a

        n = np.cross(ab, ac)
        n_norm_sq = np.dot(n, n)
        if n_norm_sq < eps:
            return min(
                point_segment_distance_sq(p, a, b),
                point_segment_distance_sq(p, b, c),
                point_segment_distance_sq(p, c, a),
            )

        dist_plane = np.dot(ap, n) / np.sqrt(n_norm_sq)
        p_proj = p - (np.dot(ap, n) / n_norm_sq) * n

        v0 = ab
        v1 = ac
        v2 = p_proj - a
        d00 = np.dot(v0, v0)
        d01 = np.dot(v0, v1)
        d11 = np.dot(v1, v1)
        d20 = np.dot(v2, v0)
        d21 = np.dot(v2, v1)
        denom = d00 * d11 - d01 * d01

        if abs(denom) >= eps:
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            if u >= -eps and v >= -eps and w >= -eps:
                return float(dist_plane * dist_plane)

        return min(
            point_segment_distance_sq(p, a, b),
            point_segment_distance_sq(p, b, c),
            point_segment_distance_sq(p, c, a),
        )

    # ---------- main selection by XZ containment + interpolated surface Y ----------
    candidates = []
    for i, tri in enumerate(tris):
        a3, b3, c3 = tri
        a2 = a3[[0, 2]]
        b2 = b3[[0, 2]]
        c2 = c3[[0, 2]]

        u, v, w, valid = barycentric_2d(q, a2, b2, c2)
        if not valid:
            continue

        if u >= -eps and v >= -eps and w >= -eps:
            y_hat = u * a3[1] + v * b3[1] + w * c3[1]
            candidates.append((abs(y_hat - py), i))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return int(candidates[0][1])

    # ---------- robust fallback: true nearest 3D triangle ----------
    best_idx = -1
    best_dist_sq = float("inf")
    for i, tri in enumerate(tris):
        d2 = point_triangle_distance_sq(p, tri)
        if d2 < best_dist_sq:
            best_dist_sq = d2
            best_idx = i

    return int(best_idx)


class RegionMap:
    """Maps a 3D world position to a ground-truth region name for one scene.

    Loads the scene's recomputed ``<scene_id>.lhvln.navmesh`` (whose triangle
    ordering matches ``region_segmentation.json``) and inverts the per-region
    ``mesh_ids`` lists into a ``triangle_id -> region_name`` table.

    Construct via :meth:`from_scene` which resolves the conventional file paths
    under a ``scene_outputs`` directory and returns ``None`` (with a warning)
    when the required files are missing — callers treat that as "region lookup
    disabled for this episode" (every position resolves to ``"unknown"``).
    """

    UNKNOWN = "unknown"

    def __init__(
        self,
        navmesh_verts: np.ndarray,
        tri_to_region: dict[int, str],
        tri_to_region_id: dict[int, str] | None = None,
    ):
        self._verts = navmesh_verts
        self._tri_to_region = tri_to_region
        self._tri_to_region_id = tri_to_region_id or {}

    @classmethod
    def from_scene(cls, scene_outputs_dir: str, scene_id: str) -> "RegionMap | None":
        """Build a RegionMap for ``scene_id`` under ``scene_outputs_dir``.

        Expects ``<dir>/<scene_id>/<scene_id>.lhvln.navmesh`` and
        ``<dir>/<scene_id>/region_segmentation.json``. Returns ``None`` if
        either is absent or fails to load (graceful degradation).
        """
        scene_dir = Path(scene_outputs_dir) / scene_id
        navmesh_path = scene_dir / f"{scene_id}.lhvln.navmesh"
        region_json_path = scene_dir / "region_segmentation.json"

        if not navmesh_path.exists() or not region_json_path.exists():
            logger.warning(
                "RegionMap disabled for scene %s: missing %s",
                scene_id,
                "navmesh" if not navmesh_path.exists() else "region_segmentation.json",
            )
            return None

        try:
            verts = load_navmesh(str(navmesh_path))
            with open(region_json_path) as f:
                region_data = json.load(f)
        except Exception as e:  # noqa: BLE001 — degrade rather than crash the episode
            logger.warning("RegionMap failed to load scene %s: %s", scene_id, e)
            return None

        # Invert regions -> {triangle_id: region_name}. region_segmentation.json
        # schema: {"regions": {"<id>": {"name": str, "mesh_ids": [int, ...]}, ...},
        #          "region_graph": {...}}
        tri_to_region: dict[int, str] = {}
        tri_to_region_id: dict[int, str] = {}
        for region_id, info in region_data.get("regions", {}).items():
            name = info.get("name", cls.UNKNOWN)
            for tri_id in info.get("mesh_ids", []):
                tri_to_region[int(tri_id)] = name
                tri_to_region_id[int(tri_id)] = str(region_id)

        if not tri_to_region:
            logger.warning(
                "RegionMap for scene %s has no mesh_ids; disabling", scene_id,
            )
            return None

        return cls(verts, tri_to_region, tri_to_region_id)

    def region_info_at(self, pos) -> tuple[str | None, str]:
        """Return ``(GT region instance id, region name)`` at ``pos``.

        The instance id is scene-local and is intentionally kept separate
        from the semantic name: one scene can contain several distinct rooms
        with the same name. Unmapped/off-mesh positions return
        ``(None, "unknown")``.
        """
        try:
            tri_id = pos_to_triangle_id(pos, self._verts)
        except Exception as e:  # noqa: BLE001
            logger.debug("pos_to_triangle_id failed for pos=%s: %s", pos, e)
            return None, self.UNKNOWN
        region_name = self._tri_to_region.get(tri_id, self.UNKNOWN)
        return self._tri_to_region_id.get(tri_id), region_name

    def region_at(self, pos) -> str:
        """Return the region name at world position ``pos`` (or ``"unknown"``)."""
        return self.region_info_at(pos)[1]
