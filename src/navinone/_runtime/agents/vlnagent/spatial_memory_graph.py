# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""SpatialMemoryGraph — vendored from agent4vln/NavModel/Spatial_Memory_Graph.py.

Lightweight in-memory region graph used by VLNAgent for long-term spatial
memory. Tracks named regions, undirected adjacency, the current node, and
a trajectory list (chronological). Supports BFS shortest-path between
named regions and a structured text rendering for MLLM prompts.

Upstream typo (``SpatialMemroyGraph``) corrected to ``SpatialMemoryGraph``.
Behavior is otherwise byte-for-byte identical to upstream.
"""
from __future__ import annotations

from collections import deque
from typing import Any


class SpatialMemoryGraph:
    def __init__(self, region_name: str, visual_observations: list[Any]):
        self.regions: dict[int, dict[str, Any]] = {
            0: {
                "name": region_name,
                "imgs": visual_observations,
            },
        }
        self.adjacent_list: dict[int, list[int]] = {0: []}
        self.current_region_id: int = 0
        self.trajectory: list[int] = [0]
        self._next_id: int = 1

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> "SpatialMemoryGraph":
        """Restore a graph from a training ``spatial_memory.json`` snapshot."""
        regions = {
            int(rid): dict(info)
            for rid, info in snapshot.get("regions", {}).items()
        }
        if not regions:
            raise ValueError("Spatial memory snapshot has no regions")

        graph = cls.__new__(cls)
        graph.regions = regions
        graph.adjacent_list = {
            int(rid): [int(n) for n in neighbors]
            for rid, neighbors in snapshot.get("adjacent_list", {}).items()
        }
        graph.current_region_id = int(snapshot["current_region_id"])
        graph.trajectory = [int(rid) for rid in snapshot.get("trajectory", [])]
        graph._next_id = max(regions) + 1

        for rid in regions:
            graph.adjacent_list.setdefault(rid, [])
        if graph.current_region_id not in graph.regions:
            raise ValueError(
                "Spatial memory snapshot current_region_id is not in regions: "
                f"{graph.current_region_id}"
            )
        if not graph.trajectory:
            graph.trajectory = [graph.current_region_id]
        return graph

    def add_node(
        self,
        region_name: str,
        visual_observations: list[Any],
        from_region_id: int | None = None,
    ) -> int:
        if from_region_id is None:
            from_region_id = self.current_region_id

        new_id = self._next_id
        self._next_id += 1
        self.regions[new_id] = {"name": region_name, "imgs": visual_observations}
        self.adjacent_list[new_id] = []

        if from_region_id in self.regions:
            self.adjacent_list[from_region_id].append(new_id)
            self.adjacent_list[new_id].append(from_region_id)

        self.current_region_id = new_id
        self.trajectory.append(new_id)
        return new_id

    def merge_nodes(self, region_id1: int, region_id2: int) -> None:
        if region_id1 not in self.regions or region_id2 not in self.regions:
            return
        if region_id1 == region_id2:
            return

        # region_id1 absorbs region_id2's images
        self.regions[region_id1]["imgs"].extend(self.regions[region_id2]["imgs"])

        # Redirect all edges from region_id2 to region_id1
        for neighbor in self.adjacent_list[region_id2]:
            if neighbor == region_id1:
                continue
            if neighbor not in self.adjacent_list[region_id1]:
                self.adjacent_list[region_id1].append(neighbor)
            adj = self.adjacent_list[neighbor]
            if region_id2 in adj:
                adj.remove(region_id2)
            if region_id1 not in adj:
                adj.append(region_id1)

        # Remove the back-edge to region_id2 from region_id1 if it exists
        if region_id2 in self.adjacent_list[region_id1]:
            self.adjacent_list[region_id1].remove(region_id2)

        del self.regions[region_id2]
        del self.adjacent_list[region_id2]

        if self.current_region_id == region_id2:
            self.current_region_id = region_id1

        self.trajectory = [
            region_id1 if r == region_id2 else r for r in self.trajectory
        ]

    def query_by_name(self, region_name: str) -> list[int]:
        return [rid for rid, info in self.regions.items() if info["name"] == region_name]

    def shortest_path(self, target_region_name: str) -> list[int]:
        targets = set(self.query_by_name(target_region_name))
        if not targets:
            return []

        start = self.current_region_id
        if start in targets:
            return [start]

        queue: deque[list[int]] = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            node = path[-1]
            for neighbor in self.adjacent_list.get(node, []):
                if neighbor in visited:
                    continue
                new_path = path + [neighbor]
                if neighbor in targets:
                    return new_path
                visited.add(neighbor)
                queue.append(new_path)

        return []

    def to_memory_text(self) -> str:
        """Serialize spatial memory as structured text for MLLM long-term memory input."""

        def region_label(rid: int) -> str:
            name = self.regions[rid]["name"] if rid in self.regions else f"<deleted:{rid}>"
            return f"[{rid}] {name}"

        # Current position and neighbors
        cur_label = region_label(self.current_region_id)
        neighbors = self.adjacent_list.get(self.current_region_id, [])
        neighbor_str = ", ".join(region_label(n) for n in neighbors) if neighbors else "none"

        # Explored map with adjacency
        map_lines = []
        for rid in sorted(self.regions):
            adj = self.adjacent_list.get(rid, [])
            adj_str = ", ".join(region_label(n) for n in adj) if adj else "none"
            here = "  <- you are here" if rid == self.current_region_id else ""
            map_lines.append(f"  {region_label(rid):<28} -> {adj_str}{here}")

        # Walk history: collapse consecutive duplicates into name(xN)
        history_parts: list[tuple[str, int]] = []
        for rid in self.trajectory:
            name = self.regions[rid]["name"] if rid in self.regions else f"<deleted:{rid}>"
            if history_parts and history_parts[-1][0] == name:
                history_parts[-1] = (name, history_parts[-1][1] + 1)
            else:
                history_parts.append((name, 1))
        history_str = " -> ".join(
            name if count == 1 else f"{name}(x{count})"
            for name, count in history_parts
        )

        return (
            "[Spatial Memory]\n"
            f"Current: {cur_label}\n"
            f"Neighbors: {neighbor_str}\n"
            "\n"
            f"Explored Map ({len(self.regions)} regions):\n"
            + "\n".join(map_lines)
            + "\n\n"
            f"Walk history: {history_str}"
        )

    def __str__(self) -> str:
        """Render as prompt-ready text. Lets prompt builders that call
        ``str(memory.spatial_memory)`` (the default
        ``LHPRVLNSpatialMemoryPromptBuilder._render_spatial_memory``) surface
        the graph without a bespoke renderer. Only region names / adjacency /
        history are emitted — never the stored image paths."""
        return self.to_memory_text()
