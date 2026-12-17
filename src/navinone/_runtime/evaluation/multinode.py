# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Multi-node coordination primitives.

Pure-stdlib helpers used by EvaluationRunner / ParallelRunner when
``num_nodes > 1``. The protocol is sentinel-file based:

    <run_dir>/.nodes_done/node{K}.done     # one per finished node
    <run_dir>/.finalize.lock               # serializes finalization across nodes
    <run_dir>/.finalize.done               # records {kind, nodes, num_nodes}

All finalization flows through ``_finalize_locked`` under ``_finalize_lock`` —
a cross-host mutex built on atomic ``os.link`` (not ``fcntl.flock``, which does
not hold across hosts on FUSE/NFS); the monotonic ``.finalize.done`` marker is
the correctness backstop (a complete summary is never downgraded to partial).
It is exposed as ``try_finalize`` (force=False — happy-path winner
plus late-arrival upgrade of a prior forced-partial) and ``force_finalize``
(force=True — the coordinator-timeout path that writes a loud partial
summary). The ``.finalize.done`` marker records which nodes were present and
whether the result was ``complete`` or ``forced_partial``; a straggler that
finishes later re-enters ``try_finalize``, sees its node set has grown past
the marker, and re-aggregates in place — upgrading a partial to complete.

Atomic writes use tmp-file + ``os.replace`` (POSIX) so partial files are
never observed by peer nodes; cross-process safety relies on shared
filesystems that honor POSIX advisory locking.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable

from navinone._runtime.core.episode import EpisodeRecord
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


@dataclasses.dataclass
class FinalizeInfo:
    """Outcome metadata passed to the finalize callback."""

    kind: str  # "complete" | "forced_partial"
    present_nodes: list[int]
    missing_nodes: list[int]
    num_nodes: int


def present_nodes(nodes_done_dir: Path) -> list[int]:
    """Return sorted node indices parsed from ``node{K}.done`` filenames.

    Returns an empty list if the directory does not exist. Never raises.
    """
    if not nodes_done_dir.is_dir():
        return []
    found: list[int] = []
    for p in nodes_done_dir.glob("node*.done"):
        m = re.fullmatch(r"node(\d+)\.done", p.name)
        if m:
            found.append(int(m.group(1)))
    return sorted(found)


def write_json_atomic(path: Path, obj: dict, indent: int | None = None) -> None:
    """Atomically write ``obj`` as JSON to ``path`` (tmp-file + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(obj, indent=indent))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


def _read_marker(run_dir: Path) -> dict | None:
    """Read ``.finalize.done`` and return the parsed dict, or None if absent/corrupt."""
    marker = run_dir / ".finalize.done"
    if not marker.is_file():
        return None
    try:
        return json.loads(marker.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Finalize marker unreadable (%s) — treating as absent", exc)
        return None


def write_sentinel(nodes_done_dir: Path, node_idx: int) -> None:
    """Atomically create ``<nodes_done_dir>/node{K}.done``.

    Idempotent: writing the same sentinel twice is a no-op (replace overwrites).
    Uses tmp-file + ``os.replace`` so partial files are never visible to peers.
    """
    nodes_done_dir.mkdir(parents=True, exist_ok=True)
    target = nodes_done_dir / f"node{node_idx}.done"
    fd, tmp_path = tempfile.mkstemp(
        prefix=f"node{node_idx}.", suffix=".tmp", dir=str(nodes_done_dir)
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"node_idx": node_idx, "ts": time.time()}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        logger.trace("Sentinel written: %s", target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


def count_sentinels(nodes_done_dir: Path) -> int:
    """Count files matching ``node*.done`` under ``nodes_done_dir``.

    Returns 0 if the directory does not exist.
    """
    if not nodes_done_dir.is_dir():
        return 0
    return sum(1 for p in nodes_done_dir.glob("node*.done") if p.is_file())


@contextlib.contextmanager
def _finalize_lock(lock_path: Path, stale_after_s: float = 300.0, poll_s: float = 0.5):
    """Cross-host finalize mutex via atomic ``os.link`` (flock-free).

    ``fcntl.flock`` does not hold across hosts on FUSE/NFS mounts; finalize runs
    cross-host, so we acquire by linking a unique temp file onto ``lock_path``
    (``os.link`` is no-clobber and serialized by the FS metadata server, like the
    claim coordinator). A lock older than ``stale_after_s`` is assumed orphaned
    by a crashed holder and stolen. The monotonic ``.finalize.done`` marker
    backstops any steal race so a stolen lock can never downgrade a complete
    summary.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_path.parent / f".{lock_path.name}.{os.getpid()}.{uuid.uuid4().hex}"
    tmp.write_text(json.dumps({"pid": os.getpid(), "ts": time.time()}))
    try:
        while True:
            try:
                os.link(tmp, lock_path)
                break
            except FileExistsError:
                try:
                    age = time.time() - lock_path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > stale_after_s:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(lock_path)
                    continue
                time.sleep(poll_s)
        try:
            yield
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(lock_path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def _finalize_locked(
    run_dir: Path,
    nodes_done_dir: Path,
    num_nodes: int,
    finalize_fn: Callable[["FinalizeInfo"], None],
    force: bool,
) -> bool:
    """Core finalization decision table. Caller MUST hold the finalize lock.

    Returns True iff this call ran ``finalize_fn`` (i.e. (re)aggregated).
    """
    present = present_nodes(nodes_done_dir)
    marker = _read_marker(run_dir)
    marker_kind = marker.get("kind") if marker else None
    marker_nodes = set(marker.get("nodes", [])) if marker else set()
    complete = len(present) >= num_nodes

    if complete:
        if marker_kind == "complete":
            logger.trace("Finalize: already complete — no-op")
            return False
        info = FinalizeInfo(
            kind="complete",
            present_nodes=present,
            missing_nodes=[],
            num_nodes=num_nodes,
        )
        logger.info(
            "Finalize: all %d nodes present — aggregating complete summary",
            num_nodes,
        )
    else:
        if not force:
            logger.trace(
                "Finalize: %d/%d nodes present, not forced — waiting",
                len(present), num_nodes,
            )
            return False
        if marker_kind == "complete":
            # A complete marker is immutable: a prior call already aggregated
            # every node. Only reachable if sentinels were removed after a
            # complete finalize (e.g. manual cleanup) — never downgrade it.
            logger.trace("Finalize: marker already complete — no-op despite force")
            return False
        if marker_kind == "forced_partial" and not (set(present) > marker_nodes):
            logger.trace("Finalize: forced partial unchanged — no-op")
            return False
        missing = sorted(set(range(num_nodes)) - set(present))
        info = FinalizeInfo(
            kind="forced_partial",
            present_nodes=present,
            missing_nodes=missing,
            num_nodes=num_nodes,
        )
        logger.warning(
            "Finalize: writing PARTIAL summary — %d/%d nodes present, missing %s",
            len(present), num_nodes, missing,
        )

    finalize_fn(info)
    write_json_atomic(
        run_dir / ".finalize.done",
        {
            "ts": time.time(),
            "kind": info.kind,
            "nodes": present,
            "num_nodes": num_nodes,
        },
    )
    return True


def try_finalize(
    run_dir: Path,
    nodes_done_dir: Path,
    num_nodes: int,
    finalize_fn: Callable[["FinalizeInfo"], None],
) -> bool:
    """Finalize iff all nodes are present, or upgrade a prior forced-partial.

    Happy-path winner + late-arrival upgrade (force=False). Serialized via
    ``_finalize_lock`` (os.link) on ``<run_dir>/.finalize.lock``. Returns True
    iff this caller ran the finalizer.
    """
    with _finalize_lock(run_dir / ".finalize.lock"):
        return _finalize_locked(
            run_dir, nodes_done_dir, num_nodes, finalize_fn, force=False
        )


def force_finalize(
    run_dir: Path,
    nodes_done_dir: Path,
    num_nodes: int,
    finalize_fn: Callable[["FinalizeInfo"], None],
) -> bool:
    """Force a (possibly partial) finalize after a coordinator timeout (force=True).

    Re-aggregates and improves a prior forced-partial when more nodes have
    arrived. Serialized via the same ``.finalize.lock``. Returns True iff this
    caller ran the finalizer.
    """
    with _finalize_lock(run_dir / ".finalize.lock"):
        return _finalize_locked(
            run_dir, nodes_done_dir, num_nodes, finalize_fn, force=True
        )


def wait_for_stragglers(
    nodes_done_dir: Path,
    num_nodes: int,
    timeout_s: float,
    poll_interval_s: float = 5.0,
) -> int:
    """Poll ``nodes_done_dir`` until all ``num_nodes`` sentinels are present.

    ``timeout_s <= 0`` means wait forever (the default coordinator behavior):
    return only once all sentinels are present. With a positive ``timeout_s``,
    return the current (possibly partial) count once the deadline passes.
    """
    infinite = timeout_s <= 0
    deadline = None if infinite else time.monotonic() + timeout_s
    while True:
        count = count_sentinels(nodes_done_dir)
        if count >= num_nodes:
            return count
        if not infinite and time.monotonic() >= deadline:
            return count
        time.sleep(poll_interval_s)


def load_all_records_from_disk(run_dir: Path) -> list[EpisodeRecord]:
    """Reconstruct ``EpisodeRecord``s from every ``episodes/*/result.json``.

    Used by the last-out finalizer to aggregate across nodes when peer
    in-memory results aren't available. Files that fail to parse are
    skipped with a warning so a single corrupt result doesn't sink the
    whole aggregation.
    """
    episodes_dir = Path(run_dir) / "episodes"
    records: list[EpisodeRecord] = []
    if not episodes_dir.is_dir():
        logger.warning("load_all_records_from_disk: no episodes dir at %s", episodes_dir)
        return records
    for ep_dir in sorted(episodes_dir.iterdir()):
        if not ep_dir.is_dir():
            continue
        result_path = ep_dir / "result.json"
        if not result_path.is_file():
            logger.warning(
                "load_all_records_from_disk: skipping %s (no result.json)",
                ep_dir.name,
            )
            continue
        try:
            episode_results = json.loads(result_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "load_all_records_from_disk: skipping corrupt %s (%s)",
                ep_dir.name, exc,
            )
            continue
        trajectory: list[dict] = []
        traj_path = ep_dir / "trajectory.jsonl"
        if traj_path.is_file():
            try:
                for line in traj_path.read_text().splitlines():
                    line = line.strip()
                    if line:
                        trajectory.append(json.loads(line))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning(
                    "load_all_records_from_disk: trajectory unreadable for %s (%s)",
                    ep_dir.name, exc,
                )
        # Folder format: ``{dataset_idx:03d}_{episode_id}``
        dataset_idx_str, _, episode_id = ep_dir.name.partition("_")
        try:
            dataset_idx = int(dataset_idx_str)
        except ValueError:
            dataset_idx = -1
        episode = {"_dataset_index": dataset_idx, "episode_id": episode_id}
        records.append(EpisodeRecord(
            episode=episode,
            trajectory=trajectory,
            episode_results=episode_results,
        ))
    return records
