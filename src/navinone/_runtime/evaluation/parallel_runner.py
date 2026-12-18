# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Thread-pool based parallel evaluation runner.

Extends EvaluationRunner with concurrent episode execution:
1. Load task once (shared read-only across workers)
2. Fill a queue with (index, episode, attempts_made) tuples
3. Launch N worker threads, each with its own simulator + agent
4. Workers pull episodes from the queue and run them via inherited _run_episode();
   failed attempts are moved to the back of the queue
5. Collect results thread-safely, aggregate metrics, save summary
"""

from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from navinone._runtime.core.episode import EpisodeRecord
from navinone._runtime.evaluation.multinode import FinalizeInfo
from navinone._runtime.evaluation.runner import EvaluationRunner, _sanitize_dirname
from navinone._runtime.utils.logging import get_logger, run_file_log

logger = get_logger(__name__)


def _get_gpu_count() -> int | None:
    """Detect the number of GPUs via nvidia-smi.

    Returns the GPU count, or None if detection fails (e.g., no GPUs,
    nvidia-smi not installed).
    """
    import subprocess

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
            return len(lines)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


class ParallelRunner(EvaluationRunner):
    """Thread-pool based parallel evaluation runner.

    Each worker thread owns its own simulator and agent instance.
    Episodes are distributed via a shared queue.
    """

    def __init__(self, *, num_parallel: int = 2, allow_gpu_overlap: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.num_parallel = num_parallel
        self.allow_gpu_overlap = allow_gpu_overlap
        self._validate_gpu_args()

    def _serialize_cli_options(self) -> dict:
        """Add num_parallel and allow_gpu_overlap to the serialized config."""
        base = super()._serialize_cli_options()
        base["num_parallel"] = self.num_parallel
        base["allow_gpu_overlap"] = self.allow_gpu_overlap
        return base

    def _validate_gpu_args(self):
        """Validate GPU allocation arguments."""
        if self.llm_instances and self.llm_instances > 1 and not self.llm_gpus:
            raise ValueError(
                "--llm-gpus is required when --llm-instances > 1. "
                "Specify which GPUs to use for LLM inference."
            )
        if self.llm_gpus and self.sim_gpus:
            overlap = set(self.llm_gpus) & set(self.sim_gpus)
            if overlap:
                if self.allow_gpu_overlap:
                    logger.warning(
                        "--llm-gpus and --sim-gpus share GPU IDs %s "
                        "(--allow-gpu-overlap is set). Ensure enough VRAM "
                        "headroom (e.g. gpu_memory_utilization < 1.0 for vLLM).",
                        sorted(overlap),
                    )
                else:
                    raise ValueError(
                        f"--llm-gpus and --sim-gpus must not overlap. "
                        f"Overlapping GPU IDs: {overlap}. Pass "
                        f"--allow-gpu-overlap to share GPUs intentionally "
                        f"(e.g. gpu_memory_utilization < 1.0)."
                    )
        # Validate GPU IDs against hardware
        all_gpu_ids = set()
        if self.llm_gpus:
            all_gpu_ids.update(self.llm_gpus)
        if self.sim_gpus:
            all_gpu_ids.update(self.sim_gpus)
        if all_gpu_ids:
            gpu_count = _get_gpu_count()
            if gpu_count is not None:
                invalid = {g for g in all_gpu_ids if g < 0 or g >= gpu_count}
                if invalid:
                    raise ValueError(
                        f"GPU IDs {sorted(invalid)} do not exist. "
                        f"This machine has {gpu_count} GPU(s) "
                        f"(valid IDs: 0-{gpu_count - 1})."
                    )

    def _parse_base_urls(self) -> list[str | None]:
        """Parse base URL(s) into list for round-robin assignment."""
        if self.llm_base_url:
            return [u.strip() for u in self.llm_base_url.split(",") if u.strip()]
        return [None]

    def run(self) -> list[dict]:
        """Run evaluation with thread-pool parallelism."""
        self.summary: dict | None = None
        # Compute run_dir up front so the file logger can be attached
        # before any other work; the runner does not need ``episodes``
        # to know where to write.
        if self.resume_dir:
            run_dir = self.resume_dir
        else:
            run_dir = self.output_dir / self.task_name / self.run_id
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)

        with run_file_log(run_dir, filename=self._node_suffix("run.log")):
            logger.trace(
                "ParallelRunner.run() called: task=%s, num_parallel=%d",
                self.task_name, self.num_parallel,
            )

            # Multi-node resume: clear stale sentinel + summary + marker.
            if self.resume_dir and self.num_nodes > 1:
                self._clear_multinode_state(run_dir)

            # --- Resolve LLM backend (used for render-platform routing) ---
            # URLs come from self.llm_specs["primary"].base_urls — the CLI
            # populated it via _build_llm_specs + prepare_llm_endpoints.
            # The runner is no longer responsible for spawning LLM servers
            # (commit 4 of the multi-LLM-server refactor); the CLI owns
            # lifecycle.
            backend, _ = self._resolve_llm_backend()
            base_urls = self.llm_specs["primary"].base_urls or [None]
            self._render_platform = None

            try:
                # Setup render platform (starts external services like Xorg if needed)
                self._render_platform = self._setup_render_platform(backend)

                # --- Load task ---
                logger.trace("Loading task")
                task = self._create_task()
                if self.refresh_data:
                    task.download_dataset(force=True)
                episodes = task.load_episodes()
                # Annotate _dataset_index, apply the --episodes filter, then
                # shard across nodes (filter BEFORE shard — see _select_episodes).
                episodes = self._select_episodes(episodes)
                logger.trace(
                    "Task loaded. %d episodes, simulator_key=%s",
                    len(episodes), task.simulator_key,
                )

                # Validate/install once on the main thread.  Without this,
                # every worker imports the simulator environment concurrently
                # and contends on the environment manager's installation lock.
                self._prepare_simulator_environment(task.simulator_key, task=task)

                # --- Resolve LLM backend + handle resume ---
                logger.trace(
                    "Resolved LLM backend=%s, primary_urls=%s",
                    backend, base_urls,
                )

                # Compute resolved generation kwargs (YAML defaults + CLI overrides)
                from navinone._runtime.llm.utils import parse_llm_kwargs, split_kwargs

                agent_config = task._config.get("agent", {})
                yaml_gen_kwargs = agent_config.get("generation_kwargs", {})
                all_llm_kwargs = parse_llm_kwargs(self.llm_kwargs_raw)
                _, cli_gen_kwargs = split_kwargs(all_llm_kwargs)
                resolved_gen_kwargs = {**yaml_gen_kwargs, **cli_gen_kwargs}

                # Handle resume: load completed-by-dataset_idx map.
                if self.resume_dir:
                    completed_by_dataset_idx = self._load_completed_results(
                        run_dir, len(episodes),
                    )
                    in_filter = sum(
                        1 for ep in episodes
                        if ep.get("_dataset_index") in completed_by_dataset_idx
                    )
                    logger.info(
                        "Resuming from %s — %d completed dirs on disk, "
                        "%d match the current episode filter",
                        run_dir, len(completed_by_dataset_idx), in_filter,
                    )
                else:
                    completed_by_dataset_idx = {}

                # --- Create output directory and save config ---
                logger.trace("Creating output directory and saving config")
                episodes_dir = run_dir / "episodes"
                episodes_dir.mkdir(parents=True, exist_ok=True)

                config = {
                    "run_id": self.run_id,
                    "total_episodes": len(episodes),
                    "num_parallel": self.num_parallel,
                    "cli_options": self._serialize_cli_options(),
                    "resolved_backend": backend,
                    "resolved_base_url": base_urls[0] if base_urls else None,
                    "resolved_generation_kwargs": resolved_gen_kwargs,
                    "task_config": task._config,
                }
                (run_dir / self._node_suffix("config.json")).write_text(
                    json.dumps(config, indent=2)
                )
                logger.trace("Run config:\n%s", json.dumps(config, indent=2, default=str))

                # Hydrate reused completed entries (in filter-position order)
                # so they look identical to freshly-run results downstream.
                reused_results: list[tuple[int, dict]] = []
                rerun_pairs: list[tuple[int, dict]] = []
                for i, episode in enumerate(episodes):
                    dataset_idx = episode.get("_dataset_index", i)
                    if dataset_idx in completed_by_dataset_idx:
                        reused_results.append((
                            i,
                            self._hydrate_resumed_result(
                                completed_by_dataset_idx[dataset_idx],
                                episode,
                                run_dir,
                                dataset_idx,
                            ),
                        ))
                    else:
                        rerun_pairs.append((i, episode))
                already_done = len(reused_results)

                # Check if every episode in the current filter is already complete.
                if not rerun_pairs:
                    logger.info("All %d episodes already complete, re-aggregating summary.", len(episodes))
                    # Skip to aggregation
                    wall_seconds = 0.0
                    results_list = list(reused_results)
                    all_results = [r for _, r in results_list]
                else:
                    # --- Fill episode queue with only the to-rerun set ---
                    # Queue entries carry the number of attempts already made.
                    # A failed episode is appended again, so workers can make
                    # progress on the rest of the dataset before retrying it.
                    episode_queue: queue.Queue[tuple[int, dict, int]] = queue.Queue()
                    for i, episode in rerun_pairs:
                        episode_queue.put((i, episode, 0))
                    remaining = episode_queue.qsize()
                    logger.trace(
                        "Queued %d episodes (skipped %d already-completed)",
                        remaining, already_done,
                    )

                    # --- Prepare thread-safe collection ---
                    results_lock = threading.Lock()
                    new_results: list[tuple[int, dict]] = []
                    progress = {"completed": 0, "failed": 0}
                    progress_lock = threading.Lock()
                    total_episodes = len(episodes)

                    num_workers = min(self.num_parallel, remaining)

                    # --- Progress bar ---
                    from navinone._runtime.utils.progress import ProgressBar

                    progress_bar = ProgressBar(
                        total=total_episodes,
                        num_workers=num_workers,
                        start_index=already_done,
                    )
                    if self.num_nodes > 1:
                        progress_bar.enable_multinode_heartbeat(
                            node_idx=self.node_idx, num_nodes=self.num_nodes,
                            run_dir=self.run_dir, is_dp_leader=self.is_dp_leader,
                        )
                    def _worker(worker_id: int) -> None:
                        """Worker thread: owns a simulator + agent, pulls episodes from queue."""
                        logger.trace("[Worker %d] Starting up", worker_id)
                        episodes_done = 0
                        sim = None

                        try:
                            # Create simulator
                            logger.trace(
                                "[Worker %d] Creating simulator (key=%s)",
                                worker_id, task.simulator_key,
                            )
                            sim, sim_runner = self._create_simulator(
                                task.simulator_key, task=task, label=f"bridge-{worker_id}",
                                worker_id=worker_id,
                            )
                            logger.trace(
                                "[Worker %d] Simulator ready (PID=%s)",
                                worker_id,
                                getattr(sim_runner, 'pid', 'unknown'),
                            )

                            # Create agent. Per-worker URL pinning via
                            # round-robin over each endpoint's base_urls
                            # (read from self.llm_specs).
                            logger.trace("[Worker %d] Creating agent", worker_id)
                            worker_urls = self._worker_urls(worker_id=worker_id)
                            agent = self._create_agent(
                                task.action_space, task._config,
                                worker_urls=worker_urls,
                            )
                            logger.trace("[Worker %d] Agent ready", worker_id)
                            while True:
                                # Pull next episode
                                try:
                                    idx, episode, attempts_made = episode_queue.get_nowait()
                                except queue.Empty:
                                    break

                                logger.trace(
                                    "[Worker %d] Queue remaining: ~%d",
                                    worker_id, episode_queue.qsize(),
                                )

                                # ``idx`` = filtered-list position (queue order).
                                # ``dataset_idx`` = original dataset index — used
                                # for folder naming so files stay stable across
                                # full vs. ``--episodes`` filtered runs.
                                # See plan 2026-05-12-episode-folder-naming-fix.md.
                                dataset_idx = episode.get("_dataset_index", idx)
                                # Fallback chain: explicit episode_id → JSONL "id"
                                # → synthetic ep_<dataset_idx>. Tasks like LHPR-VLN
                                # store the canonical identifier as "id"; reading
                                # it here puts the dataset id into folder names.
                                episode_id = (
                                    episode.get("episode_id")
                                    or episode.get("id")
                                    or f"ep_{dataset_idx}"
                                )
                                episode_dir = (
                                    episodes_dir
                                    / f"{dataset_idx:03d}_{_sanitize_dirname(str(episode_id))}"
                                )
                                episode_dir.mkdir(exist_ok=True)

                                retry_forever = self.max_retries == -1
                                attempt_limit = (
                                    "unlimited"
                                    if retry_forever
                                    else str(self.max_retries)
                                )
                                attempt = attempts_made + 1
                                result = None
                                requeued = False
                                try:
                                    logger.trace(
                                        "[Worker %d] Running episode %s "
                                        "(attempt %d/%s)",
                                        worker_id, episode_id, attempt,
                                        attempt_limit,
                                    )
                                    result = self._run_episode(
                                        sim, agent, task, episode, idx,
                                        episode_dir,
                                    )
                                    logger.trace(
                                        "[Worker %d] Episode %s completed "
                                        "in %.1fs: %s",
                                        worker_id, episode_id,
                                        result.get("elapsed_seconds", 0),
                                        {
                                            k: v for k, v in result.items()
                                            if k in (
                                                "success", "num_steps",
                                                "elapsed_seconds",
                                            )
                                        },
                                    )
                                except Exception as exc:
                                    logger.warning(
                                        "[Worker %d] Episode %s attempt "
                                        "%d/%s failed: %s",
                                        worker_id, episode_id, attempt,
                                        attempt_limit, exc,
                                    )
                                    logger.trace(
                                        "[Worker %d] Exception details:",
                                        worker_id, exc_info=True,
                                    )
                                    self._clear_episode_dir(episode_dir)
                                    if retry_forever or attempt < self.max_retries:
                                        episode_queue.put((idx, episode, attempt))
                                        requeued = True
                                        logger.info(
                                            "[Worker %d] Moved episode %s to "
                                            "the back of the queue for retry; "
                                            "re-launching simulator...",
                                            worker_id, episode_id,
                                        )
                                        try:
                                            sim.close()
                                        except Exception:
                                            pass
                                        sim = None
                                        while True:
                                            try:
                                                sim, sim_runner = self._create_simulator(
                                                    task.simulator_key,
                                                    task=task,
                                                    label=f"bridge-{worker_id}",
                                                    worker_id=worker_id,
                                                )
                                                break
                                            except Exception as restart_exc:
                                                if retry_forever:
                                                    logger.error(
                                                        "[Worker %d] Simulator restart "
                                                        "failed after requeueing episode "
                                                        "%s: %s; retrying in 5s",
                                                        worker_id, episode_id,
                                                        restart_exc,
                                                    )
                                                    time.sleep(5)
                                                    continue
                                                logger.error(
                                                    "[Worker %d] Simulator restart "
                                                    "failed after requeueing episode "
                                                    "%s: %s; stopping worker",
                                                    worker_id, episode_id,
                                                    restart_exc,
                                                )
                                                break
                                    else:
                                        logger.error(
                                            "[Worker %d] Episode %s failed "
                                            "after %d attempts, skipping",
                                            worker_id, episode_id, attempt,
                                        )
                                        result = {
                                            # Scoring needs the original goals even after the last retry.
                                            "_episode": episode,
                                            "episode_id": episode_id,
                                            "instruction": (
                                                task.get_instruction(episode)
                                            ),
                                            "success": 0.0,
                                            "num_steps": 0,
                                            "elapsed_seconds": 0.0,
                                            "error": str(exc),
                                        }

                                if requeued:
                                    # Do not save or count a failed attempt as a
                                    # completed episode. The queued copy owns the
                                    # next attempt and final result.
                                    if sim is None:
                                        logger.warning(
                                            "[Worker %d] No simulator after "
                                            "requeue, stopping worker",
                                            worker_id,
                                        )
                                        break
                                    continue

                                # Save per-episode result (strip internal keys)
                                result_to_save = {
                                    k: v for k, v in result.items()
                                    if not k.startswith("_")
                                }
                                (episode_dir / "result.json").write_text(
                                    json.dumps(result_to_save, indent=2)
                                )

                                # Thread-safe results collection
                                failed = "error" in result
                                with results_lock:
                                    new_results.append((idx, result))

                                with progress_lock:
                                    progress["completed"] += 1
                                    if failed:
                                        progress["failed"] += 1
                                    current_completed = progress["completed"] + already_done
                                    current_failed = progress["failed"]

                                progress_bar.update(
                                    completed=current_completed,
                                    failed=current_failed,
                                    active_workers=num_workers,
                                )

                                episodes_done += 1

                                # If simulator restart failed, stop this worker
                                if sim is None:
                                    logger.warning(
                                        "[Worker %d] No simulator, stopping worker", worker_id,
                                    )
                                    break

                        finally:
                            logger.trace("[Worker %d] Shutting down simulator", worker_id)
                            if sim is not None:
                                try:
                                    sim.close()
                                except Exception:
                                    pass
                            logger.trace(
                                "[Worker %d] Shutdown complete (%d episodes done)",
                                worker_id, episodes_done,
                            )

                    # --- Launch worker threads ---
                    logger.trace("Launching %d worker threads", num_workers)
                    wall_start = time.monotonic()

                    with progress_bar, ThreadPoolExecutor(max_workers=num_workers) as executor:
                        futures = []
                        for wid in range(num_workers):
                            futures.append(executor.submit(_worker, wid))
                        logger.trace("All %d worker threads submitted", num_workers)

                        # Wait for all workers to complete and propagate exceptions
                        for future in futures:
                            future.result()

                    wall_seconds = round(time.monotonic() - wall_start, 2)

                    # Merge reused (hydrated) completed entries with newly-run
                    # ones. ``i`` is the filter-position; both lists use it.
                    # The final sort step below puts everything in run order.
                    new_results.sort(key=lambda x: x[0])
                    results_list = list(reused_results)
                    results_list.extend(new_results)

                # --- Sort results and aggregate ---
                # See comment above: sort key is filter-position, independent of
                # the dataset-index folder prefix.
                results_list.sort(key=lambda x: x[0])
                all_results = [r for _, r in results_list]

                num_successful = sum(1 for r in all_results if "error" not in r)
                num_failed = len(all_results) - num_successful
                logger.trace(
                    "Results sorted. %d successful, %d failed",
                    num_successful, num_failed,
                )

                # Build EpisodeRecords for THIS NODE from in-memory results
                local_records = []
                for r in all_results:
                    trajectory = r.pop("_trajectory", [])
                    episode = r.pop("_episode", {})
                    episode_results = dict(r)
                    local_records.append(EpisodeRecord(
                        episode=episode,
                        trajectory=trajectory,
                        episode_results=episode_results,
                    ))

                # Aggregate and save summary
                from navinone._runtime.evaluation.metrics import generic_aggregate

                def _finalize(records: list[EpisodeRecord], info: FinalizeInfo | None = None) -> None:
                    try:
                        metric_results = task.aggregate_results(records)
                    except Exception as exc:
                        logger.error("aggregate_results() failed: %s", exc, exc_info=True)
                        metric_results = {"aggregation_error": str(exc)}

                    generic = generic_aggregate(records)
                    summary = {
                        **generic,
                        "effective_episodes": sum(
                            1 for r in records if "error" not in r.episode_results
                        ),
                        "metrics": metric_results,
                    }
                    summary["failed_episodes"] = len(records) - summary["effective_episodes"]
                    if self.num_nodes <= 1:
                        # Count only selected episodes, including work left queued if a worker stopped.
                        summary["expected_episodes"] = len(episodes)
                        summary["missing_episodes"] = len(episodes) - len(records)
                    summary["num_parallel"] = self.num_parallel
                    summary["wall_clock_seconds"] = wall_seconds
                    if backend and backend != "legacy":
                        summary["llm_usage"] = self._aggregate_llm_usage(all_results)
                        summary["model"] = self.model
                        summary["backend"] = backend
                    if self.num_nodes > 1:
                        summary["num_nodes"] = self.num_nodes
                    if info is not None:
                        summary["partial"] = info.kind == "forced_partial"
                        summary["missing_nodes"] = info.missing_nodes
                        summary["finalize_kind"] = info.kind
                    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
                    self.summary = summary
                    logger.info("Results saved to: %s", run_dir)

                if self.num_nodes <= 1:
                    _finalize(local_records)
                else:
                    from navinone._runtime.evaluation.multinode import (
                        force_finalize,
                        load_all_records_from_disk,
                        try_finalize,
                        wait_for_stragglers,
                        write_sentinel,
                    )

                    nodes_done_dir = run_dir / ".nodes_done"
                    write_sentinel(nodes_done_dir, self.node_idx)

                    def _finalize_from_disk(info: FinalizeInfo) -> None:
                        _finalize(load_all_records_from_disk(run_dir), info)

                    won = try_finalize(
                        run_dir=run_dir,
                        nodes_done_dir=nodes_done_dir,
                        num_nodes=self.num_nodes,
                        finalize_fn=_finalize_from_disk,
                    )
                    if not won:
                        if self.coordinator_timeout > 0:
                            logger.info(
                                "Node %d waiting up to %ds for stragglers",
                                self.node_idx, self.coordinator_timeout,
                            )
                        else:
                            logger.info(
                                "Node %d waiting (no timeout) for all %d nodes",
                                self.node_idx, self.num_nodes,
                            )
                        final = wait_for_stragglers(
                            nodes_done_dir=nodes_done_dir,
                            num_nodes=self.num_nodes,
                            timeout_s=float(self.coordinator_timeout),
                        )
                        if final >= self.num_nodes:
                            try_finalize(
                                run_dir=run_dir,
                                nodes_done_dir=nodes_done_dir,
                                num_nodes=self.num_nodes,
                                finalize_fn=_finalize_from_disk,
                            )
                        else:
                            logger.warning(
                                "Coordinator timed out: %d/%d sentinels after %ds — "
                                "force-finalizing with partial results.",
                                final, self.num_nodes, self.coordinator_timeout,
                            )
                            force_finalize(
                                run_dir=run_dir,
                                nodes_done_dir=nodes_done_dir,
                                num_nodes=self.num_nodes,
                                finalize_fn=_finalize_from_disk,
                            )

                return all_results
            finally:
                # LLM server lifecycle is owned by the CLI (cmd_start)
                # since commit 4 of the multi-LLM-server refactor; the
                # runner no longer spawns or stops servers.
                if self._render_platform is not None:
                    self._render_platform.teardown()
