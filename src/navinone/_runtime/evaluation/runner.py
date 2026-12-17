# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Sequential evaluation runner.

Ties together Task + Simulator + Agent into an episode loop:
1. Load task -> get episodes, simulator key, action space
2. Start simulator subprocess
3. For each episode:
   a. Reset simulator with format_reset_config(episode)
   b. Loop: agent.act(observation) -> simulator.step(action) until done or max_steps
   c. Evaluate: task.evaluate_episode(episode, trajectory)
   d. Save per-episode metrics + trajectory.jsonl + images
4. Aggregate metrics into summary.json

Output directory structure:
    <output_dir>/<task_name>/<run_id>/
        config.json
        summary.json
        episodes/
            000_<episode_id>/
                result.json
                trajectory.jsonl
                step_0000.png, step_0001.png, ...
"""

from __future__ import annotations

import inspect
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from navinone._runtime.core.episode import EpisodeRecord, StepResult
from navinone._runtime.evaluation.multinode import FinalizeInfo
from navinone._runtime.utils.logging import get_logger, run_file_log

logger = get_logger(__name__)


# Agents that don't need an LLM backend — skip --backend / --model
# resolution and never build an LLM client. Add new LLM-less agents here.
_LLM_FREE_AGENTS = frozenset({"dummy", "habitat_greedy"})


def _sanitize_dirname(name: str) -> str:
    """Replace characters unsafe for directory names."""
    return re.sub(r"[^\w\-.]", "_", name)


def _fast_rmtree(path: Path, max_workers: int = 16) -> None:
    """Remove ``path`` (a directory) by unlinking files in parallel.

    Opt-in alternative to ``shutil.rmtree`` for filesystems that *do* benefit
    from concurrent ``unlink`` syscalls (parallel/cluster FSes — Lustre,
    parallel-NFS, etc.). Most plain networked FSes (NFS, the FS behind
    Network filesystems can serialize metadata operations across clients.
    here — see the resume docs for benchmarks.

    End state is the same as ``shutil.rmtree(path)``: the path is gone.
    Falls back gracefully if the path doesn't exist.

    Args:
        path: directory to remove.
        max_workers: thread pool size. 16 is a reasonable starting point on
            FSes that *do* parallelize; lower if the FS throttles concurrent
            ops, higher only if you've measured the bandwidth ceiling.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    if not path.exists():
        return

    # Collect every file and dir in the tree. topdown=False yields the
    # deepest directories first so the final rmdir loop can walk in order.
    files: list[str] = []
    dirs: list[str] = []
    for root, _dnames, fnames in os.walk(str(path), topdown=False):
        for f in fnames:
            files.append(os.path.join(root, f))
        dirs.append(root)

    if files:
        # ThreadPoolExecutor.map raises the first exception from a worker
        # when consumed — desirable here: we want to know if cleanup hit
        # a permission error rather than silently leaving leftovers.
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(os.unlink, files))

    for d in dirs:
        try:
            os.rmdir(d)
        except OSError:
            # Tolerate races / broken symlinks; the only correctness check
            # is that the top-level path is gone, asserted by the caller
            # implicitly via the next runner step.
            pass


class EvaluationRunner:
    """Sequential evaluation runner."""

    # Session-specific params excluded from config.json
    _EXCLUDE_FROM_CONFIG = frozenset({
        "resume_dir", "refresh_data", "llm_specs",
        # resume_* knobs control per-invocation resume behavior and should
        # NOT survive into the next run's saved config.
        "resume_keep_errors", "use_parallel_cleanup",
    })

    def __init__(
        self,
        task_name: str,
        agent_type: str = "react",
        output_dir: Path | str = "./logs",
        data_dir: Path | str | None = None,
        episodes: str | None = None,
        llm_base_url: str | None = None,
        agent_seed: int | None = None,
        backend: str | None = None,
        model: str = "default",
        port: int = 8080,
        llm_kwargs_raw: str | None = None,
        max_retries: int = 3,
        resume_dir: Path | str | None = None,
        resume_keep_errors: bool = False,
        use_parallel_cleanup: bool = False,
        refresh_data: bool = False,
        render_platform: str | None = None,
        llm_instances: int | None = None,
        llm_gpus: list[int] | None = None,
        sim_gpus: list[int] | None = None,
        llm_specs: dict[str, "LLMSpec"] | None = None,
        aux_llm_specs: list[str] | None = None,
        aux_llm_kwargs: list[str] | None = None,
        aux_llm_urls: list[str] | None = None,
        num_nodes: int = 1,
        node_idx: int = 0,
        run_name: str | None = None,
        coordinator_timeout: int = 0,
        is_dp_leader: bool = False,
        task_overrides: dict | str | None = None,
    ):
        # Auto-capture all init args for config.json (before any mutation).
        # aux_llm_specs / aux_llm_kwargs / aux_llm_urls are accepted purely so
        # they round-trip into config.json (the runner itself drives endpoints
        # from the resolved `llm_specs`); on --resume the CLI rebuilds the aux
        # endpoints from these saved raw strings via _build_llm_specs.
        frame = inspect.currentframe()
        self._cli_options = {
            k: v
            for k, v in inspect.getargvalues(frame).locals.items()
            if k not in ("self", "frame") and k not in self._EXCLUDE_FROM_CONFIG
        }

        self.task_name = task_name
        self.agent_type = agent_type
        self.output_dir = Path(output_dir)
        if data_dir is not None:
            self.data_dir = Path(data_dir)
        else:
            from navinone._runtime.utils.paths import get_datasets_dir
            self.data_dir = get_datasets_dir()
        # Update cli_options with resolved value so config.json is accurate
        self._cli_options["data_dir"] = "./datasets" if data_dir is None else str(self.data_dir)
        self.episodes_filter = episodes
        self.llm_base_url = llm_base_url
        self.agent_seed = agent_seed
        self.backend = backend
        self.model = model
        self.port = port
        self.llm_kwargs_raw = llm_kwargs_raw
        if max_retries == 0 or max_retries < -1:
            raise ValueError("max_retries must be a positive integer or -1")
        self.max_retries = max_retries
        self.resume_dir = Path(resume_dir) if resume_dir else None
        self.resume_keep_errors = resume_keep_errors
        self.use_parallel_cleanup = use_parallel_cleanup
        self.refresh_data = refresh_data
        self.render_platform_name = render_platform
        self.llm_instances = llm_instances
        self.llm_gpus = llm_gpus
        self.sim_gpus = sim_gpus
        self.num_nodes = num_nodes
        self.node_idx = node_idx
        self.run_name = run_name
        self.coordinator_timeout = coordinator_timeout
        self.is_dp_leader = is_dp_leader
        if isinstance(task_overrides, str):
            try:
                task_overrides = json.loads(task_overrides)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid --task-overrides JSON: {exc}") from exc
        if task_overrides is not None and not isinstance(task_overrides, dict):
            raise ValueError("--task-overrides must decode to a JSON object")
        self.task_overrides = task_overrides or {}
        # Simulator environments are process-global resources.  Parallel
        # workers share this guard so validation/install runs once before
        # they start launching bridge processes.
        self._simulator_env_lock = threading.Lock()
        self._prepared_simulator_envs: set[str] = set()

        # Per-endpoint specs (model + backend + URLs + kwargs). When the CLI
        # constructs the runner it always passes a populated dict (built from
        # --model + --aux-llm* by _build_llm_specs). Programmatic users
        # (mostly tests) often omit it; we fall back to a single-spec dict
        # built from the legacy primary kwargs so direct EvaluationRunner(...)
        # constructions stay working.
        from navinone._runtime.llm.spec import LLMSpec
        if llm_specs is None:
            self.llm_specs: dict[str, LLMSpec] = {
                "primary": LLMSpec(
                    name="primary",
                    model=self.model,
                    backend=self.backend or "vllm",
                    gpus=self.llm_gpus,
                    instances=self.llm_instances,
                    port=self.port,
                    kwargs_raw=self.llm_kwargs_raw,
                    base_urls=(
                        [self.llm_base_url] if self.llm_base_url else None
                    ),
                )
            }
        else:
            self.llm_specs = dict(llm_specs)
        self.aux_endpoint_names: list[str] = [
            n for n in self.llm_specs if n != "primary"
        ]
        # LLM-less agents have no meaningful model — use the agent name in
        # the run dir instead of the placeholder "default".
        if self.agent_type in _LLM_FREE_AGENTS and self.model == "default":
            self.model = self.agent_type
        if self.run_name:
            self.run_id = _sanitize_dirname(self.run_name)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if self.model:
                safe_model = self.model.replace("/", "_")
                # For custom backend, append model_path to distinguish variants
                if self.backend == "custom" and self.llm_kwargs_raw:
                    from navinone._runtime.llm.utils import parse_llm_kwargs

                    model_path = parse_llm_kwargs(self.llm_kwargs_raw).get("model_path", "")
                    if model_path:
                        # Use last 2 path components (e.g. Qwen_Qwen3-VL-8B-Instruct)
                        path_suffix = "_".join(model_path.rstrip("/").split("/")[-2:])
                        path_suffix = path_suffix.replace("/", "_")
                        safe_model = f"{safe_model}_{path_suffix}"
                self.run_id = f"{timestamp}_{safe_model}"
            else:
                self.run_id = timestamp

    def _resolve_llm_backend(self) -> tuple[str | None, str | None]:
        """Resolve which LLM backend to use.

        Returns (backend, base_url):
            - (None, None) for LLM-less agents (dummy, habitat_greedy)
            - ("legacy", url) for --llm-url without --backend
            - (backend_name, url_or_none) for --backend
        """
        if self.agent_type in _LLM_FREE_AGENTS:
            return None, None

        if self.backend:
            return self.backend, self.llm_base_url

        if self.llm_base_url:
            return "legacy", self.llm_base_url

        raise ValueError(
            f"Agent '{self.agent_type}' requires --backend or --llm-url. "
            f"Use --backend vllm|openai|anthropic|gemini or --llm-url <url>."
        )

    def _serialize_cli_options(self) -> dict:
        """Serialize _cli_options for JSON output (convert Paths to strings)."""
        return {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self._cli_options.items()
        }

    def _setup_render_platform(self, backend: str | None = None):
        """Resolve, setup, and return the global render platform (if any).

        Calls ``platform.setup(gpu_ids=...)`` so lifecycle platforms (xorg)
        can start external services. For built-in platforms, ``setup()`` is a
        no-op.  Returns ``None`` when no ``--render-platform`` was specified
        (the platform is then resolved per-simulator in ``_create_simulator``).
        """
        from navinone._runtime.core.render_platforms import get_render_platform

        if not self.render_platform_name:
            return None

        platform = get_render_platform(self.render_platform_name)

        # Warn about GPU contention before setup
        from navinone._runtime.llm.lifecycle import SPAWN_BACKENDS
        if (
            platform.name == "xorg"
            and not self.sim_gpus
            and backend in SPAWN_BACKENDS
            and not self.llm_gpus
        ):
            logger.warning(
                "Xorg and LLM server will both use GPU 0. "
                "Use --llm-gpus and --sim-gpus to separate them."
            )

        logger.info("Render platform: %s", platform.log_name)
        platform.setup(gpu_ids=self.sim_gpus)
        return platform

    def _ensure_simulator_environment(
        self, simulator_key: str, env_manager, *, task=None, runtime: str = "conda"
    ) -> None:
        """Validate/install one simulator environment once per runner process."""
        # Some focused tests construct runners via __new__, so initialize the
        # guard lazily as well as in __init__.
        if not hasattr(self, "_simulator_env_lock"):
            self._simulator_env_lock = threading.Lock()
            self._prepared_simulator_envs = set()

        with self._simulator_env_lock:
            if simulator_key in self._prepared_simulator_envs:
                return

            if not env_manager.env_is_ready():
                if os.environ.get("EASI_AUTO_INSTALL", "1") == "0":
                    raise RuntimeError("Simulator validation failed; EASI_AUTO_INSTALL=0 prevents installation")
                logger.info("Simulator environment not ready, auto-installing...")
                env_manager.install()

            if runtime != "docker" and task and task.additional_deps:
                env_manager.install_additional_deps(task.additional_deps)

            self._prepared_simulator_envs.add(simulator_key)

    def _prepare_simulator_environment(self, simulator_key: str, *, task=None) -> None:
        """Prepare the simulator before parallel workers are launched."""
        from navinone._runtime.simulators.registry import create_env_manager, get_simulator_entry

        entry = get_simulator_entry(simulator_key)
        env_manager = create_env_manager(simulator_key)
        self._ensure_simulator_environment(
            simulator_key, env_manager, task=task, runtime=entry.runtime
        )

    def _clear_multinode_state(self, run_dir: Path) -> None:
        """Resume re-arm: drop stale sentinel + summary + marker so coordinator re-fires."""
        sentinel = run_dir / ".nodes_done" / f"node{self.node_idx}.done"
        if sentinel.exists():
            logger.info("Resume re-arm: removing stale sentinel %s", sentinel)
            sentinel.unlink()
        stale_summary = run_dir / "summary.json"
        if stale_summary.exists():
            logger.info("Resume re-arm: removing stale summary.json")
            stale_summary.unlink()
        stale_marker = run_dir / ".finalize.done"
        if stale_marker.exists():
            logger.info("Resume re-arm: removing stale .finalize.done")
            stale_marker.unlink()

    def _node_suffix(self, name: str) -> str:
        """Insert ``.node{K}`` before the extension when ``num_nodes > 1``.

        Single-node default returns ``name`` unchanged so per-run files keep
        their familiar ``run.log`` / ``config.json`` names.
        """
        if self.num_nodes <= 1:
            return name
        stem, dot, ext = name.partition(".")
        if not dot:
            return f"{name}.node{self.node_idx}"
        return f"{stem}.node{self.node_idx}.{ext}"

    def _apply_node_stride(self, episodes: list[dict]) -> list[dict]:
        """Shard ``episodes`` across nodes by stride ``episodes[K::N]``.

        Returns the input list unchanged when ``num_nodes <= 1`` (identity)
        so single-node behavior is bit-for-bit preserved.
        """
        if self.num_nodes <= 1:
            return episodes
        shard = episodes[self.node_idx::self.num_nodes]
        logger.info(
            "Multi-node shard: node index %d of %d -> %d/%d episodes (stride %d)",
            self.node_idx, self.num_nodes,
            len(shard), len(episodes), self.num_nodes,
        )
        return shard

    def _select_episodes(self, episodes: list[dict]) -> list[dict]:
        """Annotate ``_dataset_index``, apply the ``--episodes`` filter, then
        shard across nodes.

        Order matters for multi-node: the ``--episodes`` filter selects a
        subset of the FULL dataset (by ``_dataset_index`` / ``episode_id``)
        and node sharding (``episodes[K::N]``) happens AFTER — so ``--episodes``
        picks a global subset that is then split across nodes, not a per-node
        subset. ``_dataset_index`` is annotated first so episode folder names
        stay the absolute dataset position. Single-node behaviour is unchanged:
        ``_apply_node_stride`` is the identity when ``num_nodes <= 1``.
        """
        episodes = [
            {**ep, "_dataset_index": i} for i, ep in enumerate(episodes)
        ]
        if self.episodes_filter is not None:
            from navinone._runtime.evaluation.episode_filter import filter_episodes
            episodes = filter_episodes(episodes, self.episodes_filter)
        return self._apply_node_stride(episodes)

    def run(self) -> list[dict]:
        """Run evaluation and return per-episode metric dicts."""
        if self.resume_dir:
            run_dir = self.resume_dir
        else:
            run_dir = self.output_dir / self.task_name / self.run_id
        self.run_dir = run_dir

        run_dir.mkdir(parents=True, exist_ok=True)

        with run_file_log(run_dir, filename=self._node_suffix("run.log")):
            episodes_dir = run_dir / "episodes"
            episodes_dir.mkdir(parents=True, exist_ok=True)

            # Multi-node resume: clear this node's sentinel + any stale
            # summary/marker so the coordinator re-fires once all nodes finish.
            if self.resume_dir and self.num_nodes > 1:
                self._clear_multinode_state(run_dir)

            # 1. Load task (before resume so we know total_episodes)
            task = self._create_task()
            if self.refresh_data:
                task.download_dataset(force=True)
            episodes = task.load_episodes()
            # Annotate _dataset_index, apply the --episodes filter, then shard
            # across nodes (filter BEFORE shard — see _select_episodes).
            episodes = self._select_episodes(episodes)

            # Handle resume: load completed-by-dataset_idx map. Keyed by
            # dataset_index (parsed from folder prefix) so the map survives
            # filter changes between the original run and the resumed one.
            if self.resume_dir:
                completed_by_dataset_idx = self._load_completed_results(
                    run_dir, len(episodes)
                )
                in_filter = sum(
                    1 for ep in episodes
                    if ep.get("_dataset_index") in completed_by_dataset_idx
                )
                logger.info(
                    "Resuming from %s — %d completed dirs on disk, "
                    "%d match the current episode filter",
                    run_dir,
                    len(completed_by_dataset_idx),
                    in_filter,
                )
            else:
                completed_by_dataset_idx = {}

            # 2. Resolve LLM backend (used for render-platform routing).
            # URLs come from self.llm_specs["primary"].base_urls — the CLI
            # already populated it via _build_llm_specs +
            # prepare_llm_endpoints. The runner is no longer responsible
            # for spawning LLM servers (commit 4 of the multi-LLM-server
            # refactor); the CLI owns lifecycle.
            backend, _ = self._resolve_llm_backend()
            primary_urls = (self.llm_specs["primary"].base_urls or [None])
            base_url = primary_urls[0]
            if len(primary_urls) > 1:
                logger.warning(
                    "Sequential runner uses only the first of %d "
                    "pre-started primary LLM URLs",
                    len(primary_urls),
                )
            self._render_platform = None

            try:
                # Resolve and setup render platform (starts external services if needed)
                self._render_platform = self._setup_render_platform(backend)

                # Compute resolved generation kwargs (YAML defaults + CLI overrides)
                from navinone._runtime.llm.utils import parse_llm_kwargs, split_kwargs

                agent_config = task._config.get("agent", {})
                yaml_gen_kwargs = agent_config.get("generation_kwargs", {})
                all_llm_kwargs = parse_llm_kwargs(self.llm_kwargs_raw)
                _, cli_gen_kwargs = split_kwargs(all_llm_kwargs)
                resolved_gen_kwargs = {**yaml_gen_kwargs, **cli_gen_kwargs}

                # Save run config
                config = {
                    "run_id": self.run_id,
                    "total_episodes": len(episodes),
                    "cli_options": self._serialize_cli_options(),
                    "resolved_backend": backend,
                    "resolved_base_url": base_url,
                    "resolved_generation_kwargs": resolved_gen_kwargs,
                    "task_config": task._config,
                }
                (run_dir / self._node_suffix("config.json")).write_text(
                    json.dumps(config, indent=2)
                )
                logger.trace("Run config:\n%s", json.dumps(config, indent=2, default=str))

                # Compute rerun count from the current filter: episodes whose
                # dataset_index is not already in the completed map.
                rerun_count = sum(
                    1 for ep in episodes
                    if ep.get("_dataset_index") not in completed_by_dataset_idx
                )
                already_done = len(episodes) - rerun_count
                all_results: list[dict] = []

                # Skip simulator/agent if every episode in the current filter
                # is already complete.
                if rerun_count == 0:
                    logger.info(
                        "All %d episodes already complete, re-aggregating summary.",
                        len(episodes),
                    )
                    # Hydrate the result list from disk so aggregate_results
                    # has the same inputs it would after a real run.
                    for i, episode in enumerate(episodes):
                        dataset_idx = episode.get("_dataset_index", i)
                        reused = self._hydrate_resumed_result(
                            completed_by_dataset_idx[dataset_idx],
                            episode,
                            run_dir,
                            dataset_idx,
                        )
                        all_results.append(reused)
                else:
                    # 3. Create agent. Pin each configured endpoint to one
                    # URL for this worker (sequential = worker 0). Reads
                    # spec.base_urls from self.llm_specs that the CLI
                    # populated via prepare_llm_endpoints.
                    worker_urls = self._worker_urls(worker_id=0)
                    agent = self._create_agent(
                        task.action_space, task._config,
                        worker_urls=worker_urls,
                    )

                    # 4. Start simulator
                    sim, sim_runner = self._create_simulator(task.simulator_key, task=task)

                    # 5. Progress bar
                    from navinone._runtime.utils.progress import ProgressBar

                    progress_bar = ProgressBar(
                        total=len(episodes),
                        num_workers=1,
                        start_index=already_done,
                    )
                    if self.num_nodes > 1:
                        progress_bar.enable_multinode_heartbeat(
                            node_idx=self.node_idx, num_nodes=self.num_nodes,
                            run_dir=self.run_dir, is_dp_leader=self.is_dp_leader,
                        )
                    progress_bar.start()

                    try:
                        for i, episode in enumerate(episodes):
                            # ``i`` = filtered-list position (queue/progress order).
                            # ``dataset_idx`` = original dataset index (folder naming).
                            # See plan 2026-05-12-episode-folder-naming-fix.md.
                            dataset_idx = episode.get("_dataset_index", i)

                            # If this episode already has a result on disk
                            # (possibly from a previous run with a different
                            # filter), reuse it instead of rerunning.
                            if dataset_idx in completed_by_dataset_idx:
                                reused = self._hydrate_resumed_result(
                                    completed_by_dataset_idx[dataset_idx],
                                    episode,
                                    run_dir,
                                    dataset_idx,
                                )
                                all_results.append(reused)
                                continue
                            # Fallback chain: explicit episode_id → JSONL "id" →
                            # synthetic ep_<dataset_idx>. Tasks like LHPR-VLN store
                            # the canonical identifier as "id"; reading it here
                            # ensures folder names use the dataset id (e.g.
                            # "batch_1_episode_13") instead of "ep_3".
                            episode_id = (
                                episode.get("episode_id")
                                or episode.get("id")
                                or f"ep_{dataset_idx}"
                            )
                            logger.info(
                                "Episode %d/%d: %s",
                                i + 1,
                                len(episodes),
                                episode_id,
                            )

                            episode_dir = (
                                episodes_dir
                                / f"{dataset_idx:03d}_{_sanitize_dirname(str(episode_id))}"
                            )
                            episode_dir.mkdir(exist_ok=True)

                            retry_forever = self.max_retries == -1
                            attempt_limit = (
                                "unlimited" if retry_forever else str(self.max_retries)
                            )
                            attempt = 0
                            result = None
                            while retry_forever or attempt < self.max_retries:
                                attempt += 1
                                try:
                                    result = self._run_episode(
                                        sim,
                                        agent,
                                        task,
                                        episode,
                                        i,
                                        episode_dir,
                                    )
                                    break
                                except Exception as exc:
                                    logger.warning(
                                        "Episode %s attempt %d/%s failed: %s",
                                        episode_id,
                                        attempt,
                                        attempt_limit,
                                        exc,
                                    )
                                    self._clear_episode_dir(episode_dir)
                                    if retry_forever or attempt < self.max_retries:
                                        logger.info("Re-launching simulator for retry...")
                                        try:
                                            sim.close()
                                        except Exception:
                                            pass
                                        while True:
                                            try:
                                                sim, sim_runner = self._create_simulator(
                                                    task.simulator_key,
                                                    task=task,
                                                )
                                                break
                                            except Exception as restart_exc:
                                                if retry_forever:
                                                    logger.error(
                                                        "Simulator restart failed while "
                                                        "retrying episode %s: %s; "
                                                        "retrying in 5s",
                                                        episode_id,
                                                        restart_exc,
                                                    )
                                                    time.sleep(5)
                                                    continue
                                                logger.error(
                                                    "Simulator restart failed: %s",
                                                    restart_exc,
                                                )
                                                result = {
                                                    "episode_id": episode_id,
                                                    "instruction": task.get_instruction(
                                                        episode
                                                    ),
                                                    "success": 0.0,
                                                    "num_steps": 0,
                                                    "elapsed_seconds": 0.0,
                                                    "error": (
                                                        "simulator restart failed: "
                                                        f"{restart_exc}"
                                                    ),
                                                }
                                                sim = None
                                                break
                                        if sim is None:
                                            break
                                    else:
                                        logger.error(
                                            "Episode %s failed after %d attempts, "
                                            "skipping",
                                            episode_id,
                                            attempt,
                                        )
                                        result = {
                                            "episode_id": episode_id,
                                            "instruction": task.get_instruction(episode),
                                            "success": 0.0,
                                            "num_steps": 0,
                                            "elapsed_seconds": 0.0,
                                            "error": str(exc),
                                        }

                            all_results.append(result)

                            # Update progress bar
                            failed_count = sum(1 for r in all_results if "error" in r)
                            progress_bar.update(
                                completed=len(all_results),
                                failed=failed_count,
                            )

                            # Save per-episode result (strip internal keys)
                            result_to_save = {
                                k: v for k, v in result.items() if not k.startswith("_")
                            }
                            (episode_dir / "result.json").write_text(
                                json.dumps(result_to_save, indent=2)
                            )

                            # If simulator restart failed, stop evaluation
                            if sim is None:
                                logger.error(
                                    "No simulator available, stopping evaluation early."
                                )
                                break

                    finally:
                        progress_bar.stop()
                        if sim is not None:
                            sim.close()
            finally:
                # LLM server lifecycle is owned by the CLI (cmd_start)
                # since commit 4 of the multi-LLM-server refactor; the
                # runner no longer spawns or stops servers.
                if self._render_platform is not None:
                    self._render_platform.teardown()

            # 5. Build EpisodeRecords for THIS NODE from in-memory results
            local_records = []
            for r in all_results:
                trajectory = r.pop("_trajectory", [])
                episode = r.pop("_episode", {})
                episode_results = dict(r)
                local_records.append(
                    EpisodeRecord(
                        episode=episode,
                        trajectory=trajectory,
                        episode_results=episode_results,
                    )
                )

            # 6. Aggregate and save summary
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

    def _load_completed_results(
        self, run_dir: Path, total_episodes: int
    ) -> dict[int, dict]:
        """Scan episode dirs and return a sparse {dataset_index: result} map.

        Walks every episode directory under ``run_dir/episodes``. Each dir is
        named ``{dataset_idx:03d}_<episode_id>`` — we parse the numeric prefix
        and treat it as the dataset index (stable across filter changes between
        runs). For each dir:

        - If ``result.json`` parses **and** does not carry an ``"error"`` field
          (or ``self.resume_keep_errors`` is True), the dir is treated as
          complete and the result is added to the returned map.
        - Otherwise (no result.json, corrupt result.json, or — by default —
          an error'd result.json), the dir is treated as incomplete and
          **removed** so the next run starts from a clean slate.

        The ``"error"`` field is written by the runner after an episode
        exhausts ``--max-retries`` (see ``_run_episode`` retry block). By
        default, ``--resume`` treats those failures as recoverable and reruns
        them; set ``--resume-keep-errors`` to preserve the failure verbatim.

        Unlike the previous implementation, this does NOT stop at the first
        incomplete episode — completed dirs after a gap are preserved and
        their results are reused on resume.

        Args:
            run_dir: The run directory containing episodes/.
            total_episodes: Unused; retained for backwards compatibility.

        Returns:
            ``{dataset_index: result_dict}`` for every episode whose on-disk
            result should be reused on resume. The caller is responsible for
            matching dataset indices against the current run's episode filter.
        """
        import shutil

        # ``total_episodes`` is no longer needed; keep the param for API
        # stability with prior callers / tests.
        del total_episodes

        episodes_dir = run_dir / "episodes"
        if not episodes_dir.exists():
            return {}

        completed: dict[int, dict] = {}
        incomplete_dirs: list[Path] = []
        retried_error_count = 0

        for ep_dir in sorted(episodes_dir.iterdir(), key=lambda d: d.name):
            if not ep_dir.is_dir():
                continue
            try:
                dataset_idx = int(ep_dir.name.split("_", 1)[0])
            except (ValueError, IndexError):
                logger.warning(
                    "Resume: ignoring episode dir without numeric prefix: %s",
                    ep_dir,
                )
                continue

            result_file = ep_dir / "result.json"
            if result_file.exists():
                try:
                    result = json.loads(result_file.read_text())
                except (json.JSONDecodeError, OSError):
                    logger.warning(
                        "Resume: corrupt result.json in %s, treating as incomplete",
                        ep_dir,
                    )
                else:
                    if "error" in result and not self.resume_keep_errors:
                        # Episode failed after max retries last time.
                        # Default policy: rerun it (give it another retry
                        # budget in this resume). Pass --resume-keep-errors
                        # to preserve the failure instead.
                        retried_error_count += 1
                        incomplete_dirs.append(ep_dir)
                    else:
                        completed[dataset_idx] = result
                        continue
            else:
                incomplete_dirs.append(ep_dir)

        if incomplete_dirs:
            extra = (
                f" ({retried_error_count} had previous errors and will be retried)"
                if retried_error_count else ""
            )
            logger.info(
                "Resume: clearing %d incomplete episode dir(s)%s; "
                "keeping %d completed dir(s) on disk",
                len(incomplete_dirs),
                extra,
                len(completed),
            )

            # Heads-up if the cleared dirs hold a lot of frames. ``rmtree``
            # of a several-thousand-PNG dir can sit silent for many seconds
            # on a network filesystem — let the operator know it's not
            # stuck. Threshold is intentionally modest (100) since that's
            # roughly where the pause starts being noticeable.
            total_images = sum(
                len(list(d.rglob("*.png"))) for d in incomplete_dirs
            )
            if total_images > 100:
                logger.warning(
                    "Resume: removing %d image file(s) from %d incomplete "
                    "episode dir(s) — this may take a while on slow disks "
                    "(network FS, spinning rust). This is normal and only "
                    "runs once at the start of resume.",
                    total_images,
                    len(incomplete_dirs),
                )

            rmtree = _fast_rmtree if self.use_parallel_cleanup else shutil.rmtree
            for d in incomplete_dirs:
                rmtree(d)

        return completed

    @staticmethod
    def _hydrate_resumed_result(
        on_disk_result: dict,
        episode: dict,
        run_dir: Path,
        dataset_idx: int,
    ) -> dict:
        """Return a copy of ``on_disk_result`` with ``_episode``/``_trajectory`` attached.

        On save, ``_trajectory`` and ``_episode`` are stripped from
        ``result.json``. To make a resumed result indistinguishable from a
        freshly-run one (so ``aggregate_results`` sees the same shape), we
        re-attach the current ``episode`` dict and re-read ``trajectory.jsonl``
        off disk.

        The episode-id invariant from the previous resume implementation is
        preserved here: a result's ``episode_id`` (when present) must match
        the paired episode's. Mismatch raises so silent metric corruption is
        impossible.
        """
        result = dict(on_disk_result)

        # Invariant guard.
        ep_id_from_result = result.get("episode_id")
        ep_id_from_episode = (
            episode.get("episode_id")
            or episode.get("id")
            or f"ep_{dataset_idx}"
        )
        assert ep_id_from_result is None or str(ep_id_from_result) == str(ep_id_from_episode), (
            f"Resume pairing mismatch at dataset_index {dataset_idx}: "
            f"result.episode_id={ep_id_from_result!r} vs "
            f"episodes[*].episode_id={ep_id_from_episode!r}. "
            f"Run dir + episode filter may have diverged since the original run."
        )

        result["_episode"] = episode

        # Find the on-disk dir whose name starts with the dataset index prefix
        # so we can pick up trajectory.jsonl. Episode-id may have been
        # sanitized into the dirname, so glob by prefix.
        episodes_dir = run_dir / "episodes"
        candidates = list(episodes_dir.glob(f"{dataset_idx:03d}_*"))
        if candidates:
            traj_file = candidates[0] / "trajectory.jsonl"
            if traj_file.exists():
                try:
                    lines = traj_file.read_text().strip().splitlines()
                    result["_trajectory"] = [json.loads(l) for l in lines if l]
                except (json.JSONDecodeError, OSError):
                    result["_trajectory"] = []
            else:
                result.setdefault("_trajectory", [])
        else:
            result.setdefault("_trajectory", [])
        return result

    def _build_sim_tools(self, sim) -> dict:
        """Build per-episode tool callables agents can use synchronously.

        Each callable closes over the simulator (so each parallel worker
        gets its own dispatch target) and round-trips the call through
        ``BaseSimulator.tool_call`` to the bridge subprocess.

        Bridges that don't implement a tool raise NotImplementedError when
        the agent invokes the callable — fail-loud, not silent.
        """
        return {
            "capture_panorama": lambda **kw: sim.tool_call("capture_panorama", kw),
            # Used by HabitatSimGreedyGeodesic; lhpr_vln bridge implements it.
            # Other bridges that don't implement it will raise NotImplementedError
            # on invocation (the agent catches that and degrades to 'stop').
            "next_geodesic_action": lambda **kw: sim.tool_call("next_geodesic_action", kw),
        }

    def _run_episode(
        self,
        sim,
        agent,
        task,
        episode: dict,
        index: int,
        episode_dir: Path,
    ) -> dict:
        """Run a single episode and return metrics."""
        agent.reset()

        dataset_idx = episode.get("_dataset_index", index)
        episode_id = (
            episode.get("episode_id")
            or episode.get("id")
            or f"ep_{dataset_idx}"
        )
        episode_id = str(episode_id)

        # Only the explicitly selected recording client implements this hook.
        for endpoint, client in getattr(agent, "llm_clients", {}).items():
            if callable(getattr(client, "set_request_log", None)):
                client.set_request_log(episode_dir, episode_id, endpoint)

        # Reset simulator (bridge saves images to episode_dir)
        reset_config = task.format_reset_config(episode)
        observation = sim.reset(
            episode_id,
            reset_config,
            episode_output_dir=str(episode_dir),
        )

        # Task-specific post-reset setup (e.g., per-episode action space)
        task.on_episode_reset(observation, agent)

        # Inject per-episode sim tools into the agent (e.g. capture_panorama
        # for VLNAgent). The agent calls these synchronously from inside
        # act() to drive sim capabilities outside the per-step Action
        # protocol. Default BaseAgent.set_episode_tools() is a no-op.
        agent.set_episode_tools(self._build_sim_tools(sim))

        # Write reset entry to trajectory
        trajectory_path = episode_dir / "trajectory.jsonl"
        self._write_trajectory_entry(
            trajectory_path,
            {
                "step": 0,
                "type": "reset",
                "rgb_path": Path(observation.rgb_path).name,
                "agent_pose": observation.agent_pose,
                "reward": 0.0,
                "done": False,
                "info": {},
            },
        )

        # Agent-simulator loop
        trajectory: list[StepResult] = []
        task_description = task.get_instruction(episode)
        start_time = time.monotonic()

        for step in range(task.max_steps):
            action = agent.act(observation, task_description)

            # Handle stop signal (e.g., empty plan from LLM)
            if action.action_name == "<<STOP>>":
                logger.info("Agent signalled stop (empty plan), ending episode")
                break

            step_result = sim.step(action)
            trajectory.append(step_result)

            # Get LLM response + prompt text. ReActAgent stores them in
            # ``memory.steps`` (an ``AgentMemory``); agents like VLNAgent
            # expose a structured per-step debug dict via
            # ``get_step_debug()``. Both are ``None`` for buffered actions.
            from navinone._runtime.core.memory import AgentMemory  # local import: avoid cycle

            llm_response = None
            prompt_text = None
            agent_debug = None
            if hasattr(agent, "get_step_debug"):
                agent_debug = agent.get_step_debug()
            if (
                isinstance(getattr(agent, "memory", None), AgentMemory)
                and agent.memory.steps
            ):
                last_step = agent.memory.steps[-1]
                llm_response = last_step.llm_response
                prompt_text = last_step.prompt_text
            elif agent_debug:
                # Surface the nav prompt + raw response in the top-level
                # fields so easi-monitor renders the principal LLM call.
                prompt_text = next(
                    (
                        c.get("prompt")
                        for c in (agent_debug.get("llm_calls") or [])
                        if c.get("kind") == "nav"
                    ),
                    None,
                )
                llm_response = agent_debug.get("raw_nav_response")

            # Write step entry to trajectory
            triggered_fallback = getattr(agent, "triggered_fallback", False)
            entry = {
                "step": step + 1,
                "type": "step",
                "action": action.action_name,
                "llm_response": llm_response,
                "prompt": prompt_text,
                "triggered_fallback": triggered_fallback,
                # Provenance tag carried by the Action itself. None for
                # normal LLM actions; "parse_fail" / "force_escape" / etc.
                # for fallback strategies. See FALLBACK_SOURCES in
                # navinone._runtime.core.episode for the closed allowlist.
                "fallback_reason": action.source,
                "rgb_path": Path(step_result.observation.rgb_path).name,
                "agent_pose": step_result.observation.agent_pose,
                "reward": step_result.reward,
                "done": step_result.done,
                "info": step_result.info,
            }
            if agent_debug:
                entry["agent_debug"] = agent_debug
            self._write_trajectory_entry(trajectory_path, entry)

            # Feed action outcome back to agent for ReAct reasoning. Bridge
            # contract: ``last_action_success`` is 0.0 / 1.0; ``1.0``
            # default keeps existing behavior for buggy bridges that don't
            # report (fail-open).
            last_success = bool(step_result.info.get("last_action_success", 1.0))
            feedback = step_result.info.get(
                "feedback",
                "success" if last_success else "failed",
            )
            agent.add_feedback(
                action.action_name, feedback, success=last_success,
            )

            observation = step_result.observation

            if step_result.done:
                break

        elapsed = time.monotonic() - start_time

        # Evaluate
        metrics = task.evaluate_episode(episode, trajectory)

        # Aggregation retains trajectories across episodes, but no longer needs
        # image payloads. Keep all frames available until policy/scoring finish.
        from navinone._runtime.core.image import release_image_payloads
        for recorded in trajectory:
            release_image_payloads(recorded.observation)

        # Secondary subtask-judge accuracy (subtask-judge agent only). Flat
        # keys, so they persist to result.json and reload on --resume; the
        # task's aggregate_results sums the confusion counts run-wide.
        if hasattr(agent, "get_judge_stats"):
            judge_stats = agent.get_judge_stats()
            if judge_stats:
                metrics.update(judge_stats)

        # Model-predicted region usage (self-SMG agent only). Region GT is
        # intentionally absent in the self-SMG task, so this records calls
        # rather than an oracle accuracy metric.
        if hasattr(agent, "get_region_stats"):
            region_stats = agent.get_region_stats()
            if region_stats:
                metrics.update(region_stats)

        metrics["episode_id"] = episode_id
        metrics["instruction"] = task_description
        metrics["elapsed_seconds"] = round(elapsed, 2)
        metrics["forced_early_stop"] = getattr(agent, "forced_early_stop", False)

        # Attach trajectory and episode for aggregate_results()
        metrics["_trajectory"] = trajectory
        metrics["_episode"] = episode

        # Snapshot LLM usage for this episode
        if hasattr(agent, "llm_client") and hasattr(agent.llm_client, "get_usage"):
            metrics["llm_usage"] = agent.llm_client.get_usage()
            agent.llm_client.reset_usage()

        return metrics

    @staticmethod
    def _clear_episode_dir(episode_dir: Path) -> None:
        """Remove all files in an episode directory for a clean retry."""
        for f in episode_dir.iterdir():
            if f.is_file():
                f.unlink()

    @staticmethod
    def _write_trajectory_entry(path: Path, entry: dict) -> None:
        """Append a single JSON line to the trajectory file."""
        with path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    @staticmethod
    def _aggregate_llm_usage(results: list[dict]) -> dict:
        """Sum up llm_usage from per-episode results."""
        total = {
            "total_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
        }
        for r in results:
            usage = r.get("llm_usage", {})
            total["total_calls"] += usage.get("num_calls", 0)
            total["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
            total["total_completion_tokens"] += usage.get("completion_tokens", 0)
            total["total_cost_usd"] += usage.get("cost_usd", 0.0)
        total["total_tokens"] = (
            total["total_prompt_tokens"] + total["total_completion_tokens"]
        )
        n = len(results) or 1
        total["avg_prompt_tokens_per_episode"] = round(total["total_prompt_tokens"] / n)
        total["avg_cost_per_episode_usd"] = round(total["total_cost_usd"] / n, 6)
        return total

    def _create_task(self):
        from navinone._runtime.tasks.registry import get_task_entry, load_task_class

        entry = get_task_entry(self.task_name)
        TaskClass = load_task_class(self.task_name)
        return TaskClass(
            split_yaml_path=entry.config_path,
            data_dir=self.data_dir,
            config_overrides=self.task_overrides,
        )

    def _worker_urls(self, worker_id: int = 0) -> dict[str, str | None]:
        """Pin each configured endpoint to one URL for this worker.

        Round-robins over each spec's ``base_urls`` by ``worker_id``.
        Endpoints with no resolved URLs (cloud backends, dummy agents)
        map to ``None``.
        """
        out: dict[str, str | None] = {}
        for name, spec in self.llm_specs.items():
            urls = spec.base_urls or []
            out[name] = urls[worker_id % len(urls)] if urls else None
        return out

    def _llm_client_for(
        self,
        name: str,
        task_config: dict,
        base_url: str | None,
    ):
        """Build the LLM client for endpoint ``name``.

        Reads model / backend / kwargs_raw from ``self.llm_specs[name]``
        so every endpoint flows through the same body. Replaces the
        now-deleted ``_build_llm_client`` / ``_build_judge_client`` pair.

        Returns ``None`` when ``name`` is not configured (caller — the
        agent — decides whether to fall back via :meth:`BaseAgent.get_llm`).
        Legacy backend (``--llm-url`` without ``--backend``) routes
        through the older :class:`LLMApiClient`.
        """
        spec = self.llm_specs.get(name)
        if spec is None:
            return None

        backend = spec.backend
        model = spec.model
        kwargs_raw = spec.kwargs_raw

        if backend and backend != "legacy":
            from navinone._runtime.llm.client import LLMClient
            from navinone._runtime.llm.utils import (
                build_litellm_model,
                parse_llm_kwargs,
                split_kwargs,
                validate_backend,
            )

            validate_backend(backend)
            litellm_model = build_litellm_model(backend, model or "default")

            all_kwargs = parse_llm_kwargs(kwargs_raw)
            _, client_kwargs = split_kwargs(all_kwargs)

            # YAML generation_kwargs are defaults; CLI kwargs win on collision.
            # Applied uniformly to every endpoint — same block goes to every
            # client (per design: per-endpoint YAML overrides are not v1 scope).
            agent_config = task_config.get("agent", {})
            yaml_gen_kwargs = agent_config.get("generation_kwargs", {})
            merged_kwargs = {**yaml_gen_kwargs, **client_kwargs}

            client_class = LLMClient
            if merged_kwargs.pop("record_requests", False):
                from navinone._runtime.llm.recording_client import RecordingLLMClient
                client_class = RecordingLLMClient

            # Local backends need a longer timeout (generation > API speed).
            if base_url and "timeout" not in merged_kwargs:
                merged_kwargs["timeout"] = 600.0

            return client_class(
                model=litellm_model,
                base_url=base_url,
                # ``-1`` is the runner-level sentinel for retrying an episode
                # until it succeeds.  LiteLLM expects a non-negative finite
                # request retry count, so keep its normal default in that mode.
                num_retries=3 if self.max_retries == -1 else self.max_retries,
                **merged_kwargs,
            )

        # Legacy path: --llm-url without --backend.
        from navinone._runtime.llm.api_client import LLMApiClient
        return LLMApiClient(base_url=base_url or "http://127.0.0.1:8000")

    def _create_agent(
        self,
        action_space: list[str],
        task_config: dict,
        worker_urls: dict[str, str | None] | None = None,
    ):
        """Construct the agent for this worker.

        ``worker_urls`` maps endpoint name (``"primary"``, ``"judge"``, ...)
        to the worker's pinned URL for that endpoint. Built by
        :meth:`_worker_urls`. Every configured endpoint becomes an
        :class:`LLMClient` in ``llm_clients`` and is passed to the agent
        uniformly. Agents use :meth:`BaseAgent.get_llm` to look up
        auxiliaries by name (with optional fallback to ``"primary"``).
        """
        from navinone._runtime.agents.registry import get_agent_entry, load_agent_class
        from navinone._runtime.utils.import_utils import import_class

        # Validate the agent_type up front so misconfigured runs fail loud
        # before we open the LLM client / sim subprocess.
        get_agent_entry(self.agent_type)

        worker_urls = worker_urls or {}

        # Build LLM clients per configured endpoint. Every agent (including
        # LLM-less ones) gets the same dict shape; LLM-less agents simply
        # never read it. Each client's backend/model/kwargs flow from the
        # matching LLMSpec in self.llm_specs.
        llm_clients = {
            name: self._llm_client_for(name, task_config, url)
            for name, url in worker_urls.items()
        }

        if self.agent_type == "dummy":
            DummyAgent = load_agent_class("dummy")
            return DummyAgent(action_space=action_space, seed=self.agent_seed)

        elif self.agent_type == "habitat_greedy":
            GreedyAgent = load_agent_class("habitat_greedy")
            return GreedyAgent(action_space=action_space)

        elif self.agent_type in ("react", "multion_subtask"):
            ReActAgent = load_agent_class(self.agent_type)
            agent_config = task_config.get("agent", {})
            subtask_kwargs = (agent_config.get("multion_subtask", {})
                              if self.agent_type == "multion_subtask" else {})

            # Load task-specific prompt builder
            prompt_builder = None
            builder_class_name = agent_config.get("prompt_builder")
            if builder_class_name:
                BuilderClass = import_class(builder_class_name)
                builder_kwargs = agent_config.get("prompt_builder_kwargs", {})
                prompt_builder = BuilderClass(**builder_kwargs)

            return ReActAgent(
                llm_clients=llm_clients,
                action_space=action_space,
                prompt_builder=prompt_builder,
                fallback_action=agent_config.get("fallback_action"),
                fallback_strategy=agent_config.get("fallback_strategy", "default_action"),
                max_fallback_retries=agent_config.get("max_fallback_retries", 1),
                max_consecutive_fallbacks=agent_config.get("max_consecutive_fallbacks", 0),
                **subtask_kwargs,
            )
        elif self.agent_type == "vlnagent":
            VLNAgent = load_agent_class("vlnagent")

            # Resolve kwargs: manifest defaults <- yaml `agent.vlnagent.*` overrides.
            # Shared helper used by the `easi task inspect` CLI so the two
            # never drift. VLNAgent has a closed __init__ signature (no
            # **kwargs), so passthrough keys must NOT be splatted in here.
            from navinone._runtime.tasks.inspect import merge_agent_kwargs
            kwargs = merge_agent_kwargs(
                task_config, "vlnagent", include_passthrough=False
            )

            return VLNAgent(
                llm_clients=llm_clients,
                action_space=action_space,
                **kwargs,
            )

        elif self.agent_type == "nav_react":
            NavReActAgent = load_agent_class("nav_react")
            agent_config = task_config.get("agent", {})

            # Load task-specific prompt builder (same top-level shape as react).
            prompt_builder = None
            builder_class_name = agent_config.get("prompt_builder")
            if builder_class_name:
                BuilderClass = import_class(builder_class_name)
                builder_kwargs = agent_config.get("prompt_builder_kwargs", {})
                prompt_builder = BuilderClass(**builder_kwargs)

            # Resolve kwargs: manifest defaults <- yaml `agent.nav_react.*` overrides.
            # Passthrough top-level keys (prompt_builder, etc.) are wired
            # into the constructor as named args below, so exclude them here
            # to avoid double-passing.
            from navinone._runtime.tasks.inspect import merge_agent_kwargs
            kwargs = merge_agent_kwargs(
                task_config, "nav_react", include_passthrough=False
            )

            return NavReActAgent(
                llm_clients=llm_clients,
                action_space=action_space,
                prompt_builder=prompt_builder,
                **kwargs,
            )

        elif self.agent_type in (
            "nav_react_subtask_judge",
            "nav_react_spatial_memory_subtask_judge",
        ):
            NavSJAgent = load_agent_class(self.agent_type)
            agent_config = task_config.get("agent", {})

            prompt_builder = None
            builder_class_name = agent_config.get("prompt_builder")
            if builder_class_name:
                BuilderClass = import_class(builder_class_name)
                builder_kwargs = agent_config.get("prompt_builder_kwargs", {})
                prompt_builder = BuilderClass(**builder_kwargs)

            from navinone._runtime.tasks.inspect import merge_agent_kwargs
            kwargs = merge_agent_kwargs(
                task_config, self.agent_type, include_passthrough=False
            )

            # No per-agent judge-client construction. The llm_clients
            # dict carries every configured endpoint by name; the agent
            # looks the judge up via self.get_llm(self.judge_alias) and
            # falls back to primary when the named endpoint is missing.
            return NavSJAgent(
                llm_clients=llm_clients,
                action_space=action_space,
                prompt_builder=prompt_builder,
                **kwargs,
            )

        elif self.agent_type == "nav_react_spatial_memory":
            # Same construction shape as nav_react — subclass inherits
            # the constructor signature. Spatial-memory state lives on
            # the agent and is published to memory.spatial_memory each
            # step; the prompt builder reads it via _render_spatial_memory.
            NavSMAgent = load_agent_class("nav_react_spatial_memory")
            agent_config = task_config.get("agent", {})

            prompt_builder = None
            builder_class_name = agent_config.get("prompt_builder")
            if builder_class_name:
                BuilderClass = import_class(builder_class_name)
                builder_kwargs = agent_config.get("prompt_builder_kwargs", {})
                prompt_builder = BuilderClass(**builder_kwargs)

            from navinone._runtime.tasks.inspect import merge_agent_kwargs
            kwargs = merge_agent_kwargs(
                task_config, "nav_react_spatial_memory",
                include_passthrough=False,
            )
            return NavSMAgent(
                llm_clients=llm_clients,
                action_space=action_space,
                prompt_builder=prompt_builder,
                **kwargs,
            )

        else:
            # Registry validated the name above, so we land here only when
            # an agent has a manifest but no construction branch yet.
            raise NotImplementedError(
                f"Agent '{self.agent_type}' has a manifest but no _create_agent "
                f"branch. Add construction logic in EvaluationRunner._create_agent."
            )

    def _create_simulator(
        self, simulator_key: str, task=None, label: str = "bridge", worker_id: int = 0
    ):
        import json as _json

        from navinone._runtime.simulators.registry import (
            create_env_manager,
            get_simulator_entry,
            load_simulator_class,
        )
        from navinone._runtime.simulators.subprocess_runner import SubprocessRunner

        entry = get_simulator_entry(simulator_key)
        env_manager = create_env_manager(simulator_key)
        SimClass = load_simulator_class(simulator_key)
        sim = SimClass()

        self._ensure_simulator_environment(
            simulator_key, env_manager, task=task, runtime=entry.runtime
        )

        # Task-specific bridge overrides simulator default
        bridge_path = (
            task.get_bridge_script_path() if task else None
        ) or sim._get_bridge_script_path()

        extra_args = ["--data-dir", str(self.data_dir)]
        simulator_kwargs = dict(task.simulator_kwargs) if task else {}

        # Extract runner-level timeouts from simulator_configs
        sim_configs = task.simulator_configs if task else {}
        runner_kwargs = {}
        if sim_configs.get("command_timeout"):
            runner_kwargs["command_timeout"] = float(sim_configs["command_timeout"])
        if sim_configs.get("startup_timeout"):
            runner_kwargs["startup_timeout"] = float(sim_configs["startup_timeout"])

        # --- Docker runtime path ---
        if entry.runtime == "docker":
            from navinone._runtime.core.docker_env_manager import DockerEnvironmentManager
            from navinone._runtime.core.render_platforms import get_render_platform

            assert isinstance(env_manager, DockerEnvironmentManager), (
                f"Simulator {simulator_key} declares runtime=docker but env_manager "
                f"is not a DockerEnvironmentManager"
            )

            if simulator_kwargs:
                extra_args.extend(
                    ["--simulator-kwargs", _json.dumps(simulator_kwargs)]
                )

            runner = SubprocessRunner(
                python_executable=env_manager.container_python_path,
                bridge_script_path=bridge_path,
                render_platform=get_render_platform("headless"),
                extra_args=extra_args,
                label=label,
                **runner_kwargs,
            )
            data_dir_str = (
                str(self.data_dir)
                if self.data_dir
                else (
                    entry.data_dir
                    if entry.data_dir
                    else None
                )
            )
            runner.launch_docker(
                docker_env_manager=env_manager,
                data_dir=data_dir_str,
            )
            sim.set_runner(runner)
            return sim, runner

        # --- Conda runtime path (existing) ---

        # Resolve render platform: CLI > task YAML > env_manager default
        from navinone._runtime.simulators.registry import resolve_render_platform

        yaml_platform = sim_configs.get("render_platform") if task else None
        platform_name = (
            self.render_platform_name
            or yaml_platform
            or env_manager.default_render_platform
        )

        if platform_name not in env_manager.supported_render_platforms:
            raise ValueError(
                f"Render platform '{platform_name}' is not supported by "
                f"{env_manager.simulator_name}:{env_manager.version}. "
                f"Supported: {env_manager.supported_render_platforms}"
            )

        # Use pre-setup global platform if available, else resolve per-simulator
        if getattr(self, "_render_platform", None) is not None:
            render_platform = self._render_platform
        else:
            render_platform = resolve_render_platform(
                simulator_key, platform_name, env_manager=env_manager
            )
            render_platform.setup(gpu_ids=self.sim_gpus)
            # Register so teardown() is called in the finally block
            self._render_platform = render_platform
            logger.info("Render platform: %s", render_platform.log_name)

        from navinone._runtime.core.render_platforms import EnvVars

        env_vars = env_manager.get_env_vars(render_platform_name=platform_name)

        if task and task.extra_env_vars:
            env_vars = EnvVars.merge(env_vars, EnvVars(replace=task.extra_env_vars))

        from navinone._runtime.simulators.registry import (
            resolve_render_adapter as _resolve_render_adapter,
        )

        adapter = _resolve_render_adapter(simulator_key, env_manager=env_manager)

        base_render_platform = render_platform
        binding = render_platform.for_worker(worker_id)

        adapter_env = adapter.get_env_vars(binding) if adapter else EnvVars()
        binding_env = EnvVars.merge(binding.extra_env, adapter_env)

        if binding.display:
            binding_env = EnvVars.merge(
                binding_env, EnvVars(replace={"DISPLAY": binding.display})
            )
        if binding.cuda_visible_devices is not None:
            binding_env = EnvVars.merge(
                binding_env,
                EnvVars(replace={"CUDA_VISIBLE_DEVICES": binding.cuda_visible_devices}),
            )

        if self.sim_gpus is not None and binding.cuda_visible_devices is None:
            gpu_id = self.sim_gpus[worker_id % len(self.sim_gpus)]
            # Inject assigned GPU ID for simulators that manage GPU
            # selection natively (e.g. Habitat-Sim via gpu_device_id).
            # These declare "device: gpu" in their YAML.
            if task is not None:
                simulator_kwargs["_assigned_gpu_id"] = gpu_id
            # Only set CUDA_VISIBLE_DEVICES for simulators that don't
            # handle GPU selection themselves (i.e. no "device" config).
            uses_native_gpu = (
                task is not None
                and task.simulator_configs.get("device") in ("gpu", "cpu")
            )
            if not uses_native_gpu:
                env_vars = EnvVars.merge(
                    env_vars, EnvVars(replace={"CUDA_VISIBLE_DEVICES": str(gpu_id)})
                )

        env_vars = EnvVars.merge(env_vars, binding_env)
        render_platform = base_render_platform
        active_binding = binding
        active_adapter = adapter

        if simulator_kwargs:
            extra_args.extend(
                ["--simulator-kwargs", _json.dumps(simulator_kwargs)]
            )

        runner = SubprocessRunner(
            python_executable=env_manager.get_python_executable(),
            bridge_script_path=bridge_path,
            render_platform=render_platform,
            screen_config=env_manager.screen_config,
            extra_args=extra_args,
            extra_env=env_vars if env_vars else None,
            render_adapter=active_adapter,
            worker_binding=active_binding,
            label=label,
            **runner_kwargs,
        )
        runner.launch()
        sim.set_runner(runner)

        return sim, runner
