# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Abstract base class for tasks (benchmarks).

A task owns:
- Which simulator+version to use (pinned via task.yaml)
- The action space available to the agent
- The dataset (episodes to evaluate on)
- Episode-to-simulator mapping (format_reset_config)
- Success criteria and metrics (evaluate_episode)

Concrete tasks subclass this and implement:
- get_task_yaml_path() — where the task.yaml lives
- format_reset_config() — adapter from dataset episodes to simulator configs
- evaluate_episode() — compute metrics for a completed episode
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from navinone._runtime.core.episode import EpisodeRecord, StepResult
from navinone._runtime.core.exceptions import DatasetError
from navinone._runtime.tasks.yaml_utils import resolve_task_yaml
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)

# Written into a dataset dir once a download has been fully verified. Maps
# every repo file -> its remote byte size. Lets `easi start` re-validate the
# local dataset OFFLINE (no network) on subsequent runs — see
# _download_huggingface for how the online/offline split works.
_DATASET_MANIFEST_NAME = ".easi_dataset_manifest.json"


def _fetch_remote_manifest(repo_id: str, revision: str = "main") -> dict[str, int]:
    """Online: authoritative ``{rfilename: size}`` for every file in the repo.

    Uses ``HfApi.repo_info(files_metadata=True)`` — a single metadata request
    (no file content downloaded), so it's cheap. LFS files (the big zips)
    carry their real size here, which is what makes truncation detectable.
    """
    from huggingface_hub import HfApi

    info = HfApi().repo_info(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        files_metadata=True,
    )
    return {sib.rfilename: sib.size for sib in info.siblings if sib.size is not None}


def _read_cached_manifest(target: Path) -> dict[str, int] | None:
    """Return the cached manifest written at last successful download, or None."""
    path = target / _DATASET_MANIFEST_NAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _write_cached_manifest(target: Path, manifest: dict[str, int]) -> None:
    (target / _DATASET_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )


def _dataset_problems(
    target: Path, manifest: dict[str, int], zip_files: list[str]
) -> list[str]:
    """Offline completeness check of ``target`` against a known manifest.

    Returns a list of human-readable problems (empty == complete). Flags:
    missing files, size mismatches (truncated zip / jsonl), leftover
    ``*.incomplete`` download stubs, and required zips not yet extracted.
    Performs no network I/O.
    """
    problems: list[str] = []

    for rfilename, size in manifest.items():
        # The manifest also lists its own marker on re-write; skip bookkeeping.
        if rfilename == _DATASET_MANIFEST_NAME:
            continue
        fp = target / rfilename
        if not fp.exists():
            problems.append(f"missing: {rfilename}")
        elif size is not None and fp.stat().st_size != size:
            problems.append(
                f"size mismatch: {rfilename} "
                f"(local {fp.stat().st_size} != expected {size})"
            )

    stub_dir = target / ".cache" / "huggingface" / "download"
    if stub_dir.exists():
        for stub in stub_dir.rglob("*.incomplete"):
            problems.append(f"incomplete download stub: {stub.relative_to(target)}")

    for zip_name in zip_files:
        if not (target / f".{zip_name}.extracted").exists():
            problems.append(f"not extracted: {zip_name}")

    return problems


def hf_row_to_episode(row: dict) -> dict:
    """Convert a HuggingFace dataset row to an episode dict.

    HF dataset rows contain all information for a single episode.
    For EB-Alfred_easi: {id, task, repeat_idx, instruction, task_type, trial_id}
    This is a passthrough — the row IS the episode.
    """
    return dict(row)


class BaseTask(ABC):
    """Abstract base for all tasks (benchmarks)."""

    def __init__(
        self,
        data_dir: Path | None = None,
        split_yaml_path: Path | None = None,
        config_overrides: dict | None = None,
    ):
        self._split_yaml_path = split_yaml_path
        self._config = self._load_config()
        if config_overrides:
            from navinone._runtime.tasks.yaml_utils import deep_merge

            self._config = deep_merge(self._config, config_overrides)
        self._episodes: list[dict] | None = None
        self._action_space_cache: list[str] | None = None
        self._data_dir = data_dir
        self._simulator_kwarg_overrides: dict = {}

    @abstractmethod
    def get_task_yaml_path(self) -> Path:
        """Return path to this task's task.yaml."""
        ...

    @abstractmethod
    def format_reset_config(self, episode: dict) -> dict:
        """Translate a dataset episode into simulator reset kwargs.

        This is the core adapter method between dataset format and simulator API.
        """
        ...

    @abstractmethod
    def evaluate_episode(
        self, episode: dict, trajectory: list[StepResult]
    ) -> dict[str, float]:
        """Evaluate a completed episode, returning a metric dict.

        Example return: {"success": 1.0, "spl": 0.73, "distance_to_goal": 0.15}
        """
        ...

    def aggregate_results(
        self, records: list["EpisodeRecord"]
    ) -> dict[str, float]:
        """Aggregate metrics across all completed episodes.

        Default implementation: averages all numeric keys from each
        record's episode_results. Override in subclasses for custom
        aggregation logic (e.g., weighted scores, category breakdowns,
        trajectory-level analysis).

        Args:
            records: List of EpisodeRecord objects. Each contains:
                - episode: raw dataset row dict
                - trajectory: list of StepResult objects
                - episode_results: dict from evaluate_episode()

        Returns:
            Summary metrics dict (placed under "metrics" in summary.json).
        """
        from navinone._runtime.evaluation.metrics import default_aggregate
        logger.info(
            "Using default_aggregate for task '%s'. "
            "Override aggregate_results() in your task class for custom aggregation.",
            self.name,
        )
        return default_aggregate(records)

    # --- Hooks ---

    def on_episode_reset(self, observation, agent) -> None:
        """Called after simulator reset, before the agent-simulator loop.

        Override in subclasses to perform task-specific setup, e.g. updating
        the agent's action space from bridge metadata.

        Args:
            observation: The initial observation from sim.reset().
            agent: The agent instance (may have update_action_space, etc.).
        """

    # --- Shared implementation ---

    def get_bridge_script_path(self) -> Path | None:
        """Return task-specific bridge script path, or None for simulator default.

        Override in subclasses to provide a task-specific bridge that extends
        the generic simulator bridge (e.g., EBAlfredBridge extends AI2ThorBridge).
        """
        return None

    @property
    def simulator_configs(self) -> dict:
        """Full simulator configuration from task YAML (includes additional_deps)."""
        return self._config.get("simulator_configs", {})

    @property
    def additional_deps(self) -> list[str]:
        """Extra pip packages to install in the simulator conda env."""
        return self.simulator_configs.get("additional_deps", [])

    @property
    def simulator_kwargs(self) -> dict:
        """Bridge-facing kwargs (simulator_configs minus runner/infra keys + max_steps)."""
        cfg = dict(self.simulator_configs)
        cfg.pop("additional_deps", None)
        cfg.pop("env_vars", None)
        cfg.pop("command_timeout", None)
        cfg.pop("startup_timeout", None)
        cfg.pop("render_platform", None)
        cfg["max_steps"] = self.max_steps
        # Merge per-worker overrides injected by the runner
        cfg.update(self._simulator_kwarg_overrides)
        return cfg

    def inject_simulator_kwarg(self, key: str, value) -> None:
        """Inject a per-worker override into simulator_kwargs.

        Used by the runner to pass worker-specific values (e.g. assigned GPU ID)
        without mutating the shared task config.
        """
        self._simulator_kwarg_overrides[key] = value

    @property
    def extra_env_vars(self) -> dict[str, str]:
        """Task-level environment variables from simulator_configs.env_vars."""
        return self.simulator_configs.get("env_vars", {})

    def get_instruction(self, episode: dict) -> str:
        """Return human-readable task instruction for this episode.

        Default tries common field names. Override in subclasses
        for benchmarks that use different keys.
        """
        return episode.get("instruction", episode.get("task_description", self.name))

    @property
    def name(self) -> str:
        return self._config["name"]

    @property
    def simulator_key(self) -> str:
        """Returns e.g. 'dummy:v1' — used to look up from simulator registry."""
        return self._config["simulator"]

    @property
    def action_space(self) -> list[str]:
        if self._action_space_cache is None:
            self._action_space_cache = self._build_action_space()
        return self._action_space_cache

    def _build_action_space(self) -> list[str]:
        """Return the action space for this task.

        Override in subclasses to define the action space programmatically.
        """
        return []

    @property
    def max_steps(self) -> int:
        return self._config.get("max_steps", 500)

    def download_dataset(self, force: bool = False) -> Path:
        """Download dataset if needed. Returns path to local data directory.

        Args:
            force: If True, delete cached dataset and re-download.

        - source=local: validate path exists, return it
        - source=huggingface: download via huggingface_hub, cache locally
        """
        dataset_config = self._config.get("dataset", {})
        source = dataset_config.get("source", "local")

        if source == "local":
            path = dataset_config.get("path")
            if path is None:
                # Use built-in episodes (no download needed)
                return Path()
            local_path = Path(path)
            if not local_path.exists():
                raise DatasetError(f"Local dataset path does not exist: {local_path}")
            return local_path

        elif source == "huggingface":
            return self._download_huggingface(dataset_config, force=force)

        else:
            raise DatasetError(f"Unknown dataset source: {source}")

    def load_episodes(self) -> list[dict]:
        """Load and return all episodes from the dataset.

        Subclass override note: the evaluation runner annotates each
        returned dict with the reserved key ``_dataset_index`` (its
        position in the unfiltered dataset) before passing episodes to
        per-episode hooks (``format_reset_config``, ``evaluate_episode``,
        ``on_episode_reset``, etc.). Tasks that override
        ``load_episodes`` should treat ``_dataset_index`` as a reserved
        field — do not write to it or rely on it being absent. The runner
        uses it for folder naming + the default ``episode_id`` so the
        numbers stay stable across full vs. ``--episodes`` filtered runs.
        """
        if self._episodes is not None:
            return self._episodes

        self._episodes = self._load_episodes_from_config()
        logger.info("Loaded %d episodes for task %s", len(self._episodes), self.name)
        return self._episodes

    def get_episode(self, index: int) -> dict:
        """Get a single episode by index."""
        episodes = self.load_episodes()
        if index < 0 or index >= len(episodes):
            raise IndexError(f"Episode index {index} out of range [0, {len(episodes)})")
        return episodes[index]

    def __len__(self) -> int:
        """Number of episodes."""
        return len(self.load_episodes())

    def _load_config(self) -> dict:
        """Load task config from split yaml (if provided) or default task.yaml."""
        yaml_path = self._split_yaml_path or self.get_task_yaml_path()
        if not yaml_path.exists():
            raise DatasetError(f"Task config not found: {yaml_path}")
        return resolve_task_yaml(yaml_path)

    def _load_episodes_from_config(self) -> list[dict]:
        """Load episodes from the dataset.

        Three layouts are supported, in priority order:

        1. ``source: local`` with ``path: null`` (or unset) — falls through
           to ``_get_builtin_episodes()`` (used by ``dummy_task``).
        2. **HF-style layout** (``data/<split>.jsonl`` files at the dataset
           root) — used by both ``source: huggingface`` AND
           ``source: local`` when ``hf_data_dir`` or ``split`` is set in
           the dataset config. This is the recommended layout for new
           tasks and lets contributors clone an HF repo locally + point
           ``source: local`` at the clone for fast iteration.
        3. **Legacy single-file layout** (``episodes.json`` at the dataset
           root) — kept for backwards compatibility with older local
           datasets that pre-date the HF-style layout.
        """
        dataset_config = self._config.get("dataset", {})
        source = dataset_config.get("source", "local")

        if source == "huggingface":
            return self._load_episodes_from_hf(dataset_config)

        # Local source from here on.
        data_dir = self.download_dataset()
        if not data_dir or data_dir == Path():
            return self._get_builtin_episodes()

        # If the YAML configures the HF-style layout (data/<split>.jsonl),
        # use the same loader as the HF source. This is the cloned-HF-repo
        # workflow: contributor clones the HF dataset locally, points
        # ``source: local`` at the clone, edits JSONLs in place, re-runs
        # without re-downloading.
        if dataset_config.get("hf_data_dir") or dataset_config.get("split"):
            return self._load_episodes_from_hf(dataset_config)

        # Legacy single-file fallback.
        episodes_file = data_dir / "episodes.json"
        if episodes_file.exists():
            return json.loads(episodes_file.read_text())

        raise DatasetError(
            f"No episodes.json found in {data_dir}, and the dataset config "
            f"does not declare an HF-style layout (set ``hf_data_dir`` and "
            f"``split`` for ``data/<split>.jsonl`` layouts). Override "
            f"_load_episodes_from_config() for custom loading."
        )

    def _load_episodes_from_hf(self, dataset_config: dict) -> list[dict]:
        """Load episodes from an HF-style dataset layout (subset + split).

        Works for both ``source: huggingface`` (downloads via
        snapshot_download first) and ``source: local`` pointed at a
        directory with the same HF-style layout (e.g. a clone of an HF
        dataset repo). ``self.download_dataset()`` resolves the data dir
        for either source — HF triggers a download, local just returns
        the configured path.

        Loader strategy:

        1. If ``split`` is set AND the corresponding
           ``<data_dir>/<hf_data_dir>/<split>.jsonl`` exists on disk,
           load that file directly. This handles datasets with custom
           split names (anything other than ``train``/``validation``/
           ``test``) that HF's auto-detection collapses into a single
           ``"train"`` split.
        2. Otherwise fall back to HF's auto-detection via
           ``load_dataset(local_path, subset, split=split)`` — useful
           when you want HF's full feature set (multiple subsets,
           streaming, etc.).
        """
        data_dir = self.download_dataset()

        subset = dataset_config.get("subset")
        split_name = dataset_config.get("split")
        # hf_data_dir restricts which subdirectory the datasets library
        # scans for data files.  Useful when the repo also contains large
        # non-episode files (e.g. scene meshes) that would confuse auto-
        # detection.
        hf_data_dir = dataset_config.get("hf_data_dir")

        try:
            from datasets import (
                get_dataset_config_names,
                get_dataset_split_names,
                load_dataset,
            )
        except ImportError:
            raise DatasetError(
                "The 'datasets' library is required for HF episode loading. "
                "Install with: pip install datasets"
            )

        local_path = str(data_dir)

        # Fast path: explicit ``split`` + a matching JSONL on disk.
        # Skips HF's get_dataset_config_names / get_dataset_split_names
        # which collapse custom split names into "train".
        if split_name:
            subdir = (data_dir / hf_data_dir) if hf_data_dir else data_dir
            direct_jsonl = subdir / f"{split_name}.jsonl"
            if direct_jsonl.is_file():
                logger.info(
                    "Loading episodes from %s (split=%s, direct JSONL)",
                    direct_jsonl, split_name,
                )
                import tempfile
                hf_cache = Path(tempfile.gettempdir()) / "easi_hf_cache"
                ds = load_dataset(
                    "json", data_files=str(direct_jsonl), split="train",
                    cache_dir=str(hf_cache),
                )
                episodes = [hf_row_to_episode(row) for row in ds]
                for ep in episodes:
                    ep["_data_dir"] = str(data_dir)
                logger.info("Loaded %d episodes (split=%s)", len(episodes), split_name)
                return episodes

        # Fallback: full HF auto-detection.
        # Auto-detect subset if not specified
        if subset is None:
            configs = get_dataset_config_names(local_path, data_dir=hf_data_dir)
            if len(configs) == 1:
                subset = configs[0]
                logger.info("Auto-detected single subset: %s", subset)
            elif "default" in configs:
                subset = "default"
            else:
                raise DatasetError(
                    f"Dataset at {local_path} has multiple subsets {configs} — "
                    f"please specify 'subset' in task yaml."
                )

        # Auto-detect split if not specified
        if split_name is None:
            splits = get_dataset_split_names(
                local_path, subset, data_dir=hf_data_dir,
            )
            if len(splits) == 1:
                split_name = splits[0]
                logger.info("Auto-detected single split: %s", split_name)
            else:
                raise DatasetError(
                    f"Dataset at {local_path} subset={subset} has "
                    f"multiple splits {splits} — "
                    f"please specify 'split' in task yaml."
                )

        logger.info(
            "Loading episodes from local HF dataset %s subset=%s split=%s",
            local_path, subset, split_name,
        )

        import tempfile
        hf_cache = Path(tempfile.gettempdir()) / "easi_hf_cache"
        ds = load_dataset(local_path, subset, split=split_name,
                          data_dir=hf_data_dir, cache_dir=str(hf_cache))
        episodes = [hf_row_to_episode(row) for row in ds]

        for ep in episodes:
            ep["_data_dir"] = str(data_dir)

        logger.info("Loaded %d episodes from %s/%s/%s",
                     len(episodes), local_path, subset, split_name)
        return episodes

    def _get_builtin_episodes(self) -> list[dict]:
        """Return built-in episodes when no dataset download is needed.

        Override in subclasses that provide built-in test episodes (e.g., DummyTask).
        """
        return []

    def _download_huggingface(self, config: dict, force: bool = False) -> Path:
        """Ensure a HuggingFace dataset is present and complete, returning its dir.

        Online/offline split (so `easi start` works on an unstable network):

        - If a verified-complete download exists, it leaves a cached manifest
          (``.easi_dataset_manifest.json``). When that manifest is present and
          the local files still match it, this returns immediately with NO
          network access — the common case for repeated `easi start` runs.
        - Otherwise (no manifest, failing manifest, or ``force``) it takes the
          online path: fetch the authoritative remote manifest, (resumably)
          download via ``snapshot_download``, verify byte sizes, extract any
          listed zips, then write the manifest for future offline validation.
        """
        from navinone._runtime.utils.locking import file_lock
        from navinone._runtime.utils.paths import get_locks_dir

        repo_id = config["repo_id"]
        revision = config.get("revision", "main")
        zip_files = config.get("zip_files", [])
        lock_path = get_locks_dir() / f"dataset_{repo_id.replace('/', '_')}.lock"

        # Use data_dir if set, otherwise default (./datasets)
        if self._data_dir:
            base_dir = self._data_dir
        else:
            from navinone._runtime.utils.paths import get_datasets_dir
            base_dir = get_datasets_dir()  # returns ./datasets

        with file_lock(lock_path):
            target = base_dir / repo_id.replace("/", "_")

            if force and target.exists():
                import shutil
                logger.info("Force re-download: removing cached %s", target)
                shutil.rmtree(target, ignore_errors=True)

            # --- Offline fast path: validate against the cached manifest ---
            if force:
                logger.info(
                    "Dataset %s: --refresh-data set, re-downloading from remote.",
                    repo_id,
                )
            else:
                cached = _read_cached_manifest(target)
                if cached is not None:
                    problems = _dataset_problems(target, cached, zip_files)
                    if not problems:
                        logger.info(
                            "Dataset %s verified complete (offline) at %s",
                            repo_id, target,
                        )
                        return target
                    logger.warning(
                        "Dataset %s: local files do not match cached manifest "
                        "(%s); going online to resume download.",
                        repo_id, "; ".join(problems),
                    )
                else:
                    logger.info(
                        "Dataset %s: no cached manifest at %s, going online to "
                        "download and verify.",
                        repo_id, target,
                    )

            # --- Online path: (resume) download + verify against remote ---
            try:
                from huggingface_hub import snapshot_download
            except ImportError:
                raise DatasetError(
                    "huggingface_hub is required for HuggingFace downloads. "
                    "Install with: pip install huggingface_hub"
                )

            # Authoritative remote sizes (single metadata request). Used to
            # verify the download actually completed rather than trusting the
            # presence of the target directory (which a partial download also
            # creates).
            remote = _fetch_remote_manifest(repo_id, revision)

            import time as _time

            max_attempts = 5
            for attempt in range(1, max_attempts + 1):
                logger.info(
                    "Downloading dataset %s from HuggingFace (attempt %d/%d)...",
                    repo_id, attempt, max_attempts,
                )
                try:
                    snapshot_download(
                        repo_id=repo_id,
                        local_dir=str(target),
                        repo_type="dataset",
                        revision=revision,
                    )
                    break  # success
                except Exception as e:
                    if attempt < max_attempts:
                        wait = 2 ** attempt  # 2, 4, 8, 16s
                        logger.warning(
                            "Download attempt %d failed: %s. Retrying in %ds...",
                            attempt, e, wait,
                        )
                        _time.sleep(wait)
                    else:
                        raise DatasetError(
                            f"Failed to download {repo_id} after {max_attempts} attempts: {e}"
                        )

            logger.info("Downloaded dataset %s to %s", repo_id, target)

            # Verify the freshly downloaded files against the remote manifest
            # BEFORE extracting. Previously a missing/truncated file was only a
            # warning and the dataset was reported "ready" regardless.
            download_problems = _dataset_problems(target, remote, zip_files=[])
            if download_problems:
                raise DatasetError(
                    f"Dataset {repo_id} download incomplete: "
                    f"{'; '.join(download_problems)}"
                )

            # Extract any .zip files listed in config (raises on a missing zip).
            if zip_files:
                self._extract_zip_files(target, zip_files)

            # Record the verified manifest so future loads validate offline.
            _write_cached_manifest(target, remote)

            return target

    @staticmethod
    def _extract_zip_files(dataset_dir: Path, zip_filenames: list[str]) -> None:
        """Extract listed .zip files within a downloaded dataset directory.

        Raises DatasetError if a listed zip is absent — a missing required
        asset must not be silently treated as success.
        """
        import zipfile as zf

        for zip_name in zip_filenames:
            zip_path = dataset_dir / zip_name
            if not zip_path.exists():
                raise DatasetError(
                    f"Required zip file not found after download: {zip_path}. "
                    f"The dataset is incomplete — re-run the download "
                    f"(use --refresh-data to start clean) and check your network."
                )

            marker = dataset_dir / f".{zip_name}.extracted"
            if marker.exists():
                logger.trace("Already extracted: %s", zip_name)
                continue

            logger.info("Extracting %s...", zip_path)
            with zf.ZipFile(zip_path, "r") as z:
                z.extractall(dataset_dir)

            marker.write_text("extracted")
            logger.info("Extracted %s to %s", zip_name, dataset_dir)
