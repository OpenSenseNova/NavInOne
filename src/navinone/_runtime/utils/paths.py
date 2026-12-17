# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Workspace and path management utilities.

IMPORTANT: The default datasets directory is ``./datasets`` (relative to cwd).
All code that needs a datasets directory MUST use ``get_datasets_dir()`` or
``DEFAULT_DATASETS_DIR`` from this module — never hardcode a path.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default directories — single source of truth
# ---------------------------------------------------------------------------

#: Default directory for downloaded datasets, relative to the working directory.
#: Used by ``easi start``, ``easi task download``, runner, and base_task.
DEFAULT_DATASETS_DIR = Path("./datasets")

#: Default cache directory for locks and other transient state.
DEFAULT_CACHE_DIR = Path("outputs/.cache")


def get_cache_dir() -> Path:
    """Return the EASI cache directory, creating it if needed."""
    cache_dir = DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_locks_dir() -> Path:
    """Return the directory for file-based locks."""
    locks_dir = get_cache_dir() / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    return locks_dir


# Module-level latch: only emit the cwd warning once per process so it's
# loud-but-not-spammy even when get_datasets_dir() is hit many times.
_CWD_WARNING_EMITTED = False


def _find_easi_project_root(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` (default: cwd) to find the EASI project root.

    A directory is the project root iff it contains BOTH ``pyproject.toml``
    and an ``easi/`` package subdirectory. Both markers together are a
    strong signal — ``pyproject.toml`` alone is too generic (other Python
    projects on the same machine would otherwise match) and ``easi/``
    alone is also generic (the sub-package directory ``easi/tasks/`` would
    spuriously match if we walked downward).
    """
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "easi").is_dir():
            return candidate
    return None


def _warn_if_cwd_not_project_root() -> None:
    """Loudly warn if cwd looks like the wrong place to invoke EASI.

    The default datasets directory is cwd-relative; running from a
    subdirectory can silently create a duplicate ``datasets/`` directory
    there. We detect this by walking up to find the
    actual project root and comparing it against ``cwd``.

    Fires once per process via ``_CWD_WARNING_EMITTED`` latch.
    """
    global _CWD_WARNING_EMITTED
    if _CWD_WARNING_EMITTED:
        return

    cwd = Path.cwd().resolve()
    root = _find_easi_project_root(cwd)
    if root is None:
        # No project root in ancestry — user is running EASI from a
        # completely unrelated directory (e.g. a temporary directory, or a packaged install).
        # Could be intentional, so stay silent.
        _CWD_WARNING_EMITTED = True
        return
    if root == cwd:
        # cwd IS the project root. All good.
        _CWD_WARNING_EMITTED = True
        return

    # cwd is somewhere INSIDE the EASI project tree but not at the root.
    # The cwd-relative ./datasets is almost certainly wrong.
    canonical_datasets = root / "datasets"
    actual_datasets = (cwd / "datasets").resolve()
    logger.warning(
        "\n"
        "================================================================\n"
        "EASI: running from a non-root directory\n"
        "================================================================\n"
        "  cwd:                       %s\n"
        "  detected project root:     %s\n"
        "  datasets/ will resolve to: %s\n"
        "  canonical datasets/ is:    %s\n"
        "\n"
        "The default datasets path is cwd-relative. Running from this cwd\n"
        "will create or reuse a datasets/ next to your cwd, not the\n"
        "canonical one at the project root. This is the source of most\n"
        "'why is my cache stale?' incidents.\n"
        "\n"
        "To use the canonical location, either:\n"
        "  (a) cd %s\n"
        "      then re-run your easi command, OR\n"
        "  (b) pass --data-dir %s\n"
        "================================================================",
        cwd, root, actual_datasets, canonical_datasets, root, canonical_datasets,
    )
    _CWD_WARNING_EMITTED = True


def get_datasets_dir() -> Path:
    """Return the default directory for datasets.

    Returns ``./datasets`` relative to the current working directory.
    This is the single source of truth — used by the runner, base_task,
    and ``easi task download``.

    Side effect: emits a loud WARNING (once per process) if cwd doesn't
    look like the EASI project root — see ``_warn_if_cwd_not_project_root``.
    """
    _warn_if_cwd_not_project_root()
    DEFAULT_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_DATASETS_DIR


def create_temp_workspace(prefix: str = "easi_") -> Path:
    """Create a unique temporary directory for an IPC workspace."""
    return Path(tempfile.mkdtemp(prefix=prefix))


def cleanup_dir(path: Path) -> None:
    """Remove a directory tree, ignoring errors."""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
