# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Sticky terminal progress bar that coexists with logging output.

Usage::

    from navinone._runtime.utils.progress import ProgressBar

    bar = ProgressBar(total=50, num_workers=4)
    bar.start()
    # ... in worker threads:
    bar.update(completed=10, failed=1)
    # ... when done:
    bar.stop()

The progress bar renders on stderr, pinned to the bottom of the terminal.
When a log record is emitted, the bar is cleared first so log output is
never corrupted — identical pattern to spinner.py.

In non-TTY mode (piped output), periodic log-line updates are emitted instead.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from navinone._runtime.utils.logging import get_logger

_logger = get_logger(__name__)


_CLEAR = "\r\033[K"  # carriage return + ANSI erase to end of line
_REFRESH_INTERVAL = 0.5  # seconds between redraws
_NON_TTY_LOG_INTERVAL = 30.0  # seconds between log-line updates in non-TTY mode

# Bar characters
_FILL = "█"
_EMPTY = "░"

# Colors (match logging.py conventions)
_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_GRAY = "\033[90m"
_RED = "\033[31m"


class ProgressBar:
    """Thread-safe sticky progress bar for evaluation runs.

    Wraps log handler emit() methods (same pattern as spinner.py) to keep
    the bar at the bottom while logs scroll above.

    Parameters
    ----------
    total:
        Total number of episodes.
    num_workers:
        Number of parallel workers (1 for sequential).
    start_index:
        Number of already-completed episodes (for resume).
    """

    def __init__(
        self,
        total: int,
        num_workers: int = 1,
        start_index: int = 0,
    ):
        self.total = total
        self.num_workers = num_workers
        self.start_index = start_index

        self._completed = start_index
        self._failed = 0
        self._active_workers = 0
        self._elapsed_start: float = 0.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
        self._wrapped: list[tuple[logging.Handler, object]] = []
        self._last_non_tty_log: float = 0.0

        # Multinode heartbeat state — opt-in via enable_multinode_heartbeat().
        # No-op feature until configured; the single-node path never sets it.
        self._mn_enabled = False

    def start(self) -> None:
        """Start the progress bar background thread."""
        self._elapsed_start = time.monotonic()

        if self._is_tty:
            # Wrap existing handlers so they clear the bar before emitting
            for handler in logging.getLogger("easi").handlers:
                original_emit = handler.emit

                def wrapped_emit(record, _orig=original_emit):
                    with self._lock:
                        sys.stderr.write(_CLEAR)
                        sys.stderr.flush()
                        _orig(record)
                        # Redraw bar after log line
                        self._render()

                self._wrapped.append((handler, original_emit))
                handler.emit = wrapped_emit  # type: ignore[method-assign]

            self._thread = threading.Thread(target=self._refresh_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the progress bar and restore handlers."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

        # Final heartbeat / global line — outside the TTY block so multinode
        # nodes (which run non-TTY) still emit it.
        self._maybe_emit_multinode()

        if self._is_tty:
            # Final clear
            with self._lock:
                sys.stderr.write(_CLEAR)
                sys.stderr.flush()

            # Restore original emit methods
            for handler, original_emit in self._wrapped:
                handler.emit = original_emit  # type: ignore[method-assign]
            self._wrapped.clear()

    def update(
        self,
        completed: int | None = None,
        failed: int | None = None,
        active_workers: int | None = None,
    ) -> None:
        """Thread-safe progress update.

        Parameters
        ----------
        completed:
            Total completed episodes (including resumed).
        failed:
            Total failed episodes.
        active_workers:
            Number of currently active worker threads.
        """
        do_log = False
        with self._lock:
            if completed is not None:
                self._completed = completed
            if failed is not None:
                self._failed = failed
            if active_workers is not None:
                self._active_workers = active_workers

            # Non-TTY: emit periodic log lines
            if not self._is_tty:
                now = time.monotonic()
                if now - self._last_non_tty_log >= _NON_TTY_LOG_INTERVAL:
                    self._last_non_tty_log = now
                    do_log = True

        if do_log:
            self._log_progress()

    def enable_multinode_heartbeat(
        self, *, node_idx: int, num_nodes: int, run_dir, is_dp_leader: bool
    ) -> None:
        """Opt into per-node heartbeat emission (+ leader global logging).

        Single cohesive setter so the bar can never be partially configured.
        No-op feature until called; the single-node path never calls it.
        Call after construction, before ``start()``.
        """
        self._mn_node_idx = node_idx
        self._mn_num_nodes = num_nodes
        self._mn_progress_dir = Path(run_dir) / ".progress"
        self._mn_is_leader = is_dp_leader
        self._mn_enabled = True

    def _write_heartbeat(self) -> None:
        """Atomically write this node's progress heartbeat. Never raises."""
        with self._lock:
            completed = self._completed
            total = self.total
            elapsed = time.monotonic() - self._elapsed_start
            eta = self._eta_seconds(elapsed)
        new_completed = completed - self.start_index
        rate = new_completed / elapsed if elapsed > 0 and new_completed > 0 else 0.0
        hb = {
            "node_idx": self._mn_node_idx,
            "completed": completed,
            "total": total,
            "elapsed_s": round(elapsed, 1),
            "rate_eps_per_s": rate,
            "eta_s": eta,
            "updated_at": time.time(),
        }
        path = self._mn_progress_dir / f"node{self._mn_node_idx}.json"
        try:
            _atomic_write_json(path, hb)
        except OSError as exc:  # heartbeat must never break the eval
            _logger.debug("heartbeat write failed (%s): %s", path, exc)

    def _emit_multinode(self) -> None:
        """Write this node's heartbeat; if leader, log + persist the global view."""
        self._write_heartbeat()
        if self._mn_is_leader:
            gp = aggregate_progress(self._mn_progress_dir, self._mn_num_nodes)
            _logger.info("%s", format_global_progress_line(gp))
            self._write_global(gp)

    def _write_global(self, gp: "GlobalProgress") -> None:
        """Persist the aggregated global view to ``.progress/global.json``.

        Machine-readable companion to the logged line — lets tooling read
        whole-job status without parsing logs. Never raises.
        """
        payload = asdict(gp)
        payload["updated_at"] = time.time()
        try:
            _atomic_write_json(self._mn_progress_dir / "global.json", payload)
        except OSError as exc:  # must never break the eval
            _logger.debug("global.json write failed: %s", exc)

    def _maybe_emit_multinode(self) -> None:
        """No-op unless multinode heartbeat was enabled via the setter."""
        if self._mn_enabled:
            self._emit_multinode()

    def _refresh_loop(self) -> None:
        """Background thread: periodically redraw the bar."""
        while not self._stop_event.is_set():
            with self._lock:
                self._render()
            self._stop_event.wait(_REFRESH_INTERVAL)

    def _render(self) -> None:
        """Render the progress bar to stderr. Must be called with _lock held."""
        line = self._format_bar()
        sys.stderr.write(f"{_CLEAR}{line}")
        sys.stderr.flush()

    def _format_bar(self) -> str:
        """Build the progress bar string."""
        completed = self._completed
        total = self.total
        failed = self._failed
        active = self._active_workers
        elapsed = time.monotonic() - self._elapsed_start

        # Percentage and bar
        pct = completed / total if total > 0 else 0
        bar_width = min(self._get_terminal_width() - 60, 30)
        bar_width = max(bar_width, 10)
        filled = int(bar_width * pct)
        bar = _FILL * filled + _EMPTY * (bar_width - filled)

        # Color the bar
        if failed > 0:
            bar_color = _YELLOW
        elif completed >= total:
            bar_color = _GREEN
        else:
            bar_color = _CYAN

        # Elapsed + ETA (shared formatting with the non-TTY log line)
        time_str = self._fmt_duration(elapsed)
        eta = self._eta_seconds(elapsed)
        eta_str = self._fmt_duration(eta) if eta is not None else "--"

        # Build line
        parts = [
            f"{bar_color}{bar}{_RESET}",
            f" {_BOLD}{completed}/{total}{_RESET}",
        ]
        if failed > 0:
            parts.append(f" {_RED}({failed} failed){_RESET}")
        if self.num_workers > 1 and active > 0:
            parts.append(f" {_GRAY}[{active}w]{_RESET}")
        parts.append(f" {_GRAY}{time_str} elapsed, ETA {eta_str}{_RESET}")

        return "".join(parts)

    def _log_progress(self) -> None:
        """Emit a plain log line (for non-TTY mode)."""
        elapsed = time.monotonic() - self._elapsed_start
        with self._lock:
            eta = self._eta_seconds(elapsed)
        eta_str = self._fmt_duration(eta) if eta is not None else "--"
        _logger.info(
            "[Progress] %d/%d episodes (%d failed) — %s elapsed, ETA %s",
            self._completed, self.total, self._failed,
            self._fmt_duration(elapsed), eta_str,
        )
        self._maybe_emit_multinode()

    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        """Format a duration in seconds as ``1h05m`` or ``3m07s``."""
        mins, secs = divmod(int(seconds), 60)
        hours, mins = divmod(mins, 60)
        if hours > 0:
            return f"{hours}h{mins:02d}m"
        return f"{mins}m{secs:02d}s"

    def _eta_seconds(self, elapsed: float) -> float | None:
        """Estimated seconds remaining, or None if not yet computable.

        Extrapolates from episodes completed *this run* (excluding any
        resumed via ``start_index``) so a resumed run's ETA reflects the
        current session's throughput, not a stale historical average.
        Caller must hold ``_lock`` (reads ``_completed``).
        """
        completed = self._completed
        if completed <= self.start_index or completed >= self.total:
            return None
        new_completed = completed - self.start_index
        elapsed_per_ep = elapsed / new_completed
        return (self.total - completed) * elapsed_per_ep

    @staticmethod
    def _get_terminal_width() -> int:
        """Get terminal width, with fallback."""
        try:
            return os.get_terminal_size(sys.stderr.fileno()).columns
        except (ValueError, OSError):
            return 80

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


def _atomic_write_json(path: Path, obj: dict) -> None:
    """Atomic JSON write (tmp in same dir + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@dataclass
class GlobalProgress:
    """Aggregated progress across all multinode heartbeats."""

    done: int
    total: int
    num_reporting: int
    num_nodes: int
    agg_eta_s: float | None       # optimistic: remaining / summed rate
    slowest_eta_s: float | None   # realistic: max node ETA (true whole-job)
    bottleneck_node: int | None


def aggregate_progress(progress_dir, num_nodes: int) -> GlobalProgress:
    """Sum every ``node*.json`` heartbeat under ``progress_dir``.

    Tolerates missing/partial/corrupt files (skipped). The aggregate ETA
    extrapolates from summed throughput; the slowest ETA is the max per-node
    ETA among nodes with work left (the true whole-job bound, since finalize
    waits for all nodes).
    """
    progress_dir = Path(progress_dir)
    done = total = num_reporting = 0
    rate_sum = 0.0
    slowest_eta: float | None = None
    bottleneck: int | None = None
    if progress_dir.is_dir():
        for p in sorted(progress_dir.glob("node*.json")):
            try:
                hb = json.loads(p.read_text())
                c, t = int(hb["completed"]), int(hb["total"])
            except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError):
                continue
            num_reporting += 1
            done += c
            total += t
            r = hb.get("rate_eps_per_s")
            if isinstance(r, (int, float)) and r > 0:
                rate_sum += r
            eta = hb.get("eta_s")
            if c < t and isinstance(eta, (int, float)):
                if slowest_eta is None or eta > slowest_eta:
                    slowest_eta = float(eta)
                    bottleneck = int(hb.get("node_idx", -1))
    remaining = max(0, total - done)
    if num_reporting and remaining == 0:
        agg_eta: float | None = 0.0
    elif rate_sum > 0:
        agg_eta = remaining / rate_sum
    else:
        agg_eta = None
    return GlobalProgress(done, total, num_reporting, num_nodes,
                          agg_eta, slowest_eta, bottleneck)


def format_global_progress_line(gp: GlobalProgress) -> str:
    """Render a one-line global summary for the leader to log."""
    agg = ProgressBar._fmt_duration(gp.agg_eta_s) if gp.agg_eta_s is not None else "--"
    if gp.slowest_eta_s is not None and gp.bottleneck_node is not None:
        slow = (f"slowest node{gp.bottleneck_node} "
                f"ETA {ProgressBar._fmt_duration(gp.slowest_eta_s)}")
    else:
        slow = "slowest ETA --"
    return (f"[GlobalProgress] {gp.done}/{gp.total} done across "
            f"{gp.num_reporting}/{gp.num_nodes} nodes · "
            f"agg-rate ETA {agg} · {slow}")
