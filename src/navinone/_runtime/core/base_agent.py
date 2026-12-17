# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Abstract base class for agents."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from navinone._runtime.core.episode import Action, Observation
from navinone._runtime.core.protocols import LLMClientProtocol
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


class BaseAgent(ABC):
    """Abstract base for agents that bridge LLM inference and simulator actions.

    LLM clients are passed as a dict keyed by endpoint name. The primary
    endpoint (``--model``-defined) is always under the key ``"primary"``;
    auxiliary endpoints declared via ``--aux-llm`` use whatever name the
    user gave. Single-LLM agents read the primary via the
    :pyattr:`llm_client` convenience property; multi-endpoint agents use
    :pymeth:`get_llm` to look up auxiliaries by name with optional
    fallback to primary.
    """

    def __init__(
        self,
        llm_clients: dict[str, LLMClientProtocol | None] | None,
        action_space: list[str],
    ):
        self.llm_clients: dict[str, LLMClientProtocol | None] = (
            llm_clients or {}
        )
        self.action_space = action_space
        self._step_count: int = 0

    @property
    def llm_client(self) -> LLMClientProtocol | None:
        """The primary LLM client.

        Backwards-compat convenience for single-LLM agents whose call
        sites are ``self.llm_client.generate(...)`` — works identically
        before and after the multi-LLM-server refactor.
        """
        return self.llm_clients.get("primary")

    def get_llm(
        self,
        name: str,
        *,
        fallback: str | None = "primary",
    ) -> LLMClientProtocol | None:
        """Look up an LLM client by endpoint name.

        Args:
            name: Endpoint name to look up (e.g., ``"judge"``).
            fallback: Name to fall back to when ``name`` is not present.
                Default ``"primary"`` matches the common case (an aux
                endpoint that, when unconfigured, should reuse primary).
                Pass ``None`` to disable fallback (returns ``None`` when
                ``name`` is missing).

        Returns:
            The matching :class:`LLMClient` instance, or ``None`` if
            neither ``name`` nor ``fallback`` is configured.
        """
        client = self.llm_clients.get(name)
        if client is None and fallback is not None:
            client = self.llm_clients.get(fallback)
        return client

    @abstractmethod
    def act(self, observation: Observation, task_description: str) -> Action:
        """Return the next action given current observation and task."""
        ...

    def add_feedback(
        self, action_name: str, feedback: str, success: bool | None = None,
    ) -> None:
        """Record action feedback from the environment.

        Default: no-op. Subclasses (e.g., ReActAgent) override to track
        action history and clear action buffer on failure.

        Args:
            action_name: Name of the action just executed.
            feedback: Free-form feedback string from the simulator.
            success: Optional explicit success flag from
                ``StepResult.info["last_action_success"]``. When ``None``,
                subclasses that care about success should fall back to
                keyword sniffing the feedback string for ``"fail"`` /
                ``"error"`` / ``"invalid"``. Provided so subclasses can
                tell the difference between a buggy bridge (no signal) and
                an explicit success/failure.
        """

    def reset(self) -> None:
        """Reset agent state for a new episode."""
        self._step_count = 0

    def set_episode_tools(self, tools: dict[str, Callable]) -> None:
        """Inject per-episode synchronous sim tools (e.g. ``capture_panorama``).

        Called once by the runner after ``reset()`` and before the first
        ``act()``. Default no-op — agents that need sim-side capabilities
        beyond the per-step Action protocol (notably VLNAgent's panorama
        scan) override this to stash the dict.

        Each value is a callable that, when invoked from the runner's main
        process, performs an IPC round-trip to the bridge subprocess and
        returns the result synchronously.
        """

    def get_step_debug(self) -> dict | None:
        """Return a per-step debug payload to merge into trajectory.jsonl.

        Default ``None`` (omitted from trajectory). Agents like VLNAgent
        override to return a structured dict captured during ``act()`` —
        spatial-memory snapshots, LLM call records, override decisions,
        panorama tool payloads — to make the run reproducible from the
        trajectory log alone.
        """
        return None
