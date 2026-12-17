# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Agent memory: shared state between agent and prompt builder."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from navinone._runtime.core.episode import Action, Observation


@dataclass
class StepRecord:
    """Record of a single agent step."""

    observation: Observation
    action: Action | None = None
    feedback: str | None = None
    llm_response: str | None = None  # None for buffered actions
    # Flattened text preview of the prompt sent to the LLM on this step.
    # ``None`` for buffered / fallback steps that didn't re-query. Image
    # blocks are replaced with ``[img_N]`` markers to keep the string small.
    prompt_text: str | None = None
    step_number: int = 0


@dataclass
class AgentMemory:
    """Shared state that the agent populates and the prompt builder reads."""

    task_description: str = ""
    action_space: list[str] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    current_observation: Observation | None = None
    # Optional structured spatial-memory state populated by spatial-memory-
    # aware agents (e.g. a SpatialMemoryGraph instance, a dict of region
    # observations, etc.). The schema is intentionally loose — different
    # agents store different shapes. Prompt builders that want to surface
    # spatial memory in the prompt read this field and render their own
    # text from it (see LHPRVLNSpatialMemoryPromptBuilder._render_spatial_memory).
    # Default ``None`` keeps memory-unaware agents and builders unaffected.
    spatial_memory: Any = None

    @property
    def is_first_turn(self) -> bool:
        """True when no completed steps exist yet."""
        return len(self.steps) == 0

    @property
    def action_history(self) -> list[tuple[str, str]]:
        """(action_name, feedback) for completed steps with feedback."""
        return [
            (s.action.action_name, s.feedback)
            for s in self.steps
            if s.action and s.feedback is not None
        ]

    def record_step(
        self,
        observation: Observation,
        action: Action,
        llm_response: str | None,
        prompt_text: str | None = None,
    ) -> None:
        """Record a completed step (action taken, awaiting feedback)."""
        self.steps.append(
            StepRecord(
                observation=observation,
                action=action,
                llm_response=llm_response,
                prompt_text=prompt_text,
                step_number=len(self.steps),
            )
        )

    def record_feedback(self, feedback: str) -> None:
        """Attach feedback to the most recent step."""
        if self.steps:
            self.steps[-1].feedback = feedback

    def clear(self) -> None:
        """Reset memory for a new episode."""
        self.steps.clear()
        self.current_observation = None
        self.task_description = ""
