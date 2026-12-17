# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Core data structures for observations, actions, and step results."""

from __future__ import annotations

from dataclasses import dataclass, field

# Closed allowlist of source values that classify an Action as "fallback"
# (i.e. flips ``ReActAgent.triggered_fallback`` to True when popped). Any
# string outside this set is treated as informational provenance only.
# New fallback strategies must register their source name here.
FALLBACK_SOURCES: frozenset[str] = frozenset({"parse_fail", "force_escape"})


@dataclass
class Observation:
    """Observation produced by a simulator after reset or step."""

    rgb_path: str
    depth_path: str | None = None
    agent_pose: list[float] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Action:
    """An action to be executed in the simulator.

    Fields:
        action_name: action verb / name from the task's action_space.
        params: action-specific parameter dict.
        source: provenance tag for the action. Recognised values include
            ``"parse_fail"``, ``"force_escape"``, or any future strategy
            name. ``None`` means the action came from a normal LLM
            response. Values in :data:`FALLBACK_SOURCES` are classified as
            fallback by the agent's ``triggered_fallback`` flag.
    """

    action_name: str
    params: dict[str, float] = field(default_factory=dict)
    source: str | None = None


@dataclass
class StepResult:
    """Result of executing one step in the simulator."""

    observation: Observation
    reward: float = 0.0
    done: bool = False
    info: dict[str, float] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    """Bundles all data for one completed episode.

    Used by aggregate_results() to give the aggregation function
    access to both the raw episode data and the full trajectory.
    """

    episode: dict
    trajectory: list[StepResult]
    episode_results: dict[str, float]
