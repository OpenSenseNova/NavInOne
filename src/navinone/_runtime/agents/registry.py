# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Agent registry with manifest-based auto-discovery.

Scans ``easi/agents/*/manifest.yaml`` to discover available agents and the
class to instantiate for each. Mirrors the pattern used by
``easi/tasks/registry.py`` and ``easi/simulators/registry.py``.

Usage::

    from navinone._runtime.agents.registry import load_agent_class, list_agents
    cls = load_agent_class("react")
    agent = cls(llm_client=..., action_space=[...])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from navinone._runtime.utils.import_utils import import_class as _import_class
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AgentEntry:
    """Registry entry for an agent type."""

    name: str
    description: str
    agent_class: str  # fully-qualified class name
    default_kwargs: dict = field(default_factory=dict)


_registry: dict[str, AgentEntry] | None = None


def _discover_agents() -> dict[str, AgentEntry]:
    """Scan ``easi/agents/*/manifest.yaml`` and build the registry."""
    agents_dir = Path(__file__).parent
    entries: dict[str, AgentEntry] = {}

    for manifest_path in sorted(agents_dir.glob("*/manifest.yaml")):
        try:
            manifest = yaml.safe_load(manifest_path.read_text())
        except Exception as e:
            logger.warning("Failed to load %s: %s", manifest_path, e)
            continue

        name = manifest.get("name")
        if not name:
            logger.warning("Manifest %s missing 'name'; skipping", manifest_path)
            continue
        agent_class = manifest.get("agent_class")
        if not agent_class:
            logger.warning("Manifest %s missing 'agent_class'; skipping", manifest_path)
            continue

        entries[name] = AgentEntry(
            name=name,
            description=manifest.get("description", ""),
            agent_class=agent_class,
            default_kwargs=manifest.get("default_kwargs") or {},
        )

    return entries


def _get_registry() -> dict[str, AgentEntry]:
    global _registry
    if _registry is None:
        _registry = _discover_agents()
    return _registry


def get_agent_entry(name: str) -> AgentEntry:
    """Return the registry entry for ``name`` or raise ``ValueError``."""
    registry = _get_registry()
    if name not in registry:
        raise ValueError(
            f"Unknown agent '{name}'. Available: {sorted(registry.keys())}"
        )
    return registry[name]


def load_agent_class(name: str):
    """Resolve and import the class for an agent by name."""
    entry = get_agent_entry(name)
    return _import_class(entry.agent_class)


def list_agents() -> list[str]:
    """List all registered agent names."""
    return sorted(_get_registry().keys())


def reload() -> None:
    """Force re-discovery (for tests)."""
    global _registry
    _registry = None
