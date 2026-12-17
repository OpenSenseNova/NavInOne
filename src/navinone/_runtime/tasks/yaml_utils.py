# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""YAML template inheritance utilities.

Provides deep_merge() and resolve_task_yaml() for the 'extends' mechanism.
Split YAMLs reference a base template via 'extends: _base.yaml'. extends
chains are supported (A extends B extends C); cycles raise ValueError.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflicts.

    - Dicts: merged recursively
    - Lists/scalars: replaced entirely (no appending)
    - Missing keys in override: base value kept
    """
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_task_yaml(
    yaml_path: Path,
    _visited: frozenset[Path] | None = None,
) -> dict:
    """Load a task YAML, resolving ``extends:`` chain recursively.

    Supports arbitrary chain depth (``A extends B extends C``). Each level's
    config is deep-merged onto the resolved ancestor, with the innermost
    (most specific) values winning.

    Args:
        yaml_path: Path to the YAML to resolve.
        _visited: Internal — set of resolved-paths seen on the current chain.
            Used for cycle detection; do not pass from outside.

    Returns:
        Fully resolved config dict (every ``extends:`` key stripped).

    Raises:
        FileNotFoundError: If a referenced base YAML doesn't exist.
        ValueError: If a cycle is detected (``A → B → A``).
    """
    yaml_path = yaml_path.resolve()
    _visited = _visited or frozenset()
    if yaml_path in _visited:
        chain = " -> ".join(str(p) for p in (*_visited, yaml_path))
        raise ValueError(f"Cyclic extends detected: {chain}")

    config = yaml.safe_load(yaml_path.read_text())
    if not isinstance(config, dict):
        return config or {}

    extends = config.pop("extends", None)
    if extends is None:
        return config

    base_path = yaml_path.parent / extends
    if not base_path.exists():
        raise FileNotFoundError(
            f"Base YAML not found: {base_path} "
            f"(referenced by extends in {yaml_path})"
        )

    base_config = resolve_task_yaml(base_path, _visited | {yaml_path})
    return deep_merge(base_config, config)
