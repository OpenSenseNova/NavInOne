# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Read-only inspection helpers for resolved task YAML configs.

Backs the ``easi task inspect`` and ``easi task diff`` CLI commands.
Also used by ``EvaluationRunner._create_agent`` to merge agent manifest
defaults with per-task yaml overrides (so the CLI's "what config will
actually be used" answer matches what the runner does at run time).
"""
from __future__ import annotations

from navinone._runtime.agents.registry import get_agent_entry
from navinone._runtime.tasks.registry import get_task_entry
from navinone._runtime.tasks.yaml_utils import resolve_task_yaml

# Reserved keys inside the yaml `agent:` block that are NOT per-agent-type
# override dicts. Anything else under `agent:` whose value is a dict is
# assumed to be an agent-name override block (e.g. `agent.vlnagent.*`).
_AGENT_PASSTHROUGH_KEYS = frozenset({
    "prompt_builder",
    "prompt_builder_kwargs",
    "generation_kwargs",
    "fallback_strategy",
    "fallback_action",
    "max_fallback_retries",
    "max_consecutive_fallbacks",
})


def merge_agent_kwargs(
    task_config: dict,
    agent_type: str,
    *,
    include_passthrough: bool = True,
) -> dict:
    """Return the effective ``agent`` block for ``agent_type``.

    Args:
        task_config: The fully resolved task config dict.
        agent_type: e.g. ``"react"``, ``"vlnagent"``, ``"nav_react"``.
        include_passthrough: If True (default), include top-level keys from
            the yaml ``agent:`` block (``prompt_builder``, etc.) in the
            returned dict. Set False when the caller already wires those
            into the agent constructor as named arguments.
    """
    entry = get_agent_entry(agent_type)
    yaml_agent = task_config.get("agent") or {}
    yaml_overrides = yaml_agent.get(agent_type) or {}

    merged_agent_kwargs = {**entry.default_kwargs, **yaml_overrides}
    if not include_passthrough:
        return merged_agent_kwargs

    passthrough = {
        k: v for k, v in yaml_agent.items()
        if k in _AGENT_PASSTHROUGH_KEYS
    }
    return {**passthrough, **merged_agent_kwargs}


def apply_cli_overrides(
    task_config: dict,
    *,
    llm_kwargs_raw: str | None = None,
    render_platform: str | None = None,
) -> dict:
    """Apply ``easi start`` CLI flag overlays to a resolved task config.

    Returns a deep-copy; the input dict is not modified.

    Models exactly the two flags whose values mutate yaml field values at
    runtime. Everything else CLI-side either selects a manifest/dataset,
    sets an LLM endpoint, or controls operational scaling — none of which
    touch yaml.

    Overlay semantics:

    * ``render_platform``: replaces ``simulator_configs.render_platform``
      outright. Creates the ``simulator_configs`` block if missing.
    * ``llm_kwargs_raw``: parsed as JSON via
      :func:`navinone._runtime.llm.utils.parse_llm_kwargs`, then split via
      :func:`navinone._runtime.llm.utils.split_kwargs`. The client portion is overlaid
      on ``agent.generation_kwargs`` (CLI wins per-key); the server portion
      (``tensor_parallel_size`` etc.) is silently dropped since it never
      lands in yaml. Creates the ``agent`` block if missing.

    Args:
        task_config: A resolved task config (output of
            :func:`resolve_task_yaml`).
        llm_kwargs_raw: Raw ``--llm-kwargs`` JSON string, or None.
        render_platform: Raw ``--render-platform`` value, or None.

    Returns:
        New deep-copied dict with overlays applied.

    Raises:
        ValueError: If ``llm_kwargs_raw`` is not valid JSON or not a dict.
    """
    import copy

    cfg = copy.deepcopy(task_config)

    if render_platform is not None:
        # yaml `simulator_configs: ~` parses to None, so setdefault alone
        # is insufficient — coerce a null block to an empty dict first.
        if not isinstance(cfg.get("simulator_configs"), dict):
            cfg["simulator_configs"] = {}
        cfg["simulator_configs"]["render_platform"] = render_platform

    if llm_kwargs_raw:
        from navinone._runtime.llm.utils import parse_llm_kwargs, split_kwargs

        all_kw = parse_llm_kwargs(llm_kwargs_raw)
        _server, client_kwargs = split_kwargs(all_kw)
        if not isinstance(cfg.get("agent"), dict):
            cfg["agent"] = {}
        yaml_gen = cfg["agent"].get("generation_kwargs") or {}
        cfg["agent"]["generation_kwargs"] = {**yaml_gen, **client_kwargs}

    return cfg


def inspect_task(
    task_name: str,
    agent_type: str | None = None,
    *,
    llm_kwargs_raw: str | None = None,
    render_platform: str | None = None,
) -> dict:
    """Return the fully-resolved config for ``task_name``.

    Order of operations:
      1. resolve_task_yaml          (extends chain merge)
      2. apply_cli_overrides        (--llm-kwargs, --render-platform)
      3. merge_agent_kwargs         (only if agent_type given)

    Step 3 runs AFTER step 2 so the merged agent block reflects any CLI
    generation_kwargs overlay.
    """
    entry = get_task_entry(task_name)
    config = resolve_task_yaml(entry.config_path)
    config = apply_cli_overrides(
        config,
        llm_kwargs_raw=llm_kwargs_raw,
        render_platform=render_platform,
    )
    if agent_type is not None:
        config["agent"] = merge_agent_kwargs(config, agent_type)
    return config


def diff_configs(a: dict, b: dict) -> list[tuple[str, str, object]]:
    """Return a list of differences between two resolved config dicts.

    Each tuple is ``(op, dotted_path, value)`` where ``op`` is:

    * ``"~"`` — value changed; ``value`` is ``(a_value, b_value)``
    * ``"+"`` — key added in ``b``; ``value`` is ``b[key]``
    * ``"-"`` — key removed from ``b``; ``value`` is ``a[key]``

    Lists are compared as scalars (whole-list replacement), matching
    :func:`deep_merge` semantics. Dicts are walked recursively.

    The output order is deterministic: keys visited in sorted order at
    every level.
    """
    out: list[tuple[str, str, object]] = []
    _diff_walk(a, b, "", out)
    return out


def _diff_walk(a: object, b: object, path: str, out: list) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a:
                out.append(("+", p, b[k]))
            elif k not in b:
                out.append(("-", p, a[k]))
            else:
                _diff_walk(a[k], b[k], p, out)
        return
    if a != b:
        out.append(("~", path, (a, b)))


def format_diff_unified(diff: list[tuple[str, str, object]]) -> str:
    """Render a diff list as a unified-style string (one line per op)."""
    lines: list[str] = []
    for op, path, val in diff:
        if op == "~":
            old, new = val  # type: ignore[misc]
            lines.append(f"~ {path}: {old!r} -> {new!r}")
        elif op == "+":
            lines.append(f"+ {path}: {val!r}")
        elif op == "-":
            lines.append(f"- {path}: {val!r}")
    return "\n".join(lines)
