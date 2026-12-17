# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""LLMSpec dataclass and CLI parser for --aux-llm flags.

An :class:`LLMSpec` describes one LLM endpoint the runner should make
available to agents — its model, server-side config, optional pre-started
URLs, and the role name agents look it up by.

Two flows construct ``LLMSpec``s in production:

- The primary endpoint, built directly from ``--model``/``--llm-gpus``/...
  with ``name="primary"``.
- Aux endpoints, parsed from ``--aux-llm '<name>:key=val,...'`` strings via
  :func:`parse_aux_llm_spec`.

The lifecycle helper :func:`navinone._runtime.llm.lifecycle.prepare_llm_endpoints` takes
a list of ``LLMSpec``s and resolves each into a URL list + optional server
manager. See ``docs/plans/2026-06-23-multi-llm-server-cli-design.md``.

This module is intentionally separate from :mod:`navinone._runtime.llm.schemas`, which
is reserved for stateless kwarg-routing constants ("no values"). ``LLMSpec``
carries values, so it lives here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable


# Reserved aux name: refers to the primary --model-defined endpoint.
RESERVED_NAMES: frozenset[str] = frozenset({"primary"})

# Keys accepted in the --aux-llm kv-list. Anything else is a hard error
# at parse time (catches typos like "gpu=" instead of "gpus=").
_AUX_LLM_KEYS: frozenset[str] = frozenset({
    "model", "gpus", "instances", "port", "backend",
})


@dataclass(frozen=True)
class LLMSpec:
    """Configuration for one named LLM endpoint.

    Attributes:
        name: Role string agents look up by. ``"primary"`` for the
            ``--model``-defined endpoint; free string for ``--aux-llm`` entries.
        model: HF repo id or model name. ``None`` for URL-only specs.
        backend: ``vllm`` / ``custom`` / ``lmdeploy`` / ``openai`` / etc.
            Defaults to the primary's ``--backend`` when omitted from
            ``--aux-llm``.
        gpus: GPU ids for ``MultiServerManager``. ``None`` for cloud
            backends or URL-only specs.
        instances: Number of server replicas. ``None`` -> manager default (1).
        port: Base port for the server. ``None`` for URL-only specs and for
            aux specs whose port will be auto-assigned by
            :func:`assign_default_ports`.
        kwargs_raw: JSON string of server + client kwargs (the
            ``--llm-kwargs`` blob shape). ``None`` means "inherit from
            primary" at CLI-build time.
        base_urls: Pre-started server URLs. When set, no spawn happens
            (URL-only spec; the URL was either given by ``--aux-llm-url``
            or read back from a previous run's ``config.json``).
    """
    name: str
    model: str | None = None
    backend: str = "vllm"
    gpus: list[int] | None = None
    instances: int | None = None
    port: int | None = None
    kwargs_raw: str | None = None
    base_urls: list[str] | None = None

    def to_dict(self) -> dict:
        """Round-trip serialisable form for ``config.json``."""
        return {
            "name": self.name,
            "model": self.model,
            "backend": self.backend,
            "gpus": list(self.gpus) if self.gpus is not None else None,
            "instances": self.instances,
            "port": self.port,
            "kwargs_raw": self.kwargs_raw,
            "base_urls": (
                list(self.base_urls) if self.base_urls is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LLMSpec":
        """Inverse of :meth:`to_dict`. Tolerant of missing optional keys."""
        return cls(
            name=data["name"],
            model=data.get("model"),
            backend=data.get("backend", "vllm"),
            gpus=(
                list(data["gpus"]) if data.get("gpus") is not None else None
            ),
            instances=data.get("instances"),
            port=data.get("port"),
            kwargs_raw=data.get("kwargs_raw"),
            base_urls=(
                list(data["base_urls"])
                if data.get("base_urls") is not None else None
            ),
        )


def parse_aux_llm_spec(
    value: str, *, default_backend: str = "vllm",
) -> LLMSpec:
    """Parse one ``--aux-llm '<name>:key=val,key=val,...'`` argument.

    Parsing rules:

    - The first ``:`` separates ``<name>`` from the kv-list.
    - The kv-list is split on commas, then walked left-to-right: a token
      containing ``=`` opens a new key; subsequent tokens *without* ``=``
      are appended (comma-rejoined) to the current key's value. This lets
      ``gpus=4,5,6,7`` parse to ``{"gpus": "4,5,6,7"}`` without escaping.
    - ``backend`` defaults to ``default_backend`` (typically the primary
      ``--backend``) when omitted.
    - ``model`` is required.

    Raises ``ValueError`` with a clear message on every malformed input.
    """
    if ":" not in value:
        raise ValueError(
            f"--aux-llm spec missing ':' separator between name and "
            f"kv-list: {value!r}. Expected '<name>:key=val,key=val,...'."
        )
    name, _, kv_str = value.partition(":")
    name = name.strip()
    kv_str = kv_str.strip()

    if not name:
        raise ValueError(f"--aux-llm spec has empty name: {value!r}.")
    if name in RESERVED_NAMES:
        raise ValueError(
            f"--aux-llm name {name!r} is reserved (refers to the "
            f"--model-defined primary endpoint)."
        )
    if not kv_str:
        raise ValueError(
            f"--aux-llm '{name}:...' has empty kv-list. "
            f"At minimum, 'model=...' is required."
        )

    kv_map = _parse_kv_list(kv_str, source=f"--aux-llm '{value}'")

    unknown = set(kv_map) - _AUX_LLM_KEYS
    if unknown:
        raise ValueError(
            f"--aux-llm '{name}': unknown key(s) {sorted(unknown)}. "
            f"Recognised: {sorted(_AUX_LLM_KEYS)}."
        )

    model = kv_map.get("model")
    if not model:
        raise ValueError(
            f"--aux-llm '{name}': missing required 'model=...'."
        )

    gpus_raw = kv_map.get("gpus")
    gpus = (
        _parse_gpu_list(gpus_raw, source=f"--aux-llm '{name}'")
        if gpus_raw else None
    )

    instances = _parse_int(
        kv_map.get("instances"),
        key="instances", source=f"--aux-llm '{name}'",
    )
    port = _parse_int(
        kv_map.get("port"),
        key="port", source=f"--aux-llm '{name}'",
    )

    backend = kv_map.get("backend") or default_backend

    return LLMSpec(
        name=name, model=model, backend=backend,
        gpus=gpus, instances=instances, port=port,
    )


def assign_default_ports(
    primary_port: int,
    aux_specs: Iterable[LLMSpec],
) -> list[LLMSpec]:
    """Fill in default ports for spawning aux specs that didn't set one.

    Default port for the i-th *spawning* aux (0-indexed) is
    ``primary_port + 100 * (1 + i)`` — first aux on 8100 if primary is 8000.

    URL-only specs (``base_urls`` set) skip port assignment entirely.
    Specs with an explicit ``port`` are preserved but still consume an
    aux-index slot (so the next defaulted spec doesn't reuse the same
    default port).

    Raises ``ValueError`` on port collision with primary or among aux.
    """
    used_ports: set[int] = {primary_port}
    result: list[LLMSpec] = []
    aux_index = 0

    for spec in aux_specs:
        if spec.base_urls:
            result.append(spec)
            continue
        if spec.port is None:
            port = primary_port + 100 * (1 + aux_index)
            spec = replace(spec, port=port)
        if spec.port in used_ports:
            raise ValueError(
                f"--aux-llm '{spec.name}': port {spec.port} collides with "
                f"another endpoint (primary or earlier aux)."
            )
        used_ports.add(spec.port)
        aux_index += 1
        result.append(spec)
    return result


# --- Internal parsing helpers ----------------------------------------------


def _parse_kv_list(kv_str: str, *, source: str) -> dict[str, str]:
    """Split a comma-separated kv-list with bare-token value-extension.

    A token containing ``=`` opens a new key; subsequent tokens without
    ``=`` are appended (comma-rejoined) to the current key's value.
    """
    tokens = [t.strip() for t in kv_str.split(",") if t.strip()]
    out: dict[str, str] = {}
    current_key: str | None = None
    for tok in tokens:
        if "=" in tok:
            key, _, val = tok.partition("=")
            key = key.strip()
            if not key:
                raise ValueError(f"{source}: empty key in token {tok!r}.")
            if key in out:
                raise ValueError(f"{source}: duplicate key {key!r}.")
            out[key] = val.strip()
            current_key = key
        else:
            if current_key is None:
                raise ValueError(
                    f"{source}: bare token {tok!r} before any "
                    f"'key=value' pair."
                )
            out[current_key] = f"{out[current_key]},{tok}"
    return out


def _parse_gpu_list(raw: str, *, source: str) -> list[int]:
    try:
        return [int(g.strip()) for g in raw.split(",") if g.strip()]
    except ValueError as e:
        raise ValueError(
            f"{source}: invalid gpus={raw!r} — expected comma-separated "
            f"integer ids."
        ) from e


def _parse_int(raw: str | None, *, key: str, source: str) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"{source}: {key}={raw!r} is not an int.") from e
