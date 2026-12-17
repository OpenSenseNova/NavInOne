# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Utility functions for LLM backend configuration."""
from __future__ import annotations

import json
import os

from navinone._runtime.llm.schemas import BACKEND_PREFIX, REQUIRED_ENV_VARS, SERVER_KWARGS


def parse_llm_kwargs(raw: str | None) -> dict:
    """Parse --llm-kwargs JSON string into a dict."""
    if not raw:
        return {}
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON for --llm-kwargs: {e}") from e
    if not isinstance(result, dict):
        raise ValueError("--llm-kwargs must be a JSON object (dict)")
    return result


def split_kwargs(kwargs: dict) -> tuple[dict, dict]:
    """Split kwargs into (server_kwargs, client_kwargs).

    Known server params (tensor_parallel_size, etc.) go to ServerManager.
    Everything else (temperature, max_tokens, etc.) goes to LLMClient.
    """
    server = {k: v for k, v in kwargs.items() if k in SERVER_KWARGS}
    client = {k: v for k, v in kwargs.items() if k not in SERVER_KWARGS}
    return server, client


def build_litellm_model(backend: str, model: str) -> str:
    """Map EASI backend+model to a LiteLLM model string."""
    prefix = BACKEND_PREFIX.get(backend, "openai")
    return f"{prefix}/{model}"


def validate_backend(backend: str) -> None:
    """Raise EnvironmentError if required env var is missing for backend."""
    env_var = REQUIRED_ENV_VARS.get(backend)
    if env_var and not os.environ.get(env_var):
        raise EnvironmentError(
            f"Backend '{backend}' requires the {env_var} environment variable. "
            f"Set it with: export {env_var}=<your-key>"
        )
