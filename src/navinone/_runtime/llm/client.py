# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Unified LLM client wrapping LiteLLM.

Provides text generation with optional response_format pass-through
for API-level JSON schema enforcement.

Usage tracking is cumulative — call get_usage() to snapshot, reset_usage() between episodes.
"""
from __future__ import annotations

from typing import Any

from navinone._runtime.llm.schemas import LITELLM_PARAMS, VLLM_EXTRA_BODY_PARAMS
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)

# Lazy imports to avoid requiring litellm when not needed.
litellm = None


def _ensure_imports() -> None:
    """Import litellm on first use."""
    global litellm
    if litellm is None:
        try:
            import litellm as _litellm
        except ImportError as e:
            raise ImportError(
                "LLMClient requires litellm. "
                "Install with: pip install easi[llm]"
            ) from e
        litellm = _litellm
        # Suppress litellm's verbose logging
        litellm.suppress_debug_info = True


class LLMClient:
    """Unified LLM client for all backends."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        num_retries: int = 3,
        timeout: float = 120.0,
        **kwargs: Any,
    ):
        self.model = model
        self.base_url = base_url
        self.num_retries = num_retries
        self.timeout = timeout
        # Split kwargs into litellm params, vLLM extra_body, and unknown (dropped).
        self.default_kwargs = {k: v for k, v in kwargs.items() if k in LITELLM_PARAMS}
        self._extra_body = {k: v for k, v in kwargs.items() if k in VLLM_EXTRA_BODY_PARAMS}
        dropped = {k: v for k, v in kwargs.items()
                   if k not in LITELLM_PARAMS and k not in VLLM_EXTRA_BODY_PARAMS}
        if dropped:
            logger.debug("Dropping unsupported generation kwargs: %s", dropped)
        self._usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "num_calls": 0,
            "cost_usd": 0.0,
        }

    def generate(self, messages: list[dict], response_format: dict | None = None) -> str:
        """Generate text completion. Drop-in for LLMApiClient.generate()."""
        _ensure_imports()

        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "num_retries": self.num_retries,
            "timeout": self.timeout,
            "drop_params": True,
            **self.default_kwargs,
        }
        # extra_body carries vLLM-specific flags (e.g. skip_special_tokens).
        # Only attach it for local servers (base_url set); cloud APIs (Gemini,
        # OpenAI, Anthropic) reject unknown extra_body fields with HTTP 400.
        if self._extra_body and self.base_url:
            call_kwargs["extra_body"] = self._extra_body
        if self.base_url:
            call_kwargs["api_base"] = self.base_url
            # LiteLLM requires an api_key for the openai/ prefix even for local
            # servers. Use OPENAI_API_KEY from env if set (e.g. for proxy auth);
            # fall back to "dummy" for plain vLLM / unauthenticated servers.
            import os
            call_kwargs.setdefault(
                "api_key", os.environ.get("OPENAI_API_KEY", "dummy")
            )
        if response_format is not None:
            call_kwargs["response_format"] = response_format

        logger.trace("LLM call: model=%s, messages=%d", self.model, len(messages))
        try:
            response = self._completion(call_kwargs)
        except Exception as e:
            logger.trace("LLM API error: %s: %s", type(e).__name__, e)
            raise
        reasoning_tokens = self._track_usage(response)

        content = response.choices[0].message.content or ""
        if reasoning_tokens:
            logger.info("LLM thinking_tokens=%d", reasoning_tokens)
        logger.trace("LLM response: %s", content[:200] if content else "")
        return content

    def _completion(self, call_kwargs: dict):
        return litellm.completion(**call_kwargs)

    def get_usage(self) -> dict:
        """Return cumulative usage stats (copy)."""
        return dict(self._usage)

    def reset_usage(self) -> None:
        """Reset usage counters."""
        self._usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "num_calls": 0,
            "cost_usd": 0.0,
        }

    def _track_usage(self, response: Any) -> int:
        """Accumulate token usage and cost from a LiteLLM response. Returns reasoning_tokens."""
        reasoning_tokens = 0
        usage = getattr(response, "usage", None)
        if usage:
            self._usage["prompt_tokens"] += getattr(usage, "prompt_tokens", 0)
            self._usage["completion_tokens"] += getattr(usage, "completion_tokens", 0)
            details = getattr(usage, "completion_tokens_details", None)
            if details:
                reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
                self._usage["reasoning_tokens"] += reasoning_tokens
        self._usage["num_calls"] += 1
        try:
            cost = litellm.completion_cost(completion_response=response)
            self._usage["cost_usd"] += float(cost)
        except Exception:
            pass  # Cost unavailable for local/unknown models
        return reasoning_tokens
