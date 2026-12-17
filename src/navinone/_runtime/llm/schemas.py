# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Schemas describing what kwargs each LLM layer accepts.

Single source of truth for kwarg routing across the LLM stack. The constants
here are intentionally schema-only (no values); concrete values flow through
task YAML + CLI overrides into ``resolved_generation_kwargs`` at run time.

The previous layout had these constants scattered across ``client.py``,
``utils.py``, ``lifecycle.py``, ``server_manager.py``, and
``models/http_server.py``. They have implicit "must stay in sync" invariants
(e.g. every key in ``LMDEPLOY_FLAG_MAP`` must also be in ``SERVER_KWARGS``,
otherwise ``split_kwargs`` would route the kwarg to the client side instead
of the spawned server) — co-locating the schemas lets us enforce those
invariants with a module-level assertion at import time.

What lives here:
    Generation-kwarg allowlists (the client side):
        LITELLM_PARAMS              — kwargs forwarded to ``litellm.completion``
        VLLM_EXTRA_BODY_PARAMS      — kwargs routed to vLLM's ``extra_body``
        HTTP_SERVER_GENERATION_KWARGS — kwargs the custom HTTP server reads
                                        out of the request body

    Server-side kwarg allowlists:
        SERVER_KWARGS               — union of every kwarg that belongs to
                                      an inference server (not the API call)
        VLLM_DEFAULT_SERVER_FLAGS   — vLLM CLI flag defaults the runner
                                      applies if the user did not override
        LMDEPLOY_FLAG_MAP           — EASI kwarg name → lmdeploy CLI flag

    Per-backend metadata:
        BACKEND_PREFIX              — LiteLLM model prefix per backend
        REQUIRED_ENV_VARS           — API key env var per backend
        SPAWN_BACKENDS              — backends that auto-launch a local
                                      server subprocess

What does NOT live here: concrete values (those belong in YAML), prompt
templates, simulator physics constants, render-platform timings.
"""

from __future__ import annotations


# --- Client-side: kwargs forwarded to the LLM API call ----------------------

# Parameters accepted by litellm.completion() / OpenAI chat completions API.
# Anything not in this set is silently dropped to avoid provider rejections.
LITELLM_PARAMS: frozenset[str] = frozenset({
    "temperature", "max_tokens", "top_p", "n", "stop", "seed",
    "frequency_penalty", "presence_penalty", "logit_bias",
    "logprobs", "top_logprobs",
    "response_format", "tools", "tool_choice",
    "stream", "stream_options",
    "user", "metadata",
    "reasoning_effort", "thinking_effort", "thinking",
})

# Parameters passed to vLLM via extra_body (not standard OpenAI params).
VLLM_EXTRA_BODY_PARAMS: frozenset[str] = frozenset({
    "skip_special_tokens",
    "chat_template_kwargs",
})

# Generation kwargs recognised from the request body by the custom
# HTTP model server (easi/llm/models/http_server.py).
HTTP_SERVER_GENERATION_KWARGS: frozenset[str] = frozenset({
    "temperature",
    "max_tokens",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "seed",
})


# --- Server-side: kwargs that belong to the inference server, not the call --

# Union of every kwarg name that belongs to an inference server (vLLM,
# custom HTTP, or lmdeploy). Consumed by ``split_kwargs`` to peel
# server-bound kwargs off of the user's --llm-kwargs blob.
SERVER_KWARGS: frozenset[str] = frozenset({
    # --- vLLM CLI flags + custom HTTP server kwargs ---
    "tensor_parallel_size",
    "gpu_memory_utilization",
    "max_model_len",
    "dtype",
    "quantization",
    "enforce_eager",
    "enable_prefix_caching",
    "trust_remote_code",
    "hf_overrides",
    "tokenizer_mode",
    "seed",
    "max_num_seqs",
    "max_num_batched_tokens",
    "enable_log_requests",
    "limit_mm_per_prompt",
    "chat_template_content_format",
    "chat_template",
    "model_path",
    "startup_timeout",
    # --- lmdeploy-native CLI flag keys (mirror LMDEPLOY_FLAG_MAP below) ---
    "tp",
    "session_len",
    "cache_max_entry_count",
    "engine",
    "quant_policy",
    "model_format",
    "server_name",
    "max_batch_size",
    "max_prefill_token_num",
    "vision_max_batch_size",
    "rope_scaling_factor",
    "revision",
    "model_name",
    # NB: enable_prefix_caching, dtype, trust_remote_code, chat_template are
    # shared key names with vLLM and only declared once above.
})

# vLLM defaults the runner injects if the user did not override them.
VLLM_DEFAULT_SERVER_FLAGS: dict[str, object] = {
    "enable_prefix_caching": True,
    # vLLM >=0.10 dropped --disable-log-requests; logging is off by default
    # and the flag is now --enable-log-requests / --no-enable-log-requests.
    "enable_log_requests": False,
}

# EASI --llm-kwargs key -> lmdeploy api_server CLI flag.
# Keys are intentionally lmdeploy-native (tp, session_len, ...) rather
# than translated from vLLM names — users see them in lmdeploy docs.
# Note: keys whose value is a bool render as a bare flag when True and are
# omitted when False (lmdeploy uses argparse store_true). Non-bool values
# render as ``[flag, str(value)]``.
LMDEPLOY_FLAG_MAP: dict[str, str] = {
    "tp": "--tp",
    "session_len": "--session-len",
    "cache_max_entry_count": "--cache-max-entry-count",
    "engine": "--backend",          # lmdeploy's --backend = turbomind | pytorch
    "quant_policy": "--quant-policy",
    "chat_template": "--chat-template",
    "model_format": "--model-format",
    "server_name": "--server-name",
    "dtype": "--dtype",
    "trust_remote_code": "--trust-remote-code",          # bool
    # Throughput / memory tuning
    "max_batch_size": "--max-batch-size",
    "max_prefill_token_num": "--max-prefill-token-num",
    "enable_prefix_caching": "--enable-prefix-caching",  # bool
    # VLM-specific
    "vision_max_batch_size": "--vision-max-batch-size",
    # Context extension
    "rope_scaling_factor": "--rope-scaling-factor",
    # Reproducibility / identity
    "revision": "--revision",
    "model_name": "--model-name",
}


# --- Per-backend metadata ---------------------------------------------------

# Backend prefix mapping for LiteLLM model strings.
# vLLM, custom, lmdeploy and dummy all use OpenAI-compatible APIs.
BACKEND_PREFIX: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "gemini",
    "vllm": "openai",
    "custom": "openai",
    "lmdeploy": "openai",
    "dummy": "openai",
}

# Env vars required per backend (None for backends that don't need an API key).
REQUIRED_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}

# Backends that launch a local OpenAI-compatible server subprocess via
# ``MultiServerManager``. Imported by parallel_runner and runner to gate
# GPU-allocation warnings and lifecycle decisions consistently.
SPAWN_BACKENDS: tuple[str, ...] = ("vllm", "custom", "lmdeploy")


# --- Cross-constant invariants (fail-loud at import time) -------------------

# Every lmdeploy-routable key must also live in SERVER_KWARGS, otherwise
# split_kwargs would send it to the client and lmdeploy would never see it.
# Drift here used to be enforced only by a comment in utils.py.
_lmdeploy_orphans = set(LMDEPLOY_FLAG_MAP) - SERVER_KWARGS
assert not _lmdeploy_orphans, (
    f"LMDEPLOY_FLAG_MAP keys must be a subset of SERVER_KWARGS — "
    f"orphans (would never reach the server): {sorted(_lmdeploy_orphans)}"
)

# Every spawn backend should be reachable as a LiteLLM prefix.
_spawn_without_prefix = set(SPAWN_BACKENDS) - set(BACKEND_PREFIX)
assert not _spawn_without_prefix, (
    f"Every SPAWN_BACKENDS entry needs a BACKEND_PREFIX mapping — "
    f"missing: {sorted(_spawn_without_prefix)}"
)
