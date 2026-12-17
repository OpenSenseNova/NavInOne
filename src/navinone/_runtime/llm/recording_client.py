# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Opt-in streaming request telemetry; ordinary evaluations use LLMClient.

TTFT measures arrival of the first nonempty content/reasoning/tool delta,
not a role-only chunk. It includes network/queue time and is chunk-level.
"""
from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

from navinone._runtime.llm import client as client_module
from navinone._runtime.llm.client import LLMClient


_CALL_KINDS = {
    "_split_subtasks_with_fallback": "planner",
    "_query_sft_navigation": "nav",
    "_generate_with_images": "nav",
    "_run_mixed_subtask_judge": "subtask_verify",
    "_verify_subtask_complete": "subtask_verify",
    "_detect_region": "region",
    "_pick_action": "action_retry",
    "_is_same_scene": "scene_dedup",
}


def _call_context():
    # Read-only classification preserves existing agent signatures and retries.
    frame = inspect.currentframe()
    kind, step = "unknown", None
    try:
        while frame is not None:
            owner = frame.f_locals.get("self")
            if owner is not None and type(owner).__module__ == "navinone._runtime.agents.vlnagent.agent":
                if step is None:
                    step = getattr(owner, "_step_count", None)
                if frame.f_code.co_name in _CALL_KINDS:
                    kind = _CALL_KINDS[frame.f_code.co_name]
                    break
            frame = frame.f_back
    finally:
        del frame
    return kind, step


def _without_image_bytes(value):
    if isinstance(value, str) and value.startswith("data:image/"):
        return value.split(";", 1)[0] + ";[image bytes omitted]"
    if isinstance(value, dict):
        return {k: _without_image_bytes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_image_bytes(v) for v in value]
    return value


class RecordingLLMClient(LLMClient):
    def set_request_log(self, episode_dir: Path, episode_id: str, endpoint: str):
        self._request_path = Path(episode_dir) / f"model_requests_{endpoint}.jsonl"
        self._episode_id = episode_id
        self._endpoint = endpoint
        self._request_index = 0
        self.reset_usage()

    def _completion(self, call_kwargs: dict):
        if not hasattr(self, "_request_path"):
            raise RuntimeError("Recording client requires an episode request log")
        kind, step = _call_context()
        record = {
            "type": "model_request", "episode_id": self._episode_id,
            "endpoint": self._endpoint, "request_index": self._request_index,
            "kind": kind, "step": step, "model": self.model,
            "started_at_unix": time.time(), "status": "error",
            "ttft_approx_ms": None, "input_tokens": None, "output_tokens": None,
            "reasoning_tokens": None,
            "messages": _without_image_bytes(call_kwargs["messages"]),
            "response": "", "reasoning_content": "", "finish_reason": None,
        }
        self._request_index += 1
        chunks = []
        stream = None
        kwargs = {**call_kwargs, "stream": True,
                  "stream_options": {"include_usage": True}}
        started = time.perf_counter()
        try:
            stream = client_module.litellm.completion(**kwargs)
            for chunk in stream:
                chunks.append(chunk)
                for choice in chunk.choices:
                    delta = choice.delta
                    content = getattr(delta, "content", None) or ""
                    reasoning = getattr(delta, "reasoning_content", None) or ""
                    if record["ttft_approx_ms"] is None and (
                        content or reasoning or getattr(delta, "tool_calls", None)
                    ):
                        record["ttft_approx_ms"] = (time.perf_counter() - started) * 1000
                    record["response"] += content
                    record["reasoning_content"] += reasoning
                    if choice.finish_reason is not None:
                        record["finish_reason"] = choice.finish_reason
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    record["input_tokens"] = getattr(usage, "prompt_tokens", None)
                    record["output_tokens"] = getattr(usage, "completion_tokens", None)
                    details = getattr(usage, "completion_tokens_details", None)
                    record["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
            record["duration_ms"] = (time.perf_counter() - started) * 1000
            response = client_module.litellm.stream_chunk_builder(
                chunks, messages=call_kwargs["messages"]
            )
            if response is None:
                raise RuntimeError("Empty streaming response")
            record["status"] = "ok"
            return response
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.setdefault("duration_ms", (time.perf_counter() - started) * 1000)
            record["after_ttft_ms"] = (
                record["duration_ms"] - record["ttft_approx_ms"]
                if record["ttft_approx_ms"] is not None else None
            )
            with self._request_path.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if stream is not None and callable(getattr(stream, "close", None)):
                stream.close()
