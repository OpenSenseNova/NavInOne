# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""PromptBuilder protocol and default implementation.

Both protocol methods receive AgentMemory as their state source.
Contributors adding a new task only need to implement build_messages
and parse_response.
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

from navinone._runtime.core.episode import Action, Observation
from navinone._runtime.core.memory import AgentMemory
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)

_IMAGE_READ_RETRIES = 3
_IMAGE_READ_BASE_DELAY = 0.1  # seconds, doubles each retry


def _encode_image_base64(image_path: str) -> str | None:
    """Read an image file and return base64-encoded data URL.

    Validates the image is a complete PNG/JPEG before encoding.
    Retries with exponential backoff if the file appears truncated.
    If still truncated after retries, returns the raw data anyway —
    the caller (vLLM) will raise an error and the episode will restart.

    Returns None only if the file doesn't exist.
    """
    from PIL import Image
    from navinone._runtime.core.image import MemoryImage

    if isinstance(image_path, MemoryImage):
        mime = "image/png" if image_path.endswith(".png") else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(image_path.data).decode('ascii')}"

    p = Path(image_path)
    if not p.exists():
        logger.warning("Image file not found: %s", image_path)
        return None
    suffix = p.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(suffix, "image/png")

    for attempt in range(_IMAGE_READ_RETRIES):
        data = p.read_bytes()
        try:
            Image.open(io.BytesIO(data)).verify()
            return f"data:{mime};base64,{base64.b64encode(data).decode('utf-8')}"
        except Exception:
            if attempt < _IMAGE_READ_RETRIES - 1:
                delay = _IMAGE_READ_BASE_DELAY * (2 ** attempt)
                logger.debug("Image truncated (attempt %d), retrying in %.1fs: %s", attempt + 1, delay, image_path)
                time.sleep(delay)

    # Return the data as-is — let vLLM raise the error and trigger episode restart
    logger.warning("Image still truncated after %d retries, sending anyway: %s", _IMAGE_READ_RETRIES, image_path)
    return f"data:{mime};base64,{base64.b64encode(data).decode('utf-8')}"


def validate_action_name(action_name: str, action_space: list[str]) -> str | None:
    """Validate action name against action_space. Returns canonical name or None."""
    if action_name in action_space:
        return action_name
    # Case-insensitive fallback
    for valid in action_space:
        if valid.lower() == action_name.lower():
            return valid
    return None


@runtime_checkable
class PromptBuilderProtocol(Protocol):
    """Interface for task-specific prompt construction.

    Implementations are referenced in task.yaml via:
        agent:
          prompt_builder: "navinone._runtime.tasks.my_task.prompts.MyPromptBuilder"

    Required methods:
        build_messages(memory) -> list[dict]
        parse_response(llm_response, memory) -> list[Action]

    Optional methods:
        get_response_format(memory) -> dict | None
            Return a response_format dict for API-level JSON enforcement.
            E.g. {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}
            When provided, the agent passes it to LLMClient.generate().
            Builders that don't implement this get no schema enforcement.
    """

    def build_messages(self, memory: AgentMemory) -> list[dict]:
        """Build COMPLETE message list to send to LLM."""
        ...

    def parse_response(self, llm_response: str, memory: AgentMemory) -> list[Action]:
        """Parse LLM response into validated actions."""
        ...


class DefaultPromptBuilder:
    """Generic prompt builder that works with any task.

    Produces OpenAI-format messages with interleaved text+image.
    """

    SYSTEM_TEMPLATE = """You are an embodied agent operating in a simulated environment. Given a task, you must accomplish it by choosing actions from the available action space.

## Task
{task_description}

## Available Actions
{action_list}

## Output Format
You MUST respond with valid JSON in this exact format:
{{
    "observation": "Describe what you see in the current image",
    "reasoning": "Explain your step-by-step reasoning",
    "plan": "Your high-level plan",
    "executable_plan": [
        {{"action": "<action_name>"}},
        {{"action": "<action_name>"}}
    ]
}}

## Guidelines
1. Always output at least one action in executable_plan.
2. Only use actions from the available action list.
3. If previous actions failed, reason about why and try a different approach.
4. Output at most 10 actions per plan.
"""

    STEP_TEMPLATE = """Task: {task_description}

{history_section}

Based on the current observation image, decide your next action(s). Respond with valid JSON."""

    def build_messages(self, memory: AgentMemory) -> list[dict]:
        """Build complete message list from memory state."""
        messages: list[dict] = []

        # System message
        action_list = "\n".join(
            f"  {i}. {name}" for i, name in enumerate(memory.action_space)
        )
        system_text = self.SYSTEM_TEMPLATE.format(
            action_list=action_list,
            task_description=memory.task_description,
        )
        messages.append({"role": "system", "content": system_text})

        # User message with observation
        action_history = memory.action_history
        if action_history:
            history_lines = []
            for i, (action_name, feedback) in enumerate(action_history):
                history_lines.append(f"  Step {i+1}: {action_name} -> {feedback}")
            history_section = "## Action History\n" + "\n".join(history_lines)
        else:
            history_section = "This is the first step."

        text = self.STEP_TEMPLATE.format(
            task_description=memory.task_description,
            history_section=history_section,
        )

        content_parts: list[dict] = [{"type": "text", "text": text}]
        if memory.current_observation and memory.current_observation.rgb_path:
            image_url = _encode_image_base64(memory.current_observation.rgb_path)
            if image_url:
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": image_url},
                })

        messages.append({"role": "user", "content": content_parts})
        return messages

    def parse_response(self, llm_response: str, memory: AgentMemory) -> list[Action]:
        """Parse JSON response into validated actions."""
        try:
            data = json.loads(llm_response)
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse LLM response as JSON: %s", e)
            return []

        plan = data.get("executable_plan", [])
        if not isinstance(plan, list) or not plan:
            logger.warning("No executable_plan in LLM response")
            return []

        actions = []
        for entry in plan:
            if not isinstance(entry, dict):
                continue
            action_name = entry.get("action", "")
            validated = validate_action_name(action_name, memory.action_space)
            if validated:
                actions.append(Action(action_name=validated))
            else:
                logger.warning("Skipping invalid action: '%s'", action_name)
                break

        return actions
