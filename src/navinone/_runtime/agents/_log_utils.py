# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Shared logging helpers for agent implementations."""
from __future__ import annotations


def format_messages_for_log(messages: list[dict]) -> str:
    """Render OpenAI-format messages into a readable string for log output.

    Image blocks become ``[img_N]`` placeholders so that base64 image
    bytes never reach the log. Text blocks are concatenated. Each message
    is prefixed with its role for grep-ability.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            img_idx = 0
            text_parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "image_url":
                    img_idx += 1
                    text_parts.append(f"[img_{img_idx}]")
            text = "".join(text_parts)
        else:
            text = str(content)
        parts.append(f"--- {role} ---\n{text}")
    return "\n".join(parts)
