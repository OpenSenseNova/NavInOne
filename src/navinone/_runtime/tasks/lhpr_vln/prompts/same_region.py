# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""SFT-aligned same-region panorama judgement prompt for LHPR-VLN."""
from __future__ import annotations

import base64
import io
import re
from typing import Any

from PIL import Image

from navinone._runtime.tasks.lhpr_vln.prompts.sft import _encode_image_base64


class LHPRVLNSameRegionPromptBuilder:
    """Compare two equal-sized panorama groups and parse a yes/no answer."""

    @staticmethod
    def build_full_prompt_text(num_images: int) -> str:
        tokens = "<image>" * int(num_images)
        return (
            "You are given two groups of panoramic images from an indoor environment.\n"
            f"Group A: {tokens}\n"
            f"Group B: {tokens}\n"
            "Are these two groups of panoramic images from the same region? "
            'Answer with "yes" or "no".'
        )

    def build_messages(
        self, group_a: list[Any], group_b: list[Any],
    ) -> list[dict]:
        if not group_a or len(group_a) != len(group_b):
            raise ValueError(
                "Same-region groups must be non-empty and equal-sized: "
                f"{len(group_a)} != {len(group_b)}"
            )

        content: list[dict] = [{
            "type": "text",
            "text": (
                "You are given two groups of panoramic images from an indoor "
                "environment.\nGroup A: "
            ),
        }]
        self._append_images(content, group_a)
        content.append({"type": "text", "text": "\nGroup B: "})
        self._append_images(content, group_b)
        content.append({
            "type": "text",
            "text": (
                "\nAre these two groups of panoramic images from the same "
                'region? Answer with "yes" or "no".'
            ),
        })
        return [{"role": "user", "content": content}]

    @staticmethod
    def _append_images(content: list[dict], images: list[Any]) -> None:
        for item in images:
            image_url = LHPRVLNSameRegionPromptBuilder._encode_image(item)
            if not image_url:
                raise ValueError(f"Could not encode same-region image: {item!r}")
            content.append({
                "type": "image_url",
                "image_url": {"url": image_url},
            })

    @staticmethod
    def _encode_image(image: Any) -> str | None:
        if isinstance(image, (str, bytes)):
            return _encode_image_base64(image)
        if not isinstance(image, Image.Image):
            return None
        pil = image.convert("RGB") if image.mode != "RGB" else image
        buffer = io.BytesIO()
        # Training panoramas are lossless PNG files. Preserve the same pixels
        # instead of introducing JPEG artifacts at evaluation time.
        pil.save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{payload}"

    @staticmethod
    def parse_response(response: str) -> bool | None:
        """Return True/False for the last yes/no token, None if unparseable."""
        if not response:
            return None
        tokens = re.findall(r"\b(yes|no)\b", response.lower())
        if not tokens:
            return None
        return tokens[-1] == "yes"
