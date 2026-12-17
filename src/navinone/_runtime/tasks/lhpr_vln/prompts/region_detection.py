# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""SFT-aligned semantic-region detection prompt for LHPR-VLN.

The format mirrors ``gen_agentic_region_detection_qa.py`` in the training
pipeline: up to ten historical front views, followed by the current
left/front/right views, with a short region-name-only answer.
"""
from __future__ import annotations

import re

from navinone._runtime.tasks.lhpr_vln.prompts.sft import _encode_image_base64


CURRENT_OBSERVATION_TEXT = (
    "Current observations — left: <image>, front: <image>, right: <image>\n"
    "What is the name of the semantic region you are currently in? "
    "Output the region name only."
)


class LHPRVLNRegionDetectionPromptBuilder:
    """Build and parse the region-detector QA used during SFT."""

    def __init__(self, max_history_images: int = 10) -> None:
        self.max_history_images = max(1, int(max_history_images))

    def build_full_prompt_text(self, history_count: int) -> str:
        """Return the literal training prompt for ``history_count`` frames."""
        history_count = max(0, int(history_count))
        lines: list[str] = []
        if history_count:
            lines.append(
                f"Recent observations ({self.max_history_images} frames max): "
                + "<image>" * history_count
            )
        lines.append(CURRENT_OBSERVATION_TEXT)
        return "\n".join(lines)

    def build_messages(
        self,
        history_paths: list[str],
        current_views: dict[str, str | None],
    ) -> list[dict]:
        """Build one multimodal user message in training image order."""
        history_paths = [p for p in history_paths[-self.max_history_images:] if p]
        content: list[dict] = []

        if history_paths:
            content.append({
                "type": "text",
                "text": (
                    f"Recent observations ({self.max_history_images} frames max): "
                ),
            })
            for path in history_paths:
                self._append_image(content, path)
            content.append({"type": "text", "text": "\n"})

        labels = (("left", "Current observations — left: "),
                  ("front", ", front: "),
                  ("right", ", right: "))
        for view, label in labels:
            content.append({"type": "text", "text": label})
            self._append_image(content, current_views.get(view))
        content.append({
            "type": "text",
            "text": (
                "\nWhat is the name of the semantic region you are currently in? "
                "Output the region name only."
            ),
        })
        return [{"role": "user", "content": content}]

    @staticmethod
    def _append_image(content: list[dict], path: str | None) -> None:
        if not path:
            raise ValueError("Region detection requires every referenced image")
        image_url = _encode_image_base64(path)
        if not image_url:
            raise ValueError(f"Could not encode region-detection image: {path}")
        content.append({
            "type": "image_url",
            "image_url": {"url": image_url},
        })

    @staticmethod
    def parse_response(response: str) -> str | None:
        """Normalize a valid short region-name response, else return ``None``."""
        if not response:
            return None
        value = response.strip().lower()
        if not value or "\n" in value or len(value.split()) > 4:
            return None
        if not re.fullmatch(r"[a-z0-9][a-z0-9 -]*", value):
            return None
        return re.sub(r"\s+", " ", value)
