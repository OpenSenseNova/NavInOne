# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Subtask-completion judge prompt builder for LHPR-VLN.

Byte-faithful reproduction of the QA format produced by the training-data
generator ``vln_si_sft/prepare_subtask_finish_json_data.py``. The judge is a
binary VLM that, given a navigation subtask and the agent's most recent
``num_history`` timesteps (each = front/left/right views), answers whether the
target object is visible — i.e. whether the subtask is complete.

Training prompt (``PROMPT_TEMPLATE``) and answer (``"{object}, yes"`` /
``"{object}, no"``) are replicated EXACTLY so a checkpoint trained on that data
sees the same format at inference time:

* ``{subtask_text}`` — the natural-language subtask instruction. For the
  per-subtask ``*_subtask_v3`` splits each episode IS a single subtask, so the
  episode ``instruction`` equals the training ``subtask.text``.
* ``{num_steps}`` — number of timesteps in the window (1..num_history).
* ``{image_tokens}`` — ``"<image>" * (num_steps * 3)``.

Per-timestep view order is ``front, left, right`` (matching the training
``STEP_IMAGE_NAMES``), which differs from the navigation builder's
left/front/right ordering. Images are emitted as interleaved ``image_url``
content blocks at the exact slot where the template has ``{image_tokens}``;
the InternVL chat template renders each as ``<image>`` (same tolerated
"newline after each image" detail as the nav builders — see ``sft_v2.py``).
"""
from __future__ import annotations

import re

from navinone._runtime.tasks.lhpr_vln.prompts.sft import _encode_image_base64
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)

# Copied VERBATIM from prepare_subtask_finish_json_data.py. Do not edit without
# re-syncing the training generator — the model is trained on this exact text.
PROMPT_TEMPLATE = (
    "You are given a navigation subtask and the agent's recent observations.\n"
    "Subtask: {subtask_text}\n"
    "The observations cover {num_steps} consecutive timesteps, ordered from earliest "
    "to latest. Each timestep has three views (front, left, right): {image_tokens}\n"
    "First, identify the target object from the subtask description. "
    "Then, determine whether the target object is visible in any of the given images. "
    'Answer with the object name and "yes" or "no".'
)

# Per-timestep view order — matches training STEP_IMAGE_NAMES = (front, left, right).
_VIEW_ORDER = ("front", "left", "right")

# Sentinel used to split the template into the text BEFORE the image tokens and
# the text AFTER, so the interleaved content list reproduces the template
# byte-for-byte regardless of future template edits.
_IMG_SENTINEL = "\x00__IMAGE_TOKENS__\x00"


class LHPRVLNSubtaskJudgePromptBuilder:
    """Builds the subtask-completion QA prompt and parses the yes/no answer."""

    def __init__(self, num_history: int = 5) -> None:
        self.num_history = int(num_history)

    # ---- text reconstruction (used by tests for byte-match assertions) ----

    @staticmethod
    def build_full_prompt_text(subtask_text: str, num_steps: int) -> str:
        """Return the full prompt string identical to the training generator."""
        return PROMPT_TEMPLATE.format(
            subtask_text=subtask_text,
            num_steps=num_steps,
            image_tokens="<image>" * (num_steps * 3),
        )

    # ---- message construction ----

    def build_judge_messages(
        self, subtask_text: str, view_windows: list[dict],
    ) -> list[dict]:
        """Build a single user message with interleaved views.

        Args:
            subtask_text: the natural-language subtask instruction.
            view_windows: chronological list (earliest→latest) of per-timestep
                dicts with ``front``/``left``/``right`` image paths (any may be
                None). Already capped to ``num_history`` by the caller.
        """
        num_steps = len(view_windows)
        # Split the template at the image-token slot so prefix/suffix are
        # byte-identical to the training text around the images.
        templated = PROMPT_TEMPLATE.format(
            subtask_text=subtask_text,
            num_steps=num_steps,
            image_tokens=_IMG_SENTINEL,
        )
        prefix, suffix = templated.split(_IMG_SENTINEL, 1)

        content: list[dict] = [{"type": "text", "text": prefix}]
        for step_views in view_windows:
            for view in _VIEW_ORDER:
                path = step_views.get(view)
                if not path:
                    continue
                img_url = _encode_image_base64(path)
                if img_url:
                    content.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )
        content.append({"type": "text", "text": suffix})

        return [{"role": "user", "content": content}]

    # ---- answer parsing ----

    @staticmethod
    def parse_judge_response(response: str) -> bool:
        """Return True iff the target is judged visible (subtask complete).

        Training answer is ``"{object}, yes"`` / ``"{object}, no"``. We match the
        last standalone yes/no token, case-insensitively. Anything unparseable
        is treated as ``no`` (not complete) — the safe default that keeps the
        agent navigating rather than emitting a spurious stop.
        """
        if not response:
            return False
        tokens = re.findall(r"\b(yes|no)\b", response.lower())
        if not tokens:
            return False
        return tokens[-1] == "yes"
