# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""V2 SFT-aligned prompt builder for LHPR-VLN.

Mirrors the updated prompt format produced by ``build_user_prompt`` in
``vln_si_sft/prepare_jsonl_data_parallel.py`` (colleague's pipeline, as
of 2026-05-20). Key differences from ``LHPRVLNSFTPromptBuilder`` (v1):

1. Nav instruction moved to the END (after history / current observations /
   mission), not duplicated at the top.
2. ``Here are some examples: ...`` sentence removed from the preamble.
3. History block has a trailing description: ``(at most {N} frames; first
   half evenly sampled from earlier history, last half consecutive recent
   frames, no duplicates)``.
4. New ``is_subtask`` flag: when True, the trailing PS paragraph
   (``So far, you have output <|stop|> N times. ...``) is suppressed and
   the closing nav suffix becomes just ``... <|NAV|>``.

Inherits everything else from v1: action-token vocabulary, multi-action
window output (``<action>...</action>``), parse logic, history sampling,
history reset on stop, and the inherited ``_stop_count`` bookkeeping.

NOTE on image rendering: each ``image_url`` content block is converted by
the InternVL chat template to ``<image>\\n`` at inference time, so the
rendered prompt has a newline after every image — whereas colleague's
training-time pre-tokenization string has ``<image><image>`` with no
separator. This is the same v1 behaviour and is tolerated by the model
in practice; addressing it would require a separate rendering change
outside this builder's scope.
"""
from __future__ import annotations

from navinone._runtime.tasks.lhpr_vln.prompts.sft import (
    LHPRVLNSFTPromptBuilder,
    _encode_image_base64,
)


class LHPRVLNSFTV2PromptBuilder(LHPRVLNSFTPromptBuilder):
    """Prompt builder matching colleague's updated SFT training format.

    Same action-token / multi-action-window output contract as
    ``LHPRVLNSFTPromptBuilder``; only the user-message layout changes.
    Use this for checkpoints trained with the updated
    ``vln_si_sft/prepare_jsonl_data_parallel.py`` pipeline.

    Args:
        window_size: number of future actions the model predicts per call.
            Forwarded to the closing nav-suffix string.
        max_history_images: cap on historical front-view images included
            in the prompt. Forwarded to the history-tail description.
        is_subtask: when True, omits the trailing PS paragraph and emits
            only the base nav instruction + ``<|NAV|>``. Matches the
            ``is_subtask=True`` branch of colleague's ``build_nav_suffix``.
            Use for per-subtask evaluation where there is no cross-task
            stop-count signal to thread through the prompt.
    """

    def __init__(
        self,
        window_size: int = 5,
        max_history_images: int = 20,
        is_subtask: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            window_size=window_size,
            max_history_images=max_history_images,
            **kwargs,
        )
        self.is_subtask = is_subtask

    # ---- Only _build_content changes vs v1 ----------------------------------

    def _build_content(
        self,
        instruction: str,
        history_paths: list[str],
        current_views: list[str],
    ) -> list[dict]:
        """Build the user-message content list matching colleague's format."""
        content: list[dict] = []

        # 1. Preamble (single sentence — no nav instruction here, no examples)
        content.append({"type": "text", "text": (
            "You are an autonomous navigation robot. You will get a task "
            "with historical pictures and current pictures you see."
        )})

        # 2. Historical pictures (interleaved) + trailing description
        if history_paths:
            content.append({
                "type": "text",
                "text": "\n# Your historical pictures are: ",
            })
            for path in history_paths:
                img_url = _encode_image_base64(path)
                if img_url:
                    content.append({"type": "image_url", "image_url": {"url": img_url}})
            content.append({
                "type": "text",
                "text": (
                    f" (at most {self.max_history_images} frames; first half "
                    "evenly sampled from earlier history, last half consecutive "
                    "recent frames, no duplicates)"
                ),
            })

        # 3. Current observations (3 interleaved views)
        view_labels = ["left side", "front side", "right side"]
        content.append({
            "type": "text",
            "text": "\n# Your current observations are ",
        })
        for i, path in enumerate(current_views):
            if i > 0:
                content.append({"type": "text", "text": ", "})
            content.append({"type": "text", "text": f"{view_labels[i]}: "})
            img_url = _encode_image_base64(path)
            if img_url:
                content.append({"type": "image_url", "image_url": {"url": img_url}})

        # 4. Mission
        content.append({
            "type": "text",
            "text": f"\n# Your mission is: {instruction}",
        })

        # 5. Closing nav suffix (at the END now — diff vs v1)
        nav_base = (
            f"\nBased on this information, you need to decide your next "
            f"{self.window_size} actions, which could involve "
            "<|left|>,<|right|>,<|forward|>. "
            "If you finish your mission, output <|stop|>."
        )
        if self.is_subtask:
            content.append({"type": "text", "text": nav_base + " <|NAV|>"})
        else:
            content.append({"type": "text", "text": (
                nav_base + "\n"
                "PS: The mission is complex. You may infer several sub-tasks "
                "within the mission, and output <|stop|> when a sub-task is "
                "achieved. "
                f"So far, you have output <|stop|> {self._stop_count} times. "
                "Historical information reflects progress up to the current "
                "subgoal. <|NAV|>"
            )})

        return content
