# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Spatial-memory-aware prompt builder for LHPR-VLN.

Subclass of :class:`LHPRVLNSFTV2PromptBuilder` that splices a
``# Spatial Memory:\\n{text}`` block between the mission line and the
closing nav suffix, matching the optional branch in colleague's
``build_common_prompt`` (vln_si_sft/prepare_jsonl_data_parallel.py).

Design contract — three layers:

* **Agent**: maintains spatial-memory state and writes it onto
  ``memory.spatial_memory`` each step. The schema is loose (any shape:
  graph, dict, list, etc.) — agents with no spatial memory leave the
  slot at its default ``None``.
* **AgentMemory**: just holds the slot
  (``AgentMemory.spatial_memory: Any``). Nothing more.
* **This builder**: provides two knobs —
  ``use_spatial_memory`` (master on/off toggle) and
  ``_render_spatial_memory(memory)`` (how to turn the structured state
  into prompt text). Subclasses override ``_render_spatial_memory`` for
  task-specific formats; the base implementation falls back to
  ``str(memory.spatial_memory)`` so duck-typed ``__str__`` methods
  on graph objects work out of the box.

When the toggle is off OR ``memory.spatial_memory`` is ``None`` OR the
renderer returns empty text, the builder behaves identically to
:class:`LHPRVLNSFTV2PromptBuilder` (no spatial memory block emitted).
"""
from __future__ import annotations

from navinone._runtime.core.memory import AgentMemory
from navinone._runtime.tasks.lhpr_vln.prompts.sft_v2 import LHPRVLNSFTV2PromptBuilder
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


class LHPRVLNSpatialMemoryPromptBuilder(LHPRVLNSFTV2PromptBuilder):
    """V2 SFT builder with an optional ``# Spatial Memory:`` block.

    Reads spatial-memory state from ``memory.spatial_memory`` (populated
    by the agent). Renders it via ``_render_spatial_memory(memory)``
    and splices the rendered text between the mission line and the
    closing nav suffix.

    Args:
        window_size, max_history_images, is_subtask: forwarded to
            :class:`LHPRVLNSFTV2PromptBuilder`.
        use_spatial_memory: master toggle. When ``False`` the builder
            never emits the spatial memory block — byte-identical to its
            V2 parent. Useful for A/B comparison without swapping the
            ``prompt_builder`` field in YAML.
    """

    def __init__(
        self,
        window_size: int = 5,
        max_history_images: int = 20,
        is_subtask: bool = False,
        use_spatial_memory: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            window_size=window_size,
            max_history_images=max_history_images,
            is_subtask=is_subtask,
            **kwargs,
        )
        self.use_spatial_memory = use_spatial_memory

    # ---- rendering hook -----------------------------------------------------

    def _render_spatial_memory(self, memory: AgentMemory) -> str:
        """Convert ``memory.spatial_memory`` to prompt-ready text.

        Default implementation: ``str(memory.spatial_memory)`` if the
        slot is populated (lets graph objects with a custom ``__str__``
        render themselves), else ``""``.

        Override in subclasses for task-specific text formats. Returning
        ``""`` (or any falsy string) is treated as "no memory yet" and
        suppresses the block — matches the behaviour of colleague's
        ``if spatial_memory_text:`` branch in build_common_prompt.
        """
        sm = memory.spatial_memory
        if sm is None:
            return ""
        return str(sm)

    # ---- Override only build_messages: post-process content list -----------

    def build_messages(self, memory: AgentMemory) -> list[dict]:
        messages = super().build_messages(memory)
        if not self.use_spatial_memory:
            return messages

        try:
            text = self._render_spatial_memory(memory) or ""
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "_render_spatial_memory raised %s; emitting prompt "
                "without spatial memory block",
                e,
            )
            return messages

        if not text:
            return messages

        content = messages[0]["content"]
        # Sentinel: the V2 base always places the closing nav suffix as the
        # final text block. If that invariant is ever broken, the splice
        # would land in the wrong slot — fail loud here rather than emit a
        # silently malformed prompt.
        assert content and content[-1].get("type") == "text", (
            "LHPRVLNSpatialMemoryPromptBuilder expected the closing nav "
            "suffix as the last text block in the V2 content list, but "
            "found type=%r" % (content[-1].get("type") if content else None)
        )
        content.insert(-1, {
            "type": "text",
            "text": f"\n# Spatial Memory:\n{text}",
        })
        return messages
