# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""LH-VLN action tokens and image history, with MultiON camera/stop semantics."""

import re

from navinone._runtime.tasks.lhpr_vln.prompts.sft_v2 import LHPRVLNSFTV2PromptBuilder


class MultiONPromptBuilder(LHPRVLNSFTV2PromptBuilder):
    def __init__(self, stop_instruction=None, **kwargs):
        super().__init__(**kwargs)
        self.stop_instruction = stop_instruction

    def _build_content(self, instruction, history_paths, current_views):
        content = super()._build_content(instruction, history_paths, current_views)
        if self.stop_instruction is not None:
            content[-1]["text"] = content[-1]["text"].replace(
                "If you finish your mission, output <|stop|>.",
                self.stop_instruction,
                1,
            )
        return content

    def parse_response(self, llm_response, memory):
        block = re.search(r"<action>(.*?)</action>", llm_response, re.DOTALL)
        tokens = (block.group(1) if block else llm_response).strip()
        # Reject unknown tokens/text rather than silently changing the plan.
        if not re.fullmatch(r"(?:\s*<\|(?:forward|left|right|stop)\|>)+\s*", tokens):
            return []
        actions = super().parse_response(llm_response, memory)[:self.window_size]
        for index, action in enumerate(actions):
            if action.action_name == "stop":
                return actions[:index + 1]
        return actions
