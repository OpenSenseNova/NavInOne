# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Prompt templates + parsing helpers — vendored from agent4vln/NavModel/AgentModel.py.

Templates are byte-for-byte identical to upstream. Helper functions vendored:
- ``to_pil`` mirrors upstream's ``_pil``
- ``parse_subtasks`` is verbatim
- ``prepare_*_prompt`` template-fills mirror upstream's ``prepare_*`` methods
- ``extract_action`` does ONLY the upstream substring-match step; upstream's
  ``parse_action`` additionally fires an LLM retry with a strict validator
  and falls back to ``"stop"``. That LLM-retry + stop-default tail is
  implemented inline in ``VLNAgent.act()`` in Phase 3b (it needs the
  agent's LLM client, so it doesn't belong in this stateless helper module).

Action vocabulary and the validator predicates are encoded here so the
agent body can stay slim.

Notes on intentional deviations from upstream:
- ``prepare_nav_prompt`` guards against empty ``subtask_ins`` (upstream
  IndexErrors). Same output for non-empty inputs.
"""
from __future__ import annotations

from typing import Any

from PIL import Image
import numpy as np


# ---- Templates (verbatim from upstream) ------------------------------------

AGENTIC_SYSTEM_PROMPT = (
    "You are an agentic indoor navigation model.\n"
    "Follow the task-specific instruction and output only the requested format."
)

NAV_PROMPT_TEMPLATE = """
You are an autonomous navigation robot. Based on your mission and visual observations, predict the single next action to take.

Rules:
- Output exactly one of the following actions and nothing else: "forward 0.25 m", "turn left 30 degree", "turn right 30 degree", or "stop".
- Output "stop" only when the mission is complete.

Your historical observations: [his_imgs].

[spatial_memory]

[stuck_hint]
Your current observations — left: <image>, front: <image>, right: <image>.

Mission: [subtask_instruction].
"""


PLAN_PROMPT_TEMPLATE = """You are an autonomous navigation planner. Given a long-horizon task, decompose it into a sequence of navigation subgoals.

Rules:
- Produce one subgoal per distinct (location, object) pair — i.e. one subgoal per single object to find or manipulate at a single location.
- Write each subgoal as a complete, natural navigation instruction that clearly states where to go and what to do.
- A task like "take X from A to B" must be split into two subgoals: one for picking up X at A, one for placing X at B.
- If the task names two or more objects at the same location in one sentence (e.g. "go to the living room to find the desk and clock"), split it into one subgoal per object, each restating the full location.
- If the same object name appears at different locations, keep each occurrence as its own subgoal tied to its own location — never merge subgoals across different locations.
- Example — "Bring the lamp from the office to the shelf in the hallway, then fetch the vase from the shelf." → "Navigate to the office and pick up the lamp, go to the hallway and place the lamp on the shelf, look for the vase on the shelf in the hallway."
- Output all subgoals on a single line, separated by commas, with no additional explanation.

Task: [global_instruction]"""


REGION_DETECTION_TEMPLATE = """
You are a navigation robot identifying which type of region you are currently in based on visual observations.

Previously visited region names (for reference): [region_name_list].

Rules:
- Output exactly one region name and nothing else.
- If the current region matches one of the previously visited names, reuse that exact name.
- If the current region is clearly different from any previously visited name, output a new short name (1-3 words, lowercase, no punctuation).

Your current observations — left: <image>, front: <image>, right: <image>.

Which region are you in?
"""


SCENE_DEDUP_TEMPLATE = """
You are a navigation robot determining whether two sets of panoramic observations show the same physical location.

Current panoramic observations (full 360°): [current_panorama]

Previously stored panoramic observations of a known "[region_name]" region: [candidate_panorama]

Are these the same physical location? Answer with exactly "yes" or "no" and nothing else.
"""


SUBTASK_VERIFY_TEMPLATE = """
You are a navigation robot verifying whether a subtask has been completed.

Subtask: [subtask_instruction]

Your current region: [region_name]

Your current observations — left: <image>, front: <image>, right: <image>.

Based on your observations, has the subtask been completed? Answer with exactly "yes" or "no" and nothing else.
"""


# ---- Action vocabulary -----------------------------------------------------

VALID_ACTIONS: tuple[str, ...] = (
    "forward 0.25 m",
    "turn left 30 degree",
    "turn right 30 degree",
    "stop",
)

# Translation from VLM output text to LHPR-VLN sim action name.
ACTION_TO_SIM: dict[str, str] = {
    "forward 0.25 m": "move_forward",
    "turn left 30 degree": "turn_left",
    "turn right 30 degree": "turn_right",
    "stop": "stop",
}


# ---- Image helpers ---------------------------------------------------------

def to_pil(img: Any) -> Image.Image:
    """Coerce an image-like object to a PIL.Image (vendored from upstream's `_pil`)."""
    if hasattr(img, "cpu"):
        img = img.cpu().numpy()
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    return img.convert("RGB") if isinstance(img, Image.Image) else img


# ---- Template-fill helpers -------------------------------------------------

def prepare_nav_prompt(
    *,
    subtask_ins: str,
    his_img_num: int,
    textual_memory: str = "",
    stuck_steps: int = 0,
) -> str:
    """Fill NAV_PROMPT_TEMPLATE — vendored verbatim from upstream's prepare_nav_prompt."""
    if subtask_ins and subtask_ins[-1] == ".":
        subtask_ins = subtask_ins[:-1]
    prompt = NAV_PROMPT_TEMPLATE.replace("[subtask_instruction]", subtask_ins)

    if his_img_num == 0:
        prompt = prompt.replace("\nYour historical observations: [his_imgs].\n", "")
    else:
        prompt = prompt.replace("[his_imgs]", "<image>" * his_img_num)

    if not textual_memory:
        prompt = prompt.replace("\n[spatial_memory]\n", "")
    else:
        prompt = prompt.replace("[spatial_memory]", textual_memory)

    if stuck_steps > 0:
        hint = (
            f"Warning: You have attempted \"forward 0.25 m\" {stuck_steps} consecutive "
            f"time(s) but your position has not changed — you are blocked by a wall. "
            f"You MUST choose \"turn left 30 degree\" or \"turn right 30 degree\" instead."
        )
        prompt = prompt.replace("[stuck_hint]", hint)
    else:
        prompt = prompt.replace("\n[stuck_hint]\n", "")

    return prompt


def prepare_planning_prompt(task_ins: str) -> str:
    return PLAN_PROMPT_TEMPLATE.replace("[global_instruction]", task_ins)


def prepare_region_detection_prompt(region_name_list: list[str]) -> str:
    names = ", ".join(region_name_list) if region_name_list else "none"
    return REGION_DETECTION_TEMPLATE.replace("[region_name_list]", names)


def prepare_scene_dedup_prompt(
    *, region_name: str, current_count: int, candidate_count: int,
) -> str:
    """Fill SCENE_DEDUP_TEMPLATE — image placeholders are <image> tokens."""
    return (
        SCENE_DEDUP_TEMPLATE
        .replace("[region_name]", region_name)
        .replace("[current_panorama]", "<image>" * current_count)
        .replace("[candidate_panorama]", "<image>" * candidate_count)
    )


def prepare_subtask_verify_prompt(*, region_name: str, subtask_ins: str) -> str:
    return (
        SUBTASK_VERIFY_TEMPLATE
        .replace("[subtask_instruction]", subtask_ins)
        .replace("[region_name]", region_name)
    )


# ---- Output parsing --------------------------------------------------------

def parse_subtasks(text: str) -> list[str]:
    """Vendored verbatim from upstream."""
    return [s.strip() for s in text.split(",") if s.strip()]


def is_valid_action(text: str) -> bool:
    """Substring match against VALID_ACTIONS, case-insensitive."""
    lower = text.lower()
    return any(action in lower for action in VALID_ACTIONS)


def extract_action(text: str) -> str | None:
    """Return the first VALID_ACTIONS substring found in text, or None."""
    lower = text.lower()
    for action in VALID_ACTIONS:
        if action in lower:
            return action
    return None


# Validator predicates for use with chat_with_retry.

def is_valid_region_name(text: str) -> bool:
    """Single short region name: non-empty, no newline, <=4 words, no punctuation."""
    s = text.strip()
    return (
        bool(s)
        and "\n" not in s
        and len(s.split()) <= 4
        and not any(c in s for c in ".!?,;:")
    )


def is_yes_no(text: str) -> bool:
    return text.strip().lower() in ("yes", "no")


def yes_no_to_bool(text: str) -> bool:
    return text.strip().lower() == "yes"
