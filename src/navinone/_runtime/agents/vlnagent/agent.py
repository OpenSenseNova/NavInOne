# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""VLNAgent — agent4vln's Agentic_NavModel ported to EASI.

Vendoring strategy: prompts and parsing helpers live in ``prompts.py``.
This module owns the agent state machine and the EASI ↔ upstream
adapter layer (LLMClient instead of OpenAI SDK; image encoding;
ingestion of EASI's ``Observation`` schema into upstream's image lists).
"""
from __future__ import annotations

import base64
import io
import random
import time
from typing import Any, Callable

from PIL import Image

from navinone._runtime.agents._log_utils import format_messages_for_log as _format_messages_for_log
from navinone._runtime.agents.vlnagent import prompts
from navinone._runtime.agents.vlnagent.spatial_memory_graph import SpatialMemoryGraph
from navinone._runtime.core.base_agent import BaseAgent
from navinone._runtime.core.episode import Action, Observation
from navinone._runtime.core.memory import AgentMemory
from navinone._runtime.tasks.lhpr_vln.prompts.spatial_memory_sft import (
    LHPRVLNSpatialMemoryPromptBuilder,
)
from navinone._runtime.tasks.lhpr_vln.prompts.region_detection import (
    LHPRVLNRegionDetectionPromptBuilder,
)
from navinone._runtime.tasks.lhpr_vln.prompts.same_region import (
    LHPRVLNSameRegionPromptBuilder,
)
from navinone._runtime.tasks.lhpr_vln.prompts.subtask_judge import (
    LHPRVLNSubtaskJudgePromptBuilder,
)
from navinone._runtime.utils.logging import get_logger

logger = get_logger(__name__)


class VLNAgent(BaseAgent):
    """agent4vln-style agentic navigation model.

    The EASI runner drives one ``act()`` per sim step. Internally the
    agent makes up to 4 LLM calls per step (region / panorama-decide /
    nav / stop-veto) and maintains long-term spatial memory plus a
    sliding image history.

    Tool callbacks (e.g. ``capture_panorama``) are injected once per
    episode by the runner via ``set_episode_tools``.
    """

    def __init__(
        self,
        llm_clients=None,
        action_space: list[str] | None = None,
        # ── Behavior knobs (defaults match agent4vln upstream) ──
        history_size: int = 20,
        panorama_dist_threshold_m: float = 2.0,
        panorama_step_threshold: int = 30,
        capture_panorama: bool = True,
        stuck_hard_limit: int = 3,
        stuck_translation_threshold_m: float = 0.05,
        # Simulator-rejected-action fallback, aligned with NavReActAgent.
        invalid_streak_strategy: str = "none",
        max_consecutive_invalid_actions: int = 0,
        forward_action: str = "move_forward",
        left_action: str = "turn_left",
        right_action: str = "turn_right",
        invalid_streak_seed: int = 42,
        enable_subtask_verify: bool = True,
        enable_subtask_split: bool = True,
        enable_spatial_memory: bool = True,
        chat_retries: int = 3,
        image_format: str = "JPEG",
        # EASI mixed-checkpoint protocol.  The default preserves the vendored
        # Agent4VLN single-action text interface; ``sft_action_tokens`` uses
        # the repository's training-aligned <|forward|>/... chunk format.
        navigation_protocol: str = "agent4vln",
        navigation_chunk_size: int = 5,
        # Region / physical-instance identity sources.  ``model`` preserves
        # upstream behaviour.  ``gt`` consumes LHPR-VLN bridge metadata and
        # makes no region / scene-dedup model calls.
        region_source: str = "model",
        same_region_source: str = "model",
        same_region_always_check: bool = False,
        # Mixed checkpoint's subtask-judge QA protocol.
        judge_protocol: str = "agent4vln",
        judge_num_history: int = 5,
        judge_empty_chunk_retries: int = 2,
        judge_absent_confirm_windows: int = 1,
        judge_stop_only_fallback: str = "turn_left",
        # Optional task-specific SFT prompt builders. Defaults preserve the
        # existing LHPR-VLN evaluation path byte-for-byte.
        navigation_prompt_builder: str | None = None,
        region_prompt_builder: str | None = None,
        judge_prompt_builder: str | None = None,
        same_region_prompt_builder: str | None = None,
        # debug_dump default True: emit a structured agent_debug block in
        # trajectory.jsonl on every step (memory snapshots + all LLM call
        # prompts/responses). Set False to record only lightweight summary
        # fields and save trajectory.jsonl bytes.
        debug_dump: bool = True,
        external_subtask_instructions: bool = False,
        reset_history_on_stage_change: bool = False,
        role_llm_aliases: dict[str, str] | None = None,
    ):
        super().__init__(llm_clients=llm_clients, action_space=action_space or [])

        # Unspecified roles preserve the unified primary endpoint. Explicit
        # aliases are strict: a missing specialist must never use another model.
        self.role_llm_aliases = dict(role_llm_aliases or {})
        roles = {"nav", "planner", "region", "same_region", "judge"}
        unknown = self.role_llm_aliases.keys() - roles
        if unknown:
            raise ValueError(f"Unknown VLNAgent LLM roles: {sorted(unknown)}")
        for role, alias in self.role_llm_aliases.items():
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(f"Empty LLM endpoint for role {role!r}")
            if self.get_llm(alias, fallback=None) is None:
                raise ValueError(
                    f"VLNAgent role {role!r} requires LLM endpoint {alias!r}; "
                    "declare it with --aux-llm or --aux-llm-url"
                )

        self.history_size = history_size
        self.panorama_dist_threshold_m = panorama_dist_threshold_m
        self.panorama_step_threshold = panorama_step_threshold
        self.capture_panorama = bool(capture_panorama)
        self.stuck_hard_limit = stuck_hard_limit
        self.stuck_translation_threshold_m = stuck_translation_threshold_m
        if invalid_streak_strategy not in {"none", "force_escape"}:
            raise ValueError(
                "invalid_streak_strategy must be 'none' or 'force_escape', got "
                f"{invalid_streak_strategy!r}"
            )
        if invalid_streak_strategy == "force_escape":
            missing = [
                name for name, value in (
                    ("forward_action", forward_action),
                    ("left_action", left_action),
                    ("right_action", right_action),
                ) if not value
            ]
            if missing:
                raise ValueError(
                    "invalid_streak_strategy='force_escape' requires "
                    f"{missing} to be configured"
                )
        self._invalid_streak_strategy = invalid_streak_strategy
        self._max_consecutive_invalid_actions = max(
            0, int(max_consecutive_invalid_actions),
        )
        self._forward_action = forward_action
        self._left_action = left_action
        self._right_action = right_action
        self._invalid_streak_seed = int(invalid_streak_seed)
        self.enable_subtask_verify = enable_subtask_verify
        self.enable_subtask_split = enable_subtask_split
        self.external_subtask_instructions = bool(external_subtask_instructions)
        self.reset_history_on_stage_change = bool(reset_history_on_stage_change)
        if self.external_subtask_instructions and enable_subtask_split:
            raise ValueError("External subtask instructions require enable_subtask_split=False")
        self.enable_spatial_memory = bool(enable_spatial_memory)
        self.chat_retries = chat_retries
        if navigation_protocol not in {"agent4vln", "sft_action_tokens"}:
            raise ValueError(
                "navigation_protocol must be 'agent4vln' or "
                f"'sft_action_tokens', got {navigation_protocol!r}"
            )
        if region_source not in {"model", "gt"}:
            raise ValueError(
                f"region_source must be 'model' or 'gt', got {region_source!r}"
            )
        if same_region_source not in {"model", "gt"}:
            raise ValueError(
                "same_region_source must be 'model' or 'gt', got "
                f"{same_region_source!r}"
            )
        if judge_protocol not in {"agent4vln", "object_yes_no"}:
            raise ValueError(
                "judge_protocol must be 'agent4vln' or 'object_yes_no', got "
                f"{judge_protocol!r}"
            )
        self.navigation_protocol = navigation_protocol
        self.navigation_chunk_size = max(1, int(navigation_chunk_size))
        self.region_source = region_source
        self.same_region_source = same_region_source
        self.same_region_always_check = bool(same_region_always_check)
        if not self.capture_panorama and (
            self.navigation_protocol != "sft_action_tokens"
            or self.region_source != "gt"
            or self.same_region_source != "gt"
        ):
            raise ValueError(
                "capture_panorama=False requires navigation_protocol="
                "'sft_action_tokens', region_source='gt', and "
                "same_region_source='gt'"
            )
        if self.same_region_always_check and (
            self.navigation_protocol != "sft_action_tokens"
            or self.same_region_source != "model"
            or not self.capture_panorama
        ):
            raise ValueError(
                "same_region_always_check=True requires navigation_protocol="
                "'sft_action_tokens', same_region_source='model', and "
                "capture_panorama=True"
            )
        self.judge_protocol = judge_protocol
        self.judge_num_history = max(1, int(judge_num_history))
        self.judge_empty_chunk_retries = max(0, int(judge_empty_chunk_retries))
        self.judge_absent_confirm_windows = max(
            1, int(judge_absent_confirm_windows),
        )
        if judge_stop_only_fallback not in {"turn_left", "allow_stop"}:
            raise ValueError(
                "judge_stop_only_fallback must be 'turn_left' or "
                f"'allow_stop', got {judge_stop_only_fallback!r}"
            )
        self.judge_stop_only_fallback = judge_stop_only_fallback
        if image_format.upper() not in ("JPEG", "PNG"):
            raise ValueError(
                f"image_format must be 'JPEG' or 'PNG', got {image_format!r}"
            )
        self.image_format = image_format.upper()
        self.debug_dump = debug_dump

        # Per-episode state — populated by reset().
        self.his_imgs: list[Image.Image] = []
        self.memory: SpatialMemoryGraph | None = None
        self.known_regions: list[str] = []
        self._subtasks: list[str] | None = None
        self._last_panorama_pos: list[float] | None = None
        self._steps_since_panorama: int = 0
        self._stuck_count: int = 0
        self._last_position: list[float] | None = None
        self._current_stage: int | None = None
        self._last_action: str | None = None
        self._tools: dict[str, Callable] = {}
        self._consecutive_invalid_actions: int = 0
        self._episode_count: int = 0
        self._invalid_streak_rng = random.Random(self._invalid_streak_seed)
        self._force_escape_buffer: list[Action] = []
        self.triggered_fallback: bool = False
        # Training-aligned navigation state.  Kept separate from ``memory``
        # because the public VLNAgent ``memory`` slot is the SpatialMemoryGraph.
        self._nav_memory = AgentMemory(action_space=self.action_space)
        from navinone._runtime.utils.import_utils import import_class
        NavBuilder = (import_class(navigation_prompt_builder)
                      if navigation_prompt_builder
                      else LHPRVLNSpatialMemoryPromptBuilder)
        RegionBuilder = (import_class(region_prompt_builder)
                         if region_prompt_builder
                         else LHPRVLNRegionDetectionPromptBuilder)
        self._nav_builder = NavBuilder(
            window_size=self.navigation_chunk_size,
            max_history_images=self.history_size,
            is_subtask=True,
            use_spatial_memory=self.enable_spatial_memory,
        )
        if judge_prompt_builder:
            JudgeBuilder = import_class(judge_prompt_builder)
        else:
            JudgeBuilder = LHPRVLNSubtaskJudgePromptBuilder
        self._judge_builder = JudgeBuilder(num_history=self.judge_num_history)
        self._region_builder = RegionBuilder(
            max_history_images=10,
        )
        if same_region_prompt_builder:
            SameRegionBuilder = import_class(same_region_prompt_builder)
        else:
            SameRegionBuilder = LHPRVLNSameRegionPromptBuilder
        self._same_region_builder = SameRegionBuilder()
        self._action_buffer: list[Action] = []
        # Per-step debug payload, populated during act() and consumed by the
        # runner via get_step_debug() to emit the agent_debug block in
        # trajectory.jsonl. None outside of an active act() call.
        self._step_debug: dict | None = None

    # ---- BaseAgent overrides ------------------------------------------------

    def reset(self) -> None:
        super().reset()
        self.his_imgs = []
        self.memory = None
        self.known_regions = []
        self._subtasks = None
        self._last_panorama_pos = None
        self._steps_since_panorama = 0
        self._stuck_count = 0
        self._last_position = None
        self._current_stage = None
        self._last_action = None
        self._consecutive_invalid_actions = 0
        self._episode_count += 1
        # Restart the configured escape sequence on every episode. Worker
        # assignment, episode order and retries must not alter its seed.
        self._invalid_streak_rng.seed(self._invalid_streak_seed)
        self._force_escape_buffer = []
        self.triggered_fallback = False
        self._nav_memory.clear()
        self._nav_memory.action_space = self.action_space
        self._action_buffer = []
        self._step_debug = None

    def add_feedback(
        self, action_name: str, feedback: str, success: bool | None = None,
    ) -> None:
        """Attach feedback to SFT history and invalidate a stale action chunk.

        Invalid-action streak tracking applies to both VLNAgent protocols.
        SFT mode additionally attaches feedback to navigation history and
        invalidates the remainder of a stale model-produced action chunk.
        """
        failed = (
            not success if success is not None else
            any(k in feedback.lower() for k in ("fail", "error", "invalid"))
        )
        if failed:
            self._consecutive_invalid_actions += 1
        else:
            self._consecutive_invalid_actions = 0

        if self.navigation_protocol == "sft_action_tokens":
            self._nav_memory.record_feedback(feedback)
        if failed:
            self._action_buffer.clear()
            # Match ReActAgent buffering semantics: if the injected turn is
            # itself rejected, discard its pending forward and re-trigger a
            # fresh force_escape on the next act().
            self._force_escape_buffer.clear()

    def get_step_debug(self) -> dict | None:
        """Return per-step debug payload populated during the last act().

        Runner calls this after each act() to merge into trajectory.jsonl
        as the ``agent_debug`` field. Returns ``None`` when no act() has
        run yet.

        Note: payload may be partial if act() raised mid-way through (e.g.
        an LLM call exception). The runner does not append a trajectory
        entry for a step whose act() raised, so partial payloads never
        reach disk via the normal path.
        """
        return self._step_debug

    def set_episode_tools(self, tools: dict[str, Callable]) -> None:
        """Stash sim tool callables (e.g. ``capture_panorama``).

        Defensive copy of the dict; the callables themselves are aliased
        on purpose — they wrap the per-worker sim handle.
        """
        self._tools = dict(tools)

    def act(self, observation: Observation, task_description: str) -> Action:
        """Per-step decision. Vendors upstream's `Agentic_NavModel.act` shape.

        On every call: stuck detect -> hard override OR (region detect ->
        panorama-trigger -> nav prompt -> parse -> history slide -> sim
        translate -> stop-veto). Populates ``self._step_debug`` so the
        runner can emit a structured `agent_debug` block in trajectory.jsonl.
        """
        if self.external_subtask_instructions:
            self._accept_external_subtask(observation)
        elif self.reset_history_on_stage_change:
            stage = self._observation_stage(observation)
            if stage is None:
                raise ValueError("Expected subtask_stage for stage history reset")
            if stage != self._current_stage:
                self._clear_subtask_history()
                self._current_stage = stage
        if self.navigation_protocol == "sft_action_tokens":
            return self._act_sft_action_tokens(observation, task_description)

        # Initialize per-step debug payload up front; helpers append to it.
        self._step_debug = {
            "agent_type": "vlnagent",
            "stuck_count": 0,                   # filled below
            "stuck_override": None,
            "panorama_trigger_reason": None,
            "panorama_capture": None,
            "stop_veto_override": None,
            "raw_nav_response": None,
            "parsed_action": None,
            "sim_action_pre_veto": None,
            "final_action": None,
            "spatial_memory_before": None,
            "spatial_memory_after": None,
            "subtasks_index": None,
            "current_subtask": None,
        }
        # ``llm_calls`` populated lazily via ``setdefault`` in
        # ``_record_llm_call`` only when ``debug_dump=True``.

        # Update stuck-count from PREVIOUS step's effect (we now see the
        # post-action observation that the runner just received). Order
        # matters: this must run before lazy-split + override checks so
        # the counter reflects current reality.
        self._update_stuck_count(observation)
        self._step_debug["stuck_count"] = self._stuck_count
        self._step_debug["steps_since_panorama"] = self._steps_since_panorama
        self._step_debug["spatial_memory_before"] = self._memory_snapshot()

        force_escape = self._next_force_escape_action()
        if force_escape is not None:
            self._record_force_escape_debug(force_escape)
            self._step_debug["final_action"] = force_escape.action_name
            self._step_debug["spatial_memory_after"] = self._memory_snapshot()
            self._last_action = force_escape.action_name
            self._step_count += 1
            self.triggered_fallback = True
            return force_escape
        self.triggered_fallback = False

        # Lazy plan-split on first act of the episode (mirrors upstream's
        # one-shot call from HabitatAgent at episode start).
        if self._subtasks is None:
            self._subtasks = self._split_subtasks_with_fallback(task_description)
            logger.info(
                "VLNAgent split task into %d subtasks: %s",
                len(self._subtasks), self._subtasks,
            )

        # Per-stage history reset: when the bridge advances subtask_stage,
        # upstream's HabitatAgent clears `his_imgs`. Mirror that here so the
        # nav prompt does not bleed across subtasks.
        stage = self._observation_stage(observation)
        if stage != self._current_stage:
            if self._current_stage is not None:
                self.his_imgs = []
            self._current_stage = stage

        # HARD STUCK OVERRIDE: skip all LLM calls and force alternating turn
        # (matches upstream HabitatAgent which short-circuits act() entirely).
        # Alternation parity: ``stuck_count % 2 == 1`` -> turn_left, else
        # turn_right. Vendored from upstream's ternary.
        if self._stuck_count >= self.stuck_hard_limit:
            forced = "turn_left" if (self._stuck_count % 2 == 1) else "turn_right"
            logger.info(
                "VLNAgent stuck override (count=%d) -> %s",
                self._stuck_count, forced,
            )
            self._step_debug["stuck_override"] = {
                "forced_action": forced,
                "parity": self._stuck_count,
            }
            self._step_debug["final_action"] = forced
            self._step_debug["spatial_memory_after"] = self._memory_snapshot()
            self._last_action = forced
            self._step_count += 1
            return Action(action_name=forced)

        # Step 0: load the 3 current views from observation metadata
        current_imgs = self._load_views_from_observation(observation)

        region_name = "unknown"
        textual_memory = ""
        if self.enable_spatial_memory:
            # Step 1: detect region (LLM)
            region_name = self._detect_region(observation)

            # Step 2: panorama-trigger. When fired, ask the bridge to capture a
            # 360deg sweep and bring the result back synchronously.
            need_panorama, trigger_reason = self._should_capture_panorama(
                observation, region_name,
            )
            if need_panorama:
                self._step_debug["panorama_trigger_reason"] = trigger_reason
                panorama_imgs = self._invoke_panorama_capture()
                self._steps_since_panorama = 0
                if observation.agent_pose and len(observation.agent_pose) >= 3:
                    self._last_panorama_pos = list(observation.agent_pose[:3])
            else:
                # No scan: feed the 3 current views as a stand-in panorama for
                # any downstream code that wants images (matches upstream's
                # ``panorama_imgs = list(current_imgs)`` fallback).
                panorama_imgs = list(current_imgs)
                self._steps_since_panorama += 1

            # Step 3: update spatial-memory graph (vendored from upstream).
            if self.memory is None:
                self.memory = SpatialMemoryGraph(region_name, panorama_imgs)
            elif need_panorama:
                self._integrate_panorama_into_memory(region_name, panorama_imgs)

            # Step 4: serialize spatial memory text.
            textual_memory = self.memory.to_memory_text()

        # Step 5: build nav prompt
        nav_prompt = prompts.prepare_nav_prompt(
            subtask_ins=self._current_subtask(),
            his_img_num=len(self.his_imgs),
            textual_memory=textual_memory,
            stuck_steps=self._stuck_count,
        )

        # Step 6: VLM call (history images first, then current 3 views)
        raw_output = self._generate_with_images(
            nav_prompt, list(self.his_imgs) + list(current_imgs),
        )
        self._record_llm_call("nav", nav_prompt, raw_output)
        self._step_debug["raw_nav_response"] = raw_output

        # Step 7: parse action
        action_text = self._pick_action(raw_output)
        self._step_debug["parsed_action"] = action_text

        # Step 8: append front view to sliding history (front == index 1
        # guaranteed by _load_views_from_observation's fixed-length contract)
        self.his_imgs.append(current_imgs[1])
        self._truncate_history()

        # Step 9: translate to sim action name
        sim_action = prompts.ACTION_TO_SIM.get(action_text, "stop")
        self._step_debug["sim_action_pre_veto"] = sim_action

        # Step 10: stop-veto. When the agent emits "stop" but the subtask
        # verifier returns "no", upstream forces ``turn_left`` instead.
        # Single retry: do NOT recurse — if the verifier rejects, just
        # override and move on (matches upstream's one-shot veto).
        if sim_action == "stop" and self.enable_subtask_verify:
            verified, verifier_response = self._verify_subtask_complete(
                current_imgs, region_name,
            )
            if not verified:
                logger.info("VLNAgent subtask verifier rejected stop -> turn_left")
                self._step_debug["stop_veto_override"] = {
                    "verifier_response": verifier_response,
                    "forced_action": "turn_left",
                }
                sim_action = "turn_left"

        self._step_debug["final_action"] = sim_action
        self._step_debug["spatial_memory_after"] = self._memory_snapshot()
        # subtasks_index is None when the bridge does not expose
        # ``subtask_stage`` (single-subtask tasks); otherwise it's the
        # current sim stage. Use the same convention as ``_current_subtask``.
        self._step_debug["subtasks_index"] = self._current_stage
        self._step_debug["current_subtask"] = self._current_subtask()

        self._last_action = sim_action
        self._step_count += 1
        return Action(action_name=sim_action)

    # ---- Mixed-checkpoint navigation protocol ------------------------------

    def _new_step_debug(self) -> dict:
        """Create the common debug payload used by both navigation protocols."""
        return {
            "agent_type": "vlnagent",
            "navigation_protocol": self.navigation_protocol,
            "region_source": self.region_source,
            "same_region_source": self.same_region_source,
            "capture_panorama": self.capture_panorama,
            "stuck_count": 0,
            "stuck_override": None,
            "invalid_action_streak": self._consecutive_invalid_actions,
            "force_escape": None,
            "panorama_trigger_reason": None,
            "panorama_capture": None,
            "stop_veto_override": None,
            "raw_nav_response": None,
            "parsed_action": None,
            "parsed_actions": None,
            "sim_action_pre_veto": None,
            "final_action": None,
            "spatial_memory_before": None,
            "spatial_memory_after": None,
            "subtasks_index": None,
            "current_subtask": None,
            "gt_region_id": None,
            "region_name": None,
            "buffered_actions_remaining": 0,
        }

    def _act_sft_action_tokens(
        self, observation: Observation, task_description: str,
    ) -> Action:
        """Run the mixed model's split/nav/judge protocol.

        Navigation is training-aligned: the model returns an action-token
        chunk, movements are buffered, and a stop token is gated by the
        5-timestep object-visible judge.  Region and physical-instance
        identity can be supplied by GT bridge metadata, avoiding auxiliary
        model calls while retaining Agent4VLN's live spatial graph.
        """
        self._step_debug = self._new_step_debug()
        self._update_stuck_count(observation)
        self._step_debug["stuck_count"] = self._stuck_count
        self._step_debug["steps_since_panorama"] = self._steps_since_panorama
        self._step_debug["spatial_memory_before"] = self._memory_snapshot()

        force_escape = self._next_force_escape_action()
        if force_escape is not None:
            self._record_force_escape_debug(force_escape)
            return self._finish_sft_action(
                observation, force_escape, prompt_text=None, llm_response=None,
            )
        self.triggered_fallback = False

        if self._subtasks is None:
            self._subtasks = self._split_subtasks_with_fallback(task_description)
            logger.info(
                "VLNAgent split task into %d subtasks: %s",
                len(self._subtasks), self._subtasks,
            )

        stage = self._observation_stage(observation)
        if stage != self._current_stage:
            self._current_stage = stage

        self._step_debug["subtasks_index"] = self._current_stage
        self._step_debug["current_subtask"] = self._current_subtask()

        if self._stuck_count >= self.stuck_hard_limit:
            self._action_buffer.clear()
            forced = "turn_left" if (self._stuck_count % 2 == 1) else "turn_right"
            self._step_debug["stuck_override"] = {
                "forced_action": forced,
                "parity": self._stuck_count,
            }
            return self._finish_sft_action(
                observation, Action(action_name=forced), prompt_text=None,
                llm_response=None,
            )

        # Match the older NavReActSpatialMemory scheduling contract: live
        # region prediction (and therefore panorama / same-region work) runs
        # once at a navigation chunk boundary, not once per buffered action.
        # Still advance the panorama step counter for buffered movements so
        # panorama_step_threshold remains measured in executed actions rather
        # than in chunks.
        if self._action_buffer:
            action = self._action_buffer.pop(0)
            if action.action_name == "stop":
                if self._run_mixed_subtask_judge(observation):
                    self._steps_since_panorama += 1
                    return self._finish_sft_action(
                        observation, action, prompt_text=None, llm_response=None,
                    )
                self._action_buffer.clear()
                # A vetoed buffered stop falls through to a fresh chunk. Its
                # current observation is processed by region detection below,
                # where the step counter is accounted exactly once.
            else:
                self._steps_since_panorama += 1
                return self._finish_sft_action(
                    observation, action, prompt_text=None, llm_response=None,
                )

        if self.enable_spatial_memory:
            # GT region resolution needs no model call. Model mode uses the
            # training-aligned history-plus-current-view region QA.
            if self.region_source == "model":
                region_name = self._detect_region(observation)
            else:
                region_name = self._gt_region_name(observation)
            gt_region_id = self._gt_region_id(observation)
            self._step_debug["region_name"] = region_name
            self._step_debug["gt_region_id"] = gt_region_id

            # Unknown GT cells are deliberately ignored: they must not create a
            # durable "unknown" node.  Navigation continues without / with the
            # last valid spatial-memory state until the agent reaches a mapped cell.
            region_valid = bool(region_name and region_name != "unknown")
            if region_valid:
                if not self.capture_panorama:
                    self._integrate_gt_region_without_panorama(
                        region_name, gt_region_id,
                    )
                else:
                    need_panorama, trigger_reason = self._should_capture_panorama(
                        observation, region_name, gt_region_id=gt_region_id,
                    )
                    if need_panorama:
                        self._step_debug["panorama_trigger_reason"] = trigger_reason
                        panorama_imgs = self._invoke_panorama_capture()
                        self._steps_since_panorama = 0
                        if observation.agent_pose and len(observation.agent_pose) >= 3:
                            self._last_panorama_pos = list(observation.agent_pose[:3])
                        if self.memory is None:
                            self.memory = SpatialMemoryGraph(region_name, panorama_imgs)
                            if gt_region_id is not None:
                                self.memory.regions[0]["gt_region_id"] = gt_region_id
                        elif self.same_region_source == "gt":
                            self._integrate_panorama_into_memory_gt(
                                region_name, gt_region_id, panorama_imgs,
                            )
                        else:
                            self._integrate_panorama_into_memory(
                                region_name, panorama_imgs,
                            )
                    else:
                        self._steps_since_panorama += 1

        # A rejected stop-only response is re-queried a bounded number of
        # times.  If the model still refuses to move, turn left as a safe,
        # deterministic escape rather than accepting a judge-rejected stop.
        for retry in range(self.judge_empty_chunk_retries + 1):
            actions, response, prompt_text = self._query_sft_navigation(
                observation,
            )
            if not actions:
                logger.warning("VLNAgent SFT navigation produced no valid actions")
                return self._finish_sft_action(
                    observation, Action(action_name="turn_left", source="parse_fail"),
                    prompt_text=prompt_text, llm_response=response,
                )

            # Anything after the first stop belongs to no executable chunk.
            stop_idx = next(
                (i for i, a in enumerate(actions) if a.action_name == "stop"),
                None,
            )
            if stop_idx is not None:
                actions = actions[:stop_idx + 1]

            first = actions[0]
            if first.action_name == "stop":
                # The legacy NavReAct judge evaluates the original stop-only
                # chunk once, then only re-queries navigation.  Preserve the
                # 0730 behaviour (judge every retry) by default, while allowing
                # the 0802 tasks to opt into the legacy fallback contract.
                should_run_judge = (
                    retry == 0
                    or self.judge_stop_only_fallback != "allow_stop"
                )
                if should_run_judge and self._run_mixed_subtask_judge(observation):
                    return self._finish_sft_action(
                        observation, first, prompt_text=prompt_text,
                        llm_response=response,
                    )
                if retry < self.judge_empty_chunk_retries:
                    continue
                if self.judge_stop_only_fallback == "allow_stop":
                    self._step_debug["stop_veto_override"] = {
                        "forced_action": "stop",
                        "reason": "judge_rejected_stop_after_retries_allow_stop",
                    }
                    return self._finish_sft_action(
                        observation, first, prompt_text=prompt_text,
                        llm_response=response,
                    )
                self._step_debug["stop_veto_override"] = {
                    "forced_action": "turn_left",
                    "reason": "judge_rejected_stop_after_retries",
                }
                return self._finish_sft_action(
                    observation, Action(action_name="turn_left"),
                    prompt_text=prompt_text, llm_response=response,
                )

            self._action_buffer = list(actions[1:])
            return self._finish_sft_action(
                observation, first, prompt_text=prompt_text,
                llm_response=response,
            )

        raise AssertionError("unreachable SFT navigation retry tail")

    def _accept_external_subtask(self, observation: Observation) -> None:
        """Accept only the current simulator-issued instruction, retaining the graph.

        A timeout must clear buffered actions just like STOP. Never call reset()
        here: spatial memory and its panorama locations span the whole sequence.
        """
        stage = self._observation_stage(observation)
        instruction = (observation.metadata or {}).get("subtask_instruction")
        if stage is None or not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected current subtask_stage and subtask_instruction")
        if stage != self._current_stage:
            self._clear_subtask_history()
        self._current_stage = stage
        # _current_subtask clamps its index; only this instruction is available.
        self._subtasks = [instruction]

    def _clear_subtask_history(self) -> None:
        """Discard goal-local state while retaining the plan and spatial graph."""
        self.his_imgs = []
        self._nav_memory.clear()
        self._nav_memory.action_space = self.action_space
        self._action_buffer.clear()
        self._force_escape_buffer.clear()
        self._consecutive_invalid_actions = 0
        self._stuck_count = 0
        self._last_position = None
        self._last_action = None

    def _query_sft_navigation(
        self, observation: Observation,
    ) -> tuple[list[Action], str, str]:
        """Build the exact spatial-memory SFT prompt and parse one chunk."""
        self._nav_memory.current_observation = observation
        self._nav_memory.task_description = self._current_subtask()
        self._nav_memory.spatial_memory = self.memory
        messages = self._with_agentic_system(
            self._nav_builder.build_messages(self._nav_memory),
        )
        prompt_text = _format_messages_for_log(messages)
        response = self._role_llm("nav").generate(messages).strip()
        actions = self._nav_builder.parse_response(response, self._nav_memory)

        if not actions:
            correction = self._nav_builder.get_reprompt_message()
            retry_messages = list(messages) + [
                {"role": "assistant", "content": response},
                {"role": "user", "content": correction},
            ]
            # ``chat_retries`` is the total attempt budget in the vendored
            # helper, so the first response above consumes one attempt.
            for _ in range(max(0, self.chat_retries - 1)):
                response = self._role_llm("nav").generate(retry_messages).strip()
                actions = self._nav_builder.parse_response(response, self._nav_memory)
                if actions:
                    break
                retry_messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": correction},
                ])

        self._record_llm_call("nav", prompt_text, response)
        self._step_debug["raw_nav_response"] = response
        self._step_debug["parsed_actions"] = [a.action_name for a in actions]
        return actions, response, prompt_text

    def _run_mixed_subtask_judge(self, observation: Observation) -> bool:
        """Judge target visibility with the checkpoint's object,yes/no QA."""
        if not self.enable_subtask_verify:
            return True
        if self.judge_protocol != "object_yes_no":
            # Compatibility fallback for unusual configs using token nav with
            # the original three-image yes/no verifier.
            current_imgs = self._load_views_from_observation(observation)
            result, _ = self._verify_subtask_complete(
                current_imgs, self._step_debug.get("region_name") or "unknown",
            )
            return result

        window_debug: list[dict[str, Any]] = []
        complete = False
        prompt_text = ""
        response = ""
        for offset in range(self.judge_absent_confirm_windows):
            windows = self._collect_mixed_judge_windows(
                observation, end_offset=offset,
            )
            if not windows:
                break
            messages = self._with_agentic_system(
                self._judge_builder.build_judge_messages(
                    self._current_subtask(), windows,
                ),
            )
            prompt_text = _format_messages_for_log(messages)
            try:
                response = self._role_llm("judge").generate(messages).strip()
                window_complete = self._judge_builder.parse_judge_response(response)
            except Exception as exc:  # noqa: BLE001 - safe navigation default
                logger.warning(
                    "VLNAgent mixed subtask judge window %d failed: %s",
                    offset, exc,
                )
                response = f"<exception: {exc}>"
                window_complete = False
            self._record_llm_call("subtask_verify", prompt_text, response)
            window_debug.append({
                "offset": offset,
                "num_steps": len(windows),
                "prompt": prompt_text,
                "response": response,
                "result": window_complete,
            })
            if window_complete:
                complete = True
                break
        self._step_debug["subtask_judge"] = {
            "num_steps": window_debug[-1]["num_steps"] if window_debug else 0,
            "num_windows": len(window_debug),
            "windows": window_debug,
            "prompt": prompt_text,
            "response": response,
            "result": complete,
        }
        return complete

    def _collect_mixed_judge_windows(
        self, observation: Observation, *, end_offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Collect one chronological judge window, matching the legacy judge."""
        observations = [
            s.observation for s in self._nav_memory.steps
            if s.observation is not None
        ]
        observations.append(observation)
        if end_offset > 0:
            if end_offset >= len(observations):
                return []
            observations = observations[:-end_offset]

        windows: list[dict[str, Any]] = []
        for obs in observations[-self.judge_num_history:]:
            meta = obs.metadata or {}
            windows.append({
                "front": meta.get("front_rgb_path"),
                "left": meta.get("left_rgb_path"),
                "right": meta.get("right_rgb_path"),
            })
        return windows

    def _finish_sft_action(
        self,
        observation: Observation,
        action: Action,
        *,
        prompt_text: str | None,
        llm_response: str | None,
    ) -> Action:
        """Record and return one SFT-protocol action."""
        self._nav_memory.record_step(
            observation, action, llm_response=llm_response,
            prompt_text=prompt_text,
        )
        self._step_debug["parsed_action"] = action.action_name
        self._step_debug["sim_action_pre_veto"] = action.action_name
        self._step_debug["final_action"] = action.action_name
        self._step_debug["buffered_actions_remaining"] = len(self._action_buffer)
        self._step_debug["spatial_memory_after"] = self._memory_snapshot()
        self._last_action = action.action_name
        self.triggered_fallback = action.source in {"parse_fail", "force_escape"}
        self._step_count += 1
        return action

    def _next_force_escape_action(self) -> Action | None:
        """Return a buffered/new force-escape action before any LLM call."""
        if self._force_escape_buffer:
            return self._force_escape_buffer.pop(0)
        if (
            self._invalid_streak_strategy != "force_escape"
            or self._max_consecutive_invalid_actions <= 0
            or self._consecutive_invalid_actions
                < self._max_consecutive_invalid_actions
        ):
            return None

        turn = self._invalid_streak_rng.choice([
            self._left_action, self._right_action,
        ])
        actions = [
            Action(action_name=turn, source="force_escape"),
            Action(action_name=self._forward_action, source="force_escape"),
        ]
        self._action_buffer.clear()
        self._force_escape_buffer = actions[1:]
        logger.warning(
            "VLNAgent invalid-action streak (%d) -> force_escape: %s + %s",
            self._consecutive_invalid_actions, turn, self._forward_action,
        )
        return actions[0]

    def _record_force_escape_debug(self, action: Action) -> None:
        """Annotate the current step with force-escape provenance."""
        if self._step_debug is None:
            return
        self._step_debug["invalid_action_streak"] = (
            self._consecutive_invalid_actions
        )
        self._step_debug["force_escape"] = {
            "action": action.action_name,
            "buffered_actions": [
                buffered.action_name for buffered in self._force_escape_buffer
            ],
        }

    @staticmethod
    def _gt_region_name(observation: Observation) -> str | None:
        raw = (observation.metadata or {}).get("current_region")
        if raw is None:
            return None
        value = str(raw).strip().lower()
        return value or None

    @staticmethod
    def _gt_region_id(observation: Observation) -> str | None:
        raw = (observation.metadata or {}).get("gt_region_id")
        if raw is None:
            return None
        value = str(raw).strip()
        return value or None

    def _integrate_panorama_into_memory_gt(
        self,
        region_name: str,
        gt_region_id: str | None,
        panorama_imgs: list[Any],
    ) -> None:
        """Resolve physical region identity without a scene-dedup VLM call."""
        assert self.memory is not None
        if gt_region_id is not None:
            matches = [
                rid for rid, info in self.memory.regions.items()
                if str(info.get("gt_region_id") or "") == gt_region_id
            ]
            if matches:
                matched = matches[0]
                self.memory.current_region_id = matched
                self.memory.trajectory.append(matched)
                return

        new_id = self.memory.add_node(region_name, panorama_imgs)
        if gt_region_id is not None:
            self.memory.regions[new_id]["gt_region_id"] = gt_region_id

    def _integrate_gt_region_without_panorama(
        self,
        region_name: str,
        gt_region_id: str | None,
    ) -> None:
        """Maintain the GT spatial graph without rendering panorama frames."""
        if self.memory is None:
            self.memory = SpatialMemoryGraph(region_name, [])
            if gt_region_id is not None:
                self.memory.regions[0]["gt_region_id"] = gt_region_id
            return

        current = self.memory.regions.get(self.memory.current_region_id, {})
        if gt_region_id is not None:
            if str(current.get("gt_region_id") or "") == gt_region_id:
                return
        elif current.get("name") == region_name:
            return

        self._integrate_panorama_into_memory_gt(region_name, gt_region_id, [])

    # ---- Subtask planner ----------------------------------------------------

    def _split_subtasks_with_fallback(self, task_ins: str) -> list[str]:
        """Run the plan-LLM call; on any failure, fall back to a single subtask.

        Mirrors upstream HabitatAgent's wrapping of split_subtasks: catch
        broad exceptions, log, return [task_ins] so the episode still runs.
        Records the call in step_debug under ``planner`` so the runner
        emits it in the first step's agent_debug entry.
        """
        if not self.enable_subtask_split:
            return [task_ins]

        prompt_text = prompts.prepare_planning_prompt(task_ins)
        try:
            messages = [{"role": "user", "content": prompt_text}]
            retry_msg = (
                "Your output does not meet the required format. Output subgoals "
                "separated by commas only, with no additional explanation."
            )
            reply = self.chat_with_retry(
                messages,
                validator=lambda t: bool(prompts.parse_subtasks(t)),
                retry_msg=retry_msg,
                role="planner",
            )
            subs = prompts.parse_subtasks(reply)
            if not subs:
                logger.warning(
                    "split_subtasks returned empty list; falling back to full instruction",
                )
                self._record_planner(prompt_text, reply, [task_ins])
                return [task_ins]
            self._record_planner(prompt_text, reply, subs)
            return subs
        except Exception as e:  # noqa: BLE001 — match upstream's broad catch
            logger.warning(
                "split_subtasks failed (%s); falling back to full instruction", e,
            )
            self._record_planner(prompt_text, f"<exception: {e}>", [task_ins])
            return [task_ins]

    # ---- LLM call wrappers --------------------------------------------------

    def _role_llm(self, role: str):
        alias = self.role_llm_aliases.get(role, "primary")
        client = self.get_llm(alias, fallback=None)
        if client is None:
            raise ValueError(f"Missing LLM endpoint {alias!r} for role {role!r}")
        return client

    @staticmethod
    def _ensure_agentic_system(messages: list[dict]) -> list[dict]:
        """Prepend the system message used by every unified SFT sample."""
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {
                "role": "system",
                "content": prompts.AGENTIC_SYSTEM_PROMPT,
            })
        return messages

    @classmethod
    def _with_agentic_system(cls, messages: list[dict]) -> list[dict]:
        """Return ``messages`` with the unified-SFT system prefix present."""
        return cls._ensure_agentic_system(messages)

    def chat_with_retry(
        self,
        messages: list[dict],
        validator: Callable[[str], bool],
        retry_msg: str,
        max_retries: int | None = None,
        *,
        role: str = "nav",
    ) -> str:
        """Vendored from upstream — retry the same LLM call appending corrections.

        Returns the last reply, even if validator never passed (matches upstream).

        Note: ``messages`` is mutated in place across retries (assistant
        replies + user retry_msg are appended). Pass a list you own.

        Every attempt logs prompt + response at TRACE level so an operator
        running with ``--verbosity TRACE`` can inspect the exact LLM
        traffic (matches the trace conventions used by ReActAgent).
        """
        self._ensure_agentic_system(messages)
        if max_retries is None:
            max_retries = self.chat_retries
        reply = ""
        for attempt in range(1, max_retries + 1):
            logger.trace(
                "VLNAgent step %d chat_with_retry attempt %d/%d prompt:\n%s",
                self._step_count + 1, attempt, max_retries,
                _format_messages_for_log(messages),
            )
            reply = self._role_llm(role).generate(messages).strip()
            logger.trace(
                "VLNAgent step %d chat_with_retry attempt %d/%d response:\n%s",
                self._step_count + 1, attempt, max_retries, reply,
            )
            if validator(reply):
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": retry_msg})
        return reply

    def _generate_with_images(self, prompt_text: str, images: list[Any]) -> str:
        """One-shot single-user-turn call with interleaved image blocks.

        Mirrors upstream's `forward(prompt, images)` shape: text first, then
        image_url blocks as base64 data URLs.

        Trailing whitespace is stripped (upstream's ``forward`` does NOT
        strip; only ``chat_with_retry`` does). Phase 3b parsing tolerates
        either, so this difference is benign.

        Logs prompt + response at TRACE level (image bytes elided as
        ``[img_N]`` markers).
        """
        if images:
            content: list[dict] = [{"type": "text", "text": prompt_text}]
            mime = "image/jpeg" if self.image_format == "JPEG" else "image/png"
            for img in images:
                b64 = self._encode_image(img)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                })
            messages = self._with_agentic_system(
                [{"role": "user", "content": content}],
            )
        else:
            messages = self._with_agentic_system(
                [{"role": "user", "content": prompt_text}],
            )

        logger.trace(
            "VLNAgent step %d nav LLM call (%d images) prompt:\n%s",
            self._step_count + 1, len(images),
            _format_messages_for_log(messages),
        )
        reply = self._role_llm("nav").generate(messages).strip()
        logger.trace(
            "VLNAgent step %d nav LLM response:\n%s",
            self._step_count + 1, reply,
        )
        return reply

    # ---- Image encoding -----------------------------------------------------

    def _encode_image(self, img: Any) -> str:
        """Return base64-encoded image bytes in the configured format.

        Default ``JPEG`` matches agent4vln's byte-level output (upstream's
        ``encode_image`` always saves JPEG). Set ``image_format='PNG'`` to
        match EASI's standard helper instead.
        """
        pil = prompts.to_pil(img)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format=self.image_format)
        return base64.b64encode(buf.getvalue()).decode()

    # ---- Per-step decision helpers ------------------------------------------

    def _detect_region(self, observation: Observation) -> str:
        """Run the region-name QA with the exact SFT prompt and image order."""
        meta = observation.metadata or {}
        current_views = {
            "left": meta.get("left_rgb_path"),
            "front": meta.get("front_rgb_path") or observation.rgb_path,
            "right": meta.get("right_rgb_path"),
        }
        messages = self._with_agentic_system(
            self._region_builder.build_messages(
                self._region_history_paths(), current_views,
            ),
        )
        prompt_text = _format_messages_for_log(messages)
        retry_msg = (
            "Your reply must be a semantic region name only, with no "
            "punctuation, sentence, or additional explanation."
        )
        region = self.chat_with_retry(
            messages,
            validator=lambda value: (
                self._region_builder.parse_response(value) is not None
            ),
            retry_msg=retry_msg,
            role="region",
        )
        region = self._region_builder.parse_response(region) or region.strip().lower()
        self._record_llm_call("region", prompt_text, region)
        if region and region not in self.known_regions:
            self.known_regions.append(region)
        return region

    def _region_history_paths(self) -> list[str]:
        """Return the most recent front views since the last accepted stop."""
        history: list[str] = []
        for step in self._nav_memory.steps:
            meta = step.observation.metadata or {}
            front = meta.get("front_rgb_path") or step.observation.rgb_path
            if front:
                history.append(front)
            if step.action and step.action.action_name == "stop":
                history = []
        return history[-self._region_builder.max_history_images:]

    def _pick_action(self, raw_output: str) -> str:
        """Full vendor of upstream's ``parse_action``.

        Substring match against VALID_ACTIONS. On miss, fire one LLM retry
        with a strict (case-insensitive exact-match) validator and ``stop``
        as the final fallback. Returns one of the VALID_ACTIONS strings.
        """
        match = prompts.extract_action(raw_output)
        if match is not None:
            return match

        # Upstream retries with a stricter validator (exact match after strip).
        retry_prompt = (
            'Your previous reply did not contain a valid action. '
            'Output exactly one of: "forward 0.25 m", '
            '"turn left 30 degree", "turn right 30 degree", "stop". Nothing else.'
        )
        messages = [
            {"role": "user", "content": retry_prompt},
            {"role": "assistant", "content": raw_output},
            {"role": "user", "content": retry_prompt},
        ]
        result = self.chat_with_retry(
            messages,
            validator=lambda t: t.strip().lower() in prompts.VALID_ACTIONS,
            retry_msg=retry_prompt,
        )
        self._record_llm_call("action_retry", retry_prompt, result)
        canon = result.strip().lower()
        return canon if canon in prompts.VALID_ACTIONS else "stop"

    def _invoke_panorama_capture(self) -> list[Any]:
        """Call the bridge tool to scan a 360deg panorama; return PIL images.

        The bridge returns a dict with ``panorama_paths``: a list of
        per-yaw-step dicts ``{"front": path, "left": path, "right": path}``.
        Same-region training uses one front view at each of 12 yaw positions,
        so this method deliberately returns only the 12 front images. The
        bridge may still save left/right views for trajectory inspection, but
        they are not stored in spatial memory or sent to the same-region model.

        Vendor-divergence note: upstream tolerates ``panorama_capture_fn=None``
        and silently falls back to ``current_imgs``. EASI requires the tool
        to be injected by the runner; missing tool raises so misconfigured
        runs fail loud rather than producing degraded panoramas (plan §5
        deferred a "fall back to current_imgs" mode as a future option).
        """
        capture = self._tools.get("capture_panorama")
        if capture is None:
            raise RuntimeError(
                "VLNAgent panorama trigger fired but no 'capture_panorama' "
                "tool was injected. Either disable the trigger via config or "
                "ensure the runner builds the tools dict before act()."
            )

        # Bridge owns yaw_step_deg / num_views / reset_yaw via simulator
        # config; agent passes no kwargs.
        result = capture()
        if not isinstance(result, dict) or "panorama_paths" not in result:
            raise RuntimeError(
                f"capture_panorama tool returned unexpected payload: {result!r}"
            )
        # ``step_count_delta`` is informational (advances scene_simulator.step
        # by num_views); the agent does not consume it currently.

        # Surface the bridge payload in the step debug log. Paths are
        # stored as basenames so trajectory.jsonl matches the convention
        # used by the top-level ``rgb_path`` field (``Path(...).name``)
        # and stays location-independent — a viewer joining the episode
        # dir can find the frames the same way regardless of where the
        # run was originally executed.
        if self._step_debug is not None:
            from pathlib import Path as _P
            paths = result.get("panorama_paths", []) or []
            basename_paths: list[dict[str, str]] = []
            for entry in paths:
                if not isinstance(entry, dict):
                    continue
                basename_paths.append({
                    view: _P(p).name
                    for view, p in entry.items()
                    if p
                })
            self._step_debug["panorama_capture"] = {
                "step_count_delta": result.get("step_count_delta", 0),
                "frame_paths": basename_paths,
            }

        panorama_paths = result["panorama_paths"]
        front_panorama: list[Any] = []
        for entry in panorama_paths:
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"panorama_paths entry must be a dict, got {type(entry).__name__}",
                )
            p = entry.get("front")
            if not p:
                raise RuntimeError(
                    f"panorama yaw-step missing required view 'front': {entry!r}"
                )
            # Use a context manager so PIL closes the source file handle
            # deterministically. ``convert`` returns a fully-loaded copy that
            # survives after the original is closed.
            front_panorama.append(self._read_panorama_image(p))
        return front_panorama

    @staticmethod
    def _read_panorama_image(path):
        """Tolerate brief shared-filesystem visibility delays, never skip a view."""
        from navinone._runtime.core.image import open_image
        for attempt in range(4):
            try:
                with open_image(path) as image:
                    return image.convert("RGB")
            except OSError:
                if attempt == 3:
                    raise
                logger.warning("Retrying panorama image read (%d/4): %s", attempt + 1, path)
                time.sleep(0.1 * 2**attempt)

    def _integrate_panorama_into_memory(
        self, region_name: str, panorama_imgs: list[Any],
    ) -> None:
        """Vendored memory-graph mutation triggered after a panorama scan.

        - Query existing nodes by ``region_name``.
        - For each match, call the scene-dedup verifier; first hit wins.
        - On match: switch ``current_region_id`` and append to trajectory.
        - On no match (or empty query): ``add_node`` (auto-link to previous
          current node as a neighbor).
        """
        assert self.memory is not None  # caller guards this

        matching_ids = self.memory.query_by_name(region_name)
        if matching_ids:
            matched_id: int | None = None
            for node_id in matching_ids:
                candidate_imgs = self.memory.regions[node_id]["imgs"]
                if self._is_same_scene(
                    panorama_imgs, candidate_imgs, region_name, node_id=node_id,
                ):
                    matched_id = node_id
                    break
            if matched_id is not None:
                self.memory.current_region_id = matched_id
                self.memory.trajectory.append(matched_id)
                return

        self.memory.add_node(region_name, panorama_imgs)

    def _is_same_scene(
        self,
        current_panorama: list[Any],
        candidate_panorama: list[Any],
        region_name: str,
        node_id: int | None = None,
    ) -> bool:
        """Vendored from upstream's ``is_same_scene``: yes/no LLM check.

        ``node_id`` is recorded into the debug payload so a downstream
        viewer can pair each dedup attempt with its candidate node.
        """
        messages = self._with_agentic_system(
            self._same_region_builder.build_messages(
                current_panorama, candidate_panorama,
            ),
        )
        prompt_text = _format_messages_for_log(messages)
        result = self.chat_with_retry(
            messages,
            validator=lambda value: (
                self._same_region_builder.parse_response(value) is not None
            ),
            retry_msg='Answer with exactly "yes" or "no" and nothing else.',
            role="same_region",
        )
        extra = {"node_id": node_id} if node_id is not None else {}
        self._record_llm_call("scene_dedup", prompt_text, result, **extra)
        return self._same_region_builder.parse_response(result) is True

    def _verify_subtask_complete(
        self, current_imgs: list[Any], region_name: str,
    ) -> tuple[bool, str]:
        """LLM verifier: was the current subtask completed?

        Vendored from upstream's ``verify_subtask_complete``. Sends the
        SUBTASK_VERIFY_TEMPLATE prompt with the current 3 views; expects
        a "yes" or "no" answer. On retries, ``chat_with_retry`` enforces
        the strict yes/no validator.

        Returns ``(verified, raw_response)``. The raw response (stripped)
        is exposed so the runner-side debug log can record what the
        verifier actually said.
        """
        prompt_text = prompts.prepare_subtask_verify_prompt(
            region_name=region_name,
            subtask_ins=self._current_subtask(),
        )
        content: list[dict] = [{"type": "text", "text": prompt_text}]
        mime = "image/jpeg" if self.image_format == "JPEG" else "image/png"
        for img in current_imgs:
            b64 = self._encode_image(img)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })
        messages = [{"role": "user", "content": content}]
        result = self.chat_with_retry(
            messages,
            validator=prompts.is_yes_no,
            retry_msg='Answer with exactly "yes" or "no" and nothing else.',
            role="judge",
        )
        self._record_llm_call("subtask_verify", prompt_text, result)
        return prompts.yes_no_to_bool(result), result

    def _update_stuck_count(self, observation: Observation) -> None:
        """Vendored from upstream's HabitatAgent stuck detection.

        Inspects the new ``observation.agent_pose`` after the runner has
        executed our previous action. If the previous action was
        ``move_forward`` and the position barely changed, increment the
        stuck counter; otherwise zero it.

        Zeroing semantics match upstream (agent4vln/utils/agent.py:211-219)
        which unconditionally resets ``stuck_steps = 0`` whenever the
        previous action was non-forward, or no prior position is known
        (first step, missing pose). At episode start ``_stuck_count`` is
        already 0 so the unconditional reset is a no-op there.
        """
        # observation.agent_pose may be a list shorter than 3 in tests; guard.
        pose = observation.agent_pose if observation.agent_pose else []
        pos = list(pose[:3]) if len(pose) >= 3 else None

        if (
            self._last_action == "move_forward"
            and self._last_position is not None
            and pos is not None
        ):
            dx = pos[0] - self._last_position[0]
            dy = pos[1] - self._last_position[1]
            dz = pos[2] - self._last_position[2]
            dist = (dx * dx + dy * dy + dz * dz) ** 0.5
            if dist < self.stuck_translation_threshold_m:
                self._stuck_count += 1
            else:
                self._stuck_count = 0
        else:
            # Non-forward last action OR first-step OR missing pose -> reset.
            self._stuck_count = 0

        if pos is not None:
            self._last_position = pos

    def _should_capture_panorama(
        self,
        observation: Observation,
        region_name: str,
        gt_region_id: str | None = None,
    ) -> tuple[bool, str | None]:
        """Vendored trigger predicate. Returns (should_capture, reason).

        ``reason`` is the FIRST condition that fired, one of:
        ``"memory_none"`` / ``"region_change"`` / ``"moved_far"`` /
        ``"step_threshold"`` / ``None`` (when not triggered).
        """
        if self.memory is None:
            return True, "memory_none"

        if self.same_region_always_check and self.same_region_source == "model":
            return True, "same_region_always_check"

        current_node_name = (
            self.memory.regions[self.memory.current_region_id]["name"]
            if self.memory.current_region_id in self.memory.regions
            else None
        )
        if gt_region_id is not None and self.same_region_source == "gt":
            current_gt_id = self.memory.regions.get(
                self.memory.current_region_id, {},
            ).get("gt_region_id")
            if current_gt_id is not None and str(current_gt_id) != gt_region_id:
                return True, "gt_region_change"
        if region_name != current_node_name:
            return True, "region_change"

        if self._last_panorama_pos is not None:
            # Note: upstream uses ``transform_position(info["agent position"])``
            # which is an axis-permutation+sign-flip from habitat-raw to
            # standard XYZ. EASI's bridge stores raw habitat coords in
            # ``observation.agent_pose[:3]``. The L2 magnitude of a delta
            # is invariant under sign flip + axis permutation, so the
            # distance threshold check is convention-free.
            #
            # Defensive: ``agent_pose`` may be empty / None / shorter than 3
            # if a bridge produces a malformed observation. Mirror
            # ``_update_stuck_count``'s precedent and silently skip the
            # distance check rather than crashing the worker thread. The
            # other 3 triggers (memory_none, region_change, step_threshold)
            # still fire normally so panoramas continue happening.
            pose = observation.agent_pose or []
            if len(pose) >= 3:
                pos = list(pose[:3])
                dx = pos[0] - self._last_panorama_pos[0]
                dy = pos[1] - self._last_panorama_pos[1]
                dz = pos[2] - self._last_panorama_pos[2]
                dist = (dx * dx + dy * dy + dz * dz) ** 0.5
                if dist >= self.panorama_dist_threshold_m:
                    return True, "moved_far"

        if self._steps_since_panorama >= self.panorama_step_threshold:
            return True, "step_threshold"

        return False, None

    # ---- Observation ingestion ---------------------------------------------

    def _load_views_from_observation(self, observation: Observation) -> list[Any]:
        """Return [left, front, right] PIL images — fixed length 3.

        Upstream's ``HabitatAgent`` always supplies 3 views; the agent prompts
        and history-append logic both depend on positional ordering
        (front == index 1). To preserve fidelity, this method REQUIRES all
        three per-view paths in ``observation.metadata`` (LHPR-VLN bridge
        populates them). Missing views raise so failures surface loudly
        rather than degrading silently.
        """
        meta = observation.metadata or {}
        left_p = meta.get("left_rgb_path")
        front_p = meta.get("front_rgb_path") or observation.rgb_path
        right_p = meta.get("right_rgb_path")

        if not (left_p and front_p and right_p):
            raise ValueError(
                "VLNAgent requires {left,front,right}_rgb_path in "
                "observation.metadata. Got: "
                f"left={left_p!r}, front={front_p!r}, right={right_p!r}."
            )

        # ``with`` ensures PIL releases the source file handle deterministically;
        # ``convert`` returns a fully-loaded copy that survives close().
        out: list[Any] = []
        from navinone._runtime.core.image import open_image
        for p in (left_p, front_p, right_p):
            with open_image(p) as im:
                out.append(im.convert("RGB"))
        return out

    def _observation_stage(self, observation: Observation) -> int | None:
        """Read subtask_stage from observation metadata; coerce to int.

        Returns None when the bridge does not expose subtask_stage (so
        non-multi-subtask tasks don't trigger spurious resets).
        """
        meta = observation.metadata or {}
        raw = meta.get("subtask_stage")
        if raw is None:
            return None
        try:
            return int(float(raw))
        except (TypeError, ValueError):
            return None

    def _current_subtask(self) -> str:
        """Pick the subtask string for the current stage.

        The simulator owns the execution horizon and advances strictly through
        its GT targets.  Model-produced subtasks only supply the navigation
        mission text: surplus model subtasks are never reached, while a short
        model plan reuses its final subtask for the remaining GT stages.  This
        mirrors upstream HabitatAgent's ``subtasks[min(stage, len-1)]``.
        """
        if not self._subtasks:
            return ""
        stage = self._current_stage if self._current_stage is not None else 0
        idx = min(stage, len(self._subtasks) - 1)
        return self._subtasks[idx]

    # ---- Misc helpers -------------------------------------------------------

    def _truncate_history(self) -> None:
        """Cap his_imgs to the most recent ``history_size`` frames."""
        if len(self.his_imgs) > self.history_size:
            self.his_imgs = self.his_imgs[-self.history_size :]

    # ---- Step-debug recording helpers --------------------------------------

    def _record_llm_call(
        self, kind: str, prompt: str, response: str, **extra,
    ) -> None:
        """Append an LLM call record to the current step's debug payload.

        No-op when ``debug_dump`` is False (saves trajectory.jsonl bytes).
        The ``prompt`` argument should be the TEXT-only prompt (no base64
        image bytes) — all callers in this module pass the pre-image
        prompt string directly.
        """
        if not self.debug_dump or self._step_debug is None:
            return
        entry = {"kind": kind, "prompt": prompt, "response": response}
        if self.role_llm_aliases:
            role = {
                "nav": "nav", "action_retry": "nav", "region": "region",
                "scene_dedup": "same_region", "subtask_verify": "judge",
            }.get(kind, "nav")
            entry["llm_endpoint"] = self.role_llm_aliases.get(role, "primary")
        if extra:
            entry.update(extra)
        self._step_debug.setdefault("llm_calls", []).append(entry)

    def _record_planner(
        self, prompt: str, response: str, subtasks: list[str],
    ) -> None:
        """Stash the planner LLM call separately under ``planner``.

        Called once per episode (lazy split). Does not contribute to
        ``llm_calls`` because the planner runs at episode start, not as
        part of the per-step decision.
        """
        if not self.debug_dump or self._step_debug is None:
            return
        self._step_debug["planner"] = {
            "prompt": prompt,
            "response": response,
            "subtasks": list(subtasks),
        }
        if self.role_llm_aliases:
            self._step_debug["planner"]["llm_endpoint"] = (
                self.role_llm_aliases.get("planner", "primary")
            )

    def _memory_snapshot(self) -> dict | None:
        """Render ``self.memory`` as a JSON-serializable dict, or None."""
        if self.memory is None:
            return None
        return {
            "current_region_id": self.memory.current_region_id,
            "regions": {
                str(rid): info["name"]
                for rid, info in self.memory.regions.items()
            },
            "region_gt_ids": {
                str(rid): info.get("gt_region_id")
                for rid, info in self.memory.regions.items()
                if info.get("gt_region_id") is not None
            },
            "adjacent_list": {
                str(k): list(v) for k, v in self.memory.adjacent_list.items()
            },
            "trajectory": list(self.memory.trajectory),
        }
