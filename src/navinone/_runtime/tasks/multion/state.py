# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Stop-driven, ordered subtask accounting, independent of Habitat."""

import math

ACTIONS = ["move_forward", "turn_left", "turn_right", "stop"]


class EpisodeState:
    def __init__(self, distances, gt_steps, max_steps=2500, success_distance=1.0,
                 subtask_max_steps=None):
        if not distances or len(distances) != len(gt_steps):
            raise ValueError("Expected one reference step count per goal")
        if max_steps <= 0 or any(x <= 0 for x in gt_steps):
            raise ValueError("Step budgets and reference counts must be positive")
        self.max_steps = max_steps
        if subtask_max_steps is not None and subtask_max_steps <= 0:
            raise ValueError("Subtask step budget must be positive")
        self.subtask_max_steps = subtask_max_steps
        self.success_distance = success_distance
        self.stage = self.steps = 0
        self.done = False
        self.successes = [0] * len(distances)
        self.oracle = [0] * len(distances)
        self.nav_steps = [0] * len(distances)
        self.errors = list(distances)
        self.start_distances = list(distances)
        self.gt_steps = list(gt_steps)
        self.attempted = [False] * len(distances)
        self.timeouts = [False] * len(distances)
        self.begin(distances[0])

    def begin(self, distance):
        self.start_distances[self.stage] = distance
        self.errors[self.stage] = distance
        self.attempted[self.stage] = True
        self.oracle[self.stage] = int(distance <= self.success_distance)

    def advance(self, action, distance):
        if self.done:
            raise RuntimeError("Action after episode end")
        if action not in ACTIONS or not math.isfinite(distance):
            raise ValueError("Expected a valid action and finite geodesic distance")
        index = self.stage
        self.steps += 1
        self.nav_steps[index] += 1
        self.errors[index] = distance
        reached = distance <= self.success_distance
        self.oracle[index] |= int(reached)
        if action == "stop":
            self.successes[index] = int(reached)
        self.timeouts[index] = (action != "stop" and self.subtask_max_steps is not None
                                and self.nav_steps[index] >= self.subtask_max_steps)
        advanced = action == "stop" or self.timeouts[index]
        if advanced:
            self.stage += 1
        self.done = self.stage == len(self.successes) or self.steps >= self.max_steps
        return advanced

    def info(self):
        return {
            "subtask_successes": self.successes,
            "subtask_oracle_successes": self.oracle,
            "subtask_nav_errors": self.errors,
            "subtask_nav_steps": self.nav_steps,
            "subtask_attempted": self.attempted,
            "subtask_timeouts": self.timeouts,
            "gt_steps": self.gt_steps,
            "gt_paths": self.start_distances,
            "steps_taken": self.steps,
        }
