"""MultiON 2.0 paper metrics (all scores are fractions)."""

import math


def paper_scores(successes, shortest_full, traveled_full, shortest_successful, traveled_at_last_stop):
    """Score ordered goals; retain successful goals after an unsuccessful STOP."""
    if not successes:
        raise ValueError("An episode must have at least one goal")

    def efficiency(reference, traveled):
        if not all(math.isfinite(x) and x >= 0 for x in (reference, traveled)):
            raise ValueError("Path lengths must be finite and non-negative")
        return reference / max(reference, traveled) if max(reference, traveled) else 0.0

    sr = float(all(successes))
    progress = sum(bool(s) for s in successes) / len(successes)
    return {
        "SR": sr,
        "Progress": progress,
        "SPL": sr * efficiency(shortest_full, traveled_full),
        "PPL": progress * efficiency(shortest_successful, traveled_at_last_stop),
    }
