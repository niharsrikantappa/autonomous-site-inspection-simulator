"""Independent candidate safety validation for V5.

The learned/hybrid layer proposes tactical actions.  This validator and the
V4 physical safety layer remain authoritative; neither is weakened by model
scores.
"""
from __future__ import annotations

import math

from ..exploration import BLOCKED
from .observations import CandidateAction


def validate_action(sim, action: CandidateAction, t: float) -> tuple[bool, str]:
    if action.action_type in ("WAIT", "STOP", "DEFER", "ESCALATE"):
        return True, "safe fallback action"
    if action.target is None or not action.path:
        return False, "missing route"
    for x, y in action.path:
        if int(sim.belief[y, x]) == BLOCKED and float(sim.confidence[y, x]) >= 0.72:
            return False, "route crosses confidently blocked belief cell"
    clearance = sim._path_track_clearance(list(action.path), t)
    if math.isfinite(clearance) and clearance < 0.55:
        return False, f"predicted human clearance {clearance:.2f}m below 0.55m"
    return True, "feasible"


def filter_actions(sim, actions: list[CandidateAction], t: float):
    feasible, rejected = [], []
    for action in actions:
        ok, reason = validate_action(sim, action, t)
        action.feasible = ok; action.reason = reason
        (feasible if ok else rejected).append(action)
    if not feasible:
        feasible = [a for a in actions if a.action_type in ("WAIT", "STOP")]
        for action in feasible:
            action.feasible = True
    return feasible, rejected
