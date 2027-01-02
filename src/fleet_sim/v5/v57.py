"""Simulation V5.7 closed-loop DAgger-style iteration.

V5.4/V5.5 are champions; V5.6 pace routing was a negative result.
V5.4-V5.6 repeatedly relabeled stored V5.3 counterfactuals, so their
training states came from V5.1/V5.2/hybrid/heuristic behavior and
hybrid/risk continuations rather than the champion closed loop.
V5.7 keeps the V5.5 controller, candidate generation, safety shield,
clearance, yield distance, TTC logic, candidate filter, and collision
definitions invariant.  The change is data: counterfactual labels at
states actually visited by V5.5 (with V5.4 and exploratory mixtures),
continued under V5.5/V5.4.  Observable features only; no hidden layout,
undiscovered checkpoint, true human, or latent future state is read.
"""
from __future__ import annotations

from .v55 import LearnedControllerV55

# Direct closed-loop label weights.  Compared with V5.3 base labels,
# wait/coverage/completion pressure is higher and distance/deferral
# pressure is between V5.3 and the V5.5 relabel totals, guarding the
# distance gate without recreating V5.4's wait/coverage trade.
V57_REWARD_WEIGHTS = {
    "inspection": 14.5,
    "information_m2": 0.032,
    "time_min": 0.35,
    "distance_m": 0.030,
    "wait_min": 2.35,
    "intervention": 5.0,
    "near_miss": 5.5,
    "deferral": 1.00,
    "safety_stop": 2.5,
    "collision": 175.0,
    "pull_aside": 0.45,
    "target_switch": 0.20,
}

# Optional small label deltas for predefined variants, applied to the
# stored closed-loop components (not a substitute for new rollouts).
V57_LABEL_DELTAS = {
    "distance_m_extra": 0.0,
    "deferral_extra": 0.0,
    "wait_min_extra": 0.0,
    "inspection_extra": 0.0,
    "coverage_m2_extra": 0.0,
}

V57_KPI_GATES = {
    "collisions": ("<=", 0.0),
    "near_misses": ("<=", 1.08),
    "utility": (">=", 148.4),
    "distance_m": ("<=", 470.0),
    "yield_wait_min": ("<=", 22.5),
    "coverage_final": (">=", 0.875),
    "checkpoints_inspected": (">=", 15.0),
    "checkpoint_deferrals": ("<=", 5.0),
}
V57_KPI_STRETCH = {
    "utility": (">=", 150.0),
    "distance_m": ("<=", 450.0),
    "yield_wait_min": ("<=", 21.5),
    "coverage_final": (">=", 0.88),
    "near_misses": ("<=", 1.00),
}


def kpi_gate_table(aggregate: dict) -> dict:
    out = {}
    for name, gates in (("gates", V57_KPI_GATES), ("stretch", V57_KPI_STRETCH)):
        out[name] = {}
        for key, (op, threshold) in gates.items():
            value = float(aggregate.get(key, float("nan")))
            passed = value <= threshold if op == "<=" else value >= threshold
            out[name][key] = {"value": value, "op": op,
                              "threshold": threshold, "pass": bool(passed)}
    out["all_gates_pass"] = all(g["pass"] for g in out["gates"].values())
    out["all_stretch_pass"] = all(g["pass"] for g in out["stretch"].values())
    out["gates_passed"] = sum(g["pass"] for g in out["gates"].values())
    return out


class LearnedControllerV57(LearnedControllerV55):
    """V5.5 controller with a closed-loop-trained ensemble."""

    policy_label = "learned_v57"

    def __init__(self, checkpoint_path: str, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        self.mode = "learned_v57"
