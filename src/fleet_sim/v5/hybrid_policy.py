"""Rule-based context-adaptive hybrid baseline with anti-thrashing."""
from __future__ import annotations

import math
from dataclasses import replace

from ..exploration import POLICIES
from .observations import observable_context


class HybridController:
    policy_label = "hybrid"
    decision_interval_s = 1e18  # mode switching, not target forcing

    def __init__(self, dwell_s: float = 120.0, cooldown_s: float = 60.0,
                 hysteresis: float = 0.45):
        self.mode = "risk_adaptive"
        self.dwell_s = dwell_s; self.cooldown_s = cooldown_s
        self.hysteresis = hysteresis
        self.mode_since = 0.0; self.last_switch_s = -999.0
        self.last_update_s = 0.0; self.last_decision_s = -999.0
        self.previous_action = "NONE"; self.switch_log = []

    def _policy_for(self, mode: str):
        # Physical safety parameters are invariant across modes.  Switching
        # changes target scoring and wait/reroute timing only; it never
        # inherits a faster or closer-yielding safety profile.
        safety = POLICIES["risk_adaptive"]
        if mode == "cautious":
            return replace(safety, name="risk_adaptive", speed_factor=0.82,
                           yield_distance_m=1.65, desired_human_distance_m=1.35,
                           wait_before_reroute_s=90.0, wait_before_defer_s=180.0)
        base = POLICIES[mode]
        return replace(base, speed_factor=safety.speed_factor,
                       yield_distance_m=safety.yield_distance_m,
                       desired_human_distance_m=safety.desired_human_distance_m)

    def _scores(self, sim, t: float) -> dict[str, float]:
        ctx = observable_context(sim, t, self)
        known = ctx["known_fraction"]; tracks = ctx["tracks"]
        nearby = sum(1 for x in tracks if x[0] < 4)
        uncertainty = ctx["pose_uncertainty_m"]
        uninspected = len(sim.discovered - sim.inspected)
        wait_rate = sim.metrics.get("yield_wait_min", 0) / max(1.0, t/60)
        scores = {
            "nearest_wait": 1.0 - 0.2*known - 0.3*nearby + 0.3*uninspected/10,
            "info_reroute": 0.2 + 0.7*(1-known) + 0.45*nearby + 1.2*wait_rate - 1.2*uncertainty,
            "risk_adaptive": 0.8 + 0.3*known + 0.1*nearby,
            "cautious": 1.4*uncertainty + (0.9 if ctx["conflict_ttc"] < 1.5 else 0)
                        + (0.25 if nearby >= 2 else 0),
        }
        return scores

    def update(self, sim, t: float) -> None:
        elapsed_min = max(0.0, t - self.last_update_s) / 60.0
        key = f"mode_{self.mode}_min"
        if key in sim.metrics:
            sim.metrics[key] += elapsed_min
        self.last_update_s = t
        scores = self._scores(sim, t)
        best = max(scores, key=scores.get)
        ctx = observable_context(sim, t, self)
        safety_override = ((ctx["conflict_ttc"] < 0.5 and sim.wait_started is None)
                           or ctx["pose_uncertainty_m"] > 0.65)
        # Do not latch in cautious mode merely because a person remains near
        # a stopped robot; the physical safety layer already holds position.
        if (self.mode == "cautious" and t - self.mode_since > 120
                and ctx["pose_uncertainty_m"] <= 0.65):
            safety_override = False
        if safety_override:
            best = "cautious"
        if best == self.mode:
            return
        dwell_ok = t - self.mode_since >= self.dwell_s
        cooldown_ok = t - self.last_switch_s >= self.cooldown_s
        margin_ok = scores[best] >= scores[self.mode] + self.hysteresis
        if safety_override or (dwell_ok and cooldown_ok and margin_ok):
            old = self.mode; self.mode = best
            self.mode_since = t; self.last_switch_s = t
            sim.policy = self._policy_for(best)
            sim.metrics["strategy_switches"] += 1
            sim.metrics["hybrid_decisions"] += 1
            if safety_override:
                sim.metrics["safety_overrides"] += 1
            self.switch_log.append({"t_s": t, "from": old, "to": best,
                                    "scores": scores,
                                    "safety_override": safety_override})


    def choose_target(self, sim, t: float):
        """Commit to the current target across mode switches.

        Mode changes alter future scoring and wait/reroute behavior, but do
        not by themselves abandon a feasible target; that prevents the
        distance blow-up caused by strategy thrashing.
        """
        if sim.target is not None:
            return sim.target
        targets = sim._candidate_targets(t)
        return max(targets, key=lambda x: x.score) if targets else None
