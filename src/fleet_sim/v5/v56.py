"""Simulation V5.6 pace-aware KPI-recovery iteration.

V5.5 moved the frontier (utility 148.0, coverage 87.0%, distance
465 m, wait 22.7 min, near misses 0.93, zero collisions) but missed
utility, wait, and coverage gates narrowly.  Its penalties are static:
a mission already behind on wait or coverage receives the same score
adjustments as one comfortably ahead, and validation wait was far
harder than final wait, so selection had weak margin information.

V5.6 preserves candidate generation, safety shield, clearance, yield
distance, TTC logic, and collision definitions.  It fine-tunes from
V5.5 with completion/coverage-aware labels and routes score pressure
by observable mission pace: accumulated wait versus the 22.5-minute
budget, travelled distance versus the 470 m budget, belief-known
fraction versus elapsed time, and late-mission completion pressure.
No hidden layout, undiscovered checkpoint, or future-event state is
read.  Success requires all eight KPI gates on 144 paired missions.
"""
from __future__ import annotations

import time

import numpy as np

from .learned_policy import execute_action
from .observations import observable_context
from .v51 import filter_actions_v51, mask_wait_stop
from .v53 import encode_action_v53, trajectory_metrics
from .v54 import LearnedControllerV54, candidate_actions_v54

# Total label deltas versus stored V5.3 components.  V5.5 selected
# distance 0.030, deferral 1.25, wait 0.35; V5.6 adds explicit
# inspection/coverage completion pressure while retaining guardrails.
V56_LABEL_DELTAS = {
    "distance_m_extra": 0.028,
    "deferral_extra": 1.10,
    "wait_min_extra": 0.50,
    "inspection_extra": 0.50,
    "coverage_m2_extra": 0.003,
}

# User-approved KPI success gates on the 144 paired final missions.
V56_KPI_GATES = {
    "collisions": ("<=", 0.0),
    "near_misses": ("<=", 1.08),
    "utility": (">=", 148.4),
    "distance_m": ("<=", 470.0),
    "yield_wait_min": ("<=", 22.5),
    "coverage_final": (">=", 0.875),
    "checkpoints_inspected": (">=", 15.0),
    "checkpoint_deferrals": ("<=", 5.0),
}
V56_KPI_STRETCH = {
    "utility": (">=", 150.0),
    "distance_m": ("<=", 450.0),
    "yield_wait_min": ("<=", 21.5),
    "coverage_final": (">=", 0.88),
    "near_misses": ("<=", 1.00),
}


def kpi_gate_table(aggregate: dict) -> dict:
    """Pass/fail per KPI gate for a mean-metrics aggregate dict."""
    out = {}
    for name, gates in (("gates", V56_KPI_GATES), ("stretch", V56_KPI_STRETCH)):
        out[name] = {}
        for key, (op, threshold) in gates.items():
            value = float(aggregate.get(key, float("nan")))
            passed = value <= threshold if op == "<=" else value >= threshold
            out[name][key] = {"value": value, "op": op,
                              "threshold": threshold, "pass": bool(passed)}
    out["all_gates_pass"] = all(g["pass"] for g in out["gates"].values())
    out["all_stretch_pass"] = all(g["pass"] for g in out["stretch"].values())
    return out


class LearnedControllerV56(LearnedControllerV54):
    policy_label = "learned_v56"

    def __init__(self, checkpoint_path: str, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        cfg = self.payload.get("controller", {}) if isinstance(self.payload, dict) else {}
        self.coverage_bonus = float(cfg.get("coverage_bonus", 0.70))
        self.info_bonus = float(cfg.get("info_bonus", 0.006))
        self.expected_wait_penalty = float(cfg.get("expected_wait_penalty", 1.50))
        self.adaptive_hysteresis = float(cfg.get("adaptive_hysteresis", 1.0))
        self.congestion_budget_bonus = int(cfg.get("congestion_budget_bonus", 4))
        self.late_budget_cap = int(cfg.get("late_budget_cap", 4))
        self.pace_wait_gain = float(cfg.get("pace_wait_gain", 1.25))
        self.pace_distance_gain = float(cfg.get("pace_distance_gain", 1.00))
        self.coverage_pace_bonus = float(cfg.get("coverage_pace_bonus", 2.50))
        self.completion_bonus = float(cfg.get("completion_bonus", 0.35))
        self.efficiency_bonus = float(cfg.get("efficiency_bonus", 0.35))
        self.mode = "learned_v56"

    def _fallback_target(self, sim, t: float, reason: str,
                         uncertainty: bool = False):
        # Balanced fallback: between V5.3 risk-aware and V5.4 efficiency.
        self.fallback_count += 1
        sim.metrics["model_fallbacks"] = sim.metrics.get("model_fallbacks", 0) + 1
        if uncertainty:
            sim.metrics["uncertainty_fallbacks"] = (
                sim.metrics.get("uncertainty_fallbacks", 0) + 1)
        else:
            sim.metrics["ood_fallbacks"] = sim.metrics.get("ood_fallbacks", 0) + 1
        self.decision_log.append({"t_s": t, "fallback": reason})
        self.last_decision_s = t
        candidates = sim._candidate_targets(t, avoid_humans=True, broad=True)
        if not candidates:
            candidates = sim._candidate_targets(t, broad=True)
        if not candidates:
            return None

        def score(target):
            from .v51 import _target_action
            probe = _target_action("REROUTE", target, sim.config.robot_speed_mps)
            metrics = trajectory_metrics(sim, probe, t)
            return (target.score + 7.0 * target.priority
                    - 0.10 * target.route_distance_m
                    - 5.0 * metrics["exposure"]
                    - 3.0 * metrics["expected_wait"])
        return max(candidates, key=score)

    def choose_target(self, sim, t: float):
        sim.policy = self._physical_policy()
        waiting = sim.wait_started is not None or sim.forced_wait_until > t
        if sim.target is None and sim.forced_wait_until > t:
            return None
        if (sim.target is not None
                and t - self.last_decision_s < min(20.0, self.decision_interval_s)):
            return sim.target
        if (sim.target is not None and not waiting
                and t - self.last_decision_s < self.decision_interval_s):
            return sim.target
        actions, pruned = candidate_actions_v54(
            sim, t, prune_threshold=self.prune_threshold,
            far_detour_m=self.far_detour_m)
        feasible, rejected = filter_actions_v51(sim, actions, t)
        ctx = observable_context(sim, t, self)
        feasible = mask_wait_stop(feasible, ctx, self.consecutive_waits)
        mission_s = max(1.0, float(sim.config.mission_minutes) * 60.0)
        elapsed_fraction = min(1.0, t / mission_s)
        # Observable pace pressures.  Budgets are the KPI gates spread
        # over elapsed mission time; belief-known fraction is the
        # observable coverage proxy (reachable denominator is hidden).
        wait_so_far = float(sim.metrics.get("yield_wait_min", 0.0))
        distance_so_far = float(sim.metrics.get("distance_m", 0.0))
        wait_pressure = max(0.0, wait_so_far / max(1.0, 22.5 * elapsed_fraction) - 1.0) if elapsed_fraction > 0.05 else 0.0
        distance_pressure = max(0.0, distance_so_far / max(25.0, 470.0 * elapsed_fraction) - 1.0) if elapsed_fraction > 0.05 else 0.0
        coverage_deficit = max(0.0, 0.95 * elapsed_fraction - float(ctx.get("known_fraction", 0.0)))
        sim.metrics["v56_wait_pressure_decisions"] = sim.metrics.get("v56_wait_pressure_decisions", 0) + int(wait_pressure > 0)
        sim.metrics["v56_coverage_deficit_decisions"] = sim.metrics.get("v56_coverage_deficit_decisions", 0) + int(coverage_deficit > 0.05)
        # Congestion-aware deferral budget: deferring is cheaper than
        # waiting out a nearby conflict early, but late in the mission
        # remaining work should be finished rather than deferred.
        budget = self.deferral_budget
        if ctx.get("conflict_distance", 99.0) < 2.5:
            budget += self.congestion_budget_bonus
        if wait_pressure > 0.25:
            budget += 2
        if elapsed_fraction > 0.75:
            budget = min(budget, self.late_budget_cap)
        deferrals = int(sim.metrics.get("checkpoint_deferrals", 0))
        if deferrals >= budget:
            movement = [a for a in feasible if a.target is not None]
            if movement:
                feasible = [a for a in feasible if a.action_type != "DEFER"]
        if not feasible:
            feasible = [a for a in actions if a.action_type in ("YIELD", "WAIT")]
        features = np.stack([
            encode_action_v53(sim, a, ctx, pruned_count=pruned)
            for a in feasible])
        traj = [trajectory_metrics(sim, a, t) for a in feasible]
        exposures = np.asarray([m["exposure"] for m in traj])
        expected_waits = np.asarray([m["expected_wait"] for m in traj])
        start = time.perf_counter()
        try:
            import torch
            z = (features - self.mean) / self.std
            if not np.all(np.isfinite(z)):
                raise ValueError("non-finite feature vector")
            z_ood = np.delete(z, [58, 83], axis=1) if z.shape[1] > 83 else z
            max_abs_z = float(np.max(np.abs(z_ood))) if z_ood.size else 0.0
            extreme_share = float(np.mean(np.abs(z_ood) > 6.0)) if z_ood.size else 0.0
            if max_abs_z > self.fallback_z or extreme_share > 0.25:
                raise ValueError(
                    f"out-of-distribution feature vector max|z|={max_abs_z:.2f} "
                    f"extreme_share={extreme_share:.2f}")
            clip_z = float(self.payload.get("clip_z") or 8.0)
            z = np.clip(z, -clip_z, clip_z)
            with torch.no_grad():
                member_predictions = np.stack([
                    model(torch.tensor(z)).numpy() for model in self.models])
            if not np.all(np.isfinite(member_predictions)):
                raise ValueError("non-finite model output")
            predictions = np.mean(member_predictions, axis=0)
            disagreement = (np.std(member_predictions, axis=0)
                            if len(self.models) > 1 else np.zeros_like(predictions))
        except Exception as exc:
            return self._fallback_target(sim, t, str(exc))

        adjusted = predictions.copy()
        for i, action in enumerate(feasible):
            if action.action_type in ("WAIT", "YIELD", "STOP"):
                adjusted[i] -= self.wait_penalty
            if action.action_type == "ESCALATE":
                adjusted[i] -= 1.0
            if action.action_type == "DEFER":
                adjusted[i] -= self.defer_penalty
            if action.target is not None:
                wait_factor = 1.0 + self.pace_wait_gain * wait_pressure
                distance_factor = max(0.55, 1.0 + self.pace_distance_gain * distance_pressure - 0.75 * coverage_deficit)
                adjusted[i] -= self.exposure_penalty * wait_factor * exposures[i]
                adjusted[i] -= self.distance_penalty * distance_factor * action.estimated_distance_m
                adjusted[i] -= self.expected_wait_penalty * wait_factor * expected_waits[i]
                if action.action_type in ("INSPECT", "REVISIT"):
                    adjusted[i] += (self.coverage_bonus * action.priority
                                    * (0.5 + elapsed_fraction))
                    adjusted[i] += self.completion_bonus * action.priority * elapsed_fraction ** 2
                    adjusted[i] += self.coverage_pace_bonus * coverage_deficit * action.priority
                if action.action_type == "EXPLORE":
                    adjusted[i] += (self.coverage_pace_bonus * coverage_deficit
                                    * min(action.estimated_info_gain_m2, 100.0) / 25.0)
                adjusted[i] += self.info_bonus * action.estimated_info_gain_m2
                adjusted[i] += self.efficiency_bonus * (
                    action.estimated_info_gain_m2 / (1.0 + action.estimated_distance_m)
                    + 8.0 * action.priority / (1.0 + action.estimated_distance_m)) / 10.0
        latency = (time.perf_counter() - start) * 1000
        self.latencies_ms.append(latency)
        order = np.argsort(-adjusted)
        top = int(order[0])
        margin = float(adjusted[top] - adjusted[int(order[1])]) if len(order) > 1 else 99.0
        if (len(self.models) > 1
                and float(disagreement[top]) > self.uncertainty_threshold
                and margin < 1.0):
            sim.metrics["learned_decisions"] += 1
            return self._fallback_target(
                sim, t,
                f"ensemble disagreement {disagreement[top]:.2f} margin {margin:.2f}",
                uncertainty=True)
        chosen = feasible[top]
        if sim.target is not None and not waiting and t - self.last_decision_s < self.dwell_s:
            chosen = next((a for a in feasible if a.cell == sim.target.cell), chosen)
        else:
            current = next((i for i, a in enumerate(feasible)
                            if sim.target is not None and a.cell == sim.target.cell), None)
            if current is not None:
                # Adaptive commitment: a congested current target gets
                # less hysteresis protection, so the robot switches to
                # productive work instead of paying yield wait.
                eff_hysteresis = self.hysteresis / (
                    1.0 + self.adaptive_hysteresis * float(exposures[current])
                    + self.pace_wait_gain * wait_pressure)
                if adjusted[top] < adjusted[current] + eff_hysteresis:
                    chosen = feasible[current]
        if rejected:
            sim.metrics["unsafe_actions_proposed"] += len(rejected)
            sim.metrics["unsafe_actions_rejected"] += len(rejected)
            sim.metrics["safety_overrides"] += len(rejected)
        sim.metrics["learned_decisions"] += 1
        sim.metrics["model_fallbacks"] = sim.metrics.get("model_fallbacks", 0)
        sim.metrics["uncertainty_fallbacks"] = sim.metrics.get("uncertainty_fallbacks", 0)
        sim.metrics["ood_fallbacks"] = sim.metrics.get("ood_fallbacks", 0)
        sim.metrics["pruned_candidates"] = sim.metrics.get("pruned_candidates", 0) + pruned
        sim.metrics["ensemble_disagreement_mean"] = float(np.mean(disagreement))
        sim.metrics["inference_latency_ms_mean"] = float(np.mean(self.latencies_ms))
        sim.metrics["inference_latency_ms_p95"] = float(np.percentile(self.latencies_ms, 95))
        self.consecutive_waits = (
            self.consecutive_waits + 1
            if chosen.action_type in ("WAIT", "YIELD", "STOP") else 0)
        self.previous_action = chosen.action_type
        self.last_decision_s = t
        self.decision_log.append({
            "t_s": t, "chosen": chosen.action_id, "pruned_candidates": pruned,
            "ensemble_disagreement_top": float(disagreement[top]),
            "decision_margin": margin,
            "wait_pressure": wait_pressure,
            "distance_pressure": distance_pressure,
            "coverage_deficit": coverage_deficit,
            "candidates": [{"action": a.action_id,
                            "predicted_utility": float(p),
                            "adjusted_utility": float(q),
                            "disagreement": float(d),
                            "trajectory_exposure": float(e),
                            "expected_wait": float(w),
                            "estimated_distance_m": float(a.estimated_distance_m),
                            "feasible": a.feasible, "reason": a.reason}
                           for a, p, q, d, e, w in zip(
                               feasible, predictions, adjusted,
                               disagreement, exposures, expected_waits)],
            "rejected": [{"action": a.action_id, "reason": a.reason} for a in rejected],
            "latency_ms": latency})
        if chosen.action_type == "YIELD":
            sim.forced_wait_until = t + 15.0
            sim.target = None
            sim.last_failed_decision_s = t
            return None
        if chosen.action_type == "STOP":
            sim.forced_wait_until = t + 30.0
            sim.target = None
            sim.last_failed_decision_s = t
            return None
        return execute_action(sim, chosen, t)
