"""Simulation V5.4 distance-recovery iteration.

Diagnosis of V5.3 (144 paired final missions): wait fell 25.7 -> 22.3
min and coverage rose, but distance regressed 457 -> 523 m.  Checkpoint
deferrals doubled (6.1 -> 13.1/mission), pull-asides and reroutes rose,
and trajectory-exposure pruning (52.7 candidates/mission) plus the
exposure penalty steered the robot toward farther low-exposure targets
whose revisit loops repaid the wait saving in metres.

V5.4 keeps the V5.1/V5.3 candidate set, safety shield, clearance, yield
distance, TTC logic, and collision definitions invariant.  It changes
only tactical scoring and training labels:

* distance-aware pruning: a candidate is pruned for trajectory exposure
  only when it is also a far detour, protecting nearby efficient work;
* explicit distance and deferral penalties in the adjusted score;
* a deferral budget: after a mission-level deferral cap, DEFER is
  masked while any movement candidate is feasible;
* stronger target commitment (hysteresis) to cut target thrashing;
* efficiency-weighted uncertainty fallback;
* training labels relabeled from stored V5.3 counterfactual components
  with higher distance/deferral weights (see training_v54).
"""
from __future__ import annotations

import time

import numpy as np

from .learned_policy import execute_action
from .observations import observable_context
from .v51 import filter_actions_v51, mask_wait_stop
from .v53 import (LearnedControllerV53, candidate_actions_v53,
                  encode_action_v53, trajectory_metrics)

# Label-only reward deltas applied to stored V5.3 components.
V54_LABEL_DELTAS = {
    "distance_m_extra": 0.030,   # on top of V5.3 0.012 -> 0.042/m
    "deferral_extra": 1.50,      # on top of V5.3 0.35
    "wait_min_extra": 0.0,       # keep V5.3 wait pressure
}


def candidate_actions_v54(sim, t: float, max_total: int = 8,
                          prune_threshold: float = 1.15,
                          far_detour_m: float = 14.0):
    """V5.3 pruning, but nearby efficient candidates are protected.

    A movement candidate whose estimated route is short is not pruned
    for exposure alone: the physical safety layer still governs contact
    safety, and sending the robot to a far low-exposure target was the
    main V5.3 distance leak.
    """
    actions, pruned = candidate_actions_v53(
        sim, t, max_total=max_total, prune_threshold=prune_threshold)
    if pruned == 0:
        return actions, pruned
    # Re-admit nearby candidates that V5.3 pruning removed, if the cap
    # has room after dropping the farthest kept movement candidate.
    from .v51 import candidate_actions_v51
    base = candidate_actions_v51(sim, t, max_total=10)
    kept_ids = {a.action_id for a in actions}
    nearby_removed = [
        a for a in base
        if a.action_id not in kept_ids and a.target is not None
        and a.estimated_distance_m <= far_detour_m]
    if not nearby_removed:
        return actions, pruned
    nearby_removed.sort(key=lambda a: a.estimated_distance_m)
    movement = [a for a in actions if a.target is not None]
    non_movement = [a for a in actions if a.target is None]
    for cand in nearby_removed:
        if len(actions) < max_total:
            actions.append(cand)
            pruned -= 1
        elif movement:
            farthest = max(movement, key=lambda a: a.estimated_distance_m)
            if farthest.estimated_distance_m > cand.estimated_distance_m + 6.0:
                actions.remove(farthest)
                movement.remove(farthest)
                actions.append(cand)
                movement.append(cand)
                pruned -= 1
    return actions[:max_total], max(0, pruned)


class LearnedControllerV54(LearnedControllerV53):
    policy_label = "learned_v54"

    def __init__(self, checkpoint_path: str, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        cfg = self.payload.get("controller", {}) if isinstance(self.payload, dict) else {}
        self.distance_penalty = float(cfg.get("distance_penalty", 0.020))
        self.defer_penalty = float(cfg.get("defer_penalty", 1.25))
        self.deferral_budget = int(cfg.get("deferral_budget", 8))
        self.far_detour_m = float(cfg.get("far_detour_m", 14.0))
        self.hysteresis = float(cfg.get("hysteresis", max(self.hysteresis, 0.85)))
        self.mode = "learned_v54"

    def _fallback_target(self, sim, t: float, reason: str,
                         uncertainty: bool = False):
        # Efficiency-weighted fallback: same risk-aware pool as V5.3,
        # stronger route-distance weight.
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
            exposure = trajectory_metrics(sim, probe, t)["exposure"]
            return (target.score + 6.0 * target.priority
                    - 0.16 * target.route_distance_m - 5.0 * exposure)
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
        # Deferral budget: once the mission has deferred enough, DEFER
        # is masked while movement remains feasible.
        deferrals = int(sim.metrics.get("checkpoint_deferrals", 0))
        if deferrals >= self.deferral_budget:
            movement = [a for a in feasible if a.target is not None]
            if movement:
                feasible = [a for a in feasible if a.action_type != "DEFER"]
        if not feasible:
            feasible = [a for a in actions if a.action_type in ("YIELD", "WAIT")]
        features = np.stack([
            encode_action_v53(sim, a, ctx, pruned_count=pruned)
            for a in feasible])
        exposures = np.asarray([
            trajectory_metrics(sim, a, t)["exposure"] for a in feasible])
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
                adjusted[i] -= self.exposure_penalty * exposures[i]
                adjusted[i] -= self.distance_penalty * action.estimated_distance_m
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
            if current is not None and adjusted[top] < adjusted[current] + self.hysteresis:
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
            "candidates": [{"action": a.action_id,
                            "predicted_utility": float(p),
                            "adjusted_utility": float(q),
                            "disagreement": float(d),
                            "trajectory_exposure": float(e),
                            "estimated_distance_m": float(a.estimated_distance_m),
                            "feasible": a.feasible, "reason": a.reason}
                           for a, p, q, d, e in zip(
                               feasible, predictions, adjusted,
                               disagreement, exposures)],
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
