"""Simulation V5.1 wait/reroute and stress-safety iteration.

V5.1 keeps the V5 observable feature schema and independent V4 physical
safety layer.  It changes tactical semantics that were mismatched between
counterfactual training and closed-loop execution:

* the same bounded candidate set is used for labels and closed-loop control;
* REROUTE, PULL_ASIDE, REVISIT and short YIELD are explicit candidates;
* WAIT/STOP cannot form an idle loop when a movement action is feasible;
* candidate safety clearance grows with pose uncertainty and degraded
  sensing, rather than using one fixed clearance in every condition;
* model fallback is logged separately from rejected unsafe proposals.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from ..exploration import BLOCKED, FREE, UNKNOWN, POLICIES, Target
from .hybrid_policy import HybridController
from .learned_policy import LearnedController, execute_action
from .observations import CandidateAction, candidate_actions, encode_action, observable_context

V51_REWARD_WEIGHTS = {
    "inspection": 14.0,
    "information_m2": 0.025,
    "time_min": 0.35,
    "distance_m": 0.012,
    "wait_min": 1.45,
    "intervention": 5.0,
    "near_miss": 4.0,
    "deferral": 0.35,
    "safety_stop": 2.0,
    "collision": 150.0,
}


def _target_action(kind: str, target: Target, speed: float,
                   target_id: str | None = None) -> CandidateAction:
    duration = target.route_distance_m / max(0.1, speed)
    if target.kind == "checkpoint":
        duration += 140.0
    return CandidateAction(
        kind,
        target_id or target.checkpoint_id or f"{target.cell[0]},{target.cell[1]}",
        target.cell,
        tuple(target.path),
        duration,
        target.route_distance_m,
        target.info_gain_m2,
        target.route_risk,
        target.priority,
        True,
        "",
        target,
    )


def candidate_actions_v51(sim, t: float, max_total: int = 10) -> list[CandidateAction]:
    """Matched V5.1 candidate set for counterfactuals and closed loop."""
    base = candidate_actions(sim, t, max_target_actions=4)
    actions: list[CandidateAction] = []
    seen: set[tuple[str, str, tuple[int, int] | None]] = set()

    def add(action: CandidateAction | None) -> None:
        if action is None:
            return
        key = (action.action_type, action.target_id, action.cell)
        if key not in seen:
            seen.add(key)
            actions.append(action)

    # Movement first, then explicit congestion responses.  This ordering is
    # only for bounded-set construction; model scoring is order-independent.
    for action in base:
        if action.target is not None:
            add(action)

    speed = sim.config.robot_speed_mps
    conflict, _, conflict_ttc = sim._human_conflict(t)
    congestion_relevant = (
        conflict_ttc < 6.0 or sim.wait_started is not None
        or sim.forced_wait_until > t)
    # Explicit reroute: plan around currently tracked people.  Prefer a
    # different target; if the same checkpoint is best, a materially
    # different path still counts as a reroute.
    try:
        avoid = (sim._candidate_targets(t, avoid_humans=True, broad=True)
                 if congestion_relevant else [])
    except Exception:
        avoid = []
    if avoid:
        current_cell = sim.target.cell if sim.target is not None else None
        ranked = sorted(
            avoid,
            key=lambda x: (
                x.cell == current_cell,
                -(x.score - 0.15 * x.route_distance_m),
            ),
        )
        reroute_target = ranked[0]
        add(_target_action("REROUTE", reroute_target, speed,
                           f"avoid:{reroute_target.checkpoint_id or reroute_target.cell}"))

    if conflict is not None and (conflict_ttc < 3.0 or sim.wait_started is not None):
        try:
            pull = sim._pull_aside_target(conflict, t)
        except Exception:
            pull = None
        if pull is not None:
            add(_target_action("PULL_ASIDE", pull, speed))

    # Revisit a deferred checkpoint when one exists; otherwise use the
    # simulator's generic revisit target only if exploration is nearly done.
    deferred = [cid for cid in sim.deferred_until if cid not in sim.inspected]
    if deferred:
        cid = min(deferred, key=lambda x: sim.deferred_until[x])
        # Candidate targets exclude not-yet-due deferrals, so construct the
        # route directly on the observable planning grid.
        traversable = sim._planning_grid(avoid_humans=True)
        dist, parent = sim._dijkstra(traversable)
        cell = sim.checkpoints[cid].cell
        route = float(dist[cell[1], cell[0]])
        if math.isfinite(route):
            path = sim._path_from_parent(parent, cell)
            target = Target("checkpoint", cell, path, cid, 0.0, route,
                            sim._route_risk(path), t, 0.0,
                            sim.priority.get(cid, 1.0))
            add(_target_action("REVISIT", target, speed, cid))

    for action in base:
        if action.action_type == "DEFER":
            add(action)
    add(CandidateAction("YIELD", "15s", None, (), 15.0, 0, 0, 0.03))
    add(CandidateAction("WAIT", "30s", None, (), 30.0, 0, 0, 0.05))
    for action in base:
        if action.action_type in ("ESCALATE", "STOP"):
            add(action)
    return actions[:max_total]


def validate_action_v51(sim, action: CandidateAction, t: float) -> tuple[bool, str]:
    if action.action_type in ("WAIT", "YIELD", "STOP", "DEFER", "ESCALATE"):
        return True, "safe fallback action"
    if action.target is None or not action.path:
        return False, "missing route"
    unknown = blocked = low_conf = 0
    for x, y in action.path:
        state = int(sim.belief[y, x])
        conf = float(sim.confidence[y, x])
        unknown += state == UNKNOWN
        blocked += state == BLOCKED and conf >= 0.72
        low_conf += conf < 0.5
    if blocked:
        return False, "route crosses confidently blocked belief cell"
    n = max(1, len(action.path))
    degraded = sim.pose_uncertainty_m > 0.55 or sim.config.sensor_radius_m < 3.5
    if degraded and unknown / n > 0.30:
        return False, "route unknown fraction too high under degraded sensing"
    if degraded and low_conf / n > 0.45:
        return False, "route low-confidence fraction too high under degraded sensing"
    clearance = sim._path_track_clearance(list(action.path), t)
    threshold = 0.62 + min(0.38, 0.45 * max(0.0, sim.pose_uncertainty_m - 0.25))
    if sim.config.sensor_radius_m < 3.5:
        threshold += 0.08
    if math.isfinite(clearance) and clearance < threshold:
        return False, f"predicted human clearance {clearance:.2f}m below {threshold:.2f}m"
    return True, "feasible"


def filter_actions_v51(sim, actions: list[CandidateAction], t: float):
    feasible, rejected = [], []
    for action in actions:
        ok, reason = validate_action_v51(sim, action, t)
        action.feasible = ok
        action.reason = reason
        (feasible if ok else rejected).append(action)
    if not feasible:
        feasible = [a for a in actions if a.action_type in ("YIELD", "WAIT", "STOP")]
        for action in feasible:
            action.feasible = True
    return feasible, rejected


def encode_action_v51(sim, action: CandidateAction, context: dict | None = None):
    """Encode with repaired controller-history semantics.

    V5 training rows had constant-zero time_since_decision, previous-action,
    strategy-switch, and cautious-mode features, while closed-loop control
    produced large nonzero values and triggered OOD fallback.  V5.1 caps
    time since decision and uses the same repaired context in rollouts and
    closed-loop inference.
    """
    ctx = dict(context or observable_context(sim, sim.current_time_s))
    ctx["time_since_decision"] = min(180.0, max(0.0, float(ctx.get("time_since_decision", 0.0))))
    return encode_action(sim, action, ctx)


def mask_wait_stop(actions: list[CandidateAction], context: dict,
                   consecutive_waits: int = 0) -> list[CandidateAction]:
    """Prevent WAIT/STOP idle loops while preserving genuine yield options."""
    movement = [a for a in actions if a.target is not None]
    if not movement:
        return actions
    ttc = context["conflict_ttc"]
    out = []
    for action in actions:
        if action.action_type == "STOP":
            # STOP is reserved for imminent conflict or no movement option,
            # and cannot repeat while a movement action is feasible.
            if ttc >= 0.75 or consecutive_waits >= 1:
                continue
        if action.action_type == "WAIT":
            if ttc >= 3.0 or consecutive_waits >= 1:
                continue
        if action.action_type == "YIELD":
            if ttc >= 4.0 or consecutive_waits >= 1:
                continue
        out.append(action)
    return out or movement


class HybridControllerV51(HybridController):
    """Hybrid supervisor with less cautious latching and earlier reroute."""

    policy_label = "hybrid_v51"

    def __init__(self, dwell_s: float = 75.0, cooldown_s: float = 35.0,
                 hysteresis: float = 0.32):
        super().__init__(dwell_s=dwell_s, cooldown_s=cooldown_s,
                         hysteresis=hysteresis)
        self.mode = "risk_adaptive"

    def _policy_for(self, mode: str):
        safety = POLICIES["risk_adaptive"]
        if mode == "cautious":
            return replace(
                safety, name="risk_adaptive", speed_factor=0.84,
                yield_distance_m=1.62, desired_human_distance_m=1.32,
                wait_before_reroute_s=35.0, wait_before_defer_s=75.0)
        base = POLICIES[mode]
        wait_reroute = {
            "nearest_wait": 55.0,
            "info_reroute": 8.0,
            "risk_adaptive": 28.0,
        }[mode]
        wait_defer = {
            "nearest_wait": 105.0,
            "info_reroute": 45.0,
            "risk_adaptive": 80.0,
        }[mode]
        return replace(
            base, speed_factor=safety.speed_factor,
            yield_distance_m=safety.yield_distance_m,
            desired_human_distance_m=safety.desired_human_distance_m,
            wait_before_reroute_s=wait_reroute,
            wait_before_defer_s=wait_defer)

    def _scores(self, sim, t: float) -> dict[str, float]:
        ctx = observable_context(sim, t, self)
        known = ctx["known_fraction"]
        nearby = sum(1 for x in ctx["tracks"] if x[0] < 4)
        uncertainty = ctx["pose_uncertainty_m"]
        uninspected = len(sim.discovered - sim.inspected)
        wait_rate = sim.metrics.get("yield_wait_min", 0) / max(1.0, t / 60)
        recent_wait = sim.metrics.get("yield_wait_min", 0)
        return {
            "nearest_wait": 0.72 - 0.25 * known - 0.35 * nearby + 0.25 * uninspected / 10,
            "info_reroute": 0.25 + 0.75 * (1 - known) + 0.55 * nearby
                            + 1.8 * wait_rate - 1.1 * uncertainty,
            "risk_adaptive": 0.92 + 0.28 * known + 0.08 * nearby,
            "cautious": 1.55 * uncertainty
                        + (0.85 if ctx["conflict_ttc"] < 1.0 else 0)
                        + (0.2 if nearby >= 2 else 0)
                        - 0.35 * wait_rate,
        }

    def update(self, sim, t: float) -> None:
        elapsed_min = max(0.0, t - self.last_update_s) / 60.0
        key = f"mode_{self.mode}_min"
        if key in sim.metrics:
            sim.metrics[key] += elapsed_min
        self.last_update_s = t
        if t - getattr(self, "last_score_s", -999.0) < 30.0 and self.mode != "cautious":
            return
        self.last_score_s = t
        scores = self._scores(sim, t)
        best = max(scores, key=scores.get)
        ctx = observable_context(sim, t, self)
        safety_override = (
            (ctx["conflict_ttc"] < 0.75 and sim.wait_started is None)
            or ctx["pose_uncertainty_m"] > 0.78)
        if (self.mode == "cautious" and t - self.mode_since > 60
                and ctx["pose_uncertainty_m"] <= 0.78
                and ctx["conflict_ttc"] >= 0.75):
            safety_override = False
        if safety_override:
            best = "cautious"
        if best == self.mode:
            return
        dwell_ok = t - self.mode_since >= self.dwell_s
        cooldown_ok = t - self.last_switch_s >= self.cooldown_s
        margin_ok = scores[best] >= scores[self.mode] + self.hysteresis
        if safety_override or (dwell_ok and cooldown_ok and margin_ok):
            old = self.mode
            self.mode = best
            self.mode_since = t
            self.last_switch_s = t
            sim.policy = self._policy_for(best)
            sim.metrics["strategy_switches"] += 1
            sim.metrics["hybrid_decisions"] += 1
            if safety_override:
                sim.metrics["safety_overrides"] += 1
            self.switch_log.append({
                "t_s": t, "from": old, "to": best, "scores": scores,
                "safety_override": safety_override})


class LearnedControllerV51(LearnedController):
    policy_label = "learned_v51"

    def __init__(self, checkpoint_path: str, decision_interval_s: float = 45.0,
                 dwell_s: float = 45.0, hysteresis: float = 0.55,
                 wait_penalty: float = 0.0, fallback_z: float = 50.0):
        super().__init__(checkpoint_path, decision_interval_s=decision_interval_s,
                         dwell_s=dwell_s, hysteresis=hysteresis)
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass
        payload_cfg = self.payload.get("controller", {}) if isinstance(self.payload, dict) else {}
        self.wait_penalty = float(payload_cfg.get("wait_penalty", wait_penalty))
        self.fallback_z = float(payload_cfg.get("fallback_z", fallback_z))
        self.consecutive_waits = 0
        self.fallback_count = 0
        self.mode = "learned_v51"

    def _physical_policy(self):
        safety = POLICIES["risk_adaptive"]
        return replace(
            safety, name="learned_mlp", speed_factor=0.94,
            yield_distance_m=1.55, desired_human_distance_m=1.30,
            wait_before_reroute_s=22.0, wait_before_defer_s=65.0,
            dynamic_inflation_cells=2)

    def update(self, sim, t: float) -> None:
        sim.policy = self._physical_policy()

    def choose_target(self, sim, t: float):
        sim.policy = self._physical_policy()
        # Commit to a moving target briefly; blocked/waiting states are
        # reconsidered sooner so reroute/defer can actually happen.
        waiting = sim.wait_started is not None or sim.forced_wait_until > t
        if sim.target is None and sim.forced_wait_until > t:
            return None
        if (sim.target is not None
                and t - self.last_decision_s < min(20.0, self.decision_interval_s)):
            return sim.target
        if (sim.target is not None and not waiting
                and t - self.last_decision_s < self.decision_interval_s):
            return sim.target
        actions = candidate_actions_v51(sim, t)
        feasible, rejected = filter_actions_v51(sim, actions, t)
        ctx = observable_context(sim, t, self)
        feasible = mask_wait_stop(feasible, ctx, self.consecutive_waits)
        if not feasible:
            feasible = [a for a in actions if a.action_type in ("YIELD", "WAIT")]
        features = np.stack([encode_action_v51(sim, a, ctx) for a in feasible])
        start = time.perf_counter()
        try:
            import torch
            if self.payload.get("version") != "v5.1":
                # Old V5 checkpoint was trained with constant-zero broken
                # history features; match that semantics instead of
                # extrapolating on closed-loop history values.
                features[:, [35, 36, *range(66, 76), 79]] = 0.0
            z = (features - self.mean) / self.std
            if not np.all(np.isfinite(z)):
                raise ValueError("non-finite feature vector")
            max_abs_z = float(np.max(np.abs(z))) if z.size else 0.0
            extreme_share = float(np.mean(np.abs(z) > 6.0)) if z.size else 0.0
            if max_abs_z > self.fallback_z or extreme_share > 0.25:
                from .observations import FEATURE_NAMES
                top = np.argsort(-np.max(np.abs(z), axis=0))[:5]
                detail = ",".join(
                    f"{FEATURE_NAMES[i]}={np.max(np.abs(z[:, i])):.1f}" for i in top)
                raise ValueError(
                    f"out-of-distribution feature vector max|z|={max_abs_z:.2f} "
                    f"extreme_share={extreme_share:.2f} top={detail}")
            clip_z = float(self.payload.get("clip_z") or 8.0)
            z = np.clip(z, -clip_z, clip_z)
            with torch.no_grad():
                predictions = self.model(torch.tensor(z)).numpy()
            if not np.all(np.isfinite(predictions)):
                raise ValueError("non-finite model output")
        except Exception as exc:
            self.fallback_count += 1
            sim.metrics["model_fallbacks"] = sim.metrics.get("model_fallbacks", 0) + 1
            self.decision_log.append({"t_s": t, "fallback": str(exc)})
            self.last_decision_s = t
            # Explicit risk-aware fallback target, not an ambiguous None
            # that silently inherits whatever policy happens to be active.
            candidates = sim._candidate_targets(t, avoid_humans=True, broad=True)
            if not candidates:
                candidates = sim._candidate_targets(t, broad=True)
            return max(candidates, key=lambda x: x.score) if candidates else None

        # Small explicit anti-wait calibration on top of learned utility.
        # This is a controller prior, documented and validation-selected;
        # it never overrides the independent safety filter.
        adjusted = predictions.copy()
        for i, action in enumerate(feasible):
            if action.action_type in ("WAIT", "YIELD", "STOP"):
                adjusted[i] -= self.wait_penalty
            if action.action_type == "ESCALATE":
                adjusted[i] -= 1.0
        latency = (time.perf_counter() - start) * 1000
        self.latencies_ms.append(latency)
        order = np.argsort(-adjusted)
        chosen = feasible[int(order[0])]
        if sim.target is not None and not waiting and t - self.last_decision_s < self.dwell_s:
            chosen = next((a for a in feasible if a.cell == sim.target.cell), chosen)
        else:
            current = next((i for i, a in enumerate(feasible)
                            if sim.target is not None and a.cell == sim.target.cell), None)
            if current is not None and adjusted[order[0]] < adjusted[current] + self.hysteresis:
                chosen = feasible[current]
        if rejected:
            sim.metrics["unsafe_actions_proposed"] += len(rejected)
            sim.metrics["unsafe_actions_rejected"] += len(rejected)
            sim.metrics["safety_overrides"] += len(rejected)
        sim.metrics["learned_decisions"] += 1
        sim.metrics["model_fallbacks"] = sim.metrics.get("model_fallbacks", 0)
        sim.metrics["inference_latency_ms_mean"] = float(np.mean(self.latencies_ms))
        sim.metrics["inference_latency_ms_p95"] = float(np.percentile(self.latencies_ms, 95))
        self.consecutive_waits = (
            self.consecutive_waits + 1
            if chosen.action_type in ("WAIT", "YIELD", "STOP") else 0)
        self.previous_action = chosen.action_type
        self.last_decision_s = t
        self.decision_log.append({
            "t_s": t, "chosen": chosen.action_id,
            "candidates": [{"action": a.action_id,
                            "predicted_utility": float(p),
                            "adjusted_utility": float(q),
                            "feasible": a.feasible, "reason": a.reason}
                           for a, p, q in zip(feasible, predictions, adjusted)],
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
