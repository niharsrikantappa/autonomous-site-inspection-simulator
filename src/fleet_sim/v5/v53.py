"""Simulation V5.3 champion/challenger iteration.

V5.1 is the champion.  V5.3 therefore starts from the V5.1 candidate
set, candidate safety filter, physical policy, clearance, yield distance,
TTC logic, and collision definitions.  It does not repeat V5.2's
congestion-diverse candidate expansion.  Instead it:

* prunes movement candidates by predicted human-trajectory exposure;
* caps the tactical set below V5.2 (8 rather than 12 actions);
* adds observable trajectory features at 15/30/60 seconds;
* scores candidates with an ensemble and falls back to a risk-aware
  avoid-human target when ensemble disagreement/OOD evidence is high;
* logs uncertainty fallback separately from shield rejections.

All trajectory features use human tracks (estimated position, velocity,
age, uncertainty) and belief geometry only.  Hidden humans, true pose,
undiscovered checkpoints, and latent futures are never read.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from ..exploration import BLOCKED, POLICIES, cell_center
from .learned_policy import execute_action
from .observations import FEATURE_NAMES, CandidateAction, observable_context
from .v51 import (LearnedControllerV51, candidate_actions_v51,
                  encode_action_v51, filter_actions_v51, mask_wait_stop)

V53_REWARD_WEIGHTS = {
    "inspection": 14.0,
    "information_m2": 0.025,
    "time_min": 0.35,
    "distance_m": 0.012,
    "wait_min": 1.85,
    "intervention": 5.0,
    "near_miss": 5.0,
    "deferral": 0.35,
    "safety_stop": 2.5,
    "collision": 175.0,
    # Extra label-only loop penalties, applied in rollouts_v53 from
    # observable metric deltas.  Evaluation utility is unchanged.
    "pull_aside": 0.45,
    "target_switch": 0.20,
}

TRAJECTORY_FEATURE_NAMES = [
    "traj_min_clearance_15s", "traj_mean_clearance_15s",
    "traj_overlap_15s", "traj_min_clearance_30s",
    "traj_mean_clearance_30s", "traj_overlap_30s",
    "traj_min_clearance_60s", "traj_mean_clearance_60s",
    "traj_overlap_60s", "traj_arrival_overlap",
    "traj_arrival_min_clearance", "traj_expected_wait_proxy",
    "traj_tracks_near_route_future", "traj_uncertainty_mean",
    "traj_uncertainty_max", "traj_crossing_score",
    "traj_lingering_score", "traj_head_on_score",
    "traj_doorway_blocking_score", "traj_nearest_predicted_ttc",
    "traj_exposure_score", "traj_pruned_candidate_count",
    "traj_is_current_target", "traj_high_value_checkpoint",
]
FEATURE_NAMES_V53 = FEATURE_NAMES + TRAJECTORY_FEATURE_NAMES
FEATURE_SCHEMA_VERSION_V53 = "v5.3-features-1"
HORIZONS_S = (15.0, 30.0, 60.0)


def _live_tracks(sim, t: float):
    tracks = []
    for track in sim.tracks.values():
        age = max(0.0, t - track.last_seen_s)
        if age <= 12.0:
            tracks.append((track, age))
    return tracks


def _predicted(track, age: float, horizon_s: float):
    dt = age + horizon_s
    return track.x + track.vx * dt, track.y + track.vy * dt


def _uncertainty_radius(track, age: float, horizon_s: float) -> float:
    # Track uncertainty plus age/horizon growth.  This is an observable
    # planning cone, not a claim about true human motion.
    return float(track.uncertainty_m + 0.04 * age + 0.025 * horizon_s)


def _route_points(sim, action: CandidateAction):
    if not action.path:
        return [], []
    cells = list(action.path[::2])
    if action.path[-1] not in cells:
        cells.append(action.path[-1])
    points, arrivals = [], []
    travelled = 0.0
    previous = sim.estimated_pos
    speed = max(0.15, sim.config.robot_speed_mps * 0.94)
    for cell in cells:
        point = cell_center(cell)
        travelled += math.hypot(point[0] - previous[0], point[1] - previous[1])
        points.append(point)
        arrivals.append(min(60.0, travelled / speed))
        previous = point
    return points, arrivals


def _doorway_score(sim, x: float, y: float) -> float:
    """Observable narrowness around a track from belief geometry."""
    cx, cy = int(x / 0.5), int(y / 0.5)
    h, w = sim.belief.shape
    if not (0 <= cx < w and 0 <= cy < h):
        return 0.0
    blocked = total = 0
    for yy in range(max(0, cy - 2), min(h, cy + 3)):
        for xx in range(max(0, cx - 2), min(w, cx + 3)):
            total += 1
            blocked += int(sim.belief[yy, xx]) == BLOCKED
    return blocked / max(1, total)


def trajectory_metrics(sim, action: CandidateAction, t: float) -> dict:
    """Predicted route exposure from observable tracks only."""
    cache = getattr(sim, "_v53_trajectory_cache", None)
    if cache is None:
        cache = {}
        sim._v53_trajectory_cache = cache
    key = (round(float(t), 3), action.action_id, action.cell, action.path)
    if key in cache:
        return cache[key]
    result = _trajectory_metrics_uncached(sim, action, t)
    if len(cache) > 512:
        cache.clear()
    cache[key] = result
    return result


def _trajectory_metrics_uncached(sim, action: CandidateAction, t: float) -> dict:
    points, arrivals = _route_points(sim, action)
    tracks = _live_tracks(sim, t)
    empty = {
        "min_clearance": {h: 5.0 for h in HORIZONS_S},
        "mean_clearance": {h: 5.0 for h in HORIZONS_S},
        "overlap": {h: 0.0 for h in HORIZONS_S},
        "arrival_overlap": 0.0, "arrival_min_clearance": 5.0,
        "expected_wait": 0.0, "tracks_near_route_future": 0.0,
        "uncertainty_mean": 0.0, "uncertainty_max": 0.0,
        "crossing": 0.0, "lingering": 0.0, "head_on": 0.0,
        "doorway": 0.0, "nearest_ttc": 30.0, "exposure": 0.0,
    }
    if not points or not tracks:
        return empty

    min_clearance, mean_clearance, overlap = {}, {}, {}
    for horizon in HORIZONS_S:
        clearances, overlaps = [], []
        for point in points:
            best = 5.0
            hit = False
            for track, age in tracks:
                px, py = _predicted(track, age, horizon)
                dist = math.hypot(point[0] - px, point[1] - py)
                radius = 1.30 + _uncertainty_radius(track, age, horizon)
                best = min(best, dist)
                hit = hit or dist < radius
            clearances.append(min(best, 5.0))
            overlaps.append(float(hit))
        min_clearance[horizon] = float(np.min(clearances))
        mean_clearance[horizon] = float(np.mean(clearances))
        overlap[horizon] = float(np.mean(overlaps))

    arrival_clearances, arrival_overlaps = [], []
    for point, arrival in zip(points, arrivals):
        best, hit = 5.0, False
        for track, age in tracks:
            px, py = _predicted(track, age, arrival)
            dist = math.hypot(point[0] - px, point[1] - py)
            radius = 1.30 + _uncertainty_radius(track, age, arrival)
            best = min(best, dist)
            hit = hit or dist < radius
        arrival_clearances.append(min(best, 5.0))
        arrival_overlaps.append(float(hit))
    arrival_arr = np.asarray(arrival_clearances, dtype=float)
    expected_wait = float(np.mean(
        np.exp(-np.maximum(arrival_arr - 0.55, 0.0) / 0.45)))

    ex, ey = sim.estimated_pos
    if action.cell is not None:
        tx, ty = cell_center(action.cell)
        route_dx, route_dy = tx - ex, ty - ey
    else:
        route_dx, route_dy = 1.0, 0.0
    route_norm = max(1e-6, math.hypot(route_dx, route_dy))
    route_dx, route_dy = route_dx / route_norm, route_dy / route_norm

    crossing = lingering = head_on = doorway = 0.0
    nearest_ttc = 30.0
    tracks_near = 0
    uncertainties = []
    for track, age in tracks:
        uncertainties.append(_uncertainty_radius(track, age, 30.0))
        px, py = _predicted(track, age, 0.0)
        route_dist = min(math.hypot(px - x, py - y) for x, y in points)
        future_dist = min(
            math.hypot(_predicted(track, age, h)[0] - x,
                       _predicted(track, age, h)[1] - y)
            for h in HORIZONS_S for x, y in points)
        if future_dist < 2.0:
            tracks_near += 1
        proximity = math.exp(-max(route_dist - 0.8, 0.0) / 1.2)
        speed = math.hypot(track.vx, track.vy)
        if speed > 1e-6:
            vx, vy = track.vx / speed, track.vy / speed
            along = vx * route_dx + vy * route_dy
            crossing = max(crossing, proximity * abs(vx * route_dy - vy * route_dx)
                           * min(speed, 1.4))
            # Head-on: person moving opposite route direction, ahead of robot.
            ahead = ((px - ex) * route_dx + (py - ey) * route_dy) > 0
            if ahead:
                head_on = max(head_on, proximity * max(0.0, -along)
                              * min(speed, 1.4))
            # Closing-speed TTC proxy to estimated robot position.
            rx, ry = px - ex, py - ey
            dist = max(1e-6, math.hypot(rx, ry))
            closing = -(rx * track.vx + ry * track.vy) / dist
            if closing > 0.05:
                nearest_ttc = min(nearest_ttc, dist / closing)
        lingering = max(lingering, proximity * max(0.0, 1.0 - speed / 0.35))
        doorway = max(
            doorway,
            proximity * max(0.0, 1.0 - speed / 0.45)
            * _doorway_score(sim, px, py))

    exposure = float(
        2.4 * overlap[15.0] + 1.7 * overlap[30.0] + 1.0 * overlap[60.0]
        + 2.0 * float(np.mean(arrival_overlaps))
        + 1.4 * expected_wait
        + 0.45 * crossing + 0.65 * lingering + 0.75 * head_on
        + 0.85 * doorway + 0.12 * tracks_near)
    return {
        "min_clearance": min_clearance, "mean_clearance": mean_clearance,
        "overlap": overlap,
        "arrival_overlap": float(np.mean(arrival_overlaps)),
        "arrival_min_clearance": float(np.min(arrival_arr)),
        "expected_wait": expected_wait,
        "tracks_near_route_future": float(tracks_near),
        "uncertainty_mean": float(np.mean(uncertainties)),
        "uncertainty_max": float(np.max(uncertainties)),
        "crossing": float(crossing), "lingering": float(lingering),
        "head_on": float(head_on), "doorway": float(doorway),
        "nearest_ttc": float(min(nearest_ttc, 30.0)),
        "exposure": exposure,
    }


def _is_high_value(action: CandidateAction) -> bool:
    return (action.action_type in ("INSPECT", "REVISIT")
            and action.priority >= 1.15)


def candidate_actions_v53(sim, t: float, max_total: int = 8,
                          prune_threshold: float = 1.15):
    """V5.1 candidates, trajectory-pruned and capped at eight.

    Returns (actions, pruned_count).  Pruning never removes the current
    target, a high-value checkpoint, PULL_ASIDE, or every movement
    option.  Non-movement tactical actions are retained subject to cap.
    """
    base = candidate_actions_v51(sim, t, max_total=10)
    scored = [(a, trajectory_metrics(sim, a, t)) for a in base]
    movement = [(a, m) for a, m in scored if a.target is not None]
    non_movement = [(a, m) for a, m in scored if a.target is None]

    def value(item):
        action, metrics = item
        return (10.0 * action.priority
                + 0.35 * action.estimated_info_gain_m2
                - 0.035 * action.estimated_distance_m
                - 2.2 * metrics["exposure"]
                + (1.0 if action.action_type in ("REROUTE", "PULL_ASIDE") else 0.0))

    kept_movement = []
    pruned = 0
    for action, metrics in movement:
        current = sim.target is not None and action.cell == sim.target.cell
        protected = (current or _is_high_value(action)
                     or action.action_type == "PULL_ASIDE")
        if metrics["exposure"] > prune_threshold and not protected:
            pruned += 1
            continue
        kept_movement.append((action, metrics))
    # Never prune into tactical starvation.
    if len(kept_movement) < 2 and movement:
        ranked = sorted(movement, key=value, reverse=True)
        for item in ranked:
            if item not in kept_movement:
                kept_movement.append(item)
                pruned = max(0, pruned - 1)
            if len(kept_movement) >= 2:
                break
    kept_movement.sort(key=value, reverse=True)
    # Reserve slots for DEFER/YIELD/WAIT/ESCALATE/STOP when present.
    movement_cap = max(2, max_total - min(4, len(non_movement)))
    if len(kept_movement) > movement_cap:
        pruned += len(kept_movement) - movement_cap
        kept_movement = kept_movement[:movement_cap]
    actions = [a for a, _ in kept_movement]
    # Preserve V5.1 non-movement order, bounded by the cap.
    for action, _ in non_movement:
        if len(actions) >= max_total:
            break
        actions.append(action)
    return actions[:max_total], pruned


def encode_action_v53(sim, action: CandidateAction, context: dict | None = None,
                      pruned_count: int = 0):
    ctx = dict(context or observable_context(sim, sim.current_time_s))
    base = encode_action_v51(sim, action, ctx)
    metrics = trajectory_metrics(sim, action, sim.current_time_s)
    extra = np.asarray([
        metrics["min_clearance"][15.0], metrics["mean_clearance"][15.0],
        metrics["overlap"][15.0],
        metrics["min_clearance"][30.0], metrics["mean_clearance"][30.0],
        metrics["overlap"][30.0],
        metrics["min_clearance"][60.0], metrics["mean_clearance"][60.0],
        metrics["overlap"][60.0], metrics["arrival_overlap"],
        metrics["arrival_min_clearance"], metrics["expected_wait"],
        metrics["tracks_near_route_future"], metrics["uncertainty_mean"],
        metrics["uncertainty_max"], metrics["crossing"],
        metrics["lingering"], metrics["head_on"], metrics["doorway"],
        metrics["nearest_ttc"], metrics["exposure"],
        float(pruned_count),
        float(sim.target is not None and action.cell == sim.target.cell),
        float(_is_high_value(action)),
    ], dtype=np.float32)
    return np.concatenate([base, extra]).astype(np.float32)


class LearnedControllerV53(LearnedControllerV51):
    policy_label = "learned_v53"

    def __init__(self, checkpoint_path: str, decision_interval_s: float = 45.0,
                 dwell_s: float = 45.0, hysteresis: float = 0.55,
                 wait_penalty: float = 0.75, fallback_z: float = 50.0,
                 prune_threshold: float = 1.15,
                 exposure_penalty: float = 0.45,
                 uncertainty_threshold: float = 2.25,
                 shadow_v51_checkpoint: str | None = None):
        # Load through V5.1 constructor for the primary model, then expand
        # to the ensemble stored in the V5.3 payload when present.
        super().__init__(
            checkpoint_path, decision_interval_s=decision_interval_s,
            dwell_s=dwell_s, hysteresis=hysteresis,
            wait_penalty=wait_penalty, fallback_z=fallback_z)
        payload_cfg = self.payload.get("controller", {}) if isinstance(self.payload, dict) else {}
        self.wait_penalty = float(payload_cfg.get("wait_penalty", wait_penalty))
        self.prune_threshold = float(payload_cfg.get("prune_threshold", prune_threshold))
        self.exposure_penalty = float(payload_cfg.get("exposure_penalty", exposure_penalty))
        self.uncertainty_threshold = float(payload_cfg.get(
            "uncertainty_threshold", uncertainty_threshold))
        self.fallback_z = float(payload_cfg.get("fallback_z", fallback_z))
        self.mode = "learned_v53"
        self.models = [self.model]
        states = self.payload.get("ensemble_states") if isinstance(self.payload, dict) else None
        if states:
            import torch
            from .model import AutonomyValueModel
            self.models = []
            for state in states:
                model = AutonomyValueModel(self.payload["input_dim"],
                                           *self.payload["hidden"])
                model.load_state_dict(state)
                model.eval()
                self.models.append(model)
            self.model = self.models[0]
        self.shadow = None
        self.shadow_agree = 0
        self.shadow_total = 0
        if shadow_v51_checkpoint:
            self.shadow = LearnedControllerV51(shadow_v51_checkpoint)

    def _physical_policy(self):
        # Exactly the V5.1 champion physical policy.
        return super()._physical_policy()

    def _fallback_target(self, sim, t: float, reason: str,
                         uncertainty: bool = False):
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
        # Risk-aware fallback with trajectory exposure, not max-info.
        def score(target):
            from .v51 import _target_action
            probe = _target_action("REROUTE", target, sim.config.robot_speed_mps)
            exposure = trajectory_metrics(sim, probe, t)["exposure"]
            return (target.score + 6.0 * target.priority
                    - 0.08 * target.route_distance_m - 5.0 * exposure)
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
        actions, pruned = candidate_actions_v53(
            sim, t, prune_threshold=self.prune_threshold)
        feasible, rejected = filter_actions_v51(sim, actions, t)
        ctx = observable_context(sim, t, self)
        feasible = mask_wait_stop(feasible, ctx, self.consecutive_waits)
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
            model_features = features
            if self.payload.get("version") != "v5.3":
                # Controller-only ablation with the V5.1 champion checkpoint.
                model_features = features[:, :85].copy()
            z = (model_features - self.mean) / self.std
            if not np.all(np.isfinite(z)):
                raise ValueError("non-finite feature vector")
            # Sparse count/path features (unknown-path fraction and
            # checkpoint deferrals for target) have near-zero training
            # variance and routinely produce max|z|>50 without indicating
            # a genuinely unusable state; z is clipped before inference.
            # OOD detection therefore excludes those two indices and
            # relies on the remaining features plus extreme share.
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
            if action.target is not None:
                adjusted[i] -= self.exposure_penalty * exposures[i]
        latency = (time.perf_counter() - start) * 1000
        self.latencies_ms.append(latency)
        order = np.argsort(-adjusted)
        top = int(order[0])
        margin = float(adjusted[top] - adjusted[int(order[1])]) if len(order) > 1 else 99.0
        # Uncertainty fallback only when disagreement is high and the
        # decision is close; otherwise ensemble mean is allowed to act.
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
