"""Simulation V5.2 congestion-aware wait reduction.

V5.2 preserves the V5.1 candidate safety filter and V4 physical safety
layer exactly (speed, yield distance, desired human distance, TTC and
collision definitions are not loosened).  It attacks wait earlier in the
decision stack:

* congestion-diverse movement candidates, including multiple reroutes;
* explicit observable route-congestion features;
* stricter anti-wait masking when a feasible movement action exists;
* earlier reroute/defer timing and shorter target commitment in congestion;
* a validation-selected congestion prior on top of learned utility.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from ..exploration import POLICIES, Target, cell_center
from .learned_policy import execute_action
from .observations import (FEATURE_NAMES, CandidateAction, candidate_actions,
                           encode_action, observable_context)
from .v51 import (HybridControllerV51, LearnedControllerV51, _target_action,
                  candidate_actions_v51, encode_action_v51,
                  filter_actions_v51, mask_wait_stop)

V52_REWARD_WEIGHTS = {
    "inspection": 14.0,
    "information_m2": 0.025,
    "time_min": 0.45,
    "distance_m": 0.010,
    "wait_min": 2.20,
    "intervention": 5.0,
    "near_miss": 5.0,
    "deferral": 0.15,
    "safety_stop": 2.5,
    "collision": 175.0,
}

CONGESTION_FEATURE_NAMES = [
    "route_min_clearance_m", "route_mean_clearance_m",
    "route_frac_clearance_lt_1m", "route_frac_clearance_lt_1p5m",
    "route_frac_clearance_lt_2m", "route_expected_wait_proxy",
    "target_clearance_m", "tracks_near_route", "route_congestion_score",
    "current_wait_episode_s", "wait_rate_min_per_min",
    "pull_asides_per_hour", "deferrals_per_hour", "safety_stops_per_hour",
    "candidate_direction_sin", "candidate_direction_cos",
    "is_reroute_candidate", "is_low_congestion_candidate",
]
FEATURE_NAMES_V52 = FEATURE_NAMES + CONGESTION_FEATURE_NAMES
FEATURE_SCHEMA_VERSION_V52 = "v5.2-features-1"


def congestion_metrics(sim, action: CandidateAction, t: float) -> dict:
    """Observable route congestion from belief path and human tracks only."""
    if not action.path:
        return {
            "min_clearance": 5.0, "mean_clearance": 5.0,
            "frac_lt_1": 0.0, "frac_lt_1p5": 0.0, "frac_lt_2": 0.0,
            "expected_wait": 0.0, "target_clearance": 5.0,
            "tracks_near_route": 0.0, "score": 0.0,
        }
    # Sample roughly every metre; arrival horizon is capped exactly as in
    # the existing path-clearance calculation.
    cells = list(action.path[::2])
    if action.path[-1] not in cells:
        cells.append(action.path[-1])
    clearances = []
    travelled = 0.0
    previous = (sim.x, sim.y)
    speed = max(0.15, sim.config.robot_speed_mps * sim.policy.speed_factor)
    for cell in cells:
        point = cell_center(cell)
        travelled += math.hypot(point[0] - previous[0], point[1] - previous[1])
        clearance = sim._predicted_track_clearance(
            *point, t, horizon_s=min(6.0, travelled / speed))
        clearances.append(min(clearance, 5.0) if math.isfinite(clearance) else 5.0)
        previous = point
    arr = np.asarray(clearances, dtype=float)
    # Smooth expected-wait proxy: routes passing inside the desired human
    # envelope are much more likely to trigger physical yielding.
    expected_wait = float(np.mean(np.exp(-np.maximum(arr - 0.55, 0.0) / 0.45)))
    tracks_near = 0
    for track in sim.tracks.values():
        age = max(0.0, t - track.last_seen_s)
        if age > 12:
            continue
        px, py = track.x + track.vx * age, track.y + track.vy * age
        if min(math.hypot(px - cell_center(c)[0], py - cell_center(c)[1])
               for c in cells) < 2.0:
            tracks_near += 1
    score = float(
        2.2 * np.mean(arr < 1.0) + 1.2 * np.mean(arr < 1.5)
        + 0.55 * np.mean(arr < 2.0) + 1.5 * expected_wait
        + 0.18 * tracks_near)
    return {
        "min_clearance": float(np.min(arr)),
        "mean_clearance": float(np.mean(arr)),
        "frac_lt_1": float(np.mean(arr < 1.0)),
        "frac_lt_1p5": float(np.mean(arr < 1.5)),
        "frac_lt_2": float(np.mean(arr < 2.0)),
        "expected_wait": expected_wait,
        "target_clearance": float(arr[-1]),
        "tracks_near_route": float(tracks_near),
        "score": score,
    }


def _direction(sim, cell) -> tuple[float, float, int]:
    if cell is None:
        return 0.0, 0.0, -1
    x, y = cell_center(cell)
    dx, dy = x - sim.estimated_pos[0], y - sim.estimated_pos[1]
    norm = max(1e-6, math.hypot(dx, dy))
    quadrant = int(dx >= 0) + 2 * int(dy >= 0)
    return dy / norm, dx / norm, quadrant


def candidate_actions_v52(sim, t: float, max_total: int = 12) -> list[CandidateAction]:
    """Congestion-diverse matched candidate set for labels and closed loop."""
    speed = sim.config.robot_speed_mps
    actions: list[CandidateAction] = []
    seen: set[tuple[str, str, tuple[int, int] | None]] = set()

    def add(action: CandidateAction | None) -> bool:
        if action is None:
            return False
        key = (action.action_type, action.target_id, action.cell)
        if key in seen:
            return False
        seen.add(key)
        actions.append(action)
        return True

    base = candidate_actions(sim, t, max_target_actions=6)
    for action in base:
        if action.target is not None and len(actions) < 4:
            add(action)

    conflict, _, conflict_ttc = sim._human_conflict(t)
    congestion_relevant = (
        conflict_ttc < 7.0 or sim.wait_started is not None
        or sim.forced_wait_until > t
        or sim.metrics.get("yield_wait_min", 0) > 2.0)
    # Always expose low-congestion alternatives, not only after a wait has
    # already started.  Avoid-human planning is observable-track based.
    try:
        avoid_targets = sim._candidate_targets(t, avoid_humans=True, broad=True)
    except Exception:
        avoid_targets = []
    try:
        normal_targets = sim._candidate_targets(t, broad=True)
    except Exception:
        normal_targets = []

    def ranked(targets):
        scored = []
        for target in targets:
            probe = _target_action("REROUTE", target, speed)
            congestion = congestion_metrics(sim, probe, t)["score"]
            value = (target.score + 8.0 * target.priority
                     + 0.25 * target.info_gain_m2
                     - 0.18 * target.route_distance_m
                     - 7.0 * congestion)
            scored.append((value, congestion, target))
        return sorted(scored, key=lambda x: x[0], reverse=True)

    current_cell = sim.target.cell if sim.target is not None else None
    quadrants = {_direction(sim, a.cell)[2] for a in actions if a.cell}
    reroutes_added = 0
    for _, congestion, target in ranked(avoid_targets):
        if reroutes_added >= 3 or len(actions) >= 8:
            break
        quadrant = _direction(sim, target.cell)[2]
        # Prefer a new direction/kind, but do not starve the set if the
        # site only offers one useful escape direction.
        if reroutes_added and quadrant in quadrants and congestion > 0.35:
            continue
        kind = "REROUTE" if congestion_relevant or target.cell != current_cell else (
            "INSPECT" if target.kind == "checkpoint" else "EXPLORE")
        if add(_target_action(
                kind, target, speed,
                f"avoid52:{target.checkpoint_id or target.cell}")):
            reroutes_added += 1
            quadrants.add(quadrant)
    # One or two low-congestion normal targets in other directions.
    for _, congestion, target in ranked(normal_targets):
        if len(actions) >= 9:
            break
        if congestion > 0.65:
            continue
        kind = "INSPECT" if target.kind == "checkpoint" else "EXPLORE"
        add(_target_action(kind, target, speed,
                           target.checkpoint_id or f"{target.cell[0]},{target.cell[1]}"))

    if conflict is not None and (conflict_ttc < 4.0 or sim.wait_started is not None):
        try:
            pull = sim._pull_aside_target(conflict, t)
        except Exception:
            pull = None
        if pull is not None:
            add(_target_action("PULL_ASIDE", pull, speed))

    deferred = [cid for cid in sim.deferred_until if cid not in sim.inspected]
    if deferred:
        cid = min(deferred, key=lambda x: sim.deferred_until[x])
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

    # Defer the currently blocked checkpoint first; otherwise a discovered
    # uninspected checkpoint.  This makes deferral a real congestion escape.
    defer_id = None
    if sim.target is not None and sim.target.checkpoint_id:
        defer_id = sim.target.checkpoint_id
    elif sim.discovered - sim.inspected:
        defer_id = sorted(sim.discovered - sim.inspected)[0]
    if defer_id:
        add(CandidateAction("DEFER", defer_id, None, (), 5.0, 0, 0, 0.1,
                            sim.priority.get(defer_id, 1.0)))
    add(CandidateAction("YIELD", "15s", None, (), 15.0, 0, 0, 0.03))
    add(CandidateAction("WAIT", "30s", None, (), 30.0, 0, 0, 0.05))
    for action in base:
        if action.action_type in ("ESCALATE", "STOP"):
            add(action)
    return actions[:max_total]


def encode_action_v52(sim, action: CandidateAction, context: dict | None = None):
    ctx = dict(context or observable_context(sim, sim.current_time_s))
    base = encode_action_v51(sim, action, ctx)
    t = sim.current_time_s
    congestion = congestion_metrics(sim, action, t)
    elapsed_h = max(1.0 / 60.0, t / 3600.0)
    wait_episode = (t - sim.wait_started) if sim.wait_started is not None else 0.0
    sin_dir, cos_dir, _ = _direction(sim, action.cell)
    extra = np.asarray([
        congestion["min_clearance"], congestion["mean_clearance"],
        congestion["frac_lt_1"], congestion["frac_lt_1p5"],
        congestion["frac_lt_2"], congestion["expected_wait"],
        congestion["target_clearance"], congestion["tracks_near_route"],
        congestion["score"], min(wait_episode, 300.0),
        sim.metrics.get("yield_wait_min", 0) / max(1.0, t / 60.0),
        sim.metrics.get("pull_aside_events", 0) / elapsed_h,
        sim.metrics.get("checkpoint_deferrals", 0) / elapsed_h,
        sim.metrics.get("safety_stops", 0) / elapsed_h,
        sin_dir, cos_dir,
        float(action.action_type == "REROUTE"),
        float(action.target is not None and congestion["score"] < 0.35),
    ], dtype=np.float32)
    return np.concatenate([base, extra]).astype(np.float32)


def mask_wait_stop_v52(actions: list[CandidateAction], context: dict,
                       consecutive_waits: int = 0,
                       wait_episode_s: float = 0.0) -> list[CandidateAction]:
    movement = [a for a in actions if a.target is not None]
    if not movement:
        return actions
    ttc = context["conflict_ttc"]
    out = []
    for action in actions:
        if action.action_type == "STOP" and (ttc >= 0.75 or consecutive_waits >= 1):
            continue
        if action.action_type == "WAIT" and (
                ttc >= 1.5 or consecutive_waits >= 1 or wait_episode_s >= 20):
            continue
        if action.action_type == "YIELD" and (
                ttc >= 2.5 or consecutive_waits >= 1 or wait_episode_s >= 30):
            continue
        out.append(action)
    return out or movement


class HybridControllerV52(HybridControllerV51):
    policy_label = "hybrid_v52"

    def __init__(self, dwell_s: float = 60.0, cooldown_s: float = 25.0,
                 hysteresis: float = 0.28):
        super().__init__(dwell_s=dwell_s, cooldown_s=cooldown_s,
                         hysteresis=hysteresis)

    def _policy_for(self, mode: str):
        policy = super()._policy_for(mode)
        # Earlier tactical escape only; physical safety parameters inherited.
        return replace(
            policy,
            wait_before_reroute_s=min(policy.wait_before_reroute_s, 18.0),
            wait_before_defer_s=min(policy.wait_before_defer_s, 60.0))


class LearnedControllerV52(LearnedControllerV51):
    policy_label = "learned_v52"

    def __init__(self, checkpoint_path: str, decision_interval_s: float = 20.0,
                 dwell_s: float = 20.0, hysteresis: float = 0.30,
                 wait_penalty: float = 1.25, fallback_z: float = 50.0,
                 congestion_penalty: float = 1.5, reroute_bonus: float = 0.75):
        super().__init__(
            checkpoint_path, decision_interval_s=decision_interval_s,
            dwell_s=dwell_s, hysteresis=hysteresis,
            wait_penalty=wait_penalty, fallback_z=fallback_z)
        payload_cfg = self.payload.get("controller", {}) if isinstance(self.payload, dict) else {}
        self.congestion_penalty = float(payload_cfg.get(
            "congestion_penalty", congestion_penalty))
        self.reroute_bonus = float(payload_cfg.get("reroute_bonus", reroute_bonus))
        self.wait_penalty = float(payload_cfg.get("wait_penalty", wait_penalty))
        self.hysteresis = float(payload_cfg.get("hysteresis", hysteresis))
        self.commitment_s = float(payload_cfg.get("commitment_s", 35.0))
        self.conflict_commitment_s = float(payload_cfg.get(
            "conflict_commitment_s", 12.0))
        self.distance_penalty = float(payload_cfg.get("distance_penalty", 0.0))
        self.switch_penalty = float(payload_cfg.get("switch_penalty", 0.0))
        self.expected_wait_penalty = float(payload_cfg.get(
            "expected_wait_penalty", 0.75))
        self.defer_bonus = float(payload_cfg.get("defer_bonus", 0.75))
        self.candidate_gate = str(payload_cfg.get("candidate_gate", "always"))
        self.gate_ttc_s = float(payload_cfg.get("gate_ttc_s", 4.0))
        self.mode = "learned_v52"

    def _physical_policy(self):
        safety = POLICIES["risk_adaptive"]
        # Identical speed/clearance/desired-distance/inflation to V5.1.
        # Only reroute/defer timing is earlier.
        return replace(
            safety, name="learned_mlp", speed_factor=0.94,
            yield_distance_m=1.55, desired_human_distance_m=1.30,
            wait_before_reroute_s=10.0, wait_before_defer_s=40.0,
            dynamic_inflation_cells=2)

    def choose_target(self, sim, t: float):
        sim.policy = self._physical_policy()
        waiting = sim.wait_started is not None or sim.forced_wait_until > t
        conflict, _, conflict_ttc = sim._human_conflict(t)
        if sim.target is None and sim.forced_wait_until > t:
            return None
        elapsed = t - self.last_decision_s
        if sim.target is not None and not waiting and conflict_ttc >= 4.0 and elapsed < self.commitment_s:
            return sim.target
        if sim.target is not None and elapsed < self.conflict_commitment_s:
            return sim.target
        congestion_active = (
            waiting or conflict_ttc < self.gate_ttc_s
            or sim.metrics.get("safety_stops", 0) > 0
            and sim.wait_started is not None)
        gated = self.candidate_gate == "congestion" and not congestion_active
        actions = (candidate_actions_v51(sim, t) if gated
                   else candidate_actions_v52(sim, t))
        feasible, rejected = filter_actions_v51(sim, actions, t)
        ctx = observable_context(sim, t, self)
        wait_episode = (t - sim.wait_started) if sim.wait_started is not None else 0.0
        feasible = (mask_wait_stop(feasible, ctx, self.consecutive_waits)
                    if gated else mask_wait_stop_v52(
                        feasible, ctx, self.consecutive_waits, wait_episode))
        if not feasible:
            feasible = [a for a in actions if a.action_type in ("YIELD", "WAIT")]
        features = np.stack([encode_action_v52(sim, a, ctx) for a in feasible])
        congestion = [congestion_metrics(sim, a, t) for a in feasible]
        start = time.perf_counter()
        try:
            import torch
            model_features = features
            if self.payload.get("version") != "v5.2":
                # Allows controller-only ablation with the V5.1 checkpoint.
                model_features = features[:, :85].copy()
                model_features[:, [35, 36, *range(66, 76), 79]] = (
                    features[:, [35, 36, *range(66, 76), 79]])
            z = (model_features - self.mean) / self.std
            if not np.all(np.isfinite(z)):
                raise ValueError("non-finite feature vector")
            max_abs_z = float(np.max(np.abs(z))) if z.size else 0.0
            extreme_share = float(np.mean(np.abs(z) > 6.0)) if z.size else 0.0
            if max_abs_z > self.fallback_z or extreme_share > 0.25:
                raise ValueError(
                    f"out-of-distribution feature vector max|z|={max_abs_z:.2f} "
                    f"extreme_share={extreme_share:.2f}")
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
            candidates = sim._candidate_targets(t, avoid_humans=True, broad=True)
            if not candidates:
                candidates = sim._candidate_targets(t, broad=True)
            if not candidates:
                return None
            def fallback_score(target):
                probe = _target_action("REROUTE", target, sim.config.robot_speed_mps)
                return (target.score + 8 * target.priority
                        - 0.18 * target.route_distance_m
                        - 8.0 * congestion_metrics(sim, probe, t)["score"])
            return max(candidates, key=fallback_score)

        adjusted = predictions.copy()
        for i, action in enumerate(feasible):
            if action.action_type in ("WAIT", "YIELD", "STOP"):
                adjusted[i] -= self.wait_penalty
            if action.action_type == "ESCALATE":
                adjusted[i] -= 1.0
            if action.target is not None and not gated:
                adjusted[i] -= self.congestion_penalty * congestion[i]["score"]
                adjusted[i] -= self.expected_wait_penalty * congestion[i]["expected_wait"]
            if action.action_type in ("REROUTE", "PULL_ASIDE") and (
                    waiting or conflict_ttc < 4.0):
                adjusted[i] += self.reroute_bonus
            if action.action_type == "DEFER" and wait_episode >= 25.0:
                adjusted[i] += self.defer_bonus
            if action.action_type == "REVISIT" and congestion[i]["score"] < 0.35:
                adjusted[i] += 0.25
            adjusted[i] -= self.distance_penalty * action.estimated_distance_m
            if (sim.target is not None and action.cell is not None
                    and action.cell != sim.target.cell):
                adjusted[i] -= self.switch_penalty
        latency = (time.perf_counter() - start) * 1000
        self.latencies_ms.append(latency)
        order = np.argsort(-adjusted)
        chosen = feasible[int(order[0])]
        # Shorter commitment in congestion: hysteresis only outside conflict.
        if sim.target is not None and not waiting and conflict_ttc >= 4.0:
            current = next((i for i, a in enumerate(feasible)
                            if a.cell == sim.target.cell), None)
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
                            "congestion_score": float(c["score"]),
                            "feasible": a.feasible, "reason": a.reason}
                           for a, p, q, c in zip(
                               feasible, predictions, adjusted, congestion)],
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
