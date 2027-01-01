"""Observable-state candidate actions and feature encoding.

Inference features are built only from belief, confidence, estimated pose,
pose-uncertainty proxy, human tracks, discovered task state, mission clock,
config, candidate route summaries, and controller history.  Hidden layout
geometry, undiscovered checkpoints, true humans, latent future events, true
pose error, and reachable-area denominators are never read here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..exploration import BLOCKED, FREE, UNKNOWN, Target, cell_center
from ..layouts import HEIGHT, WIDTH

ACTION_TYPES = ("EXPLORE", "INSPECT", "WAIT", "YIELD", "PULL_ASIDE",
                "REROUTE", "DEFER", "REVISIT", "ESCALATE", "STOP")
FEATURE_SCHEMA_VERSION = "v5-features-1"


@dataclass
class CandidateAction:
    action_type: str
    target_id: str
    cell: tuple[int, int] | None = None
    path: tuple[tuple[int, int], ...] = ()
    estimated_duration_s: float = 0.0
    estimated_distance_m: float = 0.0
    estimated_info_gain_m2: float = 0.0
    estimated_risk: float = 0.0
    priority: float = 0.0
    feasible: bool = True
    reason: str = ""
    target: Target | None = field(default=None, repr=False)

    @property
    def action_id(self) -> str:
        return f"{self.action_type}:{self.target_id}"


def _action_from_target(target: Target, speed: float) -> CandidateAction:
    kind = {"frontier": "EXPLORE", "checkpoint": "INSPECT",
            "revisit": "REVISIT", "pull_aside": "PULL_ASIDE"}.get(
                target.kind, "REROUTE")
    duration = target.route_distance_m / max(0.1, speed)
    if kind == "INSPECT":
        duration += 140.0
    return CandidateAction(
        kind, target.checkpoint_id or f"{target.cell[0]},{target.cell[1]}",
        target.cell, tuple(target.path), duration,
        target.route_distance_m, target.info_gain_m2, target.route_risk,
        target.priority, True, "", target)


def candidate_actions(sim, t: float, max_target_actions: int = 6) -> list[CandidateAction]:
    targets = sim._candidate_targets(t, broad=True)
    speed = sim.config.robot_speed_mps
    selected: list[Target] = []
    def add(target):
        if target is not None and all(
                (target.kind, target.cell, target.checkpoint_id) !=
                (x.kind, x.cell, x.checkpoint_id) for x in selected):
            selected.append(target)
    checkpoints = [x for x in targets if x.kind == "checkpoint"]
    frontiers = [x for x in targets if x.kind == "frontier"]
    if checkpoints:
        add(max(checkpoints, key=lambda x: x.priority * 20 - x.route_distance_m))
        add(min(checkpoints, key=lambda x: x.route_distance_m))
    if frontiers:
        add(min(frontiers, key=lambda x: x.route_distance_m))
        add(max(frontiers, key=lambda x: x.info_gain_m2 - 0.2 * x.route_distance_m))
        add(max(frontiers, key=lambda x: x.info_gain_m2 / (1 + x.route_distance_m)))
        add(min(frontiers, key=lambda x: x.route_risk + 0.03 * x.route_distance_m))
    for target in sorted(targets, key=lambda x: x.score, reverse=True):
        if len(selected) >= max_target_actions:
            break
        add(target)
    actions = [_action_from_target(x, speed) for x in selected[:max_target_actions]]
    actions.append(CandidateAction("WAIT", "30s", None, (), 30.0, 0, 0, 0.05))
    uninspected = sorted(sim.discovered - sim.inspected)
    if uninspected:
        cid = uninspected[0]
        actions.append(CandidateAction("DEFER", cid, None, (), 5.0, 0, 0, 0.1,
                                       sim.priority.get(cid, 1.0)))
    if sim.metrics.get("interventions", 0) > 0 or t - sim.last_progress_s > 180:
        actions.append(CandidateAction("ESCALATE", "operator", None, (), 60.0,
                                       0, 0, 0.2))
    actions.append(CandidateAction("STOP", "safe-stop", None, (), 60.0, 0, 0, 0.0))
    return actions


def observable_context(sim, t: float, controller=None) -> dict:
    belief = sim.belief
    known = belief != UNKNOWN
    ex, ey = sim.estimated_pos
    tracks = []
    for track in sim.tracks.values():
        age = max(0.0, t - track.last_seen_s)
        if age <= 12:
            px, py = track.x + track.vx * age, track.y + track.vy * age
            tracks.append((math.hypot(px-ex, py-ey), track, age, px, py))
    tracks.sort(key=lambda x: x[0])
    conflict, conflict_distance, conflict_ttc = sim._human_conflict(t)
    return {
        "t": t, "known_fraction": float(np.mean(known)),
        "free_fraction": float(np.mean(belief == FREE)),
        "blocked_fraction": float(np.mean(belief == BLOCKED)),
        "unknown_fraction": float(np.mean(belief == UNKNOWN)),
        "mean_confidence": float(np.mean(sim.confidence[known])) if np.any(known) else 0.0,
        "estimated_x": ex, "estimated_y": ey,
        "pose_uncertainty_m": sim.pose_uncertainty_m,
        "tracks": tracks, "conflict_distance": conflict_distance,
        "conflict_ttc": conflict_ttc,
        "previous_action": getattr(controller, "previous_action", "NONE"),
        "time_since_decision": t - getattr(controller, "last_decision_s", t),
        "mode": getattr(controller, "mode", sim.policy.name),
        "switches": sim.metrics.get("strategy_switches", 0),
    }


def _path_features(sim, action: CandidateAction) -> list[float]:
    if not action.path:
        return [0.0] * 8
    cells = action.path
    unknown = blocked = low_conf = visited = 0
    conf_sum = 0.0
    for x, y in cells:
        state = int(sim.belief[y, x]); conf = float(sim.confidence[y, x])
        unknown += state == UNKNOWN; blocked += state == BLOCKED
        low_conf += conf < 0.5; visited += int(sim.visit_count[y, x]) > 1
        conf_sum += conf
    n = max(1, len(cells))
    clearance = sim._path_track_clearance(list(cells), sim.current_time_s)
    return [unknown/n, blocked/n, low_conf/n, visited/n, conf_sum/n,
            min(clearance, 5.0) if math.isfinite(clearance) else 5.0,
            float(cells[-1][0] / WIDTH), float(cells[-1][1] / HEIGHT)]


FEATURE_NAMES: list[str] = []
def _build_names() -> list[str]:
    names = [
        "elapsed_fraction", "remaining_fraction", "known_fraction",
        "free_fraction", "blocked_fraction", "unknown_fraction",
        "mean_confidence", "discovered_count", "inspected_count",
        "deferred_count", "discovered_uninspected", "recent_wait_min",
        "distance_m", "interventions", "escalations", "near_misses",
        "safety_stops", "pull_asides", "inspection_pauses", "replans",
        "estimated_x_norm", "estimated_y_norm", "pose_uncertainty_m",
        "sensor_radius_m", "inspection_seconds", "robot_speed_mps",
        "track_count", "nearest_track_distance", "nearest_track_speed",
        "nearest_track_uncertainty", "nearest_track_age", "conflict_distance",
        "conflict_ttc", "tracks_within_2m", "tracks_within_4m",
        "time_since_decision", "strategy_switches",
    ]
    names += [f"action_{x.lower()}" for x in ACTION_TYPES]
    names += ["action_duration_s", "action_distance_m", "action_info_gain_m2",
              "action_risk", "action_priority", "action_feasible",
              "target_dx_norm", "target_dy_norm", "target_distance_norm",
              "info_per_meter", "priority_per_meter"]
    names += [f"path_{i}" for i in range(8)]
    names += [f"prev_{x.lower()}" for x in ACTION_TYPES]
    names += ["mode_nearest", "mode_info", "mode_risk", "mode_cautious",
              "missing_track", "missing_target", "is_current_target",
              "checkpoint_deferrals_for_target", "inspection_remaining_s"]
    return names
FEATURE_NAMES = _build_names()


def encode_action(sim, action: CandidateAction, context: dict | None = None) -> np.ndarray:
    t = sim.current_time_s
    ctx = context or observable_context(sim, t)
    total_s = max(1.0, sim.config.mission_minutes * 60)
    tracks = ctx["tracks"]
    if tracks:
        dist, track, age, _, _ = tracks[0]
        track_speed = math.hypot(track.vx, track.vy)
        track_unc = track.uncertainty_m
    else:
        dist, track_speed, track_unc, age = 10.0, 0.0, 1.0, 99.0
    ex, ey = ctx["estimated_x"], ctx["estimated_y"]
    if action.cell is not None:
        tx, ty = cell_center(action.cell)
        dx, dy = (tx-ex)/42.0, (ty-ey)/28.0
        target_dist = math.hypot(tx-ex, ty-ey)
    else:
        dx = dy = 0.0; target_dist = 0.0
    values = [
        t/total_s, max(0.0, 1-t/total_s), ctx["known_fraction"],
        ctx["free_fraction"], ctx["blocked_fraction"], ctx["unknown_fraction"],
        ctx["mean_confidence"], len(sim.discovered), len(sim.inspected),
        len(sim.deferred_until), len(sim.discovered-sim.inspected),
        sim.metrics.get("yield_wait_min", 0), sim.metrics.get("distance_m", 0),
        sim.metrics.get("interventions", 0), sim.metrics.get("escalations", 0),
        sim.metrics.get("near_misses", 0), sim.metrics.get("safety_stops", 0),
        sim.metrics.get("pull_aside_events", 0),
        sim.metrics.get("inspection_pauses", 0), sim.metrics.get("replans", 0),
        ex/42.0, ey/28.0, ctx["pose_uncertainty_m"],
        sim.config.sensor_radius_m, sim.config.inspection_seconds,
        sim.config.robot_speed_mps, len(tracks), min(dist, 10.0), track_speed,
        track_unc, min(age, 99.0),
        min(ctx["conflict_distance"], 10.0) if math.isfinite(ctx["conflict_distance"]) else 10.0,
        min(ctx["conflict_ttc"], 30.0) if math.isfinite(ctx["conflict_ttc"]) else 30.0,
        sum(1 for x in tracks if x[0] < 2), sum(1 for x in tracks if x[0] < 4),
        ctx["time_since_decision"], ctx["switches"],
    ]
    values += [1.0 if action.action_type == x else 0.0 for x in ACTION_TYPES]
    values += [action.estimated_duration_s, action.estimated_distance_m,
               action.estimated_info_gain_m2, action.estimated_risk,
               action.priority, float(action.feasible), dx, dy,
               target_dist/50.0,
               action.estimated_info_gain_m2/(1+action.estimated_distance_m),
               action.priority/(1+action.estimated_distance_m)]
    values += _path_features(sim, action)
    values += [1.0 if ctx["previous_action"] == x else 0.0 for x in ACTION_TYPES]
    mode = ctx["mode"]
    values += [float(mode == "nearest_wait"), float(mode == "info_reroute"),
               float(mode in ("risk_adaptive", "hybrid", "learned_mlp")),
               float(mode == "cautious"), float(not tracks),
               float(action.cell is None),
               float(sim.target is not None and action.cell == sim.target.cell),
               sim.deferral_counts.get(action.target_id, 0),
               sim.inspection_remaining_s.get(action.target_id, 0.0)]
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[0] != len(FEATURE_NAMES):
        raise AssertionError(f"feature length {arr.shape[0]} != {len(FEATURE_NAMES)}")
    return np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)
