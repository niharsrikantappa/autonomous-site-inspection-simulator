"""Simulation v4: unknown-environment exploration with dynamic humans.

The robot starts with no site map, GPS, predefined route, cloud connection,
or checkpoint locations.  It has general autonomy priors in the form of a
frontier-exploration policy, a safety layer, and task-management rules.  The
model separates:

* the hidden true site;
* the robot's belief map (unknown / free / blocked, with confidence);
* estimated pose and localization uncertainty;
* dynamic human tracks and near-term occupancy predictions; and
* discovered / deferred / inspected checkpoint state.

This is a belief-state deployment simulation.  It does not simulate a
production perception stack, SLAM, physics, or learned world model.
"""
from __future__ import annotations

import copy
import hashlib
import heapq
import math
import random
import statistics
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Iterable

import numpy as np

from .layouts import CELL_M, HEIGHT, WIDTH, Cell, Layout, all_layouts, get_layout

UNKNOWN = 0
FREE = 1
BLOCKED = 2
BASE_SEED = 20261230
MISSION_MINUTES = 90.0


@dataclass(frozen=True)
class ExplorationConfig:
    mission_minutes: float = MISSION_MINUTES
    sensor_radius_m: float = 4.0
    localization_drift: float = 1.0
    human_count: int = 4
    change_cells: int = 3
    inspection_seconds: float = 140.0
    robot_speed_mps: float = 0.58
    sense_interval_s: int = 4
    motion_dt_s: float = 0.5
    track_interval_s: float = 1.0


@dataclass(frozen=True)
class Policy:
    name: str
    label: str
    frontier_weight: float
    travel_weight: float
    risk_weight: float
    checkpoint_radius_m: float
    checkpoint_coverage_gate: float
    yield_distance_m: float
    desired_human_distance_m: float
    wait_before_reroute_s: float
    wait_before_defer_s: float
    speed_factor: float = 1.0
    dynamic_inflation_cells: int = 1


POLICIES: dict[str, Policy] = {
    "nearest_wait": Policy(
        name="nearest_wait",
        label="Nearest frontier + wait-first",
        frontier_weight=0.08,
        travel_weight=1.0,
        risk_weight=0.35,
        checkpoint_radius_m=13.0,
        checkpoint_coverage_gate=0.55,
        yield_distance_m=1.55,
        desired_human_distance_m=1.25,
        wait_before_reroute_s=150.0,
        wait_before_defer_s=240.0,
        speed_factor=0.96,
        dynamic_inflation_cells=2,
    ),
    "info_reroute": Policy(
        name="info_reroute",
        label="Maximum information + reroute-first",
        frontier_weight=1.0,
        travel_weight=0.10,
        risk_weight=0.05,
        checkpoint_radius_m=4.5,
        checkpoint_coverage_gate=0.88,
        yield_distance_m=0.92,
        desired_human_distance_m=0.78,
        wait_before_reroute_s=12.0,
        wait_before_defer_s=55.0,
        speed_factor=1.08,
        dynamic_inflation_cells=1,
    ),
    "risk_adaptive": Policy(
        name="risk_adaptive",
        label="Risk-aware adaptive",
        frontier_weight=0.48,
        travel_weight=0.42,
        risk_weight=1.0,
        checkpoint_radius_m=10.0,
        checkpoint_coverage_gate=0.72,
        yield_distance_m=1.42,
        desired_human_distance_m=1.20,
        wait_before_reroute_s=45.0,
        wait_before_defer_s=120.0,
        speed_factor=1.0,
        dynamic_inflation_cells=2,
    ),
}
POLICIES["hybrid"] = Policy(
    name="hybrid", label="Rule-based context-adaptive hybrid",
    frontier_weight=0.48, travel_weight=0.42, risk_weight=1.0,
    checkpoint_radius_m=10.0, checkpoint_coverage_gate=0.72,
    yield_distance_m=1.42, desired_human_distance_m=1.20,
    wait_before_reroute_s=45.0, wait_before_defer_s=120.0,
    speed_factor=1.0, dynamic_inflation_cells=2)
POLICIES["learned_mlp"] = Policy(
    name="learned_mlp", label="Learned MLP tactical policy",
    frontier_weight=0.48, travel_weight=0.42, risk_weight=1.0,
    checkpoint_radius_m=10.0, checkpoint_coverage_gate=0.72,
    yield_distance_m=1.42, desired_human_distance_m=1.20,
    wait_before_reroute_s=45.0, wait_before_defer_s=120.0,
    speed_factor=1.0, dynamic_inflation_cells=2)
POLICY_ORDER = ("nearest_wait", "info_reroute", "risk_adaptive")


@dataclass(frozen=True)
class HumanSpec:
    human_id: str
    kind: str
    waypoints: tuple[Cell, ...]
    speed_mps: float
    start_delay_s: float
    dwell_waypoints: tuple[tuple[int, float], ...] = ()
    unpredictable_times: tuple[float, ...] = ()


@dataclass(frozen=True)
class LatentScenario:
    layout_id: str
    replication: int
    seed: int
    scenario_id: str
    change_time_s: float
    change_cells: tuple[Cell, ...]
    humans: tuple[HumanSpec, ...]
    localization_increments: tuple[tuple[float, float], ...]
    checkpoint_priority: tuple[tuple[str, float], ...]


@dataclass
class HumanState:
    spec: HumanSpec
    x: float
    y: float
    waypoint_index: int = 1
    direction: int = 1
    dwell_until: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    active: bool = False
    unpredictable_index: int = 0
    pause_until: float = 0.0
    avoidance_events: int = 0
    last_avoidance_event_s: float = -999.0

    @property
    def pos(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass
class HumanTrack:
    human_id: str
    x: float
    y: float
    vx: float
    vy: float
    last_seen_s: float
    uncertainty_m: float = 0.25


@dataclass
class Target:
    kind: str  # frontier or checkpoint
    cell: Cell
    path: list[Cell]
    checkpoint_id: str | None = None
    score: float = 0.0
    route_distance_m: float = 0.0
    route_risk: float = 0.0
    created_s: float = 0.0
    info_gain_m2: float = 0.0
    priority: float = 0.0


@dataclass
class MissionResult:
    layout_id: str
    replication: int
    seed: int
    scenario_id: str
    policy: str
    config: dict
    metrics: dict
    trajectory: list[dict] = field(default_factory=list)
    frames: list[dict] = field(default_factory=list)

    def row(self) -> dict:
        return {
            "layout": self.layout_id,
            "replication": self.replication,
            "seed": self.seed,
            "scenario_id": self.scenario_id,
            "policy": self.policy,
            **self.metrics,
        }


def cell_center(cell: Cell) -> tuple[float, float]:
    return ((cell[0] + 0.5) * CELL_M, (cell[1] + 0.5) * CELL_M)


def cell_of_xy(x: float, y: float) -> Cell:
    return (max(0, min(WIDTH - 1, int(x / CELL_M))),
            max(0, min(HEIGHT - 1, int(y / CELL_M))))



def segment_min_distance(p0: tuple[float, float], p1: tuple[float, float],
                         q0: tuple[float, float],
                         q1: tuple[float, float]) -> tuple[float, float]:
    """Minimum distance and time fraction for two swept point segments.

    Both agents are interpolated over the same time interval.  This catches
    crossings between integration endpoints, unlike endpoint-only checks.
    """
    rx, ry = p0[0] - q0[0], p0[1] - q0[1]
    vx = (p1[0] - p0[0]) - (q1[0] - q0[0])
    vy = (p1[1] - p0[1]) - (q1[1] - q0[1])
    denom = vx * vx + vy * vy
    fraction = 0.0 if denom <= 1e-12 else max(
        0.0, min(1.0, -(rx * vx + ry * vy) / denom))
    return math.hypot(rx + vx * fraction, ry + vy * fraction), fraction


def _seed_for(layout_id: str, replication: int) -> int:
    digest = hashlib.sha256(
        f"v4:{BASE_SEED}:{layout_id}:{replication}".encode()).hexdigest()
    return int(digest[:12], 16)


def _hash_uniform(seed: int, *parts: object) -> float:
    text = ":".join([str(seed), *(str(p) for p in parts)])
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16**12


def _neighbors(cell: Cell) -> Iterable[tuple[Cell, float]]:
    x, y = cell
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)):
        nxt = (x + dx, y + dy)
        if 0 <= nxt[0] < WIDTH and 0 <= nxt[1] < HEIGHT:
            yield nxt, math.hypot(dx, dy)


def _astar_cells(start: Cell, goal: Cell, blocked: set[Cell] | frozenset[Cell],
                 inflation: int = 0) -> list[Cell] | None:
    blocked_set = set(blocked)
    if inflation:
        inflated = set(blocked_set)
        for x, y in blocked_set:
            for dx in range(-inflation, inflation + 1):
                for dy in range(-inflation, inflation + 1):
                    inflated.add((x + dx, y + dy))
        blocked_set = inflated
    blocked_set.discard(start)
    blocked_set.discard(goal)
    heap: list[tuple[float, Cell]] = [(0.0, start)]
    came: dict[Cell, Cell | None] = {start: None}
    gscore = {start: 0.0}
    while heap:
        _, current = heapq.heappop(heap)
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came[current]
            return list(reversed(path))
        for nxt, step in _neighbors(current):
            if nxt in blocked_set:
                continue
            if nxt[0] != current[0] and nxt[1] != current[1]:
                if ((nxt[0], current[1]) in blocked_set or
                        (current[0], nxt[1]) in blocked_set):
                    continue
            new_g = gscore[current] + step
            if new_g < gscore.get(nxt, float("inf")):
                gscore[nxt] = new_g
                came[nxt] = current
                heuristic = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(heap, (new_g + heuristic, nxt))
    return None


def reachable_free_cells(layout: Layout, start: Cell,
                         extra_blocked: Iterable[Cell] = ()) -> set[Cell]:
    blocked = set(layout.blocked) | set(extra_blocked)
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for nxt, _ in _neighbors(current):
            if nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _simplify_path(path: list[Cell], stride: int = 4) -> tuple[Cell, ...]:
    if len(path) <= 2:
        return tuple(path)
    points = [path[0]]
    for index in range(stride, len(path) - 1, stride):
        points.append(path[index])
    points.append(path[-1])
    return tuple(points)


def _human_route(layout: Layout, rng: random.Random, kind: str,
                 index: int) -> HumanSpec:
    nodes = list(layout.checkpoints + layout.docks)
    bottleneck_cells = [cell for bottleneck in layout.bottlenecks
                        for cell in bottleneck.cells
                        if cell not in layout.blocked]
    for _ in range(80):
        if kind == "lingering" and bottleneck_cells:
            destination = rng.choice(bottleneck_cells)
            start_node = rng.choice(nodes)
            start = start_node.cell
        elif kind == "head_on" and bottleneck_cells:
            centre = rng.choice(bottleneck_cells)
            candidates = sorted(nodes, key=lambda n: math.hypot(
                n.cell[0] - centre[0], n.cell[1] - centre[1]), reverse=True)
            start = candidates[rng.randrange(min(6, len(candidates)))].cell
            destination = candidates[-1 - rng.randrange(min(6, len(candidates)))].cell
        else:
            start = rng.choice(nodes).cell
            destination = rng.choice(nodes).cell
        if math.hypot(start[0] - destination[0],
                      start[1] - destination[1]) < 18:
            continue
        path = _astar_cells(start, destination, layout.blocked, inflation=0)
        if path and len(path) > 24:
            break
    else:
        start = layout.docks[0].cell
        destination = layout.checkpoints[-1].cell
        path = _astar_cells(start, destination, layout.blocked, inflation=0) or [start, destination]
    waypoints = _simplify_path(path)
    dwell: tuple[tuple[int, float], ...] = ()
    if kind == "lingering":
        dwell = ((len(waypoints) - 1, rng.uniform(180, 480)),
                 (max(1, len(waypoints) // 2), rng.uniform(60, 180)))
    elif kind == "crossing":
        dwell = ((max(1, len(waypoints) // 2), rng.uniform(5, 35)),)
    unpredictable: tuple[float, ...] = ()
    if kind == "unpredictable":
        unpredictable = tuple(sorted(rng.uniform(600, 3900)
                                     for _ in range(5)))
    return HumanSpec(
        human_id=f"H{index + 1:02d}",
        kind=kind,
        waypoints=waypoints,
        speed_mps=rng.uniform(0.78, 1.28),
        start_delay_s=rng.uniform(0, 900),
        dwell_waypoints=dwell,
        unpredictable_times=unpredictable,
    )


def generate_latent_for_layout(
        layout: Layout, replication: int,
        mission_minutes: float = MISSION_MINUTES,
        seed: int | None = None) -> LatentScenario:
    layout_id = layout.layout_id
    seed = _seed_for(layout_id, replication) if seed is None else int(seed)
    rng = random.Random(seed)
    kinds = ["crossing", "lingering", "head_on", "unpredictable",
             "crossing", "lingering", "head_on", "crossing",
             "unpredictable", "lingering"]
    humans = tuple(_human_route(layout, rng, kind, index)
                   for index, kind in enumerate(kinds))
    human_path_cells = {cell for human in humans for cell in human.waypoints}
    node_cells = {node.cell for node in layout.checkpoints + layout.docks}
    candidates: list[tuple[Cell, ...]] = []
    for bottleneck in layout.bottlenecks:
        cells = [cell for cell in bottleneck.cells
                 if cell not in layout.blocked and cell not in node_cells
                 and cell not in human_path_cells]
        rng.shuffle(cells)
        if len(cells) >= 3:
            candidates.append(tuple(cells[:6]))
    if not candidates:
        free = [cell for cell in reachable_free_cells(layout, layout.docks[0].cell)
                if cell not in node_cells and cell not in human_path_cells]
        rng.shuffle(free)
        candidates.append(tuple(free[:6]))
    # Prefer a change that does not disconnect the site.  It should create a
    # stale-belief / rerouting problem, not make the mission impossible.
    change_cells = candidates[0]
    for candidate in candidates:
        reachable = reachable_free_cells(layout, layout.docks[0].cell,
                                         candidate[:3])
        if all(node.cell in reachable for node in layout.checkpoints):
            change_cells = candidate
            break
    seconds = int(mission_minutes * 60)
    increments = tuple(
        (rng.gauss(0, 0.010), rng.gauss(0, 0.010))
        for _ in range(seconds + 1))
    priorities = tuple((node.node_id, rng.uniform(0.8, 1.5) * node.risk)
                       for node in layout.checkpoints)
    scenario_id = hashlib.sha256(
        f"{layout_id}:{replication}:{seed}:{change_cells}:"
        f"{[(h.kind, h.waypoints) for h in humans]}".encode()
    ).hexdigest()[:16]
    return LatentScenario(
        layout_id=layout_id,
        replication=replication,
        seed=seed,
        scenario_id=scenario_id,
        change_time_s=rng.uniform(1500, 2100),
        change_cells=change_cells,
        humans=humans,
        localization_increments=increments,
        checkpoint_priority=priorities,
    )


@lru_cache(maxsize=256)
def generate_latent(layout_id: str, replication: int,
                    mission_minutes: float = MISSION_MINUTES) -> LatentScenario:
    return generate_latent_for_layout(
        get_layout(layout_id), replication, mission_minutes)


class ExplorationSimulator:
    def __init__(self, layout: Layout, latent: LatentScenario,
                 policy: Policy, config: ExplorationConfig,
                 record_frames: bool = False):
        self.layout = layout
        self.latent = latent
        self.policy = policy
        self.config = config
        self.record_frames = record_frames
        self.rng = random.Random(latent.seed ^ 0x5EED)
        self.start_cell = layout.docks[0].cell
        self.x, self.y = cell_center(self.start_cell)
        self.error_x = 0.0
        self.error_y = 0.0
        self.belief = np.zeros((HEIGHT, WIDTH), dtype=np.int8)
        self.confidence = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.visit_count = np.zeros((HEIGHT, WIDTH), dtype=np.int16)
        self.true_blocked = set(layout.blocked)
        self.change_active = False
        self.reachable_denominator = reachable_free_cells(
            layout, self.start_cell)
        self.checkpoints = {node.node_id: node for node in layout.checkpoints}
        self.priority = dict(latent.checkpoint_priority)
        self.discovered: set[str] = set()
        self.inspected: set[str] = set()
        self.deferred_until: dict[str, float] = {}
        self.frontier_cooldown: list[tuple[Cell, float]] = []
        self.deferral_counts: dict[str, int] = {}
        self.blocked_checkpoint_ids: set[str] = set()
        self.recovered_checkpoint_ids: set[str] = set()
        self.humans = []
        for spec in latent.humans[:config.human_count]:
            hx, hy = cell_center(spec.waypoints[0])
            self.humans.append(HumanState(spec=spec, x=hx, y=hy))
        self.tracks: dict[str, HumanTrack] = {}
        self.target: Target | None = None
        self.path_index = 0
        self.inspection_until: float | None = None
        self.inspection_checkpoint: str | None = None
        self.inspection_remaining_s: dict[str, float] = {}
        self.pending_resume_checkpoint: str | None = None
        self.pending_resume_since: float | None = None
        self.inspection_interruptions: dict[str, int] = {}
        self.robot_vx = 0.0
        self.robot_vy = 0.0
        self._prev_robot_pos = (self.x, self.y)
        self._prev_human_pos: dict[str, tuple[float, float]] = {}
        self._prev_segment_inspecting = False
        self._last_track_update_s = -999.0
        self._safety_stop_streak = 0
        self._escalated_checkpoints: set[str] = set()
        self._collision_stop = False
        self._near_miss_active = False
        self._suspended_target: Target | None = None
        self._next_resume_attempt_s = 0.0
        self._current_time_s = 0.0
        self.debug_events: list[dict] = []
        self._yield_clear_since: float | None = None
        self._refuge_until = 0.0
        self._safety_blocked_until: dict[Cell, float] = {}
        self._last_wait_alternative_attempt_s = -999.0
        self._last_pull_aside_success_s = -999.0
        self._pull_aside_counts: dict[str, int] = {}
        self._last_safety_stop_s = -999.0
        self._last_safety_stop_cell: Cell | None = None
        self._sense_version = 0
        self._frontier_cache: tuple[int, list[list[Cell]]] | None = None
        self._stale_cells_seen: set[Cell] = set()
        self.wait_started: float | None = None
        self.wait_reason: str | None = None
        self.current_yield_episode = 0.0
        self.last_decision_s = -999.0
        self.last_failed_decision_s = -999.0
        self.last_pull_aside_attempt_s = -999.0
        self.discovered_at_decision = 0
        self.last_sense_s = -999.0
        self.last_progress_s = 0.0
        self.last_progress_pos = (self.x, self.y)
        self.near_miss_cooldown_until = 0.0
        self.collision_cooldown_until = 0.0
        self.escalation_cooldown_until = 0.0
        self.metrics = self._initial_metrics()
        self.trajectory: list[dict] = []
        self.frames: list[dict] = []
        self.controller = None
        self.decision_log: list[dict] = []
        self.pose_uncertainty_m = 0.08
        self.forced_wait_until = 0.0
        self._run_initialized = False
        self._step_index = 0
        self._localization_errors: list[float] = []
        self._finished = False
        self._elapsed_s = int(config.mission_minutes * 60)
        self._finalized = False
        self._result: MissionResult | None = None
        self._ray_offsets = self._make_ray_offsets()
        self._unknown_offsets = self._make_circle_offsets(
            int(math.ceil(config.sensor_radius_m / CELL_M)))
        self._observed_reachable_count = 0

    def _initial_metrics(self) -> dict:
        return {
            "mission_minutes": self.config.mission_minutes,
            "elapsed_minutes": 0.0,
            "reachable_free_cells": len(self.reachable_denominator),
            "reachable_free_area_m2": len(self.reachable_denominator) * CELL_M**2,
            "coverage_final": 0.0,
            "observed_area_m2": 0.0,
            "new_area_m2": 0.0,
            "map_accuracy": 0.0,
            "false_free_rate": 0.0,
            "false_blocked_rate": 0.0,
            "checkpoints_total": len(self.checkpoints),
            "checkpoints_discovered": 0,
            "checkpoints_inspected": 0,
            "checkpoint_discovery_rate": 0.0,
            "checkpoint_inspection_rate": 0.0,
            "time_to_first_inspection_min": None,
            "distance_m": 0.0,
            "distance_per_new_area_m_per_m2": None,
            "revisit_distance_m": 0.0,
            "revisit_share": 0.0,
            "exploration_travel_min": 0.0,
            "inspection_travel_min": 0.0,
            "inspection_dwell_min": 0.0,
            "yield_wait_min": 0.0,
            "recovery_min": 0.0,
            "idle_min": 0.0,
            "productive_inspection_share": 0.0,
            "collisions": 0,
            "human_collisions": 0,
            "static_collisions": 0,
            "near_misses": 0,
            "min_human_distance_m": None,
            "yield_count": 0,
            "brief_yield_wait_min": 0.0,
            "unnecessary_wait_min": 0.0,
            "human_blocked_events": 0,
            "checkpoint_deferrals": 0,
            "blocked_checkpoints": 0,
            "recovered_blocked_checkpoints": 0,
            "abandoned_discovered_checkpoints": 0,
            "undiscovered_checkpoints": 0,
            "replans": 0,
            "stale_belief_events": 0,
            "dynamic_change_observed": 0,
            "localization_error_mean_m": 0.0,
            "localization_error_p95_m": 0.0,
            "localization_error_max_m": 0.0,
            "interventions": 0,
            "escalations": 0,
            "frontier_targets": 0,
            "checkpoint_targets": 0,
            "human_encounters": 0,
            "decision_outcomes_wait": 0,
            "decision_outcomes_reroute": 0,
            "decision_outcomes_defer": 0,
            "decision_outcomes_escalate": 0,
            "safety_stops": 0,
            "pull_aside_events": 0,
            "inspection_pauses": 0,
            "inspection_resumes": 0,
            "human_avoidance_events": 0,
            "safety_slowdown_min": 0.0,
            "collision_interventions": 0,
            "persistent_blockage_escalations": 0,
            "no_progress_escalations": 0,
            "safety_escalations": 0,
            "min_time_to_collision_s": None,
            "deployment_ending_failure": 0,
            "safety_gate_pass": 1,
            "collision_stop_min": None,
            "strategy_switches": 0,
            "hybrid_decisions": 0,
            "learned_decisions": 0,
            "safety_overrides": 0,
            "unsafe_actions_proposed": 0,
            "unsafe_actions_rejected": 0,
            "inference_latency_ms_mean": 0.0,
            "inference_latency_ms_p95": 0.0,
            "mode_nearest_wait_min": 0.0,
            "mode_info_reroute_min": 0.0,
            "mode_risk_adaptive_min": 0.0,
            "mode_cautious_min": 0.0,
        }

    def _make_ray_offsets(self) -> list[list[Cell]]:
        """Unique relative cells crossed by each sensing ray.

        Sensing is evaluated from the robot's current grid cell.  This is a
        deliberate grid-level abstraction that preserves occlusion while
        keeping paired Monte Carlo runs computationally tractable.
        """
        rays = []
        for index in range(96):
            angle = 2 * math.pi * index / 96
            cells: list[Cell] = []
            seen: set[Cell] = set()
            distance = 0.05
            while distance <= self.config.sensor_radius_m:
                cell = (int(math.floor(math.cos(angle) * distance / CELL_M + 0.5)),
                        int(math.floor(math.sin(angle) * distance / CELL_M + 0.5)))
                if cell not in seen:
                    seen.add(cell)
                    cells.append(cell)
                distance += 0.05
            rays.append(cells)
        return rays

    @staticmethod
    def _make_circle_offsets(radius_cells: int) -> list[Cell]:
        return [(dx, dy)
                for dx in range(-radius_cells, radius_cells + 1)
                for dy in range(-radius_cells, radius_cells + 1)
                if math.hypot(dx, dy) <= radius_cells]

    @property
    def estimated_pos(self) -> tuple[float, float]:
        return self.x + self.error_x, self.y + self.error_y

    @property
    def localization_error(self) -> float:
        return math.hypot(self.error_x, self.error_y)

    def _belief_shift(self) -> Cell:
        return (int(round(self.error_x / CELL_M)),
                int(round(self.error_y / CELL_M)))

    def _observe_cell(self, true_cell: Cell, observed_state: int,
                      distance_m: float, t: float,
                      shift: Cell | None = None) -> None:
        shift_x, shift_y = shift or self._belief_shift()
        bx, by = true_cell[0] + shift_x, true_cell[1] + shift_y
        if not (0 <= bx < WIDTH and 0 <= by < HEIGHT):
            return
        noise_probability = 0.0015 + 0.004 * (
            distance_m / max(self.config.sensor_radius_m, 0.1))**2
        # Fast deterministic integer hash; identical cell/time draws pair
        # across policies without cryptographic hashing in the inner loop.
        hashed = (self.latent.seed ^ (true_cell[0] * 73856093) ^
                  (true_cell[1] * 19349663) ^ (int(t // 10) * 83492791))
        hashed = (hashed ^ (hashed >> 16)) * 2246822519 & 0xFFFFFFFF
        hashed = (hashed ^ (hashed >> 13)) * 3266489917 & 0xFFFFFFFF
        if (hashed / 0xFFFFFFFF) < noise_probability:
            observed_state = BLOCKED if observed_state == FREE else FREE
        previous = int(self.belief[by, bx])
        if previous == observed_state and float(self.confidence[by, bx]) > 0.82:
            return
        if previous == observed_state:
            self.confidence[by, bx] = min(
                1.0, float(self.confidence[by, bx]) + 0.13)
        else:
            if (previous == FREE and observed_state == BLOCKED and
                    true_cell in self.latent.change_cells[:self.config.change_cells]
                    and self.change_active):
                if true_cell not in self._stale_cells_seen:
                    self._stale_cells_seen.add(true_cell)
                    self.metrics["stale_belief_events"] += 1
                self.metrics["dynamic_change_observed"] = 1
            self.belief[by, bx] = observed_state
            self.confidence[by, bx] = 0.40 if previous == UNKNOWN else 0.36
            if previous == UNKNOWN and (bx, by) in self.reachable_denominator:
                self._observed_reachable_count += 1

    def sense(self, t: float) -> None:
        observed_true_cells: set[Cell] = set()
        robot_cell = cell_of_xy(self.x, self.y)
        shift_x, shift_y = self._belief_shift()
        belief = self.belief
        confidence = self.confidence
        true_blocked = self.true_blocked
        change_cells = set(self.latent.change_cells[:self.config.change_cells])
        time_bucket = int(t // 10)
        for ray in self._ray_offsets:
            for dx, dy in ray:
                cell = (robot_cell[0] + dx, robot_cell[1] + dy)
                if not (0 <= cell[0] < WIDTH and 0 <= cell[1] < HEIGHT):
                    break
                if cell in observed_true_cells:
                    if cell in true_blocked:
                        break
                    continue
                observed_true_cells.add(cell)
                state = BLOCKED if cell in true_blocked else FREE
                bx, by = cell[0] + shift_x, cell[1] + shift_y
                if 0 <= bx < WIDTH and 0 <= by < HEIGHT:
                    previous = int(belief[by, bx])
                    if previous == state and float(confidence[by, bx]) > 0.82:
                        pass
                    else:
                        distance = math.hypot(dx, dy) * CELL_M
                        noise_probability = 0.0015 + 0.004 * (
                            distance / max(self.config.sensor_radius_m, 0.1))**2
                        hashed = (self.latent.seed ^ (cell[0] * 73856093) ^
                                  (cell[1] * 19349663) ^
                                  (time_bucket * 83492791))
                        hashed = (hashed ^ (hashed >> 16)) * 2246822519 & 0xFFFFFFFF
                        hashed = (hashed ^ (hashed >> 13)) * 3266489917 & 0xFFFFFFFF
                        observed_state = state
                        if (hashed / 0xFFFFFFFF) < noise_probability:
                            observed_state = BLOCKED if state == FREE else FREE
                        if previous == observed_state:
                            confidence[by, bx] = min(
                                1.0, float(confidence[by, bx]) + 0.13)
                        else:
                            if (previous == FREE and observed_state == BLOCKED
                                    and cell in change_cells
                                    and self.change_active):
                                if cell not in self._stale_cells_seen:
                                    self._stale_cells_seen.add(cell)
                                    self.metrics["stale_belief_events"] += 1
                                self.metrics["dynamic_change_observed"] = 1
                            belief[by, bx] = observed_state
                            confidence[by, bx] = (
                                0.40 if previous == UNKNOWN else 0.36)
                            if (previous == UNKNOWN and
                                    (bx, by) in self.reachable_denominator):
                                self._observed_reachable_count += 1
                if state == BLOCKED:
                    break
        self._observe_cell(robot_cell, FREE, 0.0, t, (shift_x, shift_y))
        for checkpoint_id, node in self.checkpoints.items():
            if node.cell in observed_true_cells:
                self.discovered.add(checkpoint_id)
        self._update_human_tracks(t)
        # Observable pose-uncertainty proxy: sensing with confident local
        # structure reduces uncertainty; it never reads true pose error.
        self.pose_uncertainty_m = max(
            0.05, min(0.85, self.pose_uncertainty_m * 0.94))
        self.last_sense_s = t
        self._sense_version += 1

    def _line_of_sight(self, x0: float, y0: float,
                       x1: float, y1: float) -> bool:
        distance = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(distance / 0.2))
        for index in range(1, steps):
            fraction = index / steps
            cell = cell_of_xy(x0 + (x1 - x0) * fraction,
                              y0 + (y1 - y0) * fraction)
            if cell in self.true_blocked:
                return False
        return True

    def _update_human_tracks(self, t: float) -> None:
        """Alpha-beta tracking from noisy observations only.

        True human velocity is never read here.  A new track starts with
        zero velocity and high uncertainty; velocity is inferred from the
        observation sequence and aged when line of sight is lost.
        """
        if t - self._last_track_update_s < self.config.track_interval_s - 1e-9:
            return
        self._last_track_update_s = t
        observed_ids = set()
        for human in self.humans:
            if not human.active:
                continue
            distance = math.hypot(human.x - self.x, human.y - self.y)
            if distance > self.config.sensor_radius_m:
                continue
            if not self._line_of_sight(self.x, self.y, human.x, human.y):
                continue
            observed_ids.add(human.spec.human_id)
            noise = 0.035 + 0.018 * distance
            bucket = int(round(t / self.config.track_interval_s))
            observed_x = human.x + (_hash_uniform(
                self.latent.seed, "hx", human.spec.human_id, bucket) - 0.5) * noise
            observed_y = human.y + (_hash_uniform(
                self.latent.seed, "hy", human.spec.human_id, bucket) - 0.5) * noise
            previous = self.tracks.get(human.spec.human_id)
            if previous and t > previous.last_seen_s:
                dt = t - previous.last_seen_s
                predicted_x = previous.x + previous.vx * dt
                predicted_y = previous.y + previous.vy * dt
                residual_x = observed_x - predicted_x
                residual_y = observed_y - predicted_y
                # Observation-only alpha-beta filter.  Gains are deliberately
                # moderate because 1 Hz position observations are noisy.
                x = predicted_x + 0.80 * residual_x
                y = predicted_y + 0.80 * residual_y
                vx = previous.vx + 0.65 * residual_x / dt
                vy = previous.vy + 0.65 * residual_y / dt
                speed = math.hypot(vx, vy)
                if speed > 1.45:
                    vx *= 1.45 / speed
                    vy *= 1.45 / speed
                uncertainty = 0.16 + 0.030 * distance
            else:
                x, y = observed_x, observed_y
                vx = vy = 0.0
                uncertainty = 0.38 + 0.035 * distance
            self.tracks[human.spec.human_id] = HumanTrack(
                human.spec.human_id, x, y, vx, vy, t,
                uncertainty_m=uncertainty)
        stale = []
        for human_id, track in self.tracks.items():
            age = t - track.last_seen_s
            if age > 12:
                stale.append(human_id)
            elif human_id not in observed_ids:
                # Coast the estimate and grow uncertainty while occluded.
                track.uncertainty_m = min(
                    1.15, track.uncertainty_m + 0.045 * self.config.track_interval_s)
        for human_id in stale:
            del self.tracks[human_id]

    def _segment_static_clear(self, x0: float, y0: float,
                              x1: float, y1: float) -> bool:
        # Substeps are at most 0.64 m for people and 0.32 m for the robot;
        # quarter-point samples catch cell crossings without ray marching.
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = x0 + (x1 - x0) * fraction
            y = y0 + (y1 - y0) * fraction
            cell = (max(0, min(WIDTH - 1, int(x / CELL_M))),
                    max(0, min(HEIGHT - 1, int(y / CELL_M))))
            if cell in self.true_blocked:
                return False
        return True

    def _choose_human_velocity(self, human: HumanState, desired_vx: float,
                               desired_vy: float, dt: float) -> tuple[float, float]:
        """Reciprocal physical avoidance for every human pattern.

        Candidates include continuing, slowing, stopping, and sidestepping.
        Scoring uses swept clearance from the robot's predicted segment and
        from other people, plus route progress and static clearance.  An
        unpredictable person may stop or turn, but is not exempt from
        collision avoidance.
        """
        speed = human.spec.speed_mps
        desired_speed = math.hypot(desired_vx, desired_vy)
        # Fast path: no reciprocal maneuver is needed when the desired
        # swept segment is comfortably clear.  Full candidate search is
        # reserved for close encounters, where fidelity matters.
        desired_end = (human.x + desired_vx * dt, human.y + desired_vy * dt)
        if (math.hypot(human.x - self.x, human.y - self.y) > 2.4 and
                not any(other is not human and other.active and
                        math.hypot(other.x - human.x, other.y - human.y) < 1.6
                        for other in self.humans) and
                self._segment_static_clear(human.x, human.y, *desired_end)):
            return desired_vx, desired_vy
        robot_clearance, _ = segment_min_distance(
            (human.x, human.y), desired_end, (self.x, self.y),
            (self.x + self.robot_vx * dt, self.y + self.robot_vy * dt))
        nearby_other = any(
            other is not human and other.active and
            math.hypot(other.x - human.x, other.y - human.y) < 1.6
            for other in self.humans)
        if (robot_clearance > 0.95 and not nearby_other and
                self._segment_static_clear(human.x, human.y, *desired_end)):
            return desired_vx, desired_vy
        if desired_speed <= 1e-9:
            ux = uy = 0.0
        else:
            ux, uy = desired_vx / desired_speed, desired_vy / desired_speed
        px, py = -uy, ux
        candidates: list[tuple[float, float]] = []
        for forward in (1.0, 0.68, 0.38, 0.0):
            candidates.append((desired_vx * forward, desired_vy * forward))
            for side in (1.0, -1.0):
                for lateral in (0.45, 0.80):
                    vx = desired_vx * forward + side * px * speed * lateral
                    vy = desired_vy * forward + side * py * speed * lateral
                    magnitude = math.hypot(vx, vy)
                    if magnitude > speed:
                        vx *= speed / magnitude
                        vy *= speed / magnitude
                    candidates.append((vx, vy))
        robot_start = (self.x, self.y)
        robot_end = (self.x + self.robot_vx * dt,
                     self.y + self.robot_vy * dt)
        best: tuple[float, float, float] | None = None
        best_safe: tuple[float, float, float] | None = None
        for vx, vy in candidates:
            nx, ny = human.x + vx * dt, human.y + vy * dt
            if not self._segment_static_clear(human.x, human.y, nx, ny):
                continue
            robot_clearance, _ = segment_min_distance(
                (human.x, human.y), (nx, ny), robot_start, robot_end)
            other_clearance = 3.0
            for other in self.humans:
                if other is human or not other.active:
                    continue
                if math.hypot(other.x - human.x, other.y - human.y) > 2.2:
                    continue
                clearance, _ = segment_min_distance(
                    (human.x, human.y), (nx, ny), (other.x, other.y),
                    (other.x + other.vx * dt, other.y + other.vy * dt))
                other_clearance = min(other_clearance, clearance)
            progress = vx * ux + vy * uy
            score = 1.15 * progress
            # Strongly penalize swept paths that enter the physical contact
            # envelope, then prefer comfortable clearance.  In a genuinely
            # constrained corridor the best available candidate may be to
            # stop or pass close; it is not forced through the robot.
            if robot_clearance < 0.68:
                score -= 30.0 * (0.68 - robot_clearance)
            if robot_clearance < 0.85:
                score -= 1.35 * (0.85 - robot_clearance)
            if other_clearance < 0.45:
                score -= 3.0 * (0.45 - other_clearance)
            score += 0.08 * min(robot_clearance, 1.4)
            if best is None or score > best[0]:
                best = (score, vx, vy)
            if robot_clearance >= 0.68 and (
                    best_safe is None or score > best_safe[0]):
                best_safe = (score, vx, vy)
        chosen = best_safe or best
        if chosen is None:
            return 0.0, 0.0
        _, vx, vy = chosen
        if math.hypot(vx - desired_vx, vy - desired_vy) > 0.08:
            if self._current_time_s - human.last_avoidance_event_s >= 5.0:
                human.avoidance_events += 1
                human.last_avoidance_event_s = self._current_time_s
                self.metrics["human_avoidance_events"] += 1
        return vx, vy

    def _update_humans(self, t: float, dt: float) -> None:
        self._current_time_s = t
        for human in self.humans:
            spec = human.spec
            if t < spec.start_delay_s:
                human.active = False
                human.vx = human.vy = 0.0
                continue
            if (not human.active and
                    math.hypot(human.x - self.x, human.y - self.y) < 2.0):
                # Do not materialize a person inside the robot safety
                # envelope at a shared entrance/checkpoint.
                human.vx = human.vy = 0.0
                continue
            human.active = True
            if (spec.kind == "unpredictable" and
                    human.unpredictable_index < len(spec.unpredictable_times) and
                    t >= spec.unpredictable_times[human.unpredictable_index]):
                human.unpredictable_index += 1
                if human.unpredictable_index % 2:
                    human.pause_until = t + 18.0
                else:
                    human.direction *= -1
            if t < human.dwell_until or t < human.pause_until:
                # A lingering/paused person remains an obstacle, but if the
                # robot is already very close they can physically shift
                # aside when space allows rather than be walked into.
                robot_distance = math.hypot(human.x - self.x, human.y - self.y)
                if robot_distance < 0.72:
                    away_x = (human.x - self.x) / max(robot_distance, 0.05)
                    away_y = (human.y - self.y) / max(robot_distance, 0.05)
                    vx, vy = self._choose_human_velocity(
                        human, away_x * 0.45, away_y * 0.45, dt)
                    human.vx, human.vy = vx, vy
                    human.x += vx * dt
                    human.y += vy * dt
                else:
                    human.vx = human.vy = 0.0
                continue
            target_cell = spec.waypoints[human.waypoint_index]
            tx, ty = cell_center(target_cell)
            dx, dy = tx - human.x, ty - human.y
            distance = math.hypot(dx, dy)
            if distance < 0.22:
                dwell = dict(spec.dwell_waypoints).get(
                    human.waypoint_index, 0.0)
                if dwell:
                    human.dwell_until = t + dwell
                human.waypoint_index += human.direction
                if human.waypoint_index >= len(spec.waypoints):
                    human.direction = -1
                    human.waypoint_index = len(spec.waypoints) - 2
                elif human.waypoint_index < 0:
                    human.direction = 1
                    human.waypoint_index = 1
                human.vx = human.vy = 0.0
                continue
            desired_speed = min(spec.speed_mps, distance / dt)
            desired_vx = dx / distance * desired_speed
            desired_vy = dy / distance * desired_speed
            vx, vy = self._choose_human_velocity(
                human, desired_vx, desired_vy, dt)
            human.vx, human.vy = vx, vy
            human.x += vx * dt
            human.y += vy * dt

    def _dynamic_blocked_cells(self) -> set[Cell]:
        cells: set[Cell] = set()
        radius = self.policy.dynamic_inflation_cells
        for track in self.tracks.values():
            for horizon in (0.0, 1.5, 3.0):
                px = track.x + track.vx * horizon
                py = track.y + track.vy * horizon
                centre = cell_of_xy(px, py)
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        cell = (centre[0] + dx, centre[1] + dy)
                        if 0 <= cell[0] < WIDTH and 0 <= cell[1] < HEIGHT:
                            cells.add(cell)
        return cells

    def _planning_grid(self, avoid_humans: bool = False,
                       inflation: int = 1,
                       allow_unknown: bool = False) -> np.ndarray:
        # Low-confidence blocked cells remain traversable at higher route
        # risk.  This prevents one shifted/noisy observation from sealing a
        # doorway in belief while preserving a safety margin around
        # repeatedly observed obstacles.
        traversable = (self.belief == FREE) | (
            (self.belief == BLOCKED) & (self.confidence < 0.72))
        if allow_unknown:
            traversable |= self.belief == UNKNOWN
        blocked = (self.belief == BLOCKED) & (self.confidence >= 0.72)
        if inflation:
            inflated = blocked.copy()
            inflated[1:, :] |= blocked[:-1, :]
            inflated[:-1, :] |= blocked[1:, :]
            inflated[:, 1:] |= blocked[:, :-1]
            inflated[:, :-1] |= blocked[:, 1:]
            inflated[1:, 1:] |= blocked[:-1, :-1]
            inflated[1:, :-1] |= blocked[:-1, 1:]
            inflated[:-1, 1:] |= blocked[1:, :-1]
            inflated[:-1, :-1] |= blocked[1:, 1:]
            traversable &= ~inflated
            # Restore low-confidence cells unless adjacent to a confident
            # obstacle; the expression above already handles that via
            # inflated confident blockage.
        if avoid_humans:
            for x, y in self._dynamic_blocked_cells():
                traversable[y, x] = False
        for cell, until in list(self._safety_blocked_until.items()):
            if until > self._current_time_s:
                traversable[cell[1], cell[0]] = False
            else:
                del self._safety_blocked_until[cell]
        start = cell_of_xy(*self.estimated_pos)
        traversable[start[1], start[0]] = True
        return traversable

    def _dijkstra(self, traversable: np.ndarray):
        start = cell_of_xy(*self.estimated_pos)
        flat = traversable.ravel()
        dist_flat = [float("inf")] * (WIDTH * HEIGHT)
        parent_flat = [-1] * (WIDTH * HEIGHT)
        start_index = start[1] * WIDTH + start[0]
        dist_flat[start_index] = 0.0
        heap: list[tuple[float, int]] = [(0.0, start_index)]
        diagonal = CELL_M * 1.4142135623730951
        while heap:
            current_dist, index = heapq.heappop(heap)
            if current_dist != dist_flat[index]:
                continue
            x = index % WIDTH
            y = index // WIDTH
            for dx, dy, step in ((1, 0, CELL_M), (-1, 0, CELL_M),
                                 (0, 1, CELL_M), (0, -1, CELL_M),
                                 (1, 1, diagonal), (1, -1, diagonal),
                                 (-1, 1, diagonal), (-1, -1, diagonal)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < WIDTH and 0 <= ny < HEIGHT):
                    continue
                nxt = ny * WIDTH + nx
                if not flat[nxt]:
                    continue
                if dx and dy and (not flat[y * WIDTH + nx] or
                                  not flat[ny * WIDTH + x]):
                    continue
                new_dist = current_dist + step
                if new_dist < dist_flat[nxt]:
                    dist_flat[nxt] = new_dist
                    parent_flat[nxt] = index
                    heapq.heappush(heap, (new_dist, nxt))
        return (np.asarray(dist_flat, dtype=np.float32).reshape(HEIGHT, WIDTH),
                np.asarray(parent_flat, dtype=np.int32).reshape(HEIGHT, WIDTH))

    @staticmethod
    def _path_from_parent(parent: np.ndarray, goal: Cell) -> list[Cell]:
        path = []
        current: Cell | None = goal
        while current is not None:
            path.append(current)
            encoded = int(parent[current[1], current[0]])
            current = None if encoded < 0 else (encoded % WIDTH,
                                                encoded // WIDTH)
        return list(reversed(path))

    def _frontier_clusters(self) -> list[list[Cell]]:
        if self._frontier_cache and self._frontier_cache[0] == self._sense_version:
            return self._frontier_cache[1]
        known_free = self.belief == FREE
        unknown = self.belief == UNKNOWN
        frontier = np.zeros_like(known_free)
        frontier[1:, :] |= known_free[1:, :] & unknown[:-1, :]
        frontier[:-1, :] |= known_free[:-1, :] & unknown[1:, :]
        frontier[:, 1:] |= known_free[:, 1:] & unknown[:, :-1]
        frontier[:, :-1] |= known_free[:, :-1] & unknown[:, 1:]
        cells = {(int(x), int(y)) for y, x in zip(*np.where(frontier))}
        clusters = []
        while cells:
            seed = cells.pop()
            cluster = [seed]
            stack = [seed]
            while stack:
                current = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nxt = (current[0] + dx, current[1] + dy)
                        if nxt in cells:
                            cells.remove(nxt)
                            cluster.append(nxt)
                            stack.append(nxt)
            clusters.append(cluster)
        self._frontier_cache = (self._sense_version, clusters)
        return clusters

    def _information_gain(self, cell: Cell) -> float:
        # Square-window approximation to the circular sensing footprint,
        # evaluated with an integral image.  The cache is refreshed when
        # the observed-cell count changes materially.
        cache_key = self._observed_reachable_count // 25
        if getattr(self, "_unknown_integral_key", None) != cache_key:
            unknown = (self.belief == UNKNOWN).astype(np.int32)
            self._unknown_integral = np.pad(
                unknown.cumsum(axis=0).cumsum(axis=1),
                ((1, 0), (1, 0)))
            self._unknown_integral_key = cache_key
        radius = int(math.ceil(self.config.sensor_radius_m / CELL_M))
        x0 = max(0, cell[0] - radius)
        x1 = min(WIDTH, cell[0] + radius + 1)
        y0 = max(0, cell[1] - radius)
        y1 = min(HEIGHT, cell[1] + radius + 1)
        integral = self._unknown_integral
        unknown = (integral[y1, x1] - integral[y0, x1]
                   - integral[y1, x0] + integral[y0, x0])
        return float(unknown) * CELL_M**2

    def _route_risk(self, path: list[Cell]) -> float:
        if not path:
            return 1.0
        risky = 0
        for x, y in path:
            adjacent_blocked = False
            adjacent_unknown = False
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < WIDTH and 0 <= ny < HEIGHT:
                    adjacent_blocked |= self.belief[ny, nx] == BLOCKED
                    adjacent_unknown |= self.belief[ny, nx] == UNKNOWN
            risky += int(adjacent_blocked) + 0.55 * int(adjacent_unknown)
        return risky / len(path)

    def coverage(self) -> float:
        return (self._observed_reachable_count /
                max(1, len(self.reachable_denominator)))

    def _candidate_targets(self, t: float, avoid_humans: bool = False,
                           broad: bool = False) -> list[Target]:
        traversable = self._planning_grid(avoid_humans=avoid_humans)
        dist, parent = self._dijkstra(traversable)
        coverage = self.coverage()
        candidates: list[Target] = []
        remaining_minutes = self.config.mission_minutes - t / 60.0
        for checkpoint_id in sorted(self.discovered - self.inspected):
            if self.deferred_until.get(checkpoint_id, 0) > t:
                continue
            cell = self.checkpoints[checkpoint_id].cell
            # A discovered checkpoint may sit in a cell currently inflated by
            # a nearby believed obstacle.  Allow the final cell itself.
            route_dist = float(dist[cell[1], cell[0]])
            if not math.isfinite(route_dist):
                # Search a small ring around the checkpoint for a reachable
                # inspection pose.
                alternatives = []
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        alt = (cell[0] + dx, cell[1] + dy)
                        if (0 <= alt[0] < WIDTH and 0 <= alt[1] < HEIGHT and
                                math.isfinite(float(dist[alt[1], alt[0]]))):
                            alternatives.append((float(dist[alt[1], alt[0]]), alt))
                if not alternatives:
                    continue
                route_dist, cell = min(alternatives)
            path = self._path_from_parent(parent, cell)
            risk = self._route_risk(path)
            priority = self.priority.get(checkpoint_id, 1.0)
            urgency = 1.0
            if coverage >= self.policy.checkpoint_coverage_gate:
                urgency += 1.4
            if remaining_minutes < 18:
                urgency += 2.2
            if route_dist <= self.policy.checkpoint_radius_m:
                urgency += 1.1
            score = (18.0 * priority * urgency
                     - self.policy.travel_weight * route_dist
                     - 5.0 * self.policy.risk_weight * risk)
            candidates.append(Target(
                "checkpoint", cell, path, checkpoint_id, score,
                route_dist, risk, t, 0.0, priority))
        frontier_candidates: list[Target] = []
        for cluster in self._frontier_clusters():
            reachable = [(float(dist[y, x]), (x, y)) for x, y in cluster
                         if math.isfinite(float(dist[y, x]))]
            if not reachable:
                continue
            if any(t < until and any(
                    math.hypot(cell[0] - blocked[0],
                               cell[1] - blocked[1]) <= 4
                    for cell in cluster)
                   for blocked, until in self.frontier_cooldown):
                continue
            # Representative: a reachable cell near the cluster centroid.
            cx = statistics.fmean(cell[0] for cell in cluster)
            cy = statistics.fmean(cell[1] for cell in cluster)
            reachable.sort(key=lambda item: (
                math.hypot(item[1][0] - cx, item[1][1] - cy)
                + 0.08 * item[0]))
            route_dist, cell = reachable[0]
            if route_dist < 1.25:
                continue
            path = self._path_from_parent(parent, cell)
            gain = self._information_gain(cell)
            risk = self._route_risk(path)
            score = (self.policy.frontier_weight * gain
                     + 0.12 * min(len(cluster), 30)
                     - self.policy.travel_weight * route_dist
                     - 7.0 * self.policy.risk_weight * risk
                     - 3.0 * self.policy.risk_weight * self.pose_uncertainty_m)
            frontier_candidates.append(Target(
                "frontier", cell, path, None, score, route_dist, risk, t,
                gain, 0.0))
        # Policy phase rules keep the integrated strategies distinct.
        checkpoint_candidates = candidates
        if broad:
            pass
        elif self.policy.name == "info_reroute" and coverage < 0.88:
            checkpoint_candidates = [c for c in candidates
                                     if c.route_distance_m <= 4.5]
        elif self.policy.name == "nearest_wait" and coverage < 0.55:
            checkpoint_candidates = [c for c in candidates
                                     if c.route_distance_m <= 13.0]
        elif self.policy.name == "risk_adaptive" and coverage < 0.72:
            checkpoint_candidates = [c for c in candidates
                                     if c.route_distance_m <= 10.0]
        if remaining_minutes < 15:
            checkpoint_candidates = candidates
        all_candidates = checkpoint_candidates + frontier_candidates
        if not all_candidates:
            # Cautious unknown traversal fallback.  If belief fragmentation
            # or a stale blockage leaves no known-free route to a frontier,
            # plan through unknown cells at a high cost and move slowly
            # while sensing.  Confidently blocked cells remain prohibited.
            # This models local exploration under uncertainty; it does not
            # give the robot access to the hidden true map.
            weighted = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
            weighted[self.belief == FREE] = 1.0
            weighted[self.belief == UNKNOWN] = 5.0
            weighted[(self.belief == BLOCKED) &
                     (self.confidence < 0.72)] = 2.5
            start = cell_of_xy(*self.estimated_pos)
            weighted[start[1], start[0]] = 1.0
            dist2 = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
            parent2 = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
            dist2[start[1], start[0]] = 0.0
            heap: list[tuple[float, Cell]] = [(0.0, start)]
            while heap:
                current_dist, current = heapq.heappop(heap)
                if current_dist != float(dist2[current[1], current[0]]):
                    continue
                for nxt, step_cells in _neighbors(current):
                    cell_cost = float(weighted[nxt[1], nxt[0]])
                    if not math.isfinite(cell_cost):
                        continue
                    new_dist = current_dist + step_cells * CELL_M * cell_cost
                    if new_dist < float(dist2[nxt[1], nxt[0]]):
                        dist2[nxt[1], nxt[0]] = new_dist
                        parent2[nxt[1], nxt[0]] = current[1] * WIDTH + current[0]
                        heapq.heappush(heap, (new_dist, nxt))
            fallback: list[Target] = []
            for cluster in self._frontier_clusters():
                reachable = [(float(dist2[y, x]), (x, y)) for x, y in cluster
                             if math.isfinite(float(dist2[y, x]))]
                if not reachable:
                    continue
                route_cost, cell = min(reachable)
                path = self._path_from_parent(parent2, cell)
                gain = self._information_gain(cell)
                score = (self.policy.frontier_weight * gain
                         - 0.35 * route_cost)
                fallback.append(Target(
                    "frontier", cell, path, None, score,
                    route_cost, 1.0, t, gain, 0.0))
            for checkpoint_id in sorted(self.discovered - self.inspected):
                if self.deferred_until.get(checkpoint_id, 0) > t:
                    continue
                cell = self.checkpoints[checkpoint_id].cell
                route_cost = float(dist2[cell[1], cell[0]])
                if math.isfinite(route_cost):
                    path = self._path_from_parent(parent2, cell)
                    fallback.append(Target(
                        "checkpoint", cell, path, checkpoint_id,
                        10.0 - 0.25 * route_cost, route_cost, 1.0, t,
                        0.0, self.priority.get(checkpoint_id, 1.0)))
            return fallback
        return all_candidates

    def _choose_target(self, t: float, avoid_humans: bool = False) -> Target | None:
        if (not avoid_humans and self.controller is not None and
                hasattr(self.controller, "choose_target")):
            chosen = self.controller.choose_target(self, t)
            if chosen is not None:
                return chosen
        candidates = self._candidate_targets(t, avoid_humans=avoid_humans)
        if not candidates:
            return None
        return max(candidates, key=lambda candidate: candidate.score)

    def clone(self) -> "ExplorationSimulator":
        """Copy simulator state for counterfactual rollouts.

        Immutable layout/latent/config/policy objects are shared.  Mutable
        belief arrays, task/human/track state, metrics, caches that can be
        replaced, and RNG state are copied.  Controllers/models are not
        copied; callers attach the continuation controller explicitly.
        Frames are dropped to bound memory.
        """
        cloned = object.__new__(ExplorationSimulator)
        cloned.__dict__.update(self.__dict__)
        for name in ("belief", "confidence", "visit_count", "_unknown_integral"):
            value = getattr(self, name)
            if value is not None:
                setattr(cloned, name, value.copy())
        for name in ("discovered", "inspected", "blocked_checkpoint_ids",
                     "recovered_checkpoint_ids", "_escalated_checkpoints",
                     "_stale_cells_seen", "true_blocked"):
            setattr(cloned, name, set(getattr(self, name)))
        for name in ("metrics", "priority", "deferred_until",
                     "deferral_counts", "inspection_remaining_s",
                     "inspection_interruptions", "_pull_aside_counts",
                     "_safety_blocked_until", "_prev_human_pos"):
            setattr(cloned, name, dict(getattr(self, name)))
        cloned.tracks = {key: copy.copy(value)
                         for key, value in self.tracks.items()}
        cloned.humans = [copy.copy(human) for human in self.humans]
        for name in ("frontier_cooldown", "trajectory", "decision_log",
                     "debug_events", "_localization_errors"):
            setattr(cloned, name, list(getattr(self, name)))
        for name in ("target", "_suspended_target"):
            value = getattr(self, name)
            if value is not None:
                copied = copy.copy(value)
                copied.path = list(value.path)
                setattr(cloned, name, copied)
        cloned.rng = random.Random()
        cloned.rng.setstate(self.rng.getstate())
        cloned.controller = None
        cloned.frames = []
        cloned.record_frames = False
        cloned._result = None
        cloned._finalized = False
        return cloned

    def _set_target(self, target: Target | None, t: float) -> None:
        self.target = target
        self.path_index = 1 if target and len(target.path) > 1 else 0
        self.last_decision_s = t
        self.discovered_at_decision = len(self.discovered)
        if target:
            if target.kind == "frontier":
                self.metrics["frontier_targets"] += 1
            elif target.kind == "checkpoint":
                self.metrics["checkpoint_targets"] += 1

    def _revisit_target(self, t: float) -> Target | None:
        traversable = self._planning_grid()
        dist, parent = self._dijkstra(traversable)
        candidates = []
        for y in range(0, HEIGHT, 2):
            for x in range(0, WIDTH, 2):
                route = float(dist[y, x])
                if not math.isfinite(route) or route < 4.0:
                    continue
                cx, cy = cell_center((x, y))
                ex, ey = self.estimated_pos
                if math.hypot(cx - ex, cy - ey) < 2.0:
                    continue
                unknown_nearby = self._information_gain((x, y))
                score = unknown_nearby - 0.4 * route - 2.0 * int(self.visit_count[y, x])
                candidates.append((score, (x, y), route))
        if not candidates:
            traversable = self._planning_grid(allow_unknown=True, inflation=0)
            dist, parent = self._dijkstra(traversable)
            for y in range(0, HEIGHT, 2):
                for x in range(0, WIDTH, 2):
                    route = float(dist[y, x])
                    if not math.isfinite(route) or route < 4.0:
                        continue
                    cx, cy = cell_center((x, y))
                    ex, ey = self.estimated_pos
                    if math.hypot(cx - ex, cy - ey) < 2.0:
                        continue
                    unknown_nearby = self._information_gain((x, y))
                    score = (unknown_nearby - 0.4 * route
                             - 2.0 * int(self.visit_count[y, x]))
                    candidates.append((score, (x, y), route))
        if not candidates:
            return None
        _, cell, route = max(candidates)
        path = self._path_from_parent(parent, cell)
        return Target("revisit", cell, path, None, 0.0, route,
                      self._route_risk(path), t)

    def _robot_path_point_at(self, travel_m: float) -> tuple[float, float]:
        if not self.target or travel_m <= 0:
            return self.x, self.y
        remaining = travel_m
        previous = (self.x, self.y)
        for cell in self.target.path[self.path_index:self.path_index + 30]:
            point = cell_center(cell)
            segment = math.hypot(point[0] - previous[0],
                                 point[1] - previous[1])
            if segment >= remaining:
                fraction = remaining / segment if segment else 0.0
                return (previous[0] + (point[0] - previous[0]) * fraction,
                        previous[1] + (point[1] - previous[1]) * fraction)
            remaining -= segment
            previous = point
        return previous

    def _human_conflict(self, t: float = 0.0) -> tuple[HumanTrack | None, float, float]:
        """Nearest predicted conflict, adjusted distance, and TTC.

        Tracks are propagated from their last observation with growing
        uncertainty.  The robot is propagated along its current path (or
        held stationary during inspection / no target).  Distance is
        uncertainty-adjusted, so an old occluded track is treated more
        cautiously than a fresh observation.
        """
        nearest: HumanTrack | None = None
        nearest_distance = float("inf")
        nearest_ttc = float("inf")
        robot_speed = (0.0 if self.inspection_until is not None or not self.target
                       else self.config.robot_speed_mps * self.policy.speed_factor)
        for track in self.tracks.values():
            age = max(0.0, t - track.last_seen_s) if t else 0.0
            current_x = track.x + track.vx * age
            current_y = track.y + track.vy * age
            if math.hypot(current_x - self.x, current_y - self.y) > 4.2:
                continue
            track_min = float("inf")
            track_ttc = float("inf")
            previous_robot = (self.x, self.y)
            previous_human = (current_x, current_y)
            for step in range(1, 9):
                horizon = step * 0.5
                human_point = (current_x + track.vx * horizon,
                               current_y + track.vy * horizon)
                robot_point = self._robot_path_point_at(robot_speed * horizon)
                swept, fraction = segment_min_distance(
                    previous_robot, robot_point, previous_human, human_point)
                uncertainty = track.uncertainty_m + 0.055 * (age + horizon)
                adjusted = swept - 0.32 * uncertainty
                if adjusted < track_min:
                    track_min = adjusted
                if (track_ttc == float("inf") and
                        adjusted < self.policy.desired_human_distance_m):
                    track_ttc = horizon - 0.5 + 0.5 * fraction
                previous_robot = robot_point
                previous_human = human_point
            current_adjusted = (
                math.hypot(current_x - self.x, current_y - self.y)
                - 0.32 * track.uncertainty_m)
            track_min = min(track_min, current_adjusted)
            if track_min < nearest_distance:
                nearest = track
                nearest_distance = track_min
                nearest_ttc = track_ttc
        if nearest is not None and math.isfinite(nearest_ttc):
            current = self.metrics["min_time_to_collision_s"]
            self.metrics["min_time_to_collision_s"] = (
                nearest_ttc if current is None else min(current, nearest_ttc))
        return nearest, nearest_distance, nearest_ttc

    def _escape_improves_separation(self, conflict: HumanTrack | None,
                                    conflict_distance: float) -> bool:
        """Allow a slow pull-aside only when it moves away from the person."""
        if conflict is None or not self.target:
            return False
        if self.target.kind != "pull_aside":
            return False
        if conflict_distance < 0.52:
            return False
        if self.path_index >= len(self.target.path):
            return False
        wx, wy = cell_center(self.target.path[self.path_index])
        dx, dy = wx - self.x, wy - self.y
        distance = math.hypot(dx, dy)
        if distance <= 1e-9:
            return False
        away_x, away_y = self.x - conflict.x, self.y - conflict.y
        away_distance = math.hypot(away_x, away_y)
        if away_distance <= 1e-9:
            return False
        alignment = (dx * away_x + dy * away_y) / (distance * away_distance)
        return alignment > 0.15

    def _defer_checkpoint(self, checkpoint_id: str, t: float,
                          reason: str) -> None:
        self.deferral_counts[checkpoint_id] = (
            self.deferral_counts.get(checkpoint_id, 0) + 1)
        self.metrics["checkpoint_deferrals"] += 1
        self.metrics["decision_outcomes_defer"] += 1
        self.blocked_checkpoint_ids.add(checkpoint_id)
        delay = 150.0 if self.policy.name != "info_reroute" else 90.0
        self.deferred_until[checkpoint_id] = t + delay
        self.target = None
        if (self.deferral_counts[checkpoint_id] >= 3 and
                checkpoint_id not in self._escalated_checkpoints):
            self._escalated_checkpoints.add(checkpoint_id)
            self.metrics["interventions"] += 1
            self.metrics["escalations"] += 1
            self.metrics["persistent_blockage_escalations"] += 1
            self.metrics["decision_outcomes_escalate"] += 1

    def _cool_down_current_target(self, t: float) -> None:
        if not self.target:
            return
        if self.target.kind == "checkpoint" and self.target.checkpoint_id:
            self.deferred_until[self.target.checkpoint_id] = t + 300
            self.blocked_checkpoint_ids.add(self.target.checkpoint_id)
            self.deferral_counts[self.target.checkpoint_id] = (
                self.deferral_counts.get(self.target.checkpoint_id, 0) + 1)
            self.metrics["checkpoint_deferrals"] += 1
            self.metrics["decision_outcomes_defer"] += 1
        elif self.target.kind == "frontier":
            self.frontier_cooldown.append((self.target.cell, t + 300))

    def _handle_wait_decision(self, t: float, conflict: HumanTrack | None) -> bool:
        """Return True if the robot should remain stopped this second."""
        if self.wait_started is None:
            return False
        waited = t - self.wait_started
        pull_aside_after = {
            "nearest_wait": 60.0,
            "info_reroute": 20.0,
            "risk_adaptive": 30.0,
            "hybrid": 30.0,
            "learned_mlp": 30.0,
        }[self.policy.name]
        if conflict is not None:
            conflict_distance = math.hypot(conflict.x - self.x,
                                           conflict.y - self.y)
            if conflict_distance < self.policy.desired_human_distance_m + 0.25:
                # If the robot is physically in the person's path, waiting
                # there is not patience; clear the corridor promptly.
                pull_aside_after = min(pull_aside_after, 8.0)
        if (waited >= pull_aside_after and conflict is not None and
                t - self.last_pull_aside_attempt_s >= 45 and
                t - self._last_pull_aside_success_s >= 120):
            self.last_pull_aside_attempt_s = t
            pull_target = self._pull_aside_target(conflict, t)
            if pull_target:
                identity = (self.target.checkpoint_id if self.target and self.target.checkpoint_id
                            else str(self.target.cell) if self.target else "none")
                self._pull_aside_counts[identity] = self._pull_aside_counts.get(identity, 0) + 1
                if self._pull_aside_counts[identity] >= 3:
                    self._cool_down_current_target(t)
                    self._suspended_target = None
                else:
                    self._suspended_target = self.target
                self._last_pull_aside_success_s = t
                self.metrics["pull_aside_events"] += 1
                self.metrics["decision_outcomes_reroute"] += 1
                self._set_target(pull_target, t)
                self._end_yield(t)
                return False
        if (waited >= self.policy.wait_before_reroute_s and
                t - self._last_wait_alternative_attempt_s >= 15):
            self._last_wait_alternative_attempt_s = t
            alternative = self._choose_target(t, avoid_humans=True)
            if alternative:
                self.metrics["decision_outcomes_reroute"] += 1
                self.metrics["replans"] += 1
                self._set_target(alternative, t)
                self._end_yield(t)
                return False
        if waited >= self.policy.wait_before_defer_s:
            if self.target and self.target.kind == "checkpoint" and self.target.checkpoint_id:
                self._defer_checkpoint(self.target.checkpoint_id, t,
                                       "human blockage")
                self._end_yield(t)
                return False
            if waited >= 240 and t >= self.escalation_cooldown_until:
                self.metrics["interventions"] += 1
                self.metrics["escalations"] += 1
                self.metrics["persistent_blockage_escalations"] += 1
                self.metrics["decision_outcomes_escalate"] += 1
                self.escalation_cooldown_until = t + 300
                self.target = None
                self._end_yield(t)
                return False
        return True

    def _predicted_track_clearance(self, x: float, y: float, t: float,
                                   horizon_s: float | None = None) -> float:
        clearance = float("inf")
        horizons = ((horizon_s,) if horizon_s is not None
                    else (0.0, 1.5, 3.0, 5.0))
        for track in self.tracks.values():
            age = max(0.0, t - track.last_seen_s)
            for horizon in horizons:
                px = track.x + track.vx * (age + horizon)
                py = track.y + track.vy * (age + horizon)
                uncertainty = track.uncertainty_m + 0.055 * (age + horizon)
                clearance = min(
                    clearance,
                    math.hypot(x - px, y - py) - 0.32 * uncertainty)
        return clearance

    def _path_track_clearance(self, path: list[Cell], t: float) -> float:
        if not path:
            return float("inf")
        clearance = float("inf")
        travelled = 0.0
        previous = (self.x, self.y)
        speed = max(0.15, self.config.robot_speed_mps * self.policy.speed_factor)
        for cell in path:
            point = cell_center(cell)
            travelled += math.hypot(point[0] - previous[0],
                                    point[1] - previous[1])
            clearance = min(clearance, self._predicted_track_clearance(
                *point, t, horizon_s=min(6.0, travelled / speed)))
            previous = point
        return clearance

    def _checkpoint_target(self, checkpoint_id: str,
                           t: float) -> Target | None:
        node = self.checkpoints[checkpoint_id]
        traversable = self._planning_grid(avoid_humans=False)
        for track in self.tracks.values():
            centre = cell_of_xy(track.x, track.y)
            for y in range(max(0, centre[1] - 9), min(HEIGHT, centre[1] + 10)):
                for x in range(max(0, centre[0] - 9), min(WIDTH, centre[0] + 10)):
                    if (x, y) not in (node.cell, cell_of_xy(self.x, self.y)) and self._predicted_track_clearance(*cell_center((x, y)), t) < 0.60:
                        traversable[y, x] = False
        dist, parent = self._dijkstra(traversable)
        route = float(dist[node.cell[1], node.cell[0]])
        if not math.isfinite(route):
            traversable = self._planning_grid(avoid_humans=False)
            dist, parent = self._dijkstra(traversable)
            route = float(dist[node.cell[1], node.cell[0]])
            if not math.isfinite(route):
                return None
        path = self._path_from_parent(parent, node.cell)
        return Target("checkpoint", node.cell, path, checkpoint_id, 0.0,
                      route, self._route_risk(path), t)

    def _start_inspection(self, checkpoint_id: str, t: float) -> None:
        remaining = self.inspection_remaining_s.get(
            checkpoint_id, self.config.inspection_seconds)
        if remaining < self.config.inspection_seconds:
            self.metrics["inspection_resumes"] += 1
        self.inspection_checkpoint = checkpoint_id
        self.inspection_until = t + remaining
        self.pending_resume_checkpoint = None
        self.pending_resume_since = None
        self.target = None
        self.robot_vx = self.robot_vy = 0.0

    def _interrupt_inspection(self, conflict: HumanTrack | None,
                              t: float) -> bool:
        """Pause dwell and pull aside; preserve completed inspection time."""
        if self.inspection_until is None or not self.inspection_checkpoint:
            return False
        checkpoint_id = self.inspection_checkpoint
        self.inspection_remaining_s[checkpoint_id] = max(
            0.0, self.inspection_until - t)
        self.inspection_until = None
        self.inspection_checkpoint = None
        self.pending_resume_checkpoint = checkpoint_id
        self.pending_resume_since = t
        self.metrics["inspection_pauses"] += 1
        interruptions = self.inspection_interruptions.get(checkpoint_id, 0) + 1
        self.inspection_interruptions[checkpoint_id] = interruptions
        if (interruptions >= 3 and
                checkpoint_id not in self._escalated_checkpoints):
            self._escalated_checkpoints.add(checkpoint_id)
            self.metrics["interventions"] += 1
            self.metrics["escalations"] += 1
            self.metrics["persistent_blockage_escalations"] += 1
            self.metrics["decision_outcomes_escalate"] += 1
        if conflict is not None:
            pull_target = self._pull_aside_target(conflict, t)
            if pull_target:
                self.metrics["pull_aside_events"] += 1
                self.metrics["decision_outcomes_reroute"] += 1
                self._set_target(pull_target, t)
                return True
        self._start_yield(t, "human")
        return True

    def _pull_aside_target(self, conflict: HumanTrack,
                           t: float) -> Target | None:
        """Find a nearby refuge whose route and endpoint clear all tracks.

        There is no unknown-space fallback that ignores people.  If no safe
        refuge is reachable in belief, the robot waits and the person and
        robot safety layers maintain separation.
        """
        traversable = self._planning_grid(avoid_humans=False)
        robot_cell = cell_of_xy(self.x, self.y)
        for y in range(max(0, robot_cell[1] - 15), min(HEIGHT, robot_cell[1] + 16)):
            for x in range(max(0, robot_cell[0] - 15), min(WIDTH, robot_cell[0] + 16)):
                if (x, y) == robot_cell:
                    continue
                if self._predicted_track_clearance(*cell_center((x, y)), t, horizon_s=0.0) < 0.66:
                    traversable[y, x] = False
        dist, parent = self._dijkstra(traversable)
        candidates = []
        for y in range(max(0, robot_cell[1] - 14), min(HEIGHT, robot_cell[1] + 15)):
            for x in range(max(0, robot_cell[0] - 14), min(WIDTH, robot_cell[0] + 15)):
                route = float(dist[y, x])
                if not math.isfinite(route) or route < 0.75 or route > 6.5:
                    continue
                cx, cy = cell_center((x, y))
                arrival_s = min(6.0, route / max(0.15, self.config.robot_speed_mps))
                clearance = self._predicted_track_clearance(
                    cx, cy, t, horizon_s=arrival_s)
                if clearance < max(0.95, 0.9 * self.policy.desired_human_distance_m):
                    continue
                # Prefer clear, nearby refuges; do not reward driving far
                # away merely to maximize distance.
                score = min(clearance, 2.2) - 0.38 * route
                candidates.append((score, (x, y), route))
        candidates.sort(reverse=True)
        for _, cell, route in candidates[:80]:
            path = self._path_from_parent(parent, cell)
            # The first step may start inside the desired envelope because
            # the robot is already there.  Require it to improve separation
            # and require the remainder of the route to clear tracks.
            if len(path) > 2 and self._path_track_clearance(path[2:], t) < 0.64:
                continue
            return Target("pull_aside", cell, path, None, 0.0, route,
                          self._route_risk(path), t)
        return None

    def _start_yield(self, t: float, reason: str) -> None:
        if self.wait_started is None:
            self.wait_started = t
            self.wait_reason = reason
            self.current_yield_episode = 0.0
            self.metrics["yield_count"] += 1
            self.metrics["decision_outcomes_wait"] += 1
            if reason == "human":
                self.metrics["human_encounters"] += 1
                if self.target and self.target.kind == "checkpoint":
                    self.metrics["human_blocked_events"] += 1
                    if self.target.checkpoint_id:
                        self.blocked_checkpoint_ids.add(
                            self.target.checkpoint_id)

    def _end_yield(self, t: float) -> None:
        if self.wait_started is None:
            return
        duration = t - self.wait_started
        if duration < 30:
            self.metrics["brief_yield_wait_min"] += duration / 60.0
            self.metrics["unnecessary_wait_min"] += max(0.0, duration - 10.0) / 60.0
        self.wait_started = None
        self.wait_reason = None
        self.current_yield_episode = 0.0

    def _record_trajectory(self, t: float) -> None:
        self.trajectory.append({
            "minute": round(t / 60.0, 3),
            "coverage": self.coverage(),
            "checkpoints_discovered": len(self.discovered),
            "checkpoints_inspected": len(self.inspected),
            "belief_accuracy": self._map_accuracy()[0],
            "localization_error_m": self.localization_error,
            "distance_m": self.metrics["distance_m"],
        })

    def _map_accuracy(self) -> tuple[float, float, float]:
        observed = self.belief != UNKNOWN
        if not np.any(observed):
            return 0.0, 0.0, 0.0
        true_blocked = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for x, y in self.true_blocked:
            true_blocked[y, x] = True
        believed_blocked = self.belief == BLOCKED
        correct = observed & (believed_blocked == true_blocked)
        accuracy = float(np.sum(correct) / np.sum(observed))
        believed_free = self.belief == FREE
        false_free = (float(np.sum(believed_free & true_blocked) /
                            max(1, np.sum(believed_free))))
        false_blocked = (float(np.sum(believed_blocked & ~true_blocked) /
                               max(1, np.sum(believed_blocked))))
        return accuracy, false_free, false_blocked

    def _record_frame(self, t: float) -> None:
        if not self.record_frames:
            return
        self.frames.append({
            "t_s": t,
            "belief": self.belief.copy(),
            "robot": (self.x, self.y),
            "estimated_robot": self.estimated_pos,
            "humans": [(h.x, h.y, h.spec.kind) for h in self.humans if h.active],
            "track_positions": [(track.x, track.y)
                                for track in self.tracks.values()],
            "discovered": set(self.discovered),
            "inspected": set(self.inspected),
            "change_active": self.change_active,
            "coverage": self.coverage(),
            "target_kind": self.target.kind if self.target else None,
        })

    def _record_swept_safety(self, t: float) -> None:
        """Evaluate the just-completed robot/human swept segments."""
        nearest = None
        nearest_human = None
        for human in self.humans:
            if not human.active:
                continue
            previous = self._prev_human_pos.get(
                human.spec.human_id, (human.x, human.y))
            distance, _ = segment_min_distance(
                self._prev_robot_pos, (self.x, self.y),
                previous, (human.x, human.y))
            if nearest is None or distance < nearest:
                nearest = distance
                nearest_human = human
        if nearest is None:
            return
        current = self.metrics["min_human_distance_m"]
        self.metrics["min_human_distance_m"] = (
            nearest if current is None else min(current, nearest))
        near_threshold = 0.58 if self._prev_segment_inspecting else 0.68
        if nearest > 1.05:
            self._near_miss_active = False
        if nearest < near_threshold and not self._near_miss_active:
            self.metrics["near_misses"] += 1
            self._near_miss_active = True
            self.near_miss_cooldown_until = t + 90
        if nearest < 0.38 and not self._collision_stop:
            self.metrics["collisions"] += 1
            self.metrics["human_collisions"] += 1
            self.metrics["interventions"] += 1
            self.metrics["collision_interventions"] += 1
            self.metrics["deployment_ending_failure"] = 1
            self.metrics["safety_gate_pass"] = 0
            self.metrics["collision_stop_min"] = t / 60.0
            self._collision_stop = True
            self.robot_vx = self.robot_vy = 0.0
            track = self.tracks.get(nearest_human.spec.human_id) if nearest_human else None
            self.debug_events.append({
                "type": "human_collision", "t_s": t,
                "distance_m": nearest,
                "human_id": nearest_human.spec.human_id if nearest_human else None,
                "human_kind": nearest_human.spec.kind if nearest_human else None,
                "human_pos": (nearest_human.x, nearest_human.y) if nearest_human else None,
                "human_vel": (nearest_human.vx, nearest_human.vy) if nearest_human else None,
                "robot_pos": (self.x, self.y),
                "robot_vel": (self.robot_vx, self.robot_vy),
                "track_age_s": (t - track.last_seen_s) if track else None,
                "track_pos": (track.x, track.y) if track else None,
                "track_vel": (track.vx, track.vy) if track else None,
                "target_kind": self.target.kind if self.target else None,
                "inspecting": self.inspection_until is not None,
                "localization_error_m": self.localization_error,
            })

    @property
    def current_time_s(self) -> float:
        dt = min(0.5, max(0.05, self.config.motion_dt_s))
        return self._step_index * dt

    @property
    def finished(self) -> bool:
        return self._finished

    def run_until(self, end_s: float) -> None:
        """Advance simulation to end_s; safe to call repeatedly/clone."""
        if self._finished:
            return
        total_seconds = int(self.config.mission_minutes * 60)
        dt = min(0.5, max(0.05, self.config.motion_dt_s))
        total_steps = int(math.ceil(total_seconds / dt))
        if not self._run_initialized:
            self.sense(0.0)
            self._record_trajectory(0.0)
            self._record_frame(0.0)
            self._prev_robot_pos = (self.x, self.y)
            self._prev_human_pos = {
                human.spec.human_id: (human.x, human.y)
                for human in self.humans}
            self._run_initialized = True
        end_s = min(float(end_s), float(total_seconds))
        while self._step_index < total_steps:
            step_index = self._step_index
            t = step_index * dt
            if t >= end_s - 1e-9:
                return
            self._step_index += 1
            self._current_time_s = t
            second = int(t)
            if self.controller is not None and abs(t % 10.0) < 1e-9:
                self.controller.update(self, t)
            if step_index:
                self._record_swept_safety(t)
                if self._collision_stop:
                    self._elapsed_s = int(t)
                    self._finished = True
                    return
            self._prev_robot_pos = (self.x, self.y)
            self._prev_human_pos = {
                human.spec.human_id: (human.x, human.y)
                for human in self.humans}
            self._prev_segment_inspecting = self.inspection_until is not None
            if (not self.change_active and
                    t >= self.latent.change_time_s and
                    self.config.change_cells > 0):
                self.change_active = True
                self.true_blocked.update(
                    self.latent.change_cells[:self.config.change_cells])
            self._update_humans(t, dt)
            self._update_human_tracks(t)
            if abs(t - round(t)) < 1e-9:
                # Localization random walk with weak feature correction.
                inc_x, inc_y = self.latent.localization_increments[
                    min(second, len(self.latent.localization_increments) - 1)]
                drift = (self.config.localization_drift *
                         self.layout.localization_risk)
                self.error_x = (self.error_x + inc_x * drift) * 0.9985
                self.error_y = (self.error_y + inc_y * drift) * 0.9985
                if self.localization_error > 0.85:
                    scale = 0.85 / self.localization_error
                    self.error_x *= scale
                    self.error_y *= scale
                self._localization_errors.append(self.localization_error)
                self.pose_uncertainty_m = max(
                    0.05, min(0.85, self.pose_uncertainty_m +
                              0.0015 * self.config.localization_drift))
            if abs(t % self.config.sense_interval_s) < 1e-9:
                self.sense(t)
            if len(self.inspected) == len(self.checkpoints) and self.coverage() >= 0.95:
                self._elapsed_s = int(t)
                self._finished = True
                return
            if self.inspection_until is not None:
                self.robot_vx = self.robot_vy = 0.0
                conflict, conflict_distance, conflict_ttc = self._human_conflict(t)
                pause_threshold = min(
                    0.78, 0.62 * self.policy.desired_human_distance_m + 0.12)
                if self.inspection_checkpoint and self.inspection_interruptions.get(
                        self.inspection_checkpoint, 0):
                    pause_threshold = min(pause_threshold, 0.64)
                if self.inspection_until - t < 25:
                    pause_threshold = min(pause_threshold, 0.56)
                if (conflict is not None and
                        conflict_distance < pause_threshold and
                        conflict_ttc <= 2.8 and t < self.inspection_until):
                    self._interrupt_inspection(conflict, t)
                    self._maybe_record(second, t)
                    continue
                self.metrics["inspection_dwell_min"] += dt / 60.0
                if t + dt >= self.inspection_until:
                    checkpoint_id = self.inspection_checkpoint
                    if checkpoint_id:
                        self.inspected.add(checkpoint_id)
                        self.inspection_remaining_s.pop(checkpoint_id, None)
                        if checkpoint_id in self.blocked_checkpoint_ids:
                            self.recovered_checkpoint_ids.add(checkpoint_id)
                        if self.metrics["time_to_first_inspection_min"] is None:
                            self.metrics["time_to_first_inspection_min"] = (
                                self.inspection_until / 60.0)
                    self.inspection_until = None
                    self.inspection_checkpoint = None
                    self.target = None
                self._maybe_record(second, t)
                continue
            self.robot_vx = self.robot_vy = 0.0
            conflict, conflict_distance, conflict_ttc = self._human_conflict(t)
            escaping = self._escape_improves_separation(
                conflict, conflict_distance)
            must_yield = (conflict is not None and
                          conflict_distance < min(0.95, 0.74 * self.policy.desired_human_distance_m + 0.12) and
                          conflict_ttc <= 3.2 and not escaping)
            if must_yield:
                self._start_yield(t, "human")
            elif self.wait_started is not None:
                if conflict_distance > self.policy.desired_human_distance_m + 0.30:
                    if self._yield_clear_since is None:
                        self._yield_clear_since = t
                    elif t - self._yield_clear_since >= 3.0:
                        self._end_yield(t)
                        self._yield_clear_since = None
                else:
                    self._yield_clear_since = None
            if self.wait_started is not None:
                self.metrics["yield_wait_min"] += dt / 60.0
                self.current_yield_episode += dt
                if self._handle_wait_decision(t, conflict):
                    self._maybe_record(second, t)
                    continue
            if self.forced_wait_until > t:
                if conflict_distance > self.policy.desired_human_distance_m + 0.15:
                    self.metrics["yield_wait_min"] += dt / 60.0
                    self.metrics["idle_min"] += dt / 60.0
                    self._maybe_record(second, t)
                    continue
                self.forced_wait_until = t
            if self._suspended_target is not None and self.target is None:
                if t < self._refuge_until or conflict_distance <= self.policy.desired_human_distance_m + 0.15:
                    self.metrics["idle_min"] += dt / 60.0
                    self._maybe_record(second, t)
                    continue
                suspended = self._suspended_target
                self._suspended_target = None
                if suspended.kind == "checkpoint" and suspended.checkpoint_id:
                    restored = self._checkpoint_target(suspended.checkpoint_id, t)
                else:
                    traversable = self._planning_grid(avoid_humans=True)
                    dist, parent = self._dijkstra(traversable)
                    route = float(dist[suspended.cell[1], suspended.cell[0]])
                    restored = None
                    if math.isfinite(route):
                        path = self._path_from_parent(parent, suspended.cell)
                        restored = Target(suspended.kind, suspended.cell, path,
                                          suspended.checkpoint_id, suspended.score,
                                          route, self._route_risk(path), t)
                if restored:
                    self._set_target(restored, t)
            # Resume a paused inspection before choosing new work.  If the
            # checkpoint remains occupied for three minutes, defer it rather
            # than trapping the robot in a refuge indefinitely.
            if self.pending_resume_checkpoint and self.target is None:
                checkpoint_id = self.pending_resume_checkpoint
                if (self.pending_resume_since is not None and
                        t - self.pending_resume_since > 180):
                    self.pending_resume_checkpoint = None
                    self.pending_resume_since = None
                    self._defer_checkpoint(checkpoint_id, t,
                                           "inspection interruption")
                elif (conflict_distance > self.policy.desired_human_distance_m + 0.15 and
                        t >= self._next_resume_attempt_s):
                    self._next_resume_attempt_s = t + 10.0
                    resume_target = self._checkpoint_target(checkpoint_id, t)
                    if resume_target:
                        self._set_target(resume_target, t)
                    else:
                        self.metrics["idle_min"] += dt / 60.0
                        self._maybe_record(second, t)
                        continue
                else:
                    self.metrics["idle_min"] += dt / 60.0
                    self._maybe_record(second, t)
                    continue
            # Re-evaluate periodically so newly discovered checkpoints and
            # stale routes can change the plan.
            controller_due = (
                self.controller is not None and self.target is not None and
                self.wait_started is None and
                t - getattr(self.controller, "last_decision_s", -999.0) >=
                getattr(self.controller, "decision_interval_s", 1e18))
            if (controller_due or
                    (self.target is None and
                    t - self.last_failed_decision_s >= 15) or
                    (self.target is not None and
                     self.target.kind == "frontier" and
                     (t - self.last_decision_s >= 35 and
                      (self.target.route_risk >= 0.99 or
                       len(self.discovered) > self.discovered_at_decision)))):
                new_target = self._choose_target(t)
                if new_target:
                    if (self.target and
                            (new_target.cell != self.target.cell or
                             new_target.checkpoint_id != self.target.checkpoint_id)):
                        self.metrics["replans"] += 1
                    self._set_target(new_target, t)
                elif self.target is None and self.forced_wait_until > t:
                    self.metrics["idle_min"] += dt / 60.0
                    self._maybe_record(second, t)
                    continue
                elif self.target is None:
                    self.last_failed_decision_s = t
                    revisit = self._revisit_target(t)
                    if revisit:
                        self._set_target(revisit, t)
                    else:
                        self.metrics["idle_min"] += dt / 60.0
                        if t - self.last_progress_s > 240 and t >= self.escalation_cooldown_until:
                            self.metrics["interventions"] += 1
                            self.metrics["escalations"] += 1
                            self.metrics["decision_outcomes_escalate"] += 1
                            self.metrics["no_progress_escalations"] += 1
                            self.escalation_cooldown_until = t + 300
                            self.error_x *= 0.3
                            self.error_y *= 0.3
                            self.last_progress_s = t
                        self._maybe_record(second, t)
                        continue
            if self.target is None:
                self.metrics["idle_min"] += dt / 60.0
                self._maybe_record(second, t)
                continue
            # Target arrival.
            target_x, target_y = cell_center(self.target.cell)
            target_distance = math.hypot(target_x - self.x, target_y - self.y)
            if self.target.kind == "checkpoint" and target_distance < 0.85:
                checkpoint_id = self.target.checkpoint_id
                human_near_checkpoint = (
                    self._predicted_track_clearance(target_x, target_y, t) < 0.85)
                if human_near_checkpoint:
                    self._start_yield(t, "human")
                    self.metrics["yield_wait_min"] += dt / 60.0
                    if self._handle_wait_decision(t, conflict):
                        self._maybe_record(second, t)
                        continue
                else:
                    self._start_inspection(checkpoint_id, t)
                    self._maybe_record(second, t)
                    continue
            if self.target.kind in ("frontier", "pull_aside", "revisit") and target_distance < 0.45:
                if self.target.kind == "frontier":
                    self.frontier_cooldown.append((self.target.cell, t + 180))
                self.target = None
                self.last_failed_decision_s = -999.0
                if self._suspended_target is not None:
                    self._refuge_until = t + 6.0
                if (self._suspended_target is not None and
                        not self.pending_resume_checkpoint and
                        t >= self._refuge_until):
                    suspended = self._suspended_target
                    self._suspended_target = None
                    if suspended.kind == "checkpoint" and suspended.checkpoint_id:
                        restored = self._checkpoint_target(suspended.checkpoint_id, t)
                    else:
                        traversable = self._planning_grid(avoid_humans=True)
                        dist, parent = self._dijkstra(traversable)
                        route = float(dist[suspended.cell[1], suspended.cell[0]])
                        restored = None
                        if math.isfinite(route):
                            path = self._path_from_parent(parent, suspended.cell)
                            restored = Target(suspended.kind, suspended.cell, path,
                                              suspended.checkpoint_id, suspended.score,
                                              route, self._route_risk(path), t)
                    if restored:
                        self._set_target(restored, t)
                self._maybe_record(second, t)
                continue
            # Advance along path, skipping reached waypoints.
            while self.path_index < len(self.target.path):
                wx, wy = cell_center(self.target.path[self.path_index])
                if math.hypot(wx - self.x, wy - self.y) < 0.28:
                    self.path_index += 1
                else:
                    break
            if self.path_index >= len(self.target.path):
                if self.target.kind == "checkpoint":
                    # Treat path exhaustion near the checkpoint as arrival;
                    # otherwise force a fresh decision.
                    if target_distance < 1.25 and self.target.checkpoint_id:
                        self._start_inspection(self.target.checkpoint_id, t)
                    else:
                        self.target = None
                else:
                    if self.target.kind == "frontier":
                        self.frontier_cooldown.append(
                            (self.target.cell, t + 180))
                    self.target = None
                    self.last_failed_decision_s = -999.0
                self._maybe_record(second, t)
                continue
            wx, wy = cell_center(self.target.path[self.path_index])
            dx, dy = wx - self.x, wy - self.y
            distance = math.hypot(dx, dy)
            base_speed = self.config.robot_speed_mps * self.policy.speed_factor
            speed = base_speed
            if conflict is not None and conflict_ttc <= 5.0:
                # Every policy has the same physical safety layer; policies
                # differ in desired clearance, yield threshold, and nominal
                # speed.  Speed falls smoothly as predicted clearance/TTC
                # shrink.  A verified pull-aside escape is capped, not
                # exempted.
                clearance_span = max(
                    0.35, self.policy.yield_distance_m + 0.55 - 0.52)
                clearance_factor = max(
                    0.12, min(1.0, (conflict_distance - 0.52) / clearance_span))
                ttc_factor = max(0.18, min(1.0, conflict_ttc / 4.0))
                speed *= min(clearance_factor, ttc_factor)
                if escaping:
                    speed = min(speed, 0.34 * base_speed)
                if speed < 0.92 * base_speed:
                    self.metrics["safety_slowdown_min"] += dt / 60.0
            if self.localization_error > 0.45:
                speed *= (0.82 if self.policy.name in
                          ("risk_adaptive", "hybrid", "learned_mlp") else 0.90)
            next_cell = self.target.path[self.path_index]
            if self.belief[next_cell[1], next_cell[0]] == UNKNOWN:
                speed *= 0.55
            step = min(distance, speed * dt)
            nx = self.x + dx / distance * step
            ny = self.y + dy / distance * step
            # Last-resort swept safety check on the actual intended step.
            # Path-level prediction can miss corner cutting; the physical
            # safety layer checks the segment the robot is about to drive.
            intended_clearance = float("inf")
            for track in self.tracks.values():
                age = max(0.0, t - track.last_seen_s)
                if age > 12:
                    continue
                human_start = (track.x + track.vx * age,
                               track.y + track.vy * age)
                human_end = (human_start[0] + track.vx * dt,
                             human_start[1] + track.vy * dt)
                clearance, _ = segment_min_distance(
                    (self.x, self.y), (nx, ny), human_start, human_end)
                intended_clearance = min(
                    intended_clearance,
                    clearance - 0.32 * track.uncertainty_m)
            if intended_clearance < 0.55 and not escaping:
                self._start_yield(t, "human")
                self.metrics["yield_wait_min"] += dt / 60.0
                self.robot_vx = self.robot_vy = 0.0
                self._maybe_record(second, t)
                continue
            proposed_cell = cell_of_xy(nx, ny)
            current_blocked = cell_of_xy(self.x, self.y) in self.true_blocked
            if (not self._segment_static_clear(self.x, self.y, nx, ny) and
                    not (current_blocked and proposed_cell not in self.true_blocked)):
                # The local safety layer normally stops before the robot
                # centre enters a blocked cell.  Contact is reserved for
                # high localization error, where belief and true pose are
                # materially misaligned.
                if (t - self._last_safety_stop_s >= 10.0 or
                        proposed_cell != self._last_safety_stop_cell):
                    self.metrics["safety_stops"] += 1
                    self._safety_stop_streak += 1
                    self._last_safety_stop_s = t
                    self._last_safety_stop_cell = proposed_cell
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        cell = (proposed_cell[0] + dx, proposed_cell[1] + dy)
                        if 0 <= cell[0] < WIDTH and 0 <= cell[1] < HEIGHT:
                            self._safety_blocked_until[cell] = t + 180.0
                if self.localization_error > 0.80 and speed > 0.45:
                    # Local obstacle sensing normally stops the robot before
                    # contact.  Static contact is reserved for extreme pose
                    # error at speed, not routine map misalignment.
                    self.metrics["static_collisions"] += 1
                    self.metrics["collisions"] += 1
                    self.metrics["interventions"] += 1
                    self.metrics["collision_interventions"] += 1
                    self.metrics["deployment_ending_failure"] = 1
                    self.metrics["safety_gate_pass"] = 0
                    self.metrics["collision_stop_min"] = t / 60.0
                    self._collision_stop = True
                    self._elapsed_s = int(t)
                    self._finished = True
                    return
                elif (self._safety_stop_streak >= 3 and
                        t >= self.escalation_cooldown_until):
                    self.metrics["interventions"] += 1
                    self.metrics["escalations"] += 1
                    self.metrics["safety_escalations"] += 1
                    self.metrics["decision_outcomes_escalate"] += 1
                    self.escalation_cooldown_until = t + 300
                    self._safety_stop_streak = 0
                    self._safety_blocked_until.clear()
                    self.frontier_cooldown.clear()
                self.metrics["recovery_min"] += 0.25
                if proposed_cell in self.latent.change_cells[:self.config.change_cells]:
                    if proposed_cell not in self._stale_cells_seen:
                        self._stale_cells_seen.add(proposed_cell)
                        self.metrics["stale_belief_events"] += 1
                    self.metrics["dynamic_change_observed"] = 1
                self.sense(t)
                self.error_x *= 0.3
                self.error_y *= 0.3
                if self.target and self.target.kind == "frontier":
                    self.frontier_cooldown.append((self.target.cell, t + 180))
                elif self.target and self.target.kind == "checkpoint" and self.target.checkpoint_id:
                    self.deferred_until[self.target.checkpoint_id] = t + 60
                self.target = None
                self.last_failed_decision_s = t
                self.robot_vx = self.robot_vy = 0.0
                self._maybe_record(second, t)
                continue
            current_cell = cell_of_xy(self.x, self.y)
            if self.visit_count[current_cell[1], current_cell[0]] > 1:
                self.metrics["revisit_distance_m"] += step
            self.robot_vx = (nx - self.x) / dt
            self.robot_vy = (ny - self.y) / dt
            self.x, self.y = nx, ny
            self._safety_stop_streak = 0
            self.metrics["distance_m"] += step
            new_cell = cell_of_xy(self.x, self.y)
            if new_cell != current_cell:
                self.visit_count[new_cell[1], new_cell[0]] += 1
            if self.target.kind in ("frontier", "pull_aside", "revisit"):
                self.metrics["exploration_travel_min"] += dt / 60.0
            else:
                self.metrics["inspection_travel_min"] += dt / 60.0
            if math.hypot(self.x - self.last_progress_pos[0],
                          self.y - self.last_progress_pos[1]) > 2.0:
                self.last_progress_pos = (self.x, self.y)
                self.last_progress_s = t
            self._maybe_record(second, t)
        self._elapsed_s = total_seconds
        self._finished = True

    def finish(self) -> MissionResult:
        if self._result is not None:
            return self._result
        if not self._finished:
            self.run_until(self.config.mission_minutes * 60)
        elapsed = self._elapsed_s
        self._record_swept_safety(float(elapsed))
        self._end_yield(float(elapsed))
        self.sense(float(elapsed))
        self._record_trajectory(float(elapsed))
        self._record_frame(float(elapsed))
        self._finalize_metrics(elapsed, self._localization_errors)
        self._finalized = True
        self._result = MissionResult(
            layout_id=self.layout.layout_id,
            replication=self.latent.replication,
            seed=self.latent.seed,
            scenario_id=self.latent.scenario_id,
            policy=self.policy.name,
            config={
                "mission_minutes": self.config.mission_minutes,
                "sensor_radius_m": self.config.sensor_radius_m,
                "localization_drift": self.config.localization_drift,
                "human_count": self.config.human_count,
                "change_cells": self.config.change_cells,
                "inspection_seconds": self.config.inspection_seconds,
                "motion_dt_s": self.config.motion_dt_s,
                "track_interval_s": self.config.track_interval_s,
            },
            metrics=self.metrics,
            trajectory=self.trajectory,
            frames=self.frames,
        )
        return self._result

    def run(self) -> MissionResult:
        return self.finish()

    def _maybe_record(self, second: int, t: float) -> None:
        if t > 0 and abs(t % 60.0) < 1e-9:
            self._record_trajectory(t)
        if self.record_frames and t > 0 and abs(t % 50.0) < 1e-9:
            self._record_frame(t)

    def _finalize_metrics(self, elapsed: int,
                          localization_errors: list[float]) -> None:
        metrics = self.metrics
        metrics["elapsed_minutes"] = elapsed / 60.0
        metrics["coverage_final"] = self.coverage()
        observed_cells = int(np.sum(self.belief != UNKNOWN))
        metrics["observed_area_m2"] = observed_cells * CELL_M**2
        metrics["new_area_m2"] = self._observed_reachable_count * CELL_M**2
        accuracy, false_free, false_blocked = self._map_accuracy()
        metrics["map_accuracy"] = accuracy
        metrics["false_free_rate"] = false_free
        metrics["false_blocked_rate"] = false_blocked
        metrics["checkpoints_discovered"] = len(self.discovered)
        metrics["checkpoints_inspected"] = len(self.inspected)
        metrics["checkpoint_discovery_rate"] = (
            len(self.discovered) / len(self.checkpoints))
        metrics["checkpoint_inspection_rate"] = (
            len(self.inspected) / len(self.checkpoints))
        metrics["distance_per_new_area_m_per_m2"] = (
            metrics["distance_m"] / metrics["new_area_m2"]
            if metrics["new_area_m2"] else None)
        metrics["revisit_share"] = (
            metrics["revisit_distance_m"] / metrics["distance_m"]
            if metrics["distance_m"] else 0.0)
        metrics["productive_inspection_share"] = (
            metrics["inspection_dwell_min"] / self.config.mission_minutes)
        metrics["blocked_checkpoints"] = len(self.blocked_checkpoint_ids)
        metrics["recovered_blocked_checkpoints"] = len(
            self.recovered_checkpoint_ids)
        metrics["abandoned_discovered_checkpoints"] = len(
            self.discovered - self.inspected)
        metrics["undiscovered_checkpoints"] = len(
            set(self.checkpoints) - self.discovered)
        if localization_errors:
            metrics["localization_error_mean_m"] = statistics.fmean(
                localization_errors)
            metrics["localization_error_p95_m"] = float(
                np.percentile(localization_errors, 95))
            metrics["localization_error_max_m"] = max(localization_errors)
        for threshold in (50, 80, 90, 95):
            reached = next(
                (point["minute"] for point in self.trajectory
                 if point["coverage"] >= threshold / 100.0), None)
            metrics[f"time_to_{threshold}pct_coverage_min"] = reached
            metrics[f"reached_{threshold}pct_coverage"] = int(reached is not None)
        # Round floats for stable CSV/JSON while preserving useful precision.
        for key, value in list(metrics.items()):
            if isinstance(value, float):
                metrics[key] = round(value, 6)


def simulate_mission(layout_id: str, replication: int, policy_name: str,
                     config: ExplorationConfig | None = None,
                     latent: LatentScenario | None = None,
                     record_frames: bool = False) -> MissionResult:
    config = config or ExplorationConfig()
    latent = latent or generate_latent(layout_id, replication,
                                       config.mission_minutes)
    simulator = ExplorationSimulator(
        get_layout(layout_id), latent, POLICIES[policy_name], config,
        record_frames=record_frames)
    return simulator.run()


def simulate_layout_mission(layout: Layout, latent: LatentScenario,
                            policy_name: str,
                            config: ExplorationConfig | None = None,
                            controller=None,
                            record_frames: bool = False) -> MissionResult:
    config = config or ExplorationConfig()
    simulator = ExplorationSimulator(
        layout, latent, POLICIES[policy_name], config,
        record_frames=record_frames)
    simulator.controller = controller
    result = simulator.run()
    # Controller-managed policies report their own label even though the
    # physical safety parameters come from a named Policy object.
    if controller is not None and getattr(controller, "policy_label", None):
        result.policy = controller.policy_label
    return result


def _bootstrap_mean(values: list[float], seed: int,
                    samples: int = 1200) -> tuple[float, float]:
    clean = np.asarray([value for value in values if value is not None
                        and math.isfinite(value)], dtype=float)
    if clean.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.choice(clean, size=(samples, clean.size), replace=True)
    means = np.sort(draws.mean(axis=1))
    return (float(means[int(0.025 * samples)]),
            float(means[min(samples - 1, int(0.975 * samples))]))


def _wilson(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    z = 1.96
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total +
                           z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


SUMMARY_METRICS = (
    "safety_stops", "pull_aside_events",
    "coverage_final", "map_accuracy", "false_free_rate", "false_blocked_rate", "elapsed_minutes",
    "checkpoints_discovered", "checkpoints_inspected",
    "checkpoint_discovery_rate", "checkpoint_inspection_rate",
    "time_to_first_inspection_min", "distance_m",
    "distance_per_new_area_m_per_m2", "revisit_share",
    "exploration_travel_min", "inspection_travel_min",
    "inspection_dwell_min", "yield_wait_min", "productive_inspection_share",
    "collisions", "near_misses", "min_human_distance_m", "yield_count",
    "unnecessary_wait_min", "checkpoint_deferrals",
    "abandoned_discovered_checkpoints", "replans", "stale_belief_events",
    "localization_error_mean_m", "localization_error_p95_m",
    "interventions", "escalations",
    "time_to_50pct_coverage_min", "time_to_80pct_coverage_min",
    "time_to_90pct_coverage_min", "time_to_95pct_coverage_min",
    "blocked_checkpoints", "recovered_blocked_checkpoints",
    "undiscovered_checkpoints", "human_blocked_events", "recovery_min",
    "idle_min", "human_collisions", "static_collisions",
    "brief_yield_wait_min", "frontier_targets", "checkpoint_targets",
    "human_encounters", "inspection_pauses", "inspection_resumes",
    "human_avoidance_events", "safety_slowdown_min",
    "collision_interventions", "persistent_blockage_escalations",
    "no_progress_escalations", "safety_escalations",
    "min_time_to_collision_s", "deployment_ending_failure",
    "safety_gate_pass", "collision_stop_min",
)


def summarize_results(results: list[MissionResult]) -> dict:
    summary: dict[str, dict] = {}
    for policy in POLICY_ORDER:
        rows = [result for result in results if result.policy == policy]
        if not rows:
            continue
        item: dict[str, object] = {"missions": len(rows)}
        for metric in SUMMARY_METRICS:
            values = [result.metrics.get(metric) for result in rows]
            clean = [float(value) for value in values
                     if value is not None and math.isfinite(float(value))]
            item[metric] = statistics.fmean(clean) if clean else None
            item[f"{metric}_n"] = len(clean)
            low, high = _bootstrap_mean(
                clean, seed=hash((policy, metric)) & 0xFFFFFFFF)
            item[f"{metric}_bootstrap95"] = [low, high]
        for threshold in (50, 80, 90, 95):
            successes = sum(result.metrics[f"reached_{threshold}pct_coverage"]
                            for result in rows)
            item[f"reached_{threshold}pct_coverage_rate"] = successes / len(rows)
            item[f"reached_{threshold}pct_coverage_wilson95"] = list(
                _wilson(successes, len(rows)))
        collision_free = sum(1 for result in rows
                             if result.metrics["collisions"] == 0)
        item["collision_free_rate"] = collision_free / len(rows)
        item["collision_free_wilson95"] = list(
            _wilson(collision_free, len(rows)))
        item["checkpoints_inspected_total"] = sum(
            result.metrics["checkpoints_inspected"] for result in rows)
        item["checkpoints_total"] = sum(
            result.metrics["checkpoints_total"] for result in rows)
        item["pooled_checkpoint_inspection_rate"] = (
            item["checkpoints_inspected_total"] / item["checkpoints_total"])
        item["pooled_checkpoint_inspection_wilson95"] = list(_wilson(
            item["checkpoints_inspected_total"], item["checkpoints_total"]))
        summary[policy] = item
    return summary


def paired_deltas(results: list[MissionResult]) -> dict:
    by_key = {(result.layout_id, result.replication, result.policy): result
              for result in results}
    output = {}
    comparisons = (("risk_adaptive", "nearest_wait"),
                   ("risk_adaptive", "info_reroute"),
                   ("info_reroute", "nearest_wait"))
    for left, right in comparisons:
        pairs = []
        for layout in all_layouts():
            replications = sorted({result.replication for result in results
                                   if result.layout_id == layout.layout_id})
            for replication in replications:
                a = by_key.get((layout.layout_id, replication, left))
                b = by_key.get((layout.layout_id, replication, right))
                if a and b:
                    pairs.append((a, b))
        item = {"pairs": len(pairs)}
        for metric in SUMMARY_METRICS:
            deltas = []
            for a, b in pairs:
                av, bv = a.metrics.get(metric), b.metrics.get(metric)
                if av is not None and bv is not None:
                    deltas.append(float(av) - float(bv))
            item[metric] = statistics.fmean(deltas) if deltas else None
            item[f"{metric}_n"] = len(deltas)
            low, high = _bootstrap_mean(
                deltas, seed=hash((left, right, metric)) & 0xFFFFFFFF)
            item[f"{metric}_bootstrap95"] = [low, high]
        output[f"{left}_minus_{right}"] = item
    return output


def trajectory_summary(results: list[MissionResult]) -> dict:
    output = {}
    for policy in POLICY_ORDER:
        rows = [result for result in results if result.policy == policy]
        minutes = sorted({point["minute"] for result in rows
                          for point in result.trajectory})
        series = []
        for minute in minutes:
            points = []
            for result in rows:
                eligible = [point for point in result.trajectory
                            if point["minute"] <= minute + 0.001]
                if eligible:
                    points.append(eligible[-1])
            if points:
                series.append({
                    "minute": minute,
                    "coverage": statistics.fmean(
                        point["coverage"] for point in points),
                    "checkpoints_discovered": statistics.fmean(
                        point["checkpoints_discovered"] for point in points),
                    "checkpoints_inspected": statistics.fmean(
                        point["checkpoints_inspected"] for point in points),
                    "belief_accuracy": statistics.fmean(
                        point["belief_accuracy"] for point in points),
                })
        output[policy] = series
    return output


def decision_outcome_summary(results: list[MissionResult]) -> list[dict]:
    rows = []
    for policy in POLICY_ORDER:
        subset = [result for result in results if result.policy == policy]
        if not subset:
            continue
        for outcome in ("wait", "reroute", "defer", "escalate"):
            rows.append({
                "policy": policy,
                "outcome": outcome,
                "events_per_mission": statistics.fmean(
                    result.metrics[f"decision_outcomes_{outcome}"]
                    for result in subset),
                "events_total": sum(
                    result.metrics[f"decision_outcomes_{outcome}"]
                    for result in subset),
            })
    return rows


def sensitivity_paired_deltas(
        sensitivity_results: dict[str, dict[str, list[MissionResult]]],
        base_levels: dict[str, object]) -> dict:
    """Matched level-minus-base deltas using common latent scenarios."""
    metrics = ("coverage_final", "checkpoints_inspected", "yield_wait_min",
               "near_misses", "collisions", "safety_gate_pass",
               "interventions", "map_accuracy", "distance_m")
    output = {}
    for parameter, levels in sensitivity_results.items():
        base_label = str(base_levels[parameter])
        base = {(r.layout_id, r.replication, r.policy): r
                for r in levels[base_label]}
        output[parameter] = {}
        for label, results in levels.items():
            output[parameter][label] = {}
            for policy in POLICY_ORDER:
                pairs = [(r, base[(r.layout_id, r.replication, r.policy)])
                         for r in results if r.policy == policy
                         and (r.layout_id, r.replication, r.policy) in base]
                item = {"pairs": len(pairs)}
                for metric in metrics:
                    deltas = [float(a.metrics[metric]) - float(b.metrics[metric])
                              for a, b in pairs
                              if a.metrics.get(metric) is not None
                              and b.metrics.get(metric) is not None]
                    item[metric] = statistics.fmean(deltas) if deltas else None
                    low, high = _bootstrap_mean(
                        deltas, seed=hash((parameter, label, policy, metric)) & 0xFFFFFFFF)
                    item[f"{metric}_bootstrap95"] = [low, high]
                output[parameter][label][policy] = item
    return output


def run_experiment(replications: int, config: ExplorationConfig,
                   layouts: Iterable[str] | None = None) -> list[MissionResult]:
    layout_ids = list(layouts or [layout.layout_id for layout in all_layouts()])
    results = []
    for layout_id in layout_ids:
        for replication in range(replications):
            latent = generate_latent(layout_id, replication,
                                     config.mission_minutes)
            for policy in POLICY_ORDER:
                results.append(simulate_mission(
                    layout_id, replication, policy, config, latent))
    return results


SENSITIVITY_LEVELS = {
    "sensor_radius_m": (3.0, 4.0, 5.0),
    "localization_drift": (0.5, 1.0, 1.8),
    "human_count": (2, 4, 7),
    "change_cells": (0, 3, 6),
}


def sensitivity_config(base: ExplorationConfig, parameter: str,
                       level: float | int) -> ExplorationConfig:
    return replace(base, **{parameter: level})
