"""90-day deployment simulation (Simulation v3).

Simulation v2 asked what happens over one shift.  v3 asks the deployment
question that follows: can an autonomous inspection deployment reach steady
state and pass Day 30 / 60 / 90 expansion gates over 90 operating days?

Design notes
------------
* The spatial layer is reused from v2: route distance, narrow-passage
  exposure, and checkpoint risk are sampled from the actual A* route matrix
  of each occupancy-grid layout in ``layouts.py``.
* The day layer is new: demand ramp and weekly seasonality, accumulating map
  staleness with scheduled refreshes, software releases with temporary
  regressions and strategy-specific rollback, a finite remote-operator queue,
  preventive and unplanned maintenance with repair delay and spare posture,
  diminishing-returns learning, and supervised versus limited-unattended
  operating phases with safety stops.
* Strategies are compared on paired latent scenarios: the same demand noise,
  task pool, incident uniforms, map-drift draws, release severities, and
  robot-failure draws are replayed under each deployment strategy.
* Incident probabilities, recovery rates, staffing, and costs are explicit
  planning assumptions for comparing deployment strategies.  They are not
  field measurements, not estimates of real-world prevalence, and not a
  production autonomy stack.  The model does not simulate LiDAR, SLAM,
  perception, vehicle dynamics, or human behavior.
"""
from __future__ import annotations

import heapq
import math
import statistics
from dataclasses import dataclass, field, replace

import numpy as np

from .analysis import bootstrap_mean_ci, wilson_interval
from .layouts import Layout, all_layouts, get_layout

CAUSES = (
    "dynamic_obstacle",
    "temporary_blockage",
    "localization_drift",
    "sensor_dropout",
    "connectivity_loss",
    "stale_map_unreachable",
    "software_regression",
)
BASE_SEED = 20261229
RELEASE_DAYS = (21, 45, 69)
# Weekly seasonality for seven-day operation, day 1 = Monday.
WEEKDAY_FACTORS = (1.06, 1.04, 1.00, 0.99, 0.93, 0.76, 0.68)


@dataclass(frozen=True)
class DeploymentConfig:
    days: int = 90
    mature_demand: float = 112.0       # scheduled tasks/day at full ramp (v2)
    max_tasks: int = 140               # latent task pool per day
    fleet_size: int = 3
    shift_minutes: float = 480.0
    priority_share: float = 0.22
    priority_sla_minutes: float = 60.0
    routine_sla_minutes: float = 120.0
    robot_speed_m_min: float = 39.0
    # Sensitivity knobs (headline values are the defaults).
    operator_delta: int = 0
    map_drift_multiplier: float = 1.0
    regression_multiplier: float = 1.0
    demand_multiplier: float = 1.0
    refresh_interval_multiplier: float = 1.0
    # Cost assumptions (planning values, documented in docs/v3-design.md).
    robot_platform_cost_per_day: float = 145.0
    operator_cost_per_hour: float = 48.0
    supervision_premium_per_day: float = 120.0
    map_refresh_cost: float = 450.0
    preventive_maintenance_cost: float = 180.0
    repair_parts_cost: float = 350.0
    release_management_cost: float = 600.0


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str
    # Demand ramp: (day, fraction of mature demand) anchor points.
    ramp_anchors: tuple[tuple[int, float], ...]
    supervised_until_day: int
    operators_early: int
    operators_late: int
    operator_switch_day: int
    release_operator_surge: bool
    map_refresh_interval_days: int
    map_refresh_residual: float        # staleness fraction remaining
    preventive_interval_days: int | None
    spare_robot: bool
    release_delay_days: int
    regression_exposure: float         # fraction of fleet exposed pre-rollback
    regression_days: int               # days until rollback/mitigation bites
    escalation_wait_min: float
    priority_escalation_wait_min: float
    recovery_bonus: float
    safety_speed_factor: float
    priority_dispatch: bool
    learning_strength: float           # max incident-rate reduction
    learning_tau_days: float
    findings_review_bonus: float

    def ramp_fraction(self, day: int) -> float:
        anchors = self.ramp_anchors
        if day <= anchors[0][0]:
            return anchors[0][1]
        for (d0, f0), (d1, f1) in zip(anchors, anchors[1:]):
            if day <= d1:
                return f0 + (f1 - f0) * (day - d0) / (d1 - d0)
        return anchors[-1][1]

    def operators(self, day: int) -> int:
        return (self.operators_early if day <= self.operator_switch_day
                else self.operators_late)

    def supervised(self, day: int) -> bool:
        return day <= self.supervised_until_day


CONSERVATIVE = Strategy(
    name="conservative",
    label="Conservative supervised ramp",
    ramp_anchors=((1, 0.32), (30, 0.55), (60, 0.78), (90, 0.92)),
    supervised_until_day=60,
    operators_early=2, operators_late=1, operator_switch_day=60,
    release_operator_surge=False,
    map_refresh_interval_days=21, map_refresh_residual=0.25,
    preventive_interval_days=30,
    spare_robot=False,
    release_delay_days=7, regression_exposure=0.7, regression_days=3,
    escalation_wait_min=8.0, priority_escalation_wait_min=6.0,
    recovery_bonus=0.05, safety_speed_factor=0.92,
    priority_dispatch=True,
    learning_strength=0.24, learning_tau_days=40.0,
    findings_review_bonus=0.06,
)

ACCELERATED = Strategy(
    name="accelerated",
    label="Accelerated unattended ramp",
    ramp_anchors=((1, 0.55), (30, 0.85), (60, 1.0), (90, 1.0)),
    supervised_until_day=30,
    operators_early=2, operators_late=1, operator_switch_day=30,
    release_operator_surge=False,
    map_refresh_interval_days=21, map_refresh_residual=0.35,
    preventive_interval_days=45,
    spare_robot=False,
    release_delay_days=0, regression_exposure=1.0, regression_days=5,
    escalation_wait_min=6.0, priority_escalation_wait_min=5.0,
    recovery_bonus=0.0, safety_speed_factor=1.0,
    priority_dispatch=True,
    learning_strength=0.18, learning_tau_days=55.0,
    findings_review_bonus=0.03,
)

ADAPTIVE_OPS = Strategy(
    name="adaptive_ops",
    label="Adaptive operations",
    ramp_anchors=((1, 0.45), (30, 0.72), (60, 0.92), (75, 1.0), (90, 1.0)),
    supervised_until_day=45,
    operators_early=2, operators_late=1, operator_switch_day=45,
    release_operator_surge=True,
    map_refresh_interval_days=10, map_refresh_residual=0.12,
    preventive_interval_days=21,
    spare_robot=True,
    release_delay_days=2, regression_exposure=0.35, regression_days=2,
    escalation_wait_min=6.5, priority_escalation_wait_min=3.5,
    recovery_bonus=0.07, safety_speed_factor=0.94,
    priority_dispatch=True,
    learning_strength=0.26, learning_tau_days=38.0,
    findings_review_bonus=0.12,
)

STRATEGIES = {s.name: s for s in (CONSERVATIVE, ACCELERATED, ADAPTIVE_OPS)}
STRATEGY_ORDER = ("conservative", "accelerated", "adaptive_ops")


# --------------------------------------------------------------------------
# Pure model components (unit-tested directly)
# --------------------------------------------------------------------------

def demand_for_day(day: int, strategy: Strategy, noise: float,
                   config: DeploymentConfig = DeploymentConfig()) -> int:
    """Scheduled tasks on a day: ramp x weekly seasonality x paired noise."""
    seasonal = WEEKDAY_FACTORS[(day - 1) % 7]
    expected = (config.mature_demand * config.demand_multiplier
                * strategy.ramp_fraction(day) * seasonal * noise)
    return int(max(8, min(config.max_tasks, round(expected))))


def learning_factor(day: int, strategy: Strategy) -> float:
    """Incident-rate multiplier from learning; bounded, diminishing returns."""
    reduction = strategy.learning_strength * (
        1.0 - math.exp(-max(0, day - 1) / strategy.learning_tau_days))
    return 1.0 - reduction


def update_map_staleness(staleness: float, drift_rate: float, draw: float,
                         config: DeploymentConfig = DeploymentConfig()
                         ) -> float:
    increment = drift_rate * config.map_drift_multiplier * (0.7 + 0.6 * draw)
    return min(1.0, staleness + increment)


def regression_level(day: int, severities: tuple[float, ...],
                     strategy: Strategy,
                     config: DeploymentConfig = DeploymentConfig()) -> float:
    """Active software-regression intensity on a day (0 = none).

    Each release carries a paired latent severity.  Strategies differ in
    adoption delay, exposed fleet fraction (canary versus full rollout),
    and days until rollback or mitigation removes the regression.
    """
    level = 0.0
    for release_day, severity in zip(RELEASE_DAYS, severities):
        adoption = release_day + strategy.release_delay_days
        age = day - adoption
        if 0 <= age < strategy.regression_days:
            decay = 1.0 - 0.55 * age / max(1, strategy.regression_days)
            level += (severity * strategy.regression_exposure * decay
                      * config.regression_multiplier)
    return level


def operator_queue_waits(requests: list[tuple[float, float]],
                         operators: int) -> list[float]:
    """FIFO remote-operator queue.

    ``requests`` are (arrival_min, hands_on_min) in request order.  Returns
    the queue wait for each request given finite operator capacity.  Wait is
    reported separately from hands-on operator minutes.
    """
    if operators < 1:
        raise ValueError("operators must be at least 1")
    available = [0.0] * operators
    waits = []
    for arrival, hands_on in requests:
        index = min(range(operators), key=lambda i: available[i])
        start = max(arrival, available[index])
        waits.append(start - arrival)
        available[index] = start + hands_on
    return waits


@dataclass(frozen=True)
class GateThresholds:
    day30_completion: float = 0.95
    day30_sla: float = 0.85
    day30_interventions_per_task: float = 0.16
    day30_auto_recovery: float = 0.80
    day60_completion: float = 0.97
    day60_sla: float = 0.90
    day60_interventions_per_task: float = 0.14
    day60_operator_min_per_completed: float = 1.5
    day60_availability: float = 0.95
    day90_completion: float = 0.98
    day90_sla: float = 0.90
    day90_interventions_per_task: float = 0.15
    day90_operator_min_per_completed: float = 1.5
    day90_cost_per_completed: float = 12.0
    day90_findings_acted_rate: float = 0.50


GATES = GateThresholds()


def evaluate_gates(windows: dict[str, dict[str, float]],
                   collisions_cumulative: dict[str, int],
                   thresholds: GateThresholds = GATES) -> dict[str, bool]:
    """Gate logic.  Safety (zero collisions) is absolute at every gate."""
    w30, w60, w90 = windows["day30"], windows["day60"], windows["day90"]
    day30 = (
        collisions_cumulative["day30"] == 0
        and w30["completion_rate"] >= thresholds.day30_completion
        and w30["sla_rate"] >= thresholds.day30_sla
        and w30["interventions_per_task"]
        <= thresholds.day30_interventions_per_task
        and w30["auto_recovery_rate"] >= thresholds.day30_auto_recovery)
    day60 = (
        collisions_cumulative["day60"] == 0
        and w60["completion_rate"] >= thresholds.day60_completion
        and w60["sla_rate"] >= thresholds.day60_sla
        and w60["interventions_per_task"]
        <= thresholds.day60_interventions_per_task
        and w60["operator_min_per_completed"]
        <= thresholds.day60_operator_min_per_completed
        and w60["availability"] >= thresholds.day60_availability)
    day90 = (
        collisions_cumulative["day90"] == 0
        and w90["completion_rate"] >= thresholds.day90_completion
        and w90["sla_rate"] >= thresholds.day90_sla
        and w90["interventions_per_task"]
        <= thresholds.day90_interventions_per_task
        and w90["operator_min_per_completed"]
        <= thresholds.day90_operator_min_per_completed
        and w90["cost_per_completed"]
        <= thresholds.day90_cost_per_completed
        and w90["findings_acted_rate"]
        >= thresholds.day90_findings_acted_rate)
    return {"day30": bool(day30), "day60": bool(day60),
            "day90": bool(day90), "all_gates": bool(day30 and day60 and day90)}


# --------------------------------------------------------------------------
# Paired latent scenarios
# --------------------------------------------------------------------------

_ROUTE_CACHE: dict[str, dict[str, np.ndarray]] = {}


def route_matrices(layout: Layout) -> dict[str, np.ndarray]:
    """Distance / narrow-fraction / checkpoint-risk matrices from v2 routes."""
    if layout.layout_id not in _ROUTE_CACHE:
        n = len(layout.checkpoints)
        distance = np.zeros((n, n))
        narrow = np.zeros((n, n))
        for i, origin in enumerate(layout.checkpoints):
            for j, destination in enumerate(layout.checkpoints):
                route = layout.route(origin.node_id, destination.node_id)
                distance[i, j] = max(route.distance_m, 6.0)
                narrow[i, j] = route.narrow_fraction
        _ROUTE_CACHE[layout.layout_id] = {
            "distance": distance,
            "narrow": narrow,
            "risk": np.array([c.risk for c in layout.checkpoints]),
        }
    return _ROUTE_CACHE[layout.layout_id]


@dataclass
class LatentScenario:
    layout_id: str
    replication: int
    seed: int
    task_uniforms: np.ndarray      # (days, max_tasks, causes, 3)
    origin_idx: np.ndarray         # (days, max_tasks)
    checkpoint_idx: np.ndarray
    priority_u: np.ndarray
    service_u: np.ndarray
    release_u: np.ndarray
    findings_u: np.ndarray
    acted_u: np.ndarray
    demand_noise: np.ndarray       # (days,)
    map_drift_u: np.ndarray
    failure_u: np.ndarray          # (days, 4 robots)
    repair_u: np.ndarray
    release_severities: tuple[float, ...]

    def fingerprint(self) -> tuple:
        return (self.layout_id, self.seed,
                float(self.task_uniforms.sum()),
                float(self.demand_noise.sum()),
                self.release_severities)


def generate_latent(layout: Layout, replication: int,
                    config: DeploymentConfig = DeploymentConfig()
                    ) -> LatentScenario:
    layout_index = [item.layout_id for item in all_layouts()].index(
        layout.layout_id)
    seed = BASE_SEED + layout_index * 1_000_000 + replication * 7919
    rng = np.random.default_rng(seed)
    days, pool = config.days, config.max_tasks
    n_checkpoints = len(layout.checkpoints)
    return LatentScenario(
        layout_id=layout.layout_id,
        replication=replication,
        seed=seed,
        task_uniforms=rng.random((days, pool, len(CAUSES), 3),
                                 dtype=np.float32),
        origin_idx=rng.integers(0, n_checkpoints, (days, pool)),
        checkpoint_idx=rng.integers(0, n_checkpoints, (days, pool)),
        priority_u=rng.random((days, pool), dtype=np.float32),
        service_u=rng.random((days, pool), dtype=np.float32),
        release_u=rng.random((days, pool), dtype=np.float32),
        findings_u=rng.random((days, pool), dtype=np.float32),
        acted_u=rng.random((days, pool), dtype=np.float32),
        demand_noise=np.exp(rng.normal(0.0, 0.07, days)),
        map_drift_u=rng.random(days),
        failure_u=rng.random((days, 4)),
        repair_u=rng.random((days, 4)),
        release_severities=tuple(
            float(min(1.0, max(0.0, value)))
            for value in rng.normal(0.45, 0.30, len(RELEASE_DAYS))),
    )


# --------------------------------------------------------------------------
# Deployment simulation
# --------------------------------------------------------------------------

@dataclass
class DeploymentResult:
    layout_id: str
    replication: int
    seed: int
    strategy: str
    daily: list[dict]
    pareto: dict[str, dict[str, float]]
    gates: dict[str, bool]
    gate_windows: dict[str, dict[str, float]]
    steady_state_day: int | None

    def totals(self) -> dict[str, float]:
        return _aggregate_days(self.daily)


def _aggregate_days(days: list[dict]) -> dict[str, float]:
    sums: dict[str, float] = {}
    for day in days:
        for key, value in day.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                sums[key] = sums.get(key, 0.0) + float(value)
    scheduled = sums.get("scheduled_tasks", 0.0)
    completed = sums.get("completed_tasks", 0.0)
    on_time = sums.get("on_time_tasks", 0.0)
    interventions = sums.get("interventions", 0.0)
    incidents = sums.get("incidents", 0.0)
    recovered = sums.get("recovered_incidents", 0.0)
    operator_min = sums.get("operator_min", 0.0)
    total_cost = sums.get("total_cost", 0.0)
    findings = sums.get("findings", 0.0)
    acted = sums.get("findings_acted", 0.0)
    operating_hours = sums.get("robot_operating_hours", 0.0)
    available = sums.get("available_robot_min", 0.0)
    scheduled_robot = sums.get("scheduled_robot_min", 0.0)
    wait_total = sums.get("operator_wait_min_total", 0.0)
    n = len(days)
    return {
        "days": n,
        "scheduled_tasks": scheduled,
        "completed_tasks": completed,
        "on_time_tasks": on_time,
        "completion_rate": completed / scheduled if scheduled else 0.0,
        "sla_rate": on_time / scheduled if scheduled else 0.0,
        "throughput_per_day": completed / n if n else 0.0,
        "incidents": incidents,
        "interventions": interventions,
        "interventions_per_task": interventions / scheduled if scheduled else 0.0,
        "interventions_per_operating_hour": (
            interventions / operating_hours if operating_hours else 0.0),
        "auto_recovery_rate": recovered / incidents if incidents else 1.0,
        "operator_min": operator_min,
        "operator_min_per_completed": (
            operator_min / completed if completed else math.inf),
        "operator_wait_min_total": wait_total,
        "operator_wait_min_per_intervention": (
            wait_total / interventions if interventions else 0.0),
        "operator_wait_p90_min": float(np.percentile(
            [d["operator_wait_p90_min"] for d in days if d["interventions"]],
            90)) if interventions else 0.0,
        "operator_fte": sums.get("operators", 0.0) / n if n else 0.0,
        "operator_utilization": (
            operator_min / (sums.get("operators", 0.0) * 480.0)
            if sums.get("operators") else 0.0),
        "collisions": sums.get("collisions", 0.0),
        "near_misses": sums.get("near_misses", 0.0),
        "safety_stops": sums.get("safety_stops", 0.0),
        "availability": available / scheduled_robot if scheduled_robot else 0.0,
        "map_staleness_mean": sums.get("map_staleness", 0.0) / n if n else 0.0,
        "map_refreshes": sums.get("map_refresh", 0.0),
        "regression_exposure_days": sum(
            1 for d in days if d["regression_level"] > 0.02),
        "regression_level_mean": (
            sums.get("regression_level", 0.0) / n if n else 0.0),
        "preventive_maintenance_events": sums.get(
            "preventive_maintenance", 0.0),
        "unplanned_failures": sums.get("unplanned_failures", 0.0),
        "downtime_charging_min": sums.get("downtime_charging_min", 0.0),
        "downtime_intervention_min": sums.get(
            "downtime_intervention_min", 0.0),
        "downtime_operator_wait_min": wait_total,
        "downtime_maintenance_min": sums.get("downtime_maintenance_min", 0.0),
        "downtime_repair_min": sums.get("downtime_repair_min", 0.0),
        "downtime_map_refresh_min": sums.get("downtime_map_refresh_min", 0.0),
        "downtime_safety_stop_min": sums.get("downtime_safety_stop_min", 0.0),
        "total_cost": total_cost,
        "cost_per_completed": total_cost / completed if completed else math.inf,
        "findings": findings,
        "findings_acted": acted,
        "findings_acted_rate": acted / findings if findings else 0.0,
    }


_BASE_DELAY = {  # (intercept, severity slope), adapted from the v2 engine
    "dynamic_obstacle": (0.7, 3.2),
    "temporary_blockage": (2.0, 11.0),
    "localization_drift": (1.5, 6.0),
    "sensor_dropout": (1.0, 5.0),
    "connectivity_loss": (1.5, 8.0),
    "stale_map_unreachable": (4.0, 14.0),
    "software_regression": (2.0, 9.0),
}
_RECOVERY = {
    "dynamic_obstacle": 0.94,
    "temporary_blockage": 0.78,
    "localization_drift": 0.82,
    "sensor_dropout": 0.78,
    "connectivity_loss": 0.84,
    "stale_map_unreachable": 0.32,
    "software_regression": 0.55,
}
_MAP_DRIFT_RATE = {"warehouse": 0.012, "construction": 0.026,
                   "industrial": 0.017}


def simulate_deployment(latent: LatentScenario, strategy: Strategy,
                        config: DeploymentConfig = DeploymentConfig()
                        ) -> DeploymentResult:
    layout = get_layout(latent.layout_id)
    routes = route_matrices(layout)
    refresh_interval = max(3, round(
        strategy.map_refresh_interval_days
        * config.refresh_interval_multiplier))
    staleness = 0.05
    days_since_refresh = 0
    days_since_maintenance = 0
    robot_down_until = [0] * 4       # day index when robot returns
    daily: list[dict] = []
    pareto: dict[str, dict[str, float]] = {
        cause: {"incidents": 0.0, "interventions": 0.0, "recovered": 0.0,
                "operator_min": 0.0, "delay_min": 0.0}
        for cause in CAUSES + ("robot_failure",)}

    for day in range(1, config.days + 1):
        idx = day - 1
        supervised = strategy.supervised(day)
        learn = learning_factor(day, strategy)
        regression = regression_level(
            day, latent.release_severities, strategy, config)
        operators = max(1, strategy.operators(day) + config.operator_delta)
        if strategy.release_operator_surge and regression > 0.02:
            operators += 1
        scheduled = demand_for_day(
            day, strategy, float(latent.demand_noise[idx]), config)

        # --- maintenance, failures, spare posture -------------------------
        preventive_today = (
            strategy.preventive_interval_days is not None
            and day > 1
            and days_since_maintenance >= strategy.preventive_interval_days)
        if preventive_today:
            days_since_maintenance = 0
        health_factor = 1.0 + 0.02 * days_since_maintenance
        failures_today = 0
        repair_downtime = 0.0
        for robot in range(config.fleet_size):
            if robot_down_until[robot] > day:
                continue
            failure_p = 0.010 * health_factor * (
                1.25 if layout.layout_id == "construction" else 1.0)
            if latent.failure_u[idx, robot] < failure_p:
                failures_today += 1
                repair_days = 1 + int(latent.repair_u[idx, robot] * 2.4)
                robot_down_until[robot] = day + repair_days
                repair_downtime += 480.0
                pareto["robot_failure"]["incidents"] += 1
                pareto["robot_failure"]["interventions"] += 1
                pareto["robot_failure"]["operator_min"] += 18.0
                pareto["robot_failure"]["delay_min"] += 60.0
        down_robots = sum(1 for robot in range(config.fleet_size)
                          if robot_down_until[robot] > day)
        robot_starts = []
        for robot in range(config.fleet_size):
            if robot_down_until[robot] > day:
                continue
            start_offset = 0.0
            if preventive_today and robot == (day % config.fleet_size):
                start_offset = 110.0    # staggered preventive maintenance
            robot_starts.append(start_offset)
        if strategy.spare_robot and down_robots:
            robot_starts.append(35.0)   # spare swaps in after checks
        if not robot_starts:
            robot_starts = [240.0]
        maintenance_downtime = 110.0 if preventive_today else 0.0

        # --- task pool for the day ----------------------------------------
        pool = slice(0, scheduled)
        origins = latent.origin_idx[idx, pool]
        checkpoints = latent.checkpoint_idx[idx, pool]
        distance = routes["distance"][origins, checkpoints]
        narrow = routes["narrow"][origins, checkpoints]
        checkpoint_risk = routes["risk"][checkpoints]
        priority = latent.priority_u[idx, pool] < config.priority_share
        service = 6.5 + 4.0 * latent.service_u[idx, pool]
        order = np.argsort(latent.release_u[idx, pool])
        release = np.empty(scheduled)
        release[order] = np.sort(latent.release_u[idx, pool]) * 420.0
        deadline = release + np.where(
            priority, config.priority_sla_minutes,
            config.routine_sla_minutes)
        deadline = np.minimum(deadline, config.shift_minutes + 60.0)

        # --- incident probabilities ---------------------------------------
        stale_factor = 0.45 + 1.8 * staleness
        supervised_factor = 0.82 if supervised else 1.12
        probs = np.empty((scheduled, len(CAUSES)))
        probs[:, 0] = 1.0 - np.exp(
            -0.0045 * layout.dynamic_density * supervised_factor
            * (1.0 + 1.8 * narrow) * distance)
        probs[:, 1] = np.minimum(0.24, 0.045 + 0.11 * narrow)
        probs[:, 2] = np.minimum(
            0.34, 0.070 * layout.localization_risk * checkpoint_risk
            * (0.75 + 0.9 * staleness) * (1.0 + 0.8 * regression))
        probs[:, 3] = 0.045 * (1.0 + 1.2 * regression)
        probs[:, 4] = np.minimum(
            0.22, 0.050 * layout.connectivity_risk
            * (1.0 + 0.7 * regression))
        probs[:, 5] = np.minimum(
            0.18, 0.030 * checkpoint_risk * stale_factor)
        probs[:, 6] = min(0.30, 0.16 * regression)
        probs *= learn
        probs = np.clip(probs, 0.0, 0.85)

        uniforms = latent.task_uniforms[idx, pool].astype(float)
        occurrence = uniforms[:, :, 0] < probs
        severity = uniforms[:, :, 1]
        recovery_u = uniforms[:, :, 2]

        threshold = np.where(
            priority, strategy.priority_escalation_wait_min,
            strategy.escalation_wait_min)[:, None]
        intercepts = np.array([_BASE_DELAY[c][0] for c in CAUSES])
        slopes = np.array([_BASE_DELAY[c][1] for c in CAUSES])
        base_delay = intercepts + slopes * severity
        recovery_p = np.clip(
            np.array([_RECOVERY[c] for c in CAUSES])
            + strategy.recovery_bonus * 0.5
            + (1.0 - learn) * 0.12 - 0.10 * regression, 0.0, 0.98)
        escalated = base_delay > threshold
        auto = recovery_u < recovery_p
        rescued = recovery_u < recovery_p + 0.22
        rec = auto | (escalated & rescued)
        delay = np.where(
            auto & ~escalated, base_delay,
            np.where(auto & escalated,
                     threshold + 0.45 * (base_delay - threshold),
                     np.where(escalated, threshold + 5.0 + 8.0 * severity,
                              base_delay + 4.0)))
        operator = np.where(
            auto & ~escalated, 0.0,
            np.where(auto & escalated, 6.0 + 5.0 * severity,
                     np.where(escalated, 11.0 + 11.0 * severity,
                              10.0 + 10.0 * severity)))
        delay = np.where(occurrence, delay, 0.0)
        operator = np.where(occurrence, operator, 0.0)
        intervention = occurrence & (escalated | ~auto)
        recovered = occurrence & rec

        # --- safety events --------------------------------------------------
        collision = np.zeros(scheduled, dtype=bool)
        near_miss = np.zeros(scheduled, dtype=bool)
        safety_factor = (0.45 if supervised else 1.0) * (
            0.55 if strategy.safety_speed_factor < 1.0 else 1.0)
        for cause_index in (0, 2, 3):
            sev = severity[:, cause_index]
            collision_p = (0.008 if cause_index == 0 else 0.005) \
                * safety_factor * (0.5 + sev)
            near_p = 0.05 * safety_factor * (0.5 + sev)
            hit = (occurrence[:, cause_index] & ~recovered[:, cause_index]
                   & (sev > 1.0 - collision_p))
            collision |= hit
            near_miss |= (occurrence[:, cause_index] & ~hit
                          & (sev > 1.0 - near_p))
        safety_stops = int(collision.sum()
                           + (near_miss & (severity[:, 0] > 0.985)).sum())

        incident_delay = delay.sum(axis=1)
        task_operator = operator.sum(axis=1)
        task_interventions = intervention.sum(axis=1)
        unrecovered_severe = (
            (occurrence & ~recovered
             & ((delay > 18.0)
                | (np.arange(len(CAUSES))[None, :] == 5)
                | (np.arange(len(CAUSES))[None, :] == 6))).any(axis=1))
        travel = distance / (config.robot_speed_m_min
                             * strategy.safety_speed_factor)
        cycle = travel + service + incident_delay + 1.0  # amortized charging

        # --- dispatch with finite robots and operator queue -----------------
        finish = np.full(scheduled, np.inf)
        waits = np.zeros(scheduled)
        operator_available = [0.0] * operators
        robot_heap = [(start, i) for i, start in enumerate(robot_starts)]
        heapq.heapify(robot_heap)
        pending: list[tuple] = []
        release_order = list(order)
        pointer = 0
        dispatched = 0
        guard = 0
        while dispatched < scheduled:
            guard += 1
            if guard > 10000:
                raise RuntimeError(f'dispatch guard day={day} scheduled={scheduled} dispatched={dispatched} pointer={pointer} pending={len(pending)} robot_heap={robot_heap} release_next={release[release_order[pointer]] if pointer < scheduled else None}')
            next_release = (release[release_order[pointer]]
                            if pointer < scheduled else math.inf)
            earliest_robot = robot_heap[0][0]
            now = max(next_release, earliest_robot) if not pending \
                else earliest_robot
            while pointer < scheduled and release[release_order[pointer]] <= now:
                task = int(release_order[pointer])
                if strategy.priority_dispatch:
                    key = (0 if priority[task] else 1, deadline[task], task)
                else:
                    key = (release[task], task)
                heapq.heappush(pending, (key, task))
                pointer += 1
            if not pending:
                continue
            robot_free, robot_id = heapq.heappop(robot_heap)
            _, task = heapq.heappop(pending)
            start = max(robot_free, release[task])
            # Interventions request operator help during the task; the
            # finite operator queue adds wait on top of hands-on minutes.
            wait_total = 0.0
            count = int(task_interventions[task])
            if count:
                hands_on_each = float(task_operator[task]) / count
                arrival = start + 0.4 * float(cycle[task])
                requests = [(arrival + 3.0 * k, hands_on_each)
                            for k in range(count)]
                # Inline queue update preserving operator state across tasks.
                for req_arrival, hands_on in requests:
                    op_index = min(range(operators),
                                   key=lambda i: operator_available[i])
                    op_start = max(req_arrival, operator_available[op_index])
                    wait_total += op_start - req_arrival
                    operator_available[op_index] = op_start + hands_on
            waits[task] = wait_total
            finish[task] = start + cycle[task] + wait_total
            heapq.heappush(robot_heap, (finish[task], robot_id))
            dispatched += 1

        failed = collision | unrecovered_severe
        incomplete = (~failed) & (finish > config.shift_minutes + 60.0)
        completed_mask = ~failed & ~incomplete
        on_time_mask = completed_mask & (finish <= deadline)
        findings_mask = completed_mask & (latent.findings_u[idx, pool] < 0.40)
        acted_probability = min(
            0.92, 0.42 + strategy.findings_review_bonus
            + (1.0 - learn) * 0.55)
        acted_mask = findings_mask & (
            latent.acted_u[idx, pool] < acted_probability)

        # --- Pareto accumulation -------------------------------------------
        for cause_index, cause in enumerate(CAUSES):
            row = pareto[cause]
            row["incidents"] += float(occurrence[:, cause_index].sum())
            row["interventions"] += float(intervention[:, cause_index].sum())
            row["recovered"] += float(recovered[:, cause_index].sum())
            row["operator_min"] += float(operator[:, cause_index].sum())
            row["delay_min"] += float(delay[:, cause_index].sum())

        # --- map refresh at end of day --------------------------------------
        refresh_today = days_since_refresh >= refresh_interval
        refresh_downtime = 0.0
        if refresh_today:
            staleness *= strategy.map_refresh_residual
            days_since_refresh = 0
            refresh_downtime = 30.0
        staleness_today = staleness
        staleness = update_map_staleness(
            staleness, _MAP_DRIFT_RATE[layout.layout_id],
            float(latent.map_drift_u[idx]), config)
        days_since_refresh += 1
        days_since_maintenance += 1

        # --- costs ------------------------------------------------------------
        robots_paid = config.fleet_size + (1 if strategy.spare_robot else 0)
        cost = (
            robots_paid * config.robot_platform_cost_per_day
            + operators * 8.0 * config.operator_cost_per_hour
            + (config.supervision_premium_per_day if supervised else 0.0)
            + (config.map_refresh_cost if refresh_today else 0.0)
            + (config.preventive_maintenance_cost if preventive_today else 0.0)
            + failures_today * config.repair_parts_cost
            + (config.release_management_cost
               if day - strategy.release_delay_days in RELEASE_DAYS else 0.0))
        completed = int(completed_mask.sum())
        interventions_today = int(task_interventions.sum()) + failures_today
        operator_min_today = float(task_operator.sum()) + 18.0 * failures_today
        wait_values = waits[task_interventions > 0]
        scheduled_robot_min = config.fleet_size * config.shift_minutes
        unavailable_min = (repair_downtime + maintenance_downtime
                           + refresh_downtime + 45.0 * safety_stops)
        daily.append({
            "day": day,
            "layout": layout.layout_id,
            "strategy": strategy.name,
            "supervised": supervised,
            "scheduled_tasks": scheduled,
            "completed_tasks": completed,
            "on_time_tasks": int(on_time_mask.sum()),
            "completion_rate": completed / scheduled,
            "sla_rate": float(on_time_mask.sum()) / scheduled,
            "incidents": int(occurrence.sum()) + failures_today,
            "recovered_incidents": int(recovered.sum()),
            "interventions": interventions_today,
            "operator_min": operator_min_today,
            "operator_wait_min_total": float(waits.sum()),
            "operator_wait_p90_min": (
                float(np.percentile(wait_values, 90)) if len(wait_values)
                else 0.0),
            "operators": operators,
            "collisions": int(collision.sum()),
            "near_misses": int(near_miss.sum()),
            "safety_stops": safety_stops,
            "map_staleness": staleness_today,
            "map_refresh": int(refresh_today),
            "regression_level": regression,
            "preventive_maintenance": int(preventive_today),
            "unplanned_failures": failures_today,
            "down_robots": down_robots,
            "available_robot_min": max(
                0.0, scheduled_robot_min - unavailable_min),
            "scheduled_robot_min": scheduled_robot_min,
            "robot_operating_hours": (
                len(robot_starts) * config.shift_minutes / 60.0),
            "downtime_charging_min": 2.2 * completed,
            "downtime_intervention_min": float(
                delay[intervention].sum()) if intervention.any() else 0.0,
            "downtime_maintenance_min": maintenance_downtime,
            "downtime_repair_min": repair_downtime,
            "downtime_map_refresh_min": refresh_downtime,
            "downtime_safety_stop_min": 45.0 * safety_stops,
            "findings": int(findings_mask.sum()),
            "findings_acted": int(acted_mask.sum()),
            "total_cost": cost,
            "cost_per_completed": cost / completed if completed else math.inf,
        })

    windows = {
        "day30": _aggregate_days(daily[16:30]),
        "day60": _aggregate_days(daily[46:60]),
        "day90": _aggregate_days(daily[60:90]),
    }
    collisions_cumulative = {
        "day30": sum(d["collisions"] for d in daily[:30]),
        "day60": sum(d["collisions"] for d in daily[:60]),
        "day90": sum(d["collisions"] for d in daily),
    }
    gates = evaluate_gates(windows, collisions_cumulative)
    return DeploymentResult(
        layout_id=layout.layout_id,
        replication=latent.replication,
        seed=latent.seed,
        strategy=strategy.name,
        daily=daily,
        pareto=pareto,
        gates=gates,
        gate_windows=windows,
        steady_state_day=_steady_state_day(daily),
    )


def _steady_state_day(daily: list[dict]) -> int | None:
    """First day a 14-day window meets steady-state criteria and holds.

    Criteria: completion >= 98.5%, SLA >= 94%, interventions/task <= 0.12,
    operator minutes/completed <= 1.25.  The window starting at that day and
    the following 14 days (or the remainder) must both satisfy them.
    """
    keys = ("scheduled_tasks", "completed_tasks", "on_time_tasks",
            "interventions", "operator_min")
    prefix = {key: np.concatenate(
        [[0.0], np.cumsum([d[key] for d in daily])]) for key in keys}

    def meets(start: int, end: int) -> bool:
        window = {key: prefix[key][end] - prefix[key][start] for key in keys}
        if not window["scheduled_tasks"] or not window["completed_tasks"]:
            return False
        return (
            window["completed_tasks"] / window["scheduled_tasks"] >= 0.985
            and window["on_time_tasks"] / window["scheduled_tasks"] >= 0.94
            and window["interventions"] / window["scheduled_tasks"] <= 0.12
            and window["operator_min"] / window["completed_tasks"] <= 1.25)

    for start in range(20, len(daily) - 13):
        if meets(start, start + 14):
            following_end = min(len(daily), start + 28)
            if following_end == start + 14 or meets(start + 14, following_end):
                return start + 1
    return None


# --------------------------------------------------------------------------
# Experiment orchestration and statistics
# --------------------------------------------------------------------------

def run_headline(replications_per_layout: int = 72,
                 config: DeploymentConfig = DeploymentConfig()
                 ) -> dict[str, list[DeploymentResult]]:
    results: dict[str, list[DeploymentResult]] = {
        name: [] for name in STRATEGY_ORDER}
    for layout in all_layouts():
        for replication in range(replications_per_layout):
            latent = generate_latent(layout, replication, config)
            for name in STRATEGY_ORDER:
                results[name].append(simulate_deployment(
                    latent, STRATEGIES[name], config))
    return results


def run_sensitivity(replications_per_layout: int = 18,
                    config: DeploymentConfig = DeploymentConfig()
                    ) -> dict[str, dict[str, dict[str, list[DeploymentResult]]]]:
    specs: dict[str, list[tuple[str, dict]]] = {
        "operator_staffing": [("-1 operator", {"operator_delta": -1}),
                              ("base", {}),
                              ("+1 operator", {"operator_delta": 1})],
        "map_drift": [("0.6x drift", {"map_drift_multiplier": 0.6}),
                      ("base", {}),
                      ("1.6x drift", {"map_drift_multiplier": 1.6})],
        "regression_severity": [
            ("0.5x severity", {"regression_multiplier": 0.5}),
            ("base", {}),
            ("1.8x severity", {"regression_multiplier": 1.8})],
        "demand_growth": [("0.9x demand", {"demand_multiplier": 0.9}),
                          ("base", {}),
                          ("1.1x demand", {"demand_multiplier": 1.1})],
    }
    def run_level(overrides: dict) -> dict[str, list[DeploymentResult]]:
        varied = replace(config, **overrides)
        per_strategy: dict[str, list[DeploymentResult]] = {
            name: [] for name in STRATEGY_ORDER}
        for layout in all_layouts():
            for replication in range(replications_per_layout):
                latent = generate_latent(layout, replication, varied)
                for name in STRATEGY_ORDER:
                    per_strategy[name].append(simulate_deployment(
                        latent, STRATEGIES[name], varied))
        return per_strategy

    base_results = run_level({})
    output: dict[str, dict[str, dict[str, list[DeploymentResult]]]] = {}
    for parameter, levels in specs.items():
        output[parameter] = {}
        for label, overrides in levels:
            output[parameter][label] = (
                base_results if label == "base" else run_level(overrides))
    return output


_SUMMARY_METRICS = (
    "scheduled_tasks", "completed_tasks", "completion_rate", "sla_rate",
    "throughput_per_day", "interventions_per_task",
    "interventions_per_operating_hour", "auto_recovery_rate",
    "operator_min_per_completed", "operator_wait_min_per_intervention",
    "operator_wait_p90_min", "operator_fte", "operator_utilization",
    "collisions", "near_misses", "safety_stops", "availability",
    "map_staleness_mean", "map_refreshes", "regression_exposure_days",
    "preventive_maintenance_events", "unplanned_failures",
    "downtime_charging_min", "downtime_intervention_min",
    "downtime_operator_wait_min", "downtime_maintenance_min",
    "downtime_repair_min", "downtime_map_refresh_min",
    "downtime_safety_stop_min", "total_cost", "cost_per_completed",
    "findings_acted_rate",
)


def _bootstrap_ci(values: list[float], seed: int,
                  samples: int = 1200) -> tuple[float, float]:
    """Deployment-level bootstrap CI for the mean (NumPy resampling)."""
    if not values:
        return (0.0, 0.0)
    array = np.asarray(values, dtype=float)
    if len(array) == 1:
        return (float(array[0]), float(array[0]))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), (samples, len(array)))
    means = array[indices].mean(axis=1)
    return (float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def summarize_deployments(results: list[DeploymentResult]) -> dict:
    """Pooled totals plus deployment-level bootstrap uncertainty.

    Resampling unit is the whole 90-day deployment, preserving day and task
    clustering inside it.
    """
    totals = [result.totals() for result in results]
    pooled_days = [day for result in results for day in result.daily]
    pooled = _aggregate_days(pooled_days)
    summary: dict[str, object] = {
        "deployments": len(results),
        "scheduled_tasks_total": pooled["scheduled_tasks"],
        "completed_tasks_total": pooled["completed_tasks"],
        "on_time_tasks_total": pooled["on_time_tasks"],
    }
    rate_metrics = {m for m in _SUMMARY_METRICS
                    if "rate" in m or "_per_" in m or m in (
                        "operator_fte", "operator_utilization",
                        "availability", "map_staleness_mean",
                        "throughput_per_day", "operator_wait_p90_min")}
    for metric in _SUMMARY_METRICS:
        values = [total[metric] for total in totals
                  if math.isfinite(total[metric])]
        summary[metric] = pooled[metric] if metric in rate_metrics else (
            statistics.fmean(values) if values else 0.0)
        summary[f"{metric}_deployment_bootstrap95"] = _bootstrap_ci(
            values, seed=BASE_SEED + sum(map(ord, metric)))
    for gate in ("day30", "day60", "day90", "all_gates"):
        passes = sum(result.gates[gate] for result in results)
        summary[f"gate_{gate}_pass_rate"] = passes / len(results)
        summary[f"gate_{gate}_pass_wilson95"] = wilson_interval(
            passes, len(results))
        summary[f"gate_{gate}_passes"] = passes
    steady = [result.steady_state_day for result in results
              if result.steady_state_day is not None]
    summary["steady_state_share"] = len(steady) / len(results)
    summary["steady_state_median_day"] = (
        float(statistics.median(steady)) if steady else None)
    summary["steady_state_p25_day"] = (
        float(np.percentile(steady, 25)) if steady else None)
    summary["steady_state_p75_day"] = (
        float(np.percentile(steady, 75)) if steady else None)
    mature = _aggregate_days(
        [day for result in results for day in result.daily[60:90]])
    summary["mature_completion_rate"] = mature["completion_rate"]
    summary["mature_sla_rate"] = mature["sla_rate"]
    summary["mature_interventions_per_task"] = mature["interventions_per_task"]
    summary["mature_operator_min_per_completed"] = (
        mature["operator_min_per_completed"])
    summary["mature_cost_per_completed"] = mature["cost_per_completed"]
    return summary


def paired_strategy_deltas(
        results: dict[str, list[DeploymentResult]]) -> dict[str, dict]:
    pairs = (("adaptive_ops", "conservative"),
             ("adaptive_ops", "accelerated"),
             ("conservative", "accelerated"))
    metrics = ("completion_rate", "sla_rate", "interventions_per_task",
               "operator_min_per_completed",
               "operator_wait_min_per_intervention", "cost_per_completed",
               "total_cost", "completed_tasks", "collisions",
               "safety_stops")
    output: dict[str, dict] = {}
    for left, right in pairs:
        left_by_key = {(r.layout_id, r.replication): r.totals()
                       for r in results[left]}
        right_by_key = {(r.layout_id, r.replication): r.totals()
                        for r in results[right]}
        keys = sorted(left_by_key.keys() & right_by_key.keys())
        if len(keys) != len(results[left]):
            raise ValueError("paired deployment sets do not match")
        entry: dict[str, dict] = {}
        for metric in metrics:
            deltas = [left_by_key[key][metric] - right_by_key[key][metric]
                      for key in keys]
            entry[metric] = {
                "mean_delta": statistics.fmean(deltas),
                "bootstrap95": _bootstrap_ci(
                    deltas, seed=BASE_SEED + sum(map(ord, metric + left))),
                "paired_deployments": len(keys),
            }
        for gate in ("day30", "day60", "day90", "all_gates"):
            left_gates = {(r.layout_id, r.replication): r.gates[gate]
                          for r in results[left]}
            right_gates = {(r.layout_id, r.replication): r.gates[gate]
                           for r in results[right]}
            deltas = [float(left_gates[key]) - float(right_gates[key])
                      for key in keys]
            entry[f"gate_{gate}_pass_rate"] = {
                "mean_delta": statistics.fmean(deltas),
                "bootstrap95": _bootstrap_ci(
                    deltas, seed=BASE_SEED + sum(map(ord, gate + left))),
                "paired_deployments": len(keys),
            }
        output[f"{left}_minus_{right}"] = entry
    return output


def failure_pareto(results: list[DeploymentResult]) -> list[dict]:
    totals: dict[str, dict[str, float]] = {}
    for result in results:
        for cause, row in result.pareto.items():
            aggregate = totals.setdefault(cause, {
                "incidents": 0.0, "interventions": 0.0, "recovered": 0.0,
                "operator_min": 0.0, "delay_min": 0.0})
            for key in aggregate:
                aggregate[key] += row[key]
    total_operator = sum(row["operator_min"] for row in totals.values())
    rows = [{"cause": cause, **row,
             "operator_min_share": (row["operator_min"] / total_operator
                                    if total_operator else 0.0),
             "operator_min_per_deployment": row["operator_min"] / len(results)}
            for cause, row in totals.items()]
    return sorted(rows, key=lambda row: row["operator_min"], reverse=True)


def weekly_trajectories(
        results: dict[str, list[DeploymentResult]]) -> dict[str, list[dict]]:
    """Mean weekly metrics per strategy across deployments."""
    output: dict[str, list[dict]] = {}
    for name, deployments in results.items():
        weeks = []
        for week in range(13):
            start = week * 7
            end = min(90, start + 7)
            days = [day for result in deployments
                    for day in result.daily[start:end]]
            agg = _aggregate_days(days)
            weeks.append({
                "week": week + 1,
                "day_start": start + 1,
                "day_end": end,
                "completion_rate": agg["completion_rate"],
                "sla_rate": agg["sla_rate"],
                "interventions_per_task": agg["interventions_per_task"],
                "operator_min_per_completed":
                    agg["operator_min_per_completed"],
                "operator_wait_min_per_intervention":
                    agg["operator_wait_min_per_intervention"],
                "cost_per_completed": agg["cost_per_completed"],
                "scheduled_per_day": agg["scheduled_tasks"] / len(deployments)
                / (end - start),
                "map_staleness_mean": agg["map_staleness_mean"],
            })
        output[name] = weeks
    return output
