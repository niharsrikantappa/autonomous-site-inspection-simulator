"""Discrete-event fleet-operations model for Simulation v2.

A shift is generated once from a seed (task releases, priorities, latent
incident draws, robot starting charge, and any degraded/failed robot), then
replayed under different policies and fleet sizes.  That paired design means
policy comparisons share the same exogenous workload instead of comparing
two unrelated random days.

Spatial quantities (route distance, narrow-passage exposure, bottleneck
identity) come from ``layouts.py``.  Incident occurrence and recovery are
stochastic operational assumptions documented in ``docs/v2-design.md``; they
are not sensor physics and are not estimates of real-world prevalence.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

from .layouts import Layout, get_layout

CAUSES = (
    "dynamic_obstacle",
    "temporary_blockage",
    "localization_drift",
    "sensor_dropout",
    "connectivity_loss",
    "stale_map_unreachable",
)


@dataclass(frozen=True)
class SimConfig:
    shift_minutes: float = 480.0
    tasks_per_shift: int = 112
    priority_share: float = 0.22
    robot_speed_m_min: float = 39.0          # 0.65 m/s
    service_minutes: tuple[float, float] = (6.5, 10.5)
    priority_sla_minutes: float = 60.0
    routine_sla_minutes: float = 120.0
    battery_drain_per_m: float = 0.035       # percentage points
    battery_drain_per_service_min: float = 0.25
    charge_rate_per_min: float = 1.1         # percentage points
    dock_capacity: int = 2
    operator_cost_per_hour: float = 48.0
    robot_fixed_cost_per_shift: float = 145.0
    energy_cost_per_charge_hour: float = 0.35
    dynamic_density: float = 1.0
    localization_quality: float = 1.0        # >1 means worse localization
    escalation_multiplier: float = 1.0


@dataclass(frozen=True)
class Policy:
    name: str
    label: str
    priority_aware: bool
    assignment_risk_weight: float
    battery_reserve_pct: float
    opportunistic_charge_pct: float
    charge_target_pct: float
    escalation_wait_min: float
    priority_escalation_wait_min: float
    reroute_probability: float
    safety_speed_factor: float
    recovery_bonus: float
    traffic_stagger: bool


BASELINE = Policy(
    name="baseline",
    label="Baseline FIFO policy",
    priority_aware=False,
    assignment_risk_weight=0.0,
    battery_reserve_pct=20.0,
    opportunistic_charge_pct=0.0,
    charge_target_pct=80.0,
    escalation_wait_min=8.0,
    priority_escalation_wait_min=8.0,
    reroute_probability=0.35,
    safety_speed_factor=1.0,
    recovery_bonus=0.0,
    traffic_stagger=False,
)

ADAPTIVE = Policy(
    name="adaptive",
    label="Adaptive deployment policy",
    priority_aware=True,
    assignment_risk_weight=1.0,
    battery_reserve_pct=30.0,
    opportunistic_charge_pct=45.0,
    charge_target_pct=86.0,
    escalation_wait_min=6.5,
    priority_escalation_wait_min=3.5,
    reroute_probability=0.78,
    safety_speed_factor=0.94,
    recovery_bonus=0.10,
    traffic_stagger=True,
)

POLICIES = {policy.name: policy for policy in (BASELINE, ADAPTIVE)}


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    checkpoint: str
    zone: str
    release_min: float
    deadline_min: float
    priority: bool
    service_min: float
    latent: dict[str, tuple[float, float, float]]  # cause -> occurrence, severity, recovery uniforms


@dataclass(frozen=True)
class ShiftScenario:
    layout_id: str
    seed: int
    tasks: tuple[TaskSpec, ...]
    starting_battery: tuple[float, ...]
    degraded_robot: int | None
    failed_robot: int | None
    failure_start_min: float
    failure_duration_min: float


@dataclass
class Incident:
    cause: str
    recovered: bool
    intervention: bool
    delay_min: float
    operator_min: float
    near_miss: bool = False
    collision: bool = False


@dataclass
class TaskResult:
    task_id: int
    checkpoint: str
    zone: str
    priority: bool
    release_min: float
    deadline_min: float
    start_min: float | None
    finish_min: float | None
    robot_id: int | None
    status: str  # completed, failed, incomplete
    on_time: bool
    travel_distance_m: float
    traffic_delay_min: float
    traffic_conflicts: int
    interventions: int
    operator_min: float
    incidents: list[Incident] = field(default_factory=list)


@dataclass
class Segment:
    """A timed spatial segment used only for the visual sample shift."""
    robot_id: int
    start_min: float
    end_min: float
    origin: str
    destination: str
    kind: str  # travel, service, charge, wait


@dataclass
class ShiftResult:
    layout_id: str
    seed: int
    policy: str
    fleet_size: int
    tasks: list[TaskResult]
    robot_busy_min: float
    charging_min: float
    failure_downtime_min: float
    intervention_downtime_min: float
    traffic_delay_min: float
    traffic_conflicts: int
    energy_charge_hours: float
    segments: list[Segment] = field(default_factory=list)

    @property
    def scheduled_tasks(self) -> int:
        return len(self.tasks)

    @property
    def completed_tasks(self) -> int:
        return sum(task.status == "completed" for task in self.tasks)

    @property
    def completed_by_shift_end(self) -> int:
        return sum(task.status == "completed" and task.finish_min is not None
                   and task.finish_min <= 480.0 for task in self.tasks)

    @property
    def on_time_tasks(self) -> int:
        return sum(task.on_time for task in self.tasks)

    @property
    def interventions(self) -> int:
        return sum(task.interventions for task in self.tasks)

    @property
    def operator_min(self) -> float:
        return sum(task.operator_min for task in self.tasks)

    @property
    def incidents(self) -> list[Incident]:
        return [incident for task in self.tasks for incident in task.incidents]

    def metrics(self, config: SimConfig = SimConfig()) -> dict[str, float]:
        completed = self.completed_tasks
        incidents = self.incidents
        cost = (
            self.fleet_size * config.robot_fixed_cost_per_shift
            + self.operator_min / 60.0 * config.operator_cost_per_hour
            + self.energy_charge_hours * config.energy_cost_per_charge_hour
        )
        return {
            "scheduled_tasks": float(self.scheduled_tasks),
            "completed_tasks": float(completed),
            "completed_by_shift_end": float(self.completed_by_shift_end),
            "completion_rate": completed / self.scheduled_tasks,
            "sla_rate": self.on_time_tasks / self.scheduled_tasks,
            "throughput_per_shift": float(self.completed_by_shift_end),
            "interventions": float(self.interventions),
            "interventions_per_task": self.interventions / self.scheduled_tasks,
            "interventions_per_operating_hour": (
                self.interventions / (self.fleet_size * config.shift_minutes / 60.0)),
            "incidents": float(len(incidents)),
            "auto_recovery_rate": (
                sum(i.recovered for i in incidents) / len(incidents)
                if incidents else 1.0),
            "collisions": float(sum(i.collision for i in incidents)),
            "near_misses": float(sum(i.near_miss for i in incidents)),
            "traffic_conflicts": float(self.traffic_conflicts),
            "traffic_delay_min": self.traffic_delay_min,
            "charging_min": self.charging_min,
            "failure_downtime_min": self.failure_downtime_min,
            "intervention_downtime_min": self.intervention_downtime_min,
            "downtime_min": (self.charging_min + self.failure_downtime_min
                             + self.intervention_downtime_min),
            "operator_min": self.operator_min,
            "operator_min_per_completed": (
                self.operator_min / completed if completed else math.inf),
            "total_cost": cost,
            "cost_per_completed": cost / completed if completed else math.inf,
            "robot_utilization": min(1.0, self.robot_busy_min / (
                self.fleet_size * config.shift_minutes)),
            "workload_ratio_including_overtime": self.robot_busy_min / (
                self.fleet_size * config.shift_minutes),
        }


def generate_scenario(layout: Layout, seed: int,
                      config: SimConfig = SimConfig()) -> ShiftScenario:
    """Generate one exogenous shift.  The same scenario is replayed paired."""
    rng = random.Random(seed)
    checkpoints = list(layout.checkpoints)
    weights = [checkpoint.risk for checkpoint in checkpoints]
    tasks: list[TaskSpec] = []
    # Releases are spread across the first seven hours, with modest bursts.
    release = 0.0
    mean_gap = 420.0 / config.tasks_per_shift
    for task_id in range(config.tasks_per_shift):
        release += rng.expovariate(1.0 / mean_gap)
        release = min(release, 430.0)
        checkpoint = rng.choices(checkpoints, weights=weights, k=1)[0]
        priority = rng.random() < config.priority_share
        sla = (config.priority_sla_minutes if priority
               else config.routine_sla_minutes)
        latent = {cause: (rng.random(), rng.random(), rng.random())
                  for cause in CAUSES}
        tasks.append(TaskSpec(
            task_id=task_id,
            checkpoint=checkpoint.node_id,
            zone=checkpoint.zone,
            release_min=release,
            deadline_min=min(config.shift_minutes, release + sla),
            priority=priority,
            service_min=rng.uniform(*config.service_minutes),
            latent=latent,
        ))
    tasks.sort(key=lambda task: task.release_min)
    tasks = [replace(task, task_id=index) for index, task in enumerate(tasks)]

    condition = rng.random()
    degraded = rng.randrange(4) if condition < 0.35 else None
    failed = rng.randrange(4) if 0.35 <= condition < 0.70 else None
    return ShiftScenario(
        layout_id=layout.layout_id,
        seed=seed,
        tasks=tuple(tasks),
        starting_battery=tuple(rng.uniform(78.0, 100.0) for _ in range(4)),
        degraded_robot=degraded,
        failed_robot=failed,
        failure_start_min=rng.uniform(90.0, 330.0),
        failure_duration_min=rng.uniform(35.0, 85.0),
    )


@dataclass
class _Robot:
    robot_id: int
    location: str
    available_min: float
    battery_pct: float
    busy_min: float = 0.0
    charging_min: float = 0.0
    failure_downtime_min: float = 0.0
    intervention_downtime_min: float = 0.0
    failure_counted: bool = False


def _incident_probability(cause: str, layout: Layout, route_distance: float,
                          narrow_fraction: float, checkpoint_risk: float,
                          config: SimConfig) -> float:
    if cause == "dynamic_obstacle":
        rate = 0.0038 * layout.dynamic_density * config.dynamic_density
        rate *= 1.0 + 1.8 * narrow_fraction
        return 1.0 - math.exp(-rate * route_distance)
    if cause == "temporary_blockage":
        return min(0.22, 0.035 + 0.10 * narrow_fraction)
    if cause == "localization_drift":
        return min(0.30, 0.055 * layout.localization_risk
                   * config.localization_quality * checkpoint_risk)
    if cause == "sensor_dropout":
        return 0.035
    if cause == "connectivity_loss":
        return min(0.18, 0.040 * layout.connectivity_risk)
    if cause == "stale_map_unreachable":
        return min(0.10, 0.018 * checkpoint_risk)
    raise ValueError(cause)


def _resolve_incident(cause: str, severity: float, recovery_uniform: float,
                      task: TaskSpec, policy: Policy,
                      config: SimConfig) -> Incident:
    """Resolve one incident from pre-drawn latent uniforms.

    Severity is a uniform quantile transformed into a delay.  Recovery
    probability depends on cause and policy capability.  If the expected
    wait exceeds the escalation threshold, an operator is engaged earlier:
    that can rescue the task, but it always costs operator time.
    """
    base_delay = {
        "dynamic_obstacle": 0.7 + 3.2 * severity,
        "temporary_blockage": 2.0 + 11.0 * severity,
        "localization_drift": 1.5 + 6.0 * severity,
        "sensor_dropout": 1.0 + 5.0 * severity,
        "connectivity_loss": 1.5 + 8.0 * severity,
        "stale_map_unreachable": 4.0 + 14.0 * severity,
    }[cause]
    recovery_probability = {
        "dynamic_obstacle": 0.94,
        "temporary_blockage": 0.62,
        "localization_drift": 0.82,
        "sensor_dropout": 0.78,
        "connectivity_loss": 0.84,
        "stale_map_unreachable": 0.38,
    }[cause]
    if cause == "temporary_blockage":
        recovery_probability = (
            0.35 + 0.55 * policy.reroute_probability)
    recovery_probability = min(
        0.98, recovery_probability + policy.recovery_bonus)

    threshold = (policy.priority_escalation_wait_min if task.priority
                 else policy.escalation_wait_min) * config.escalation_multiplier
    escalated = base_delay > threshold
    recovered = recovery_uniform < recovery_probability

    if recovered and not escalated:
        delay = base_delay
        operator = 0.0
        intervention = False
    elif recovered and escalated:
        # Operator confirms the recovery path; task survives, but the
        # intervention is real and consumes scarce attention.
        delay = threshold + 0.45 * (base_delay - threshold)
        operator = 4.0 + 5.0 * severity
        intervention = True
    elif escalated:
        # Operator assistance rescues some, not all, unrecovered incidents.
        rescued = recovery_uniform < recovery_probability + 0.22
        recovered = rescued
        delay = threshold + 5.0 + 8.0 * severity
        operator = 9.0 + 11.0 * severity
        intervention = True
    else:
        delay = base_delay + 4.0
        operator = 8.0 + 10.0 * severity
        intervention = True

    # Contact risk is conditional on a serious dynamic/localization/sensor
    # incident.  The adaptive policy's slower safety speed lowers it, at a
    # throughput cost elsewhere in the model.
    collision = False
    near_miss = False
    if cause in {"dynamic_obstacle", "localization_drift", "sensor_dropout"}:
        safety_factor = 0.55 if policy.safety_speed_factor < 1.0 else 1.0
        collision_p = (0.030 if cause == "dynamic_obstacle" else 0.020)
        collision_p *= safety_factor * (0.5 + severity)
        near_miss_p = 0.10 * safety_factor * (0.5 + severity)
        # Reuse severity/recovery quantiles deterministically; no new RNG
        # stream is introduced between paired policies.
        collision = severity > 1.0 - collision_p and not recovered
        near_miss = (not collision and severity > 1.0 - near_miss_p)
        if collision:
            recovered = False
            intervention = True
            operator = max(operator, 25.0)
            delay += 18.0
    return Incident(cause, recovered, intervention, delay, operator,
                    near_miss, collision)


def _assignment_score(policy: Policy, task: TaskSpec, robot: _Robot,
                      travel_min: float, route_distance: float,
                      narrow_fraction: float, now: float,
                      battery_after: float) -> float:
    """Lower is better.  Baseline is essentially FIFO + nearest robot."""
    if not policy.priority_aware:
        return task.release_min * 1000.0 + travel_min
    slack = max(-30.0, task.deadline_min - now)
    urgency = 55.0 / max(10.0, slack + 20.0)
    if task.priority:
        urgency += 2.2
    aging = max(0.0, now - task.release_min) / 45.0
    battery_risk = max(0.0, 38.0 - battery_after) / 18.0
    route_risk = policy.assignment_risk_weight * (
        1.4 * narrow_fraction + route_distance / 180.0)
    return travel_min + route_risk + battery_risk - urgency - aging


def simulate_shift(scenario: ShiftScenario, policy: Policy, fleet_size: int,
                   config: SimConfig = SimConfig(),
                   record_segments: bool = False) -> ShiftResult:
    if not 1 <= fleet_size <= 4:
        raise ValueError("fleet_size must be between 1 and 4")
    layout = get_layout(scenario.layout_id)
    nodes = layout.nodes
    robots = [
        _Robot(
            robot_id=index,
            location=layout.docks[index].node_id,
            available_min=0.0,
            battery_pct=scenario.starting_battery[index],
        )
        for index in range(fleet_size)
    ]
    pending = list(scenario.tasks)
    results: dict[int, TaskResult] = {}
    segments: list[Segment] = []
    reservations: dict[str, list[tuple[float, float, int]]] = {}
    dock_reservations: list[tuple[float, float]] = []
    total_traffic_delay = 0.0
    total_traffic_conflicts = 0
    energy_charge_hours = 0.0

    def degraded(robot_id: int) -> bool:
        return scenario.degraded_robot == robot_id

    def failure_window(robot_id: int) -> tuple[float, float] | None:
        if scenario.failed_robot != robot_id:
            return None
        return (scenario.failure_start_min,
                scenario.failure_start_min + scenario.failure_duration_min)

    def reserve_dock(start: float, duration: float) -> float:
        """Return actual charging start given dock capacity."""
        candidate = start
        while True:
            overlapping = [end for begin, end in dock_reservations
                           if begin < candidate + duration and candidate < end]
            if len(overlapping) < config.dock_capacity:
                dock_reservations.append((candidate, candidate + duration))
                return candidate
            candidate = min(overlapping)

    while pending:
        next_release = min(task.release_min for task in pending)
        earliest_robot = min(robot.available_min for robot in robots)
        # Dispatch can only happen when both a task has been released and a
        # robot is free.  With a backlog, next_release is in the past and
        # this reduces to the earliest robot; without one, it waits for the
        # next release or the first free robot, whichever is later.
        now = max(next_release, earliest_robot, 0.0)
        released = [task for task in pending if task.release_min <= now + 1e-9]
        idle = [robot for robot in robots if robot.available_min <= now + 1e-9]
        if not released or not idle:
            future_times = [robot.available_min for robot in robots
                            if robot.available_min > now]
            future_times += [task.release_min for task in pending
                             if task.release_min > now]
            if not future_times:
                break
            now = min(future_times)
            released = [task for task in pending
                        if task.release_min <= now + 1e-9]
            idle = [robot for robot in robots
                    if robot.available_min <= now + 1e-9]
            if not released or not idle:
                continue

        # Choose one robot/task pair.  Charging need is part of the score so
        # the adaptive policy can avoid assigning a low-battery robot to a
        # long priority route when another robot is available.
        best: tuple[float, _Robot, TaskSpec] | None = None
        for robot in idle:
            for task in released:
                route = layout.route(robot.location, task.checkpoint)
                speed = config.robot_speed_m_min * policy.safety_speed_factor
                if degraded(robot.robot_id):
                    speed *= 0.78
                travel_min = route.distance_m / speed
                drain = (route.distance_m * config.battery_drain_per_m
                         + task.service_min
                         * config.battery_drain_per_service_min)
                if degraded(robot.robot_id):
                    drain *= 1.25
                battery_after = robot.battery_pct - drain
                score = _assignment_score(
                    policy, task, robot, travel_min, route.distance_m,
                    route.narrow_fraction, now, battery_after)
                if battery_after < policy.battery_reserve_pct:
                    score += 3.0 if policy.priority_aware else 0.0
                if best is None or score < best[0]:
                    best = (score, robot, task)
        assert best is not None
        _, robot, task = best
        pending.remove(task)

        start = max(now, robot.available_min, task.release_min)
        route = layout.route(robot.location, task.checkpoint)
        speed = config.robot_speed_m_min * policy.safety_speed_factor
        drain_factor = 1.0
        if degraded(robot.robot_id):
            speed *= 0.78
            drain_factor = 1.25
        travel_min = route.distance_m / speed
        task_drain = (
            route.distance_m * config.battery_drain_per_m
            + task.service_min * config.battery_drain_per_service_min
        ) * drain_factor

        # Battery management.  A robot charges before the task if it cannot
        # finish with the policy reserve, or opportunistically under the
        # adaptive policy when the released queue is short.
        needs_charge = robot.battery_pct - task_drain < policy.battery_reserve_pct
        opportunistic = (
            policy.opportunistic_charge_pct > 0
            and robot.battery_pct < policy.opportunistic_charge_pct
            and len(released) <= fleet_size
            and not task.priority
        )
        if needs_charge or opportunistic:
            dock = min(
                layout.docks,
                key=lambda node: layout.route(robot.location, node.node_id).distance_m)
            dock_route = layout.route(robot.location, dock.node_id)
            dock_travel = dock_route.distance_m / speed
            arrival = start + dock_travel
            charge_needed = max(0.0, policy.charge_target_pct
                                - (robot.battery_pct
                                   - dock_route.distance_m
                                   * config.battery_drain_per_m * drain_factor))
            charge_duration = charge_needed / config.charge_rate_per_min
            charge_start = reserve_dock(arrival, charge_duration)
            wait_for_dock = max(0.0, charge_start - arrival)
            if record_segments:
                segments.append(Segment(robot.robot_id, start, arrival,
                                        robot.location, dock.node_id, "travel"))
                segments.append(Segment(robot.robot_id, charge_start,
                                        charge_start + charge_duration,
                                        dock.node_id, dock.node_id, "charge"))
            robot.battery_pct = policy.charge_target_pct
            robot.location = dock.node_id
            robot.charging_min += charge_duration + wait_for_dock
            robot.busy_min += dock_travel + charge_duration + wait_for_dock
            energy_charge_hours += charge_duration / 60.0
            start = charge_start + charge_duration
            route = layout.route(robot.location, task.checkpoint)
            travel_min = route.distance_m / speed
            task_drain = (
                route.distance_m * config.battery_drain_per_m
                + task.service_min * config.battery_drain_per_service_min
            ) * drain_factor

        # Traffic reservations at doors/narrow passages.  A conflict yields
        # delay; the adaptive policy staggers departure, converting some
        # in-corridor waiting into a shorter planned hold.
        traffic_delay = 0.0
        traffic_conflicts = 0
        for bottleneck_id, offset_m in zip(route.bottlenecks,
                                           route.bottleneck_offsets_m):
            entry = start + offset_m / speed + traffic_delay
            exit_time = entry + 1.2  # bottleneck occupancy window, minutes
            conflicts = [
                other for other in reservations.get(bottleneck_id, [])
                if other[2] != robot.robot_id
                and other[0] < exit_time and entry < other[1]
            ]
            if conflicts:
                traffic_conflicts += 1
                wait_until = max(other[1] for other in conflicts)
                raw_wait = max(0.0, wait_until - entry)
                if policy.traffic_stagger:
                    traffic_delay += 0.45 * raw_wait + 0.12
                else:
                    traffic_delay += raw_wait + 0.25
                entry = start + offset_m / speed + traffic_delay
                exit_time = entry + 1.2
            reservations.setdefault(bottleneck_id, []).append(
                (entry, exit_time, robot.robot_id))
        total_traffic_delay += traffic_delay
        total_traffic_conflicts += traffic_conflicts

        # Incidents use the task's pre-drawn latent uniforms, preserving the
        # paired comparison.  Route exposure changes occurrence probability.
        incidents: list[Incident] = []
        checkpoint_risk = nodes[task.checkpoint].risk
        for cause in CAUSES:
            occurrence, severity, recovery = task.latent[cause]
            probability = _incident_probability(
                cause, layout, route.distance_m, route.narrow_fraction,
                checkpoint_risk, config)
            if occurrence < probability:
                incidents.append(_resolve_incident(
                    cause, severity, recovery, task, policy, config))

        incident_delay = sum(incident.delay_min for incident in incidents)
        interventions = sum(incident.intervention for incident in incidents)
        operator_min = sum(incident.operator_min for incident in incidents)
        collision = any(incident.collision for incident in incidents)
        unrecovered = [incident for incident in incidents
                       if not incident.recovered]

        finish = start + traffic_delay + travel_min + incident_delay \
            + task.service_min

        # Robot failure/degradation.  A hard failure overlapping the task
        # pauses it and creates an intervention; the task is not magically
        # teleported to another robot mid-route.
        window = failure_window(robot.robot_id)
        if window and start < window[1] and finish > window[0]:
            overlap = min(finish, window[1]) - max(start, window[0])
            if overlap > 0:
                finish += overlap
                if not robot.failure_counted:
                    robot.failure_downtime_min += scenario.failure_duration_min
                    robot.failure_counted = True
                interventions += 1
                operator_min += 12.0
                incidents.append(Incident(
                    "robot_failure", False, True, overlap, 12.0))

        # A task fails if a collision occurs or an unrecovered incident is
        # severe enough that operator assistance cannot restore the
        # inspection.  Other unrecovered incidents still complete late.
        failed = collision or any(
            incident.cause == "stale_map_unreachable"
            or incident.delay_min > 18.0
            for incident in unrecovered)
        status = "completed"
        if failed:
            status = "failed"
        elif finish > config.shift_minutes + 60.0:
            status = "incomplete"

        robot.battery_pct = max(0.0, robot.battery_pct - task_drain)
        robot.location = task.checkpoint
        robot.available_min = finish
        robot.busy_min += max(0.0, finish - start)
        robot.intervention_downtime_min += sum(
            incident.delay_min for incident in incidents
            if incident.intervention)
        if record_segments:
            segments.append(Segment(robot.robot_id, start,
                                    start + traffic_delay + travel_min,
                                    route.origin, route.destination, "travel"))
            segments.append(Segment(
                robot.robot_id, start + traffic_delay + travel_min, finish,
                task.checkpoint, task.checkpoint, "service"))

        results[task.task_id] = TaskResult(
            task_id=task.task_id,
            checkpoint=task.checkpoint,
            zone=task.zone,
            priority=task.priority,
            release_min=task.release_min,
            deadline_min=task.deadline_min,
            start_min=start,
            finish_min=finish,
            robot_id=robot.robot_id,
            status=status,
            on_time=(status == "completed" and finish <= task.deadline_min),
            travel_distance_m=route.distance_m,
            traffic_delay_min=traffic_delay,
            traffic_conflicts=traffic_conflicts,
            interventions=interventions,
            operator_min=operator_min,
            incidents=incidents,
        )

    # Any task never dispatched (should not happen with the loop above) is
    # explicitly incomplete rather than silently dropped from denominators.
    for task in scenario.tasks:
        if task.task_id not in results:
            results[task.task_id] = TaskResult(
                task.task_id, task.checkpoint, task.zone, task.priority,
                task.release_min, task.deadline_min, None, None, None,
                "incomplete", False, 0.0, 0.0, 0, 0, 0.0, [])

    return ShiftResult(
        layout_id=scenario.layout_id,
        seed=scenario.seed,
        policy=policy.name,
        fleet_size=fleet_size,
        tasks=[results[task.task_id] for task in scenario.tasks],
        robot_busy_min=sum(robot.busy_min for robot in robots),
        charging_min=sum(robot.charging_min for robot in robots),
        failure_downtime_min=sum(robot.failure_downtime_min for robot in robots),
        intervention_downtime_min=sum(
            robot.intervention_downtime_min for robot in robots),
        traffic_delay_min=total_traffic_delay,
        traffic_conflicts=total_traffic_conflicts,
        energy_charge_hours=energy_charge_hours,
        segments=segments,
    )
