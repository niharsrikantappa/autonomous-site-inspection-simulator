#!/usr/bin/env python3
"""Autonomous Site Inspection Deployment Simulator (fallback / analysis simulator).

Honest scope
------------
This is a deterministic grid-world mission simulator written in pure Python.
It models the *deployment-level* behaviours a Technical Program Manager needs
to reason about: global path planning (A*), local obstacle avoidance via
replanning around sensed obstacles, localization error and recovery,
checkpoint mission logic, intervention/escalation rules, and mission metrics.

It is NOT ROS 2, Nav2, or Gazebo, and it does not simulate physics, LiDAR
ray-casting, SLAM, or motor control. The companion `ros2/` folder contains
the real ROS 2 + Nav2 + Gazebo TurtleBot3 setup used to validate the same
mission concept in a physics simulator when the ROS stack is available.
Results produced by this file are labelled `engine=python-grid-sim` in every
output so the two are never conflated.

World model
-----------
- Occupancy grid, 64 x 44 cells, 0.25 m per cell (16 m x 11 m indoor site).
- Walls and fixed obstacles (shelving, equipment) form corridors.
- Robot: differential-drive point robot with radius 0.18 m, max speed
  0.55 m/s, simulated at 10 Hz. Motion follows the planned path with a
  pure-pursuit style controller.
- Sensing: obstacles within 1.6 m are "seen" and added to the robot's known
  map; the planner replans when the current path is blocked in the known map.
  This mimics a costmap update + replan cycle.
- Localization: estimated pose = true pose + Gaussian noise (sigma per
  scenario) plus an initial offset in the poor-localization scenario. When
  estimated-vs-true error exceeds a threshold for a sustained period the
  robot stops and "relocalizes" (an intervention-free recovery), mirroring
  AMCL recovery behaviour at a conceptual level.
- Moving obstacle: a worker/cart crossing the main corridor on a loop.
  The robot must slow/stop or replan around it; contact = collision,
  passing within 0.35 m = near miss.
- Interventions: counted when the robot cannot make progress for 12 s
  (stuck), when a checkpoint is unreachable after retries, or when a
  collision occurs. An intervention ends that checkpoint attempt (operator
  teleports/assists), mirroring an escalation rule.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from dataclasses import dataclass, field

CELL = 0.25            # metres per grid cell
W, H = 64, 44          # grid dimensions (cells)
ROBOT_R = 0.18         # robot radius, metres
MAX_SPEED = 0.55       # m/s
DT = 0.1               # s, 10 Hz
SENSE_R = 1.6          # obstacle sensing radius, metres
NEAR_MISS_R = 0.35     # metres
CHECKPOINT_R = 0.30    # arrival tolerance, metres
MISSION_TIMEOUT = 420  # s simulated
STUCK_LIMIT = 12.0     # s without progress before intervention


def cell_of(x: float, y: float) -> tuple[int, int]:
    return int(x / CELL), int(y / CELL)


def centre(c: tuple[int, int]) -> tuple[float, float]:
    return (c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL


def build_static_map() -> set[tuple[int, int]]:
    """Walls + fixed obstacles. Returns set of blocked cells."""
    blocked: set[tuple[int, int]] = set()
    # Perimeter walls
    for x in range(W):
        blocked.add((x, 0)); blocked.add((x, H - 1))
    for y in range(H):
        blocked.add((0, y)); blocked.add((W - 1, y))
    # Vertical wall with two doorways (x=21), doors at y 8-11 and y 32-35
    for y in range(1, H - 1):
        if y not in range(8, 12) and y not in range(32, 36):
            blocked.add((21, y))
    # Vertical wall (x=43), doors at y 18-21
    for y in range(1, H - 1):
        if y not in range(18, 22):
            blocked.add((43, y))
    # Horizontal wall segment (y=22, x 22..42) with door at x 30-33
    for x in range(22, 43):
        if x not in range(30, 34):
            blocked.add((x, 22))
    # Shelving blocks (rectangles)
    def rect(x0, y0, x1, y1):
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                blocked.add((x, y))
    rect(6, 26, 14, 29)     # shelving A (west room, north)
    rect(6, 12, 12, 14)     # shelving B (west room, south)
    rect(26, 34, 36, 37)    # equipment (centre room, north)
    rect(26, 6, 34, 9)      # equipment (centre room, south)
    rect(48, 30, 58, 33)    # shelving C (east room, north)
    rect(48, 8, 56, 11)     # shelving D (east room, south)
    rect(52, 19, 55, 24)    # central pillar block (east room)
    return blocked


START = (2.0, 2.0)
CHECKPOINTS = [
    ("CP1 west-north inspection", (4.5, 9.5)),
    ("CP2 centre-north inspection", (8.0, 10.0)),
    ("CP3 centre-south inspection", (10.0, 1.75)),
    ("CP4 east-north inspection", (14.5, 9.75)),
    ("CP5 east-south inspection", (14.5, 1.75)),
]
# Corridor cells blocked mid-mission in the blocked-corridor scenario:
# both doorways of the x=21 wall get obstructed by staged material,
# leaving only... nothing: robot must detect, wait/retry, then escalate
# unless the blockage clears. In 3 of 4 seeds it clears after 45 s
# (crew moves the material); in 1 seed it never clears -> intervention.
DOOR_CELLS = [(21, y) for y in list(range(8, 12)) + list(range(32, 36))]
# Unreachable checkpoint: CP4 enclosed by crates.
ENCLOSURE = [(x, y) for x in range(55, 62) for y in (36, 42)] + \
            [(55, y) for y in range(36, 43)] + [(61, y) for y in range(36, 43)]


def astar(start, goal, blocked, inflation=1):
    """A* on grid with Chebyshev inflation of blocked cells."""
    if inflation:
        inflated = set(blocked)
        for (x, y) in blocked:
            for dx in range(-inflation, inflation + 1):
                for dy in range(-inflation, inflation + 1):
                    inflated.add((x + dx, y + dy))
        blocked = inflated
    if goal in blocked or start in blocked:
        # allow start/goal even if inflated, but not if truly walled in:
        blocked = blocked - {start, goal}
    open_heap = [(0.0, start)]
    came, gscore = {start: None}, {start: 0.0}
    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came[cur]
            return list(reversed(path))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < W and 0 <= nb[1] < H) or nb in blocked:
                continue
            if dx and dy and ((cur[0] + dx, cur[1]) in blocked or
                              (cur[0], cur[1] + dy) in blocked):
                continue  # no corner cutting
            step = math.hypot(dx, dy)
            ng = gscore[cur] + step
            if ng < gscore.get(nb, float("inf")):
                gscore[nb] = ng
                came[nb] = cur
                h = math.hypot(goal[0] - nb[0], goal[1] - nb[1])
                heapq.heappush(open_heap, (ng + h, nb))
    return None


@dataclass
class RunResult:
    scenario: str
    seed: int
    engine: str = "python-grid-sim"
    mission_success: bool = False
    checkpoints_completed: int = 0
    checkpoints_total: int = len(CHECKPOINTS)
    interventions: int = 0
    collisions: int = 0
    near_misses: int = 0
    completion_time_s: float = 0.0
    recovery_attempts: int = 0
    recovery_successes: int = 0
    distance_travelled_m: float = 0.0
    planned_distance_m: float = 0.0
    path_efficiency: float = 0.0
    replans: int = 0
    failure_modes: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)  # (t, x, y) sampled 2 Hz

    def as_row(self):
        d = {k: v for k, v in self.__dict__.items() if k != "trajectory"}
        d["failure_modes"] = ";".join(self.failure_modes)
        return d


class MovingObstacle:
    """Worker with a cart looping vertically across the centre corridor."""
    def __init__(self, speed=0.45):
        self.x = 6.0
        self.y = 5.5
        self.dir = 1
        self.speed = speed
        self.r = 0.30

    def step(self, dt, robot=None):
        self.x += self.dir * self.speed * dt
        if self.x > 10.5:
            self.x, self.dir = 10.5, -1
        if self.x < 5.8:
            self.x, self.dir = 5.8, 1


def run_mission(scenario: str, seed: int, inflation: int = 1,
                record_trajectory: bool = False) -> RunResult:
    rng = random.Random(seed)
    res = RunResult(scenario=scenario, seed=seed)
    true_blocked = build_static_map()
    known_blocked = set(true_blocked)  # static map known (prior map)
    checkpoints = list(CHECKPOINTS)

    # Scenario setup -------------------------------------------------------
    loc_sigma = 0.03
    init_offset = (0.0, 0.0)
    mover = None
    blockage = None  # (cells, start_t, clear_t or None)
    if scenario == "moving_obstacle":
        mover = MovingObstacle(speed=rng.uniform(0.35, 0.55))
    elif scenario == "poor_localization":
        loc_sigma = 0.12
        ang = rng.uniform(0, 2 * math.pi)
        init_offset = (0.85 * math.cos(ang), 0.85 * math.sin(ang))
    elif scenario == "blocked_corridor":
        clears = None if seed % 4 == 3 else rng.uniform(35, 60)
        blockage = (DOOR_CELLS, 20.0, clears)
    elif scenario == "unreachable_checkpoint":
        true_blocked |= set(ENCLOSURE)  # crates not on prior map
    elif scenario != "normal":
        raise ValueError(scenario)

    x, y = START
    est_offset = list(init_offset)
    t = 0.0
    last_progress_t = 0.0
    last_pos = (x, y)
    near_miss_cooldown = 0.0
    blockage_active = False

    for cp_name, (gx, gy) in checkpoints:
        goal_cell = cell_of(gx, gy)
        attempts = 0
        stuck_count = [0]
        last_progress_t = t
        last_pos = (x, y)
        reached = False
        while not reached and t < MISSION_TIMEOUT:
            attempts += 1
            # Plan on known map from estimated pose
            est = (x + est_offset[0], y + est_offset[1])
            path_cells = astar(cell_of(*est), goal_cell, known_blocked,
                               inflation=inflation)
            if path_cells is None:
                res.recovery_attempts += 1
                # Recovery: wait + rescan (blockage may clear / map update)
                waited = 0.0
                while waited < 15.0 and t < MISSION_TIMEOUT:
                    t += DT; waited += DT
                    if mover: mover.step(DT, robot=(x, y))
                    if blockage:
                        cells, t0, clear_t = blockage
                        if clear_t is not None and t >= t0 + clear_t and blockage_active:
                            true_blocked -= set(cells)
                            known_blocked -= set(cells)
                            blockage_active = False
                    # Sense surroundings while waiting
                    _sense(x, y, true_blocked, known_blocked)
                path_cells = astar(cell_of(x, y), goal_cell, known_blocked,
                                   inflation=inflation)
                if path_cells is None:
                    if attempts >= 6:
                        res.interventions += 1
                        res.failure_modes.append(
                            f"{cp_name}: unreachable after retries -> operator intervention")
                        break
                    continue
                res.recovery_successes += 1
            res.replans += 1
            waypoints = [centre(c) for c in path_cells[1:]] + [(gx, gy)]
            planned = sum(math.hypot(waypoints[i][0] - (waypoints[i-1][0] if i else x),
                                     waypoints[i][1] - (waypoints[i-1][1] if i else y))
                          for i in range(len(waypoints)))
            pass  # planned distance set from ideal route below
            wp_i = 0
            replan_needed = False
            while wp_i < len(waypoints) and t < MISSION_TIMEOUT:
                t += DT
                if mover: mover.step(DT, robot=(x, y))
                # Blockage appears
                if blockage and not blockage_active:
                    cells, t0, clear_t = blockage
                    if t >= t0 and (clear_t is None or t < t0 + clear_t):
                        true_blocked |= set(cells)
                        blockage_active = True
                if blockage and blockage_active:
                    cells, t0, clear_t = blockage
                    if clear_t is not None and t >= t0 + clear_t:
                        true_blocked -= set(cells)
                        known_blocked -= set(cells)
                        blockage_active = False
                # Sense: reveal true obstacles nearby into known map
                newly = _sense(x, y, true_blocked, known_blocked)
                if newly:
                    # If remaining path now blocked, replan
                    remaining = {cell_of(*w) for w in waypoints[wp_i:]}
                    if remaining & newly:
                        replan_needed = True
                        break
                # Localization estimate drift (random walk, decays when moving
                # slowly past features: simple mean reversion)
                est_offset[0] += rng.gauss(0, loc_sigma * DT) - 0.02 * est_offset[0] * DT
                est_offset[1] += rng.gauss(0, loc_sigma * DT) - 0.02 * est_offset[1] * DT
                loc_err = math.hypot(*est_offset)
                if loc_err > 0.75:
                    # Recovery: stop and relocalize (no intervention)
                    res.recovery_attempts += 1
                    t += 6.0
                    est_offset = [rng.gauss(0, 0.03), rng.gauss(0, 0.03)]
                    res.recovery_successes += 1
                    res.failure_modes.append(
                        f"{cp_name}: localization error {loc_err:.2f} m -> stop-and-relocalize recovery")
                    replan_needed = True
                    break
                # Controller: steer toward waypoint, but the robot acts on its
                # estimated pose, so true motion is offset by loc error.
                tx, ty = waypoints[wp_i]
                dx, dy = tx - (x + est_offset[0]), ty - (y + est_offset[1])
                dist = math.hypot(dx, dy)
                if dist < 0.22:
                    wp_i += 1
                    continue
                speed = MAX_SPEED
                # Moving obstacle avoidance: stop if mover close ahead
                if mover:
                    md = math.hypot(mover.x - x, mover.y - y)
                    if md < ROBOT_R + mover.r:
                        res.collisions += 1
                        res.interventions += 1
                        res.failure_modes.append(
                            f"{cp_name}: contact with moving obstacle -> intervention")
                        wp_i = len(waypoints)
                        replan_needed = False
                        reached = False
                        attempts = 99  # checkpoint failed; escalate, move on
                        break
                    if md < NEAR_MISS_R + mover.r and t > near_miss_cooldown:
                        res.near_misses += 1
                        near_miss_cooldown = t + 5.0
                    if md < 1.5 and abs(y - mover.y) > 0.65:
                        speed = 0.0  # hold before entering the worker's lane
                    elif md < 1.1 and abs(y - mover.y) <= 0.65:
                        speed = MAX_SPEED  # already in lane: clear it promptly
                step = min(speed * DT, dist)
                nx, ny = x + dx / dist * step, y + dy / dist * step
                # Collision with true static obstacle?
                if cell_of(nx, ny) in true_blocked:
                    res.collisions += 1
                    res.failure_modes.append(
                        f"{cp_name}: static obstacle contact (localization/map error)")
                    known_blocked.add(cell_of(nx, ny))
                    res.recovery_attempts += 1
                    # Back off and replan
                    x, y = x - dx / dist * 0.3, y - dy / dist * 0.3
                    est_offset = [e * 0.3 for e in est_offset]  # contact triggers relocalization
                    res.recovery_successes += 1
                    replan_needed = True
                    break
                res.distance_travelled_m += math.hypot(nx - x, ny - y)
                x, y = nx, ny
                if record_trajectory and int(t * 10) % 5 == 0:
                    res.trajectory.append((round(t, 1), round(x, 3), round(y, 3)))
                # Progress / stuck detection
                if math.hypot(x - last_pos[0], y - last_pos[1]) > 0.4:
                    last_pos, last_progress_t = (x, y), t
                elif t - last_progress_t > STUCK_LIMIT and speed > 0.01:
                    stuck_count[0] += 1
                    res.recovery_attempts += 1
                    if stuck_count[0] >= 3:
                        res.interventions += 1
                        res.failure_modes.append(
                            f"{cp_name}: no progress x3 -> operator intervention")
                        attempts = 99
                    else:
                        res.failure_modes.append(
                            f"{cp_name}: no progress for {STUCK_LIMIT:.0f} s -> back-off/wait/replan recovery")
                        t += 10.0  # wait: blockage may clear
                        res.recovery_successes += 1
                    last_progress_t = t
                    last_pos = (x, y)
                    replan_needed = True
                    break
                if math.hypot(gx - x, gy - y) < CHECKPOINT_R:
                    reached = True
                    break
            if reached:
                res.checkpoints_completed += 1
            elif not replan_needed and attempts <= 12 and t < MISSION_TIMEOUT and res.collisions == 0:
                # Path exhausted but true pose outside arrival tolerance
                # (localization offset): replan for a final approach.
                if math.hypot(gx - x, gy - y) > CHECKPOINT_R:
                    res.recovery_attempts += 1
                    t += 4.0  # scan-and-relocalize at checkpoint approach
                    est_offset = [rng.gauss(0, 0.02), rng.gauss(0, 0.02)]
                    res.recovery_successes += 1
                    continue
                break
            elif not replan_needed:
                break  # intervention already counted; move to next checkpoint
            if attempts > 12:
                res.interventions += 1
                res.failure_modes.append(f"{cp_name}: exceeded replan attempts -> intervention")
                break
        # end while attempts
    # Ideal planned distance: shortest static-map route through all checkpoints
    ideal = 0.0; prev = START
    static = build_static_map()
    for _, cp in CHECKPOINTS:
        pth = astar(cell_of(*prev), cell_of(*cp), static, inflation=inflation)
        if pth:
            pts = [prev] + [centre(c) for c in pth[1:]] + [cp]
            ideal += sum(math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1])
                         for i in range(1, len(pts)))
        prev = cp
    res.planned_distance_m = ideal
    res.completion_time_s = round(t, 1)
    res.mission_success = (res.checkpoints_completed == res.checkpoints_total
                           and res.collisions == 0)
    if res.distance_travelled_m > 0 and res.checkpoints_completed == res.checkpoints_total:
        res.path_efficiency = round(
            min(1.0, res.planned_distance_m / res.distance_travelled_m), 3)
    else:
        res.path_efficiency = None  # not meaningful for incomplete missions
    res.distance_travelled_m = round(res.distance_travelled_m, 2)
    res.planned_distance_m = round(res.planned_distance_m, 2)
    return res


def _sense(x, y, true_blocked, known_blocked):
    newly = set()
    cx, cy = cell_of(x, y)
    r = int(SENSE_R / CELL) + 1
    for bx in range(cx - r, cx + r + 1):
        for by in range(cy - r, cy + r + 1):
            if (bx, by) in true_blocked and (bx, by) not in known_blocked:
                if math.hypot(*[a - b for a, b in zip(centre((bx, by)), (x, y))]) <= SENSE_R:
                    known_blocked.add((bx, by))
                    newly.add((bx, by))
    return newly


SCENARIOS = ["normal", "blocked_corridor", "moving_obstacle",
             "poor_localization", "unreachable_checkpoint"]


def run_matrix(runs_per_scenario: int = 4, inflation: int = 1):
    results = []
    for scenario in SCENARIOS:
        for i in range(runs_per_scenario):
            seed = 1000 + i * 17 + SCENARIOS.index(scenario) * 131
            results.append(run_mission(scenario, seed, inflation=inflation))
    return results


if __name__ == "__main__":
    for r in run_matrix():
        print(json.dumps(r.as_row()))
