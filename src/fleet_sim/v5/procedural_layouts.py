"""Procedural true-site generation for Simulation V5.

Layouts reuse the V4 84x56 occupancy grid (42m x 28m at 0.5m/cell) so the
existing belief, sensing, human, navigation, and safety engine can run
unchanged.  Geometry, entrances, checkpoints, bottlenecks, and risk factors
are randomized by family.  OOD layouts use structural patterns (maze, open
hall, ring corridor) not used for ordinary training layouts.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import deque

from ..exploration import ExplorationConfig, LatentScenario, generate_latent_for_layout
from ..layouts import HEIGHT, WIDTH, Bottleneck, Cell, Layout, Node

FAMILIES = ("warehouse", "construction", "industrial")


def _border() -> set[Cell]:
    blocked = set()
    for x in range(WIDTH):
        blocked.add((x, 0)); blocked.add((x, HEIGHT - 1))
    for y in range(HEIGHT):
        blocked.add((0, y)); blocked.add((WIDTH - 1, y))
    return blocked


def _rect(blocked: set[Cell], x0: int, y0: int, x1: int, y1: int) -> None:
    for x in range(max(1, x0), min(WIDTH - 1, x1 + 1)):
        for y in range(max(1, y0), min(HEIGHT - 1, y1 + 1)):
            blocked.add((x, y))


def _wall_x(blocked: set[Cell], doors: list[Cell], x: int,
            y0: int = 1, y1: int = HEIGHT - 2) -> list[Cell]:
    door_cells = []
    door_set = set()
    for _, cy in doors:
        for y in range(cy - 2, cy + 3):
            door_set.add(y); door_cells.append((x, y))
    for y in range(y0, y1 + 1):
        if y not in door_set:
            blocked.add((x, y))
    return door_cells


def _wall_y(blocked: set[Cell], doors: list[Cell], y: int,
            x0: int = 1, x1: int = WIDTH - 2) -> list[Cell]:
    door_cells = []
    door_set = set()
    for cx, _ in doors:
        for x in range(cx - 2, cx + 3):
            door_set.add(x); door_cells.append((x, y))
    for x in range(x0, x1 + 1):
        if x not in door_set:
            blocked.add((x, y))
    return door_cells


def _reachable(blocked: set[Cell], start: Cell) -> set[Cell]:
    seen = {start}; queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt = (x + dx, y + dy)
            if (0 <= nxt[0] < WIDTH and 0 <= nxt[1] < HEIGHT
                    and nxt not in blocked and nxt not in seen):
                seen.add(nxt); queue.append(nxt)
    return seen


def generate_layout(family: str, seed: int, ood: bool = False,
                    checkpoint_count: int | None = None) -> Layout:
    if family not in FAMILIES:
        raise ValueError(f"unknown family: {family}")
    rng = random.Random(seed)
    blocked = _border()
    doors: list[Cell] = []
    pattern = rng.choice(("maze", "open_hall", "ring")) if ood else family
    if pattern == "warehouse":
        rows = rng.sample([10, 14, 20, 24, 30, 34, 40, 44], k=rng.randint(3, 5))
        for y in sorted(rows):
            gap = rng.randint(28, 52)
            _rect(blocked, rng.randint(6, 12), y, gap - rng.randint(3, 7), y + rng.randint(2, 4))
            _rect(blocked, gap + rng.randint(3, 7), y, rng.randint(68, 78), y + rng.randint(2, 4))
        for _ in range(rng.randint(2, 4)):
            x, y = rng.randint(6, 68), rng.randint(4, 46)
            _rect(blocked, x, y, x + rng.randint(5, 14), y + rng.randint(2, 5))
    elif pattern == "construction":
        for x in sorted(rng.sample([22, 28, 40, 52, 60], k=rng.randint(2, 3))):
            doors += _wall_x(blocked, [(x, rng.randint(8, 18)), (x, rng.randint(36, 48))], x)
        for y in sorted(rng.sample([18, 28, 38], k=rng.randint(1, 2))):
            doors += _wall_y(blocked, [(rng.randint(10, 24), y), (rng.randint(58, 74), y)], y)
        for _ in range(rng.randint(4, 7)):
            x, y = rng.randint(5, 70), rng.randint(4, 46)
            _rect(blocked, x, y, x + rng.randint(4, 12), y + rng.randint(2, 5))
    elif pattern == "industrial":
        for gx in (12, 30, 48, 66):
            for gy in (10, 26, 42):
                if rng.random() < 0.82:
                    x = gx + rng.randint(-3, 3); y = gy + rng.randint(-3, 3)
                    _rect(blocked, x, y, x + rng.randint(7, 12), y + rng.randint(4, 7))
        doors += _wall_x(blocked, [(58, rng.randint(8, 18))], 58, y0=28)
        doors += _wall_y(blocked, [(rng.randint(62, 76), 28)], 28, x0=42)
    elif pattern == "maze":
        for x in range(14, WIDTH - 8, 14):
            doors += _wall_x(blocked, [(x, rng.randint(6, HEIGHT - 7))], x)
        for y in range(14, HEIGHT - 8, 14):
            doors += _wall_y(blocked, [(rng.randint(6, WIDTH - 7), y)], y)
    elif pattern == "open_hall":
        for _ in range(rng.randint(5, 9)):
            x, y = rng.randint(8, 70), rng.randint(6, 44)
            _rect(blocked, x, y, x + rng.randint(3, 8), y + rng.randint(3, 8))
    else:  # ring corridor around a large central block
        _rect(blocked, rng.randint(24, 30), rng.randint(16, 20),
              rng.randint(54, 60), rng.randint(36, 40))
        for _ in range(4):
            x, y = rng.choice([(8,8),(68,8),(8,42),(68,42)])
            _rect(blocked, x, y, x + rng.randint(4, 9), y + rng.randint(3, 6))

    entrance_side = rng.choice(("west", "south", "east", "north"))
    if entrance_side == "west": dock = (3, rng.randint(6, HEIGHT - 7))
    elif entrance_side == "east": dock = (WIDTH - 4, rng.randint(6, HEIGHT - 7))
    elif entrance_side == "south": dock = (rng.randint(6, WIDTH - 7), 3)
    else: dock = (rng.randint(6, WIDTH - 7), HEIGHT - 4)
    # Clear entrance apron.
    for x in range(dock[0] - 3, dock[0] + 4):
        for y in range(dock[1] - 3, dock[1] + 4):
            if 0 < x < WIDTH - 1 and 0 < y < HEIGHT - 1:
                blocked.discard((x, y))
    reachable = _reachable(blocked, dock)
    # Fill enclosed free pockets so every remaining free cell is reachable.
    for x in range(1, WIDTH - 1):
        for y in range(1, HEIGHT - 1):
            if (x, y) not in blocked and (x, y) not in reachable:
                blocked.add((x, y))
    reachable = _reachable(blocked, dock)
    count = checkpoint_count or rng.randint(14, 22)
    candidates = [c for c in reachable
                  if 2 <= c[0] <= WIDTH-3 and 2 <= c[1] <= HEIGHT-3
                  and math.hypot(c[0]-dock[0], c[1]-dock[1]) > 8]
    rng.shuffle(candidates)
    checkpoints: list[Node] = []
    for spacing in (8, 6, 4, 2, 1):
        for cell in candidates:
            if any(cell == n.cell for n in checkpoints):
                continue
            if all(math.hypot(cell[0]-n.cell[0], cell[1]-n.cell[1]) >= spacing
                   for n in checkpoints):
                idx = len(checkpoints) + 1
                checkpoints.append(Node(f"CP{idx:02d}", "checkpoint", cell,
                                        f"{family}-zone-{1 + idx % 5}",
                                        round(rng.uniform(0.85, 1.5), 3)))
            if len(checkpoints) >= count:
                break
        if len(checkpoints) >= count:
            break
    if len(checkpoints) < 8:
        raise ValueError("procedural layout could not place checkpoints")
    dock_cells = [dock] + [c for c in sorted(
        reachable, key=lambda c: math.hypot(c[0]-dock[0], c[1]-dock[1]))
        if c != dock and math.hypot(c[0]-dock[0], c[1]-dock[1]) >= 2][:3]
    docks = tuple(Node(f"DOCK{i+1}", "dock", cell, "entrance")
                  for i, cell in enumerate(dock_cells))
    for node in tuple(checkpoints) + docks:
        blocked.discard(node.cell)
    narrow = set()
    for x, y in reachable:
        horiz = (x-1,y) in blocked and (x+1,y) in blocked
        vert = (x,y-1) in blocked and (x,y+1) in blocked
        if horiz or vert:
            narrow.add((x,y))
    bottlenecks = []
    door_free = [c for c in doors if c not in blocked]
    for i in range(0, len(door_free), 5):
        cells = frozenset(door_free[i:i+5])
        if cells:
            bottlenecks.append(Bottleneck(f"door-{i//5}", cells, "procedural doorway"))
    if not bottlenecks and narrow:
        cells = frozenset(sorted(narrow)[:12])
        bottlenecks.append(Bottleneck("narrow-pass", cells, "procedural narrow pass"))
    layout_id = f"proc-{family}-{'ood-' if ood else ''}{seed}"
    return Layout(
        layout_id, f"Procedural {family}{' OOD' if ood else ''}",
        f"Seeded procedural {pattern} layout; entrance {entrance_side}.",
        frozenset(blocked), frozenset(narrow), frozenset(),
        tuple(checkpoints), docks, tuple(bottlenecks),
        dynamic_density=round(rng.uniform(0.75, 1.45), 3),
        localization_risk=round(rng.uniform(0.8, 1.45), 3),
        connectivity_risk=round(rng.uniform(0.8, 1.3), 3))


def validate_procedural(layout: Layout) -> list[str]:
    problems = []
    reachable = _reachable(set(layout.blocked), layout.docks[0].cell)
    for node in layout.checkpoints + layout.docks:
        if node.cell in layout.blocked:
            problems.append(f"{node.node_id} blocked")
        if node.cell not in reachable:
            problems.append(f"{node.node_id} unreachable")
    if len(layout.checkpoints) < 8:
        problems.append("too few checkpoints")
    return problems


def scenario_for(family: str, seed: int, ood: bool = False,
                 stress: str | None = None,
                 mission_minutes: float = 90.0) -> tuple[Layout, LatentScenario, ExplorationConfig]:
    layout = generate_layout(family, seed, ood=ood)
    rng = random.Random(seed ^ 0xA17E)
    config = ExplorationConfig(
        mission_minutes=mission_minutes,
        sensor_radius_m=round(rng.uniform(3.2, 5.0), 2),
        localization_drift=round(rng.uniform(0.6, 1.6), 2),
        human_count=rng.randint(2, 7),
        change_cells=rng.randint(0, 6),
        inspection_seconds=float(rng.randint(100, 181)))
    if stress == "high_humans":
        config = ExplorationConfig(**{**config.__dict__, "human_count": 7})
    elif stress == "localization":
        config = ExplorationConfig(**{**config.__dict__, "localization_drift": 1.8})
    elif stress == "sensor":
        config = ExplorationConfig(**{**config.__dict__, "sensor_radius_m": 3.0})
    elif stress == "blockage":
        config = ExplorationConfig(**{**config.__dict__, "change_cells": 6})
    elif stress == "combined":
        config = ExplorationConfig(**{**config.__dict__, "human_count": 7,
                                      "localization_drift": 1.8,
                                      "sensor_radius_m": 3.0,
                                      "change_cells": 6})
    latent_seed = int(hashlib.sha256(f"v5:{layout.layout_id}:{seed}".encode()).hexdigest()[:12], 16)
    latent = generate_latent_for_layout(layout, seed, mission_minutes, seed=latent_seed)
    return layout, latent, config
