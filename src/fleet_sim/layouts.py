"""Spatial site layouts and cached route planning for Simulation v2.

The v2 engine is deliberately hybrid:

* this module is spatial: occupancy grids, checkpoints, docks, narrow
  passages, exclusion areas, and A* routes between operational nodes;
* ``engine.py`` is a discrete-event operational model layered on those
  routes (queues, battery, incidents, traffic reservations, escalation).

Keeping the two layers separate makes the assumptions auditable.  A route
distance or bottleneck in the event model always comes from a real path on
one of these maps, while incident probabilities are explicit stochastic
assumptions rather than simulated sensor physics.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

CELL_M = 0.5
WIDTH = 84
HEIGHT = 56
Cell = tuple[int, int]


@dataclass(frozen=True)
class Node:
    node_id: str
    kind: str  # "checkpoint" or "dock"
    cell: Cell
    zone: str
    risk: float = 1.0

    @property
    def xy(self) -> tuple[float, float]:
        return ((self.cell[0] + 0.5) * CELL_M, (self.cell[1] + 0.5) * CELL_M)


@dataclass(frozen=True)
class Bottleneck:
    bottleneck_id: str
    cells: frozenset[Cell]
    label: str


@dataclass(frozen=True)
class Route:
    origin: str
    destination: str
    cells: tuple[Cell, ...]
    distance_m: float
    narrow_fraction: float
    bottlenecks: tuple[str, ...]
    bottleneck_offsets_m: tuple[float, ...]


@dataclass
class Layout:
    layout_id: str
    name: str
    description: str
    blocked: frozenset[Cell]
    narrow: frozenset[Cell]
    exclusion: frozenset[Cell]
    checkpoints: tuple[Node, ...]
    docks: tuple[Node, ...]
    bottlenecks: tuple[Bottleneck, ...]
    dynamic_density: float
    localization_risk: float
    connectivity_risk: float

    @property
    def nodes(self) -> dict[str, Node]:
        return {node.node_id: node for node in self.checkpoints + self.docks}

    def route(self, origin: str, destination: str) -> Route:
        return _cached_route(self.layout_id, origin, destination)


class _Builder:
    def __init__(self) -> None:
        self.blocked: set[Cell] = set()
        self.narrow: set[Cell] = set()
        self.exclusion: set[Cell] = set()
        self.bottlenecks: list[Bottleneck] = []
        for x in range(WIDTH):
            self.blocked.add((x, 0))
            self.blocked.add((x, HEIGHT - 1))
        for y in range(HEIGHT):
            self.blocked.add((0, y))
            self.blocked.add((WIDTH - 1, y))

    def rect(self, x0: int, y0: int, x1: int, y1: int,
             target: set[Cell] | None = None) -> None:
        cells = self.blocked if target is None else target
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                cells.add((x, y))

    def wall_x(self, x: int, doors: list[tuple[int, int]],
               y0: int = 1, y1: int = HEIGHT - 2) -> None:
        door_cells = {y for start, end in doors for y in range(start, end + 1)}
        for y in range(y0, y1 + 1):
            if y not in door_cells:
                self.blocked.add((x, y))
        for index, (start, end) in enumerate(doors):
            cells = frozenset((x + dx, y) for dx in (-1, 0, 1)
                              for y in range(start, end + 1))
            self.narrow.update(cells)
            self.bottlenecks.append(
                Bottleneck(f"door-x{x}-{index}", cells, f"doorway at x={x}"))

    def wall_y(self, y: int, doors: list[tuple[int, int]],
               x0: int = 1, x1: int = WIDTH - 2) -> None:
        door_cells = {x for start, end in doors for x in range(start, end + 1)}
        for x in range(x0, x1 + 1):
            if x not in door_cells:
                self.blocked.add((x, y))
        for index, (start, end) in enumerate(doors):
            cells = frozenset((x, y + dy) for dy in (-1, 0, 1)
                              for x in range(start, end + 1))
            self.narrow.update(cells)
            self.bottlenecks.append(
                Bottleneck(f"door-y{y}-{index}", cells, f"doorway at y={y}"))

    def narrow_rect(self, bottleneck_id: str, label: str,
                    x0: int, y0: int, x1: int, y1: int) -> None:
        cells = frozenset((x, y) for x in range(x0, x1 + 1)
                          for y in range(y0, y1 + 1))
        self.narrow.update(cells)
        self.bottlenecks.append(Bottleneck(bottleneck_id, cells, label))

    def finish(self, checkpoints: list[Node], docks: list[Node]) -> None:
        """Guarantee operational nodes are not inside static geometry."""
        for node in checkpoints + docks:
            self.blocked.discard(node.cell)
            self.exclusion.discard(node.cell)


def _checkpoint(index: int, x: int, y: int, zone: str,
                risk: float = 1.0) -> Node:
    return Node(f"CP{index:02d}", "checkpoint", (x, y), zone, risk)


def _docks(points: list[tuple[int, int]]) -> list[Node]:
    return [Node(f"DOCK{i + 1}", "dock", point, "charging")
            for i, point in enumerate(points)]


def _warehouse() -> Layout:
    b = _Builder()
    # Long rack rows with cross-aisles.  Aisle ends are inspection points.
    for y in (12, 22, 32, 42):
        b.rect(10, y, 34, y + 3)
        b.rect(44, y, 72, y + 3)
    b.rect(10, 49, 28, 52)       # pallet staging
    b.rect(58, 4, 76, 7)         # outbound staging
    b.rect(37, 25, 40, 30)       # central equipment island
    b.narrow_rect("warehouse-centre-aisle", "centre cross-aisle", 37, 10, 42, 47)
    b.narrow_rect("warehouse-dock-approach", "dock approach", 4, 3, 18, 8)
    checkpoints = [
        _checkpoint(1, 6, 10, "receiving", 1.15),
        _checkpoint(2, 22, 10, "rack-a", 1.0),
        _checkpoint(3, 39, 10, "cross-aisle", 1.25),
        _checkpoint(4, 58, 10, "rack-b", 1.0),
        _checkpoint(5, 77, 10, "outbound", 1.1),
        _checkpoint(6, 6, 20, "rack-a", 1.0),
        _checkpoint(7, 22, 20, "rack-a", 1.05),
        _checkpoint(8, 39, 20, "cross-aisle", 1.3),
        _checkpoint(9, 58, 20, "rack-b", 1.05),
        _checkpoint(10, 77, 20, "rack-b", 1.0),
        _checkpoint(11, 6, 30, "rack-c", 1.0),
        _checkpoint(12, 22, 30, "rack-c", 1.05),
        _checkpoint(13, 39, 38, "cross-aisle", 1.3),
        _checkpoint(14, 58, 30, "rack-d", 1.05),
        _checkpoint(15, 77, 30, "rack-d", 1.0),
        _checkpoint(16, 14, 47, "staging", 1.2),
        _checkpoint(17, 39, 47, "cross-aisle", 1.2),
        _checkpoint(18, 68, 47, "rack-d", 1.0),
    ]
    docks = _docks([(5, 5), (10, 5), (15, 5), (20, 5)])
    b.finish(checkpoints, docks)
    return Layout(
        "warehouse", "Warehouse",
        "Rack aisles, a central cross-aisle, staging areas, and a south dock bank.",
        frozenset(b.blocked), frozenset(b.narrow), frozenset(b.exclusion),
        tuple(checkpoints), tuple(docks), tuple(b.bottlenecks),
        dynamic_density=1.0, localization_risk=0.9, connectivity_risk=0.8)


def _construction() -> Layout:
    b = _Builder()
    # Partially fitted floor: rooms, temporary partitions, material stacks,
    # and an exclusion zone around an open riser.
    b.wall_x(27, [(8, 11), (34, 37)])
    b.wall_x(55, [(20, 23), (44, 47)])
    b.wall_y(28, [(12, 15), (40, 43), (68, 71)])
    b.rect(8, 38, 18, 42)        # material stack
    b.rect(34, 8, 45, 12)        # formwork
    b.rect(62, 32, 73, 37)       # stored plant
    b.rect(64, 8, 72, 13)        # scaffold base
    b.rect(34, 42, 42, 47)       # temporary cabins
    b.rect(7, 16, 14, 19)        # pallets
    b.rect(45, 34, 50, 38, b.exclusion)  # open riser exclusion
    b.blocked.update(b.exclusion)
    b.narrow_rect("construction-hoist-lobby", "hoist lobby", 3, 45, 12, 52)
    b.narrow_rect("construction-material-pass", "material pass", 19, 23, 25, 26)
    checkpoints = [
        _checkpoint(1, 6, 8, "west-core", 1.1),
        _checkpoint(2, 18, 8, "west-core", 1.0),
        _checkpoint(3, 18, 24, "west-fitout", 1.25),
        _checkpoint(4, 8, 33, "west-fitout", 1.15),
        _checkpoint(5, 22, 47, "hoist", 1.35),
        _checkpoint(6, 34, 18, "central", 1.1),
        _checkpoint(7, 47, 18, "central", 1.15),
        _checkpoint(8, 39, 24, "central", 1.2),
        _checkpoint(9, 48, 41, "riser", 1.45),
        _checkpoint(10, 38, 51, "cabins", 1.1),
        _checkpoint(11, 51, 51, "central-north", 1.05),
        _checkpoint(12, 63, 18, "east-fitout", 1.2),
        _checkpoint(13, 77, 18, "east-fitout", 1.05),
        _checkpoint(14, 77, 25, "east-core", 1.1),
        _checkpoint(15, 59, 41, "east-plant", 1.3),
        _checkpoint(16, 77, 42, "east-plant", 1.15),
        _checkpoint(17, 68, 51, "east-north", 1.0),
        _checkpoint(18, 14, 51, "hoist", 1.3),
    ]
    docks = _docks([(5, 49), (9, 49), (13, 49), (17, 49)])
    b.finish(checkpoints, docks)
    return Layout(
        "construction", "Construction floor",
        "Partitioned fit-out floor with material stacks, a hoist lobby, and an exclusion zone.",
        frozenset(b.blocked), frozenset(b.narrow), frozenset(b.exclusion),
        tuple(checkpoints), tuple(docks), tuple(b.bottlenecks),
        dynamic_density=1.35, localization_risk=1.3, connectivity_risk=1.25)


def _industrial() -> Layout:
    b = _Builder()
    # Process equipment islands, pipe racks, a control room, and utility
    # corridors.  Several checkpoints sit in higher-risk equipment zones.
    b.wall_x(62, [(10, 13), (38, 41)], y0=28)
    b.wall_y(28, [(18, 21), (45, 48)], x0=42)
    for rect in [
        (9, 10, 20, 16), (27, 10, 38, 16), (45, 10, 56, 16),
        (9, 25, 20, 31), (27, 25, 38, 31),
        (9, 40, 20, 46), (27, 40, 38, 46), (67, 34, 78, 40),
        (67, 45, 76, 50), (45, 40, 55, 46),
    ]:
        b.rect(*rect)
    b.rect(68, 5, 79, 12)        # control / electrical room block
    b.narrow_rect("industrial-pipe-corridor", "pipe corridor", 21, 8, 25, 48)
    b.narrow_rect("industrial-utility-pass", "utility pass", 39, 23, 43, 48)
    b.narrow_rect("industrial-dock-approach", "dock approach", 3, 3, 18, 7)
    checkpoints = [
        _checkpoint(1, 5, 20, "pumps", 1.2),
        _checkpoint(2, 23, 20, "pipe-rack", 1.35),
        _checkpoint(3, 41, 20, "compressors", 1.25),
        _checkpoint(4, 59, 20, "process", 1.15),
        _checkpoint(5, 77, 20, "process", 1.1),
        _checkpoint(6, 5, 35, "pumps", 1.2),
        _checkpoint(7, 23, 35, "pipe-rack", 1.4),
        _checkpoint(8, 41, 35, "utility", 1.3),
        _checkpoint(9, 59, 35, "process", 1.15),
        _checkpoint(10, 5, 50, "tanks", 1.15),
        _checkpoint(11, 23, 50, "tanks", 1.2),
        _checkpoint(12, 41, 50, "utility", 1.25),
        _checkpoint(13, 59, 50, "process", 1.1),
        _checkpoint(14, 77, 50, "electrical", 1.2),
        _checkpoint(15, 64, 16, "control", 1.05),
        _checkpoint(16, 64, 43, "electrical", 1.25),
        _checkpoint(17, 50, 5, "loading", 1.1),
        _checkpoint(18, 14, 5, "dock", 1.05),
    ]
    docks = _docks([(4, 4), (8, 4), (12, 4), (16, 4)])
    b.finish(checkpoints, docks)
    return Layout(
        "industrial", "Industrial facility",
        "Equipment islands, pipe corridors, utility zones, and a control-room block.",
        frozenset(b.blocked), frozenset(b.narrow), frozenset(b.exclusion),
        tuple(checkpoints), tuple(docks), tuple(b.bottlenecks),
        dynamic_density=0.8, localization_risk=1.15, connectivity_risk=1.05)


_LAYOUTS = {layout.layout_id: layout
            for layout in (_warehouse(), _construction(), _industrial())}


def get_layout(layout_id: str) -> Layout:
    try:
        return _LAYOUTS[layout_id]
    except KeyError as exc:
        raise ValueError(f"unknown layout: {layout_id}") from exc


def all_layouts() -> tuple[Layout, ...]:
    return tuple(_LAYOUTS.values())


@lru_cache(maxsize=None)
def _inflated_blocked(layout_id: str, inflation: int) -> frozenset[Cell]:
    blocked = get_layout(layout_id).blocked
    if not inflation:
        return blocked
    inflated = set(blocked)
    for x, y in blocked:
        for dx in range(-inflation, inflation + 1):
            for dy in range(-inflation, inflation + 1):
                inflated.add((x + dx, y + dy))
    return frozenset(inflated)


def astar(start: Cell, goal: Cell, blocked: frozenset[Cell],
          inflation: int = 1) -> tuple[Cell, ...] | None:
    """A* over the occupancy grid with one-cell safety inflation."""
    if inflation:
        inflated = set(blocked)
        for x, y in blocked:
            for dx in range(-inflation, inflation + 1):
                for dy in range(-inflation, inflation + 1):
                    inflated.add((x + dx, y + dy))
        blocked_set = inflated - {start, goal}
    else:
        blocked_set = set(blocked) - {start, goal}

    open_heap: list[tuple[float, Cell]] = [(0.0, start)]
    came: dict[Cell, Cell | None] = {start: None}
    gscore = {start: 0.0}
    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came[current]
            return tuple(reversed(path))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbour = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbour[0] < WIDTH and 0 <= neighbour[1] < HEIGHT):
                continue
            if neighbour in blocked_set:
                continue
            if dx and dy and ((current[0] + dx, current[1]) in blocked_set or
                              (current[0], current[1] + dy) in blocked_set):
                continue
            step = math.hypot(dx, dy)
            new_g = gscore[current] + step
            if new_g < gscore.get(neighbour, float("inf")):
                gscore[neighbour] = new_g
                came[neighbour] = current
                heuristic = math.hypot(goal[0] - neighbour[0],
                                       goal[1] - neighbour[1])
                heapq.heappush(open_heap, (new_g + heuristic, neighbour))
    return None


@lru_cache(maxsize=None)
def _paths_from(layout_id: str, origin: str) -> dict[Cell, Cell | None]:
    """Dijkstra tree from one operational node.

    The event model asks for many checkpoint-to-checkpoint routes.  One
    Dijkstra search per origin is far faster than an A* search per pair and
    gives identical shortest-path distances on the same inflated grid.
    """
    layout = get_layout(layout_id)
    start = layout.nodes[origin].cell
    blocked = set(_inflated_blocked(layout_id, 1)) - {start}
    # Operational nodes remain reachable even when safety inflation touches
    # their cell; static geometry itself was already cleared in _Builder.
    blocked -= {node.cell for node in layout.checkpoints + layout.docks}
    distances = {start: 0.0}
    previous: dict[Cell, Cell | None] = {start: None}
    heap: list[tuple[float, Cell]] = [(0.0, start)]
    while heap:
        distance, current = heapq.heappop(heap)
        if distance != distances[current]:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbour = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbour[0] < WIDTH and 0 <= neighbour[1] < HEIGHT):
                continue
            if neighbour in blocked:
                continue
            if dx and dy and ((current[0] + dx, current[1]) in blocked or
                              (current[0], current[1] + dy) in blocked):
                continue
            new_distance = distance + math.hypot(dx, dy)
            if new_distance < distances.get(neighbour, float("inf")):
                distances[neighbour] = new_distance
                previous[neighbour] = current
                heapq.heappush(heap, (new_distance, neighbour))
    return previous


@lru_cache(maxsize=None)
def _cached_route(layout_id: str, origin: str, destination: str) -> Route:
    layout = get_layout(layout_id)
    nodes = layout.nodes
    if origin not in nodes or destination not in nodes:
        raise ValueError(f"unknown route node: {origin} -> {destination}")
    start, goal = nodes[origin].cell, nodes[destination].cell
    if start == goal:
        return Route(origin, destination, (start,), 0.0, 0.0, (), ())
    previous = _paths_from(layout_id, origin)
    if goal not in previous:
        raise ValueError(f"no route in {layout_id}: {origin} -> {destination}")
    reversed_cells = []
    current: Cell | None = goal
    while current is not None:
        reversed_cells.append(current)
        current = previous[current]
    cells = tuple(reversed(reversed_cells))

    cumulative = [0.0]
    for previous, current in zip(cells, cells[1:]):
        step = math.hypot(current[0] - previous[0],
                          current[1] - previous[1]) * CELL_M
        cumulative.append(cumulative[-1] + step)
    distance = cumulative[-1]
    narrow_distance = 0.0
    for index, cell in enumerate(cells[:-1]):
        if cell in layout.narrow or cells[index + 1] in layout.narrow:
            narrow_distance += cumulative[index + 1] - cumulative[index]

    bottleneck_ids: list[str] = []
    offsets: list[float] = []
    cell_index = {cell: index for index, cell in enumerate(cells)}
    for bottleneck in layout.bottlenecks:
        hits = [cell_index[cell] for cell in bottleneck.cells
                if cell in cell_index]
        if hits:
            bottleneck_ids.append(bottleneck.bottleneck_id)
            offsets.append(cumulative[min(hits)])
    return Route(
        origin=origin,
        destination=destination,
        cells=cells,
        distance_m=distance,
        narrow_fraction=(narrow_distance / distance if distance else 0.0),
        bottlenecks=tuple(bottleneck_ids),
        bottleneck_offsets_m=tuple(offsets),
    )


def validate_layout(layout: Layout) -> list[str]:
    """Return human-readable layout problems; empty means valid."""
    problems: list[str] = []
    ids = [node.node_id for node in layout.checkpoints + layout.docks]
    if len(ids) != len(set(ids)):
        problems.append("duplicate node IDs")
    for node in layout.checkpoints + layout.docks:
        if node.cell in layout.blocked:
            problems.append(f"{node.node_id} is inside a blocked cell")
        if node.cell in layout.exclusion:
            problems.append(f"{node.node_id} is inside an exclusion cell")
    for dock in layout.docks:
        for checkpoint in layout.checkpoints:
            try:
                route = layout.route(dock.node_id, checkpoint.node_id)
            except ValueError:
                problems.append(
                    f"no route {dock.node_id} -> {checkpoint.node_id}")
                continue
            if route.distance_m <= 0:
                problems.append(
                    f"non-positive route {dock.node_id} -> {checkpoint.node_id}")
    return problems
