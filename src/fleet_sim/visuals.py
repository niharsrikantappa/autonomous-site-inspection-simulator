"""Charts, layout maps, dashboard, and animated sample shift for v2."""
from __future__ import annotations

import html
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

from .engine import ADAPTIVE, SimConfig, generate_scenario, simulate_shift
from .layouts import CELL_M, HEIGHT, WIDTH, Layout, all_layouts, get_layout

NAVY = "#17365D"
TEAL = "#0F766E"
ORANGE = "#D97706"
GRAY = "#64748B"
LIGHT = "#E2E8F0"


def _layout_grid(layout: Layout) -> np.ndarray:
    grid = np.zeros((HEIGHT, WIDTH))
    for x, y in layout.narrow:
        grid[y, x] = 1
    for x, y in layout.exclusion:
        grid[y, x] = 3
    for x, y in layout.blocked:
        if (x, y) not in layout.exclusion:
            grid[y, x] = 2
    return grid


def _draw_layout(ax, layout: Layout, title: bool = True) -> None:
    cmap = ListedColormap(["#F8FAFC", "#FEF3C7", "#334155", "#FCA5A5"])
    ax.imshow(_layout_grid(layout), origin="lower", cmap=cmap,
              vmin=0, vmax=3, interpolation="nearest")
    ax.scatter([n.cell[0] for n in layout.checkpoints],
               [n.cell[1] for n in layout.checkpoints],
               s=34, color=TEAL, edgecolors="white", linewidths=0.7, zorder=5)
    for node in layout.checkpoints:
        ax.text(node.cell[0] + 0.7, node.cell[1] + 0.7,
                node.node_id.replace("CP", ""), fontsize=6, color=NAVY)
    ax.scatter([n.cell[0] for n in layout.docks],
               [n.cell[1] for n in layout.docks],
               s=90, marker="s", color=ORANGE, edgecolors="white",
               linewidths=0.8, zorder=6)
    if title:
        ax.set_title(layout.name, fontsize=12, weight="bold", color=NAVY)
    ax.set_xlim(-1, WIDTH)
    ax.set_ylim(-1, HEIGHT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")


def make_layout_map(path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=180)
    for ax, layout in zip(axes, all_layouts()):
        _draw_layout(ax, layout)
    fig.suptitle("Simulation v2 site layouts: checkpoints, docks, narrow passages, exclusion zones",
                 fontsize=13, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_policy_chart(summary: dict, path: Path) -> None:
    metrics = [
        ("completion_rate", "Completion", 100, "%"),
        ("sla_rate", "On-time SLA", 100, "%"),
        ("interventions_per_task", "Interventions / task", 1, ""),
        ("operator_min_per_completed", "Operator min / completed", 1, ""),
        ("cost_per_completed", "Cost / completed ($)", 1, ""),
        ("traffic_delay_min", "Traffic delay / shift (min)", 1, ""),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=180)
    for ax, (key, label, scale, suffix) in zip(axes.flat, metrics):
        values = [summary["baseline"][key] * scale,
                  summary["adaptive"][key] * scale]
        bars = ax.bar(["Baseline", "Adaptive"], values,
                      color=[GRAY, TEAL], width=0.58)
        ax.set_title(label, fontsize=11, weight="bold", color=NAVY)
        ax.grid(axis="y", color=LIGHT, linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        upper = max(values) * 1.18 if max(values) else 1
        ax.set_ylim(0, upper)
        for bar, value in zip(bars, values):
            text = f"{value:.1f}{suffix}" if scale == 100 else f"{value:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + upper * 0.025,
                    text, ha="center", fontsize=10, weight="bold", color=NAVY)
    fig.suptitle("Headline paired comparison: fleet of 3, 12,096 scheduled tasks per policy",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_fleet_chart(fleet_summary: dict, path: Path) -> None:
    sizes = [1, 2, 3, 4]
    panels = [
        ("completion_rate", "Completion rate", 100),
        ("sla_rate", "On-time SLA rate", 100),
        ("cost_per_completed", "Cost per completed inspection ($)", 1),
        ("interventions_per_task", "Interventions per task", 1),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=180)
    for ax, (key, label, scale) in zip(axes.flat, panels):
        for policy, color, marker in (("baseline", GRAY, "o"),
                                      ("adaptive", TEAL, "s")):
            values = [fleet_summary[policy][str(size)][key] * scale
                      for size in sizes]
            ax.plot(sizes, values, marker=marker, linewidth=2.4,
                    color=color, label=policy.title())
        ax.set_xticks(sizes)
        ax.set_xlabel("Robots per site")
        ax.set_title(label, fontsize=11, weight="bold", color=NAVY)
        ax.grid(color=LIGHT, linewidth=0.7)
        ax.legend(frameon=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Fleet-size sensitivity: throughput gains versus operating cost",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_chart(sensitivity_summary: dict, path: Path) -> None:
    labels = {
        "escalation_multiplier": "Escalation wait multiplier",
        "dynamic_density": "Dynamic obstacle density",
        "localization_quality": "Localization error multiplier",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=180)
    for ax, (parameter, label) in zip(axes, labels.items()):
        values = sorted(sensitivity_summary[parameter], key=float)
        x = [float(value) for value in values]
        for policy, color, marker in (("baseline", GRAY, "o"),
                                      ("adaptive", TEAL, "s")):
            y = [sensitivity_summary[parameter][value][policy]
                 ["interventions_per_task"] for value in values]
            ax.plot(x, y, marker=marker, linewidth=2.4, color=color,
                    label=policy.title())
        ax.set_xlabel(label)
        ax.set_ylabel("Interventions per task")
        ax.grid(color=LIGHT, linewidth=0.7)
        ax.legend(frameon=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Operational sensitivity: what drives operator burden?",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_pareto_chart(pareto: dict, path: Path) -> None:
    rows = pareto["adaptive"]
    causes = [row["cause"].replace("_", " ").title() for row in rows]
    operator = [row["operator_min"] for row in rows]
    incidents = [row["incidents"] for row in rows]
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=180)
    y = np.arange(len(causes))
    bars = ax.barh(y, operator, color=TEAL, height=0.58)
    ax.set_yticks(y, causes)
    ax.invert_yaxis()
    ax.set_xlabel("Operator minutes across headline adaptive shifts")
    ax.set_title("Failure Pareto by operator burden (adaptive policy)",
                 fontsize=14, weight="bold", color=NAVY)
    ax.grid(axis="x", color=LIGHT, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, minutes, count in zip(bars, operator, incidents):
        ax.text(minutes + max(operator) * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{minutes:,.0f} min · {count:,} incidents",
                va="center", fontsize=10, color=NAVY)
    ax.set_xlim(0, max(operator) * 1.28)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_sample_gif(path: Path, config: SimConfig = SimConfig()) -> dict:
    """Animate one spatial fleet shift on the construction layout."""
    layout = get_layout("construction")
    scenario = generate_scenario(layout, seed=20261229 + 100_000, config=config)
    result = simulate_shift(scenario, ADAPTIVE, fleet_size=3, config=config,
                            record_segments=True)
    travel_segments = [segment for segment in result.segments
                       if segment.kind == "travel"
                       and segment.origin != segment.destination]
    # Precompute route polylines in grid coordinates.
    polylines = []
    for segment in travel_segments:
        route = layout.route(segment.origin, segment.destination)
        points = np.array(route.cells, dtype=float)
        lengths = np.r_[0, np.cumsum(np.hypot(np.diff(points[:, 0]),
                                              np.diff(points[:, 1])))]
        polylines.append((segment, points, lengths))

    fig, ax = plt.subplots(figsize=(10, 6.7), dpi=130)
    _draw_layout(ax, layout, title=False)
    colors = ["#0F766E", "#2563EB", "#D97706"]
    dots = [ax.scatter([], [], s=170, color=colors[i],
                       edgecolors="white", linewidths=1.4, zorder=10)
            for i in range(3)]
    trails = [ax.plot([], [], color=colors[i], alpha=0.28, linewidth=2)[0]
              for i in range(3)]
    active_routes = [ax.plot([], [], color=colors[i], alpha=0.75,
                             linewidth=2.5)[0] for i in range(3)]
    title = ax.set_title("", fontsize=13, weight="bold", color=NAVY)
    status = ax.text(1, HEIGHT - 2, "", fontsize=10, color="white",
                     bbox=dict(boxstyle="round,pad=0.45", facecolor=NAVY,
                               alpha=0.88), zorder=12)
    frames = 110

    def position(robot_id: int, minute: float) -> tuple[float, float]:
        active = None
        last = layout.docks[robot_id].cell
        for segment, points, lengths in polylines:
            if segment.robot_id != robot_id:
                continue
            if segment.start_min <= minute <= segment.end_min:
                active = (segment, points, lengths)
                break
            if segment.end_min < minute:
                last = layout.nodes[segment.destination].cell
        if active is None:
            return (float(last[0]), float(last[1]))
        segment, points, lengths = active
        if lengths[-1] == 0 or segment.end_min == segment.start_min:
            return tuple(points[-1])
        fraction = (minute - segment.start_min) / (
            segment.end_min - segment.start_min)
        distance = fraction * lengths[-1]
        index = int(np.searchsorted(lengths, distance))
        index = max(1, min(index, len(points) - 1))
        span = lengths[index] - lengths[index - 1] or 1.0
        local = (distance - lengths[index - 1]) / span
        point = points[index - 1] + local * (points[index] - points[index - 1])
        return (float(point[0]), float(point[1]))

    def update(frame: int):
        minute = frame / (frames - 1) * config.shift_minutes
        for robot_id in range(3):
            point = position(robot_id, minute)
            dots[robot_id].set_offsets([point])
            # Draw actual route polylines, not straight lines between
            # sparse animation frames.  Recent completed routes form the
            # trail; the active route is highlighted.
            recent = [(segment, points) for segment, points, _ in polylines
                      if segment.robot_id == robot_id
                      and segment.end_min <= minute][-7:]
            if recent:
                trail = np.vstack([
                    np.vstack([points, [[np.nan, np.nan]]])
                    for _, points in recent])
                trails[robot_id].set_data(trail[:, 0], trail[:, 1])
            active = [(segment, points) for segment, points, _ in polylines
                      if segment.robot_id == robot_id
                      and segment.start_min <= minute <= segment.end_min]
            if active:
                route_points = active[-1][1]
                active_routes[robot_id].set_data(
                    route_points[:, 0], route_points[:, 1])
            else:
                active_routes[robot_id].set_data([], [])
        completed = sum(task.finish_min is not None
                        and task.finish_min <= minute
                        and task.status == "completed"
                        for task in result.tasks)
        interventions = sum(task.interventions for task in result.tasks
                            if task.finish_min is not None
                            and task.finish_min <= minute)
        title.set_text("Sample fleet shift: construction floor, adaptive policy")
        status.set_text(
            f"t = {minute:5.0f} min   completed {completed}/112   "
            f"interventions {interventions}")
        return dots + trails + active_routes + [title, status]

    animation = FuncAnimation(fig, update, frames=frames, interval=110,
                              blit=False)
    animation.save(path, writer=PillowWriter(fps=9))
    plt.close(fig)
    return result.metrics(config)


def make_dashboard(path: Path, summary: dict, deltas: dict,
                   pareto: dict) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    def row(label: str, key: str, formatter) -> str:
        return (
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{formatter(summary['baseline'][key])}</td>"
            f"<td>{formatter(summary['adaptive'][key])}</td></tr>")

    rows = "".join([
        row("Completion rate", "completion_rate", pct),
        row("On-time SLA rate", "sla_rate", pct),
        row("Throughput per shift", "throughput_per_shift",
            lambda v: f"{v:.1f}"),
        row("Interventions per task", "interventions_per_task",
            lambda v: f"{v:.3f}"),
        row("Operator minutes per completed", "operator_min_per_completed",
            lambda v: f"{v:.2f}"),
        row("Cost per completed inspection", "cost_per_completed",
            lambda v: f"${v:.2f}"),
        row("Traffic delay per shift", "traffic_delay_min",
            lambda v: f"{v:.1f} min"),
        row("Downtime per shift", "downtime_min", lambda v: f"{v:.1f} min"),
    ])
    pareto_rows = "".join(
        f"<tr><td>{html.escape(item['cause'].replace('_', ' ').title())}</td>"
        f"<td>{item['incidents']:,}</td><td>{item['interventions']:,}</td>"
        f"<td>{item['operator_min']:,.0f}</td>"
        f"<td>{100 * item['operator_min_share']:.1f}%</td></tr>"
        for item in pareto["adaptive"])
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Autonomous Site Inspection Simulator v2 Dashboard</title>
<style>
body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f1f5f9;color:#1e293b}}
main{{max-width:1180px;margin:auto;padding:32px}}
h1,h2{{color:#17365d}} .card{{background:white;border-radius:16px;padding:24px;margin:20px 0;box-shadow:0 8px 28px #0f172a14}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:11px;border-bottom:1px solid #e2e8f0;text-align:left}}
img{{width:100%;border-radius:12px}} .note{{color:#64748b;line-height:1.55}}
</style></head><body><main>
<h1>Autonomous Site Inspection Deployment Simulator v2</h1>
<p class="note">Monte Carlo fleet operations across warehouse, construction, and industrial layouts.
Headline experiment: 108 paired shifts, 112 scheduled inspection tasks per shift, fleet of three,
12,096 scheduled tasks per policy. Spatial routes come from A* paths on occupancy grids; incident
rates are explicit stochastic assumptions, not field measurements.</p>
<section class="card"><h2>Policy comparison</h2>
<table><tr><th>Metric</th><th>Baseline FIFO</th><th>Adaptive deployment</th></tr>{rows}</table>
<p class="note">Paired completion delta: {100 * deltas['completion_rate']['mean_delta']:+.2f} percentage points;
SLA delta: {100 * deltas['sla_rate']['mean_delta']:+.2f} points;
cost delta: ${deltas['cost_per_completed']['mean_delta']:+.2f} per completed inspection.</p>
<img src="media/v2/policy-comparison.png" alt="Policy comparison charts"></section>
<section class="card"><h2>Site layouts</h2><img src="media/v2/layouts.png" alt="Three site layouts">
<p class="note">Teal points are inspection checkpoints, orange squares are charging docks,
pale yellow cells are narrow passages, and red cells are exclusion zones.</p></section>
<section class="card"><h2>Fleet-size sensitivity</h2>
<img src="media/v2/fleet-sensitivity.png" alt="Fleet size sensitivity charts"></section>
<section class="card"><h2>Operational sensitivity</h2>
<img src="media/v2/operational-sensitivity.png" alt="Operational sensitivity charts"></section>
<section class="card"><h2>Failure Pareto</h2>
<table><tr><th>Cause</th><th>Incidents</th><th>Interventions</th><th>Operator min</th><th>Share</th></tr>
{pareto_rows}</table><img src="media/v2/failure-pareto.png" alt="Failure Pareto chart"></section>
<section class="card"><h2>Sample fleet shift</h2>
<img src="media/v2/sample-fleet-shift.gif" alt="Animated sample fleet shift"></section>
</main></body></html>"""
    path.write_text(document)
