"""Charts, animated 90-day deployment, dashboard, and PDF for Simulation v3."""
from __future__ import annotations

import html
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

from .deployment import STRATEGIES, STRATEGY_ORDER
from .layouts import HEIGHT, get_layout
from .visuals import NAVY, TEAL, _draw_layout

COLORS = {"conservative": "#2563EB", "accelerated": "#D97706",
          "adaptive_ops": TEAL}
LABELS = {"conservative": "Conservative", "accelerated": "Accelerated",
          "adaptive_ops": "Adaptive ops"}
LIGHT = "#E2E8F0"
GRAY = "#64748B"


def _style(ax) -> None:
    ax.grid(axis="y", color=LIGHT, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_strategy_chart(summary: dict, path: Path) -> None:
    panels = [
        ("completion_rate", "Completion rate", 100, "%"),
        ("sla_rate", "On-time SLA rate", 100, "%"),
        ("interventions_per_task", "Interventions / task", 1, ""),
        ("operator_min_per_completed", "Operator min / completed", 1, ""),
        ("cost_per_completed", "Cost / completed ($)", 1, ""),
        ("completed_tasks", "Completed tasks / deployment", 1, ""),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), dpi=180)
    for ax, (key, label, scale, suffix) in zip(axes.flat, panels):
        values = [summary[name][key] * scale for name in STRATEGY_ORDER]
        errors = []
        for name in STRATEGY_ORDER:
            low, high = summary[name][f"{key}_deployment_bootstrap95"]
            errors.append([max(0.0, summary[name][key] * scale - low * scale),
                           max(0.0, high * scale - summary[name][key] * scale)])
        bars = ax.bar([LABELS[name] for name in STRATEGY_ORDER], values,
                      color=[COLORS[name] for name in STRATEGY_ORDER],
                      width=0.58, yerr=np.array(errors).T, capsize=4,
                      error_kw={"elinewidth": 1.2, "ecolor": NAVY})
        ax.set_title(label, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        upper = max(values) * 1.22 if max(values) else 1
        ax.set_ylim(0, upper)
        ax.tick_params(axis="x", labelsize=9)
        for bar, value in zip(bars, values):
            text = (f"{value:.1f}{suffix}" if scale == 100
                    else f"{value:,.2f}" if value < 100 else f"{value:,.0f}")
            ax.text(bar.get_x() + bar.get_width() / 2, value + upper * 0.035,
                    text, ha="center", fontsize=9.5, weight="bold",
                    color=NAVY)
    fig.suptitle("90-day deployment strategies: quality, burden, cost, throughput",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_trajectory_chart(trajectories: dict, path: Path) -> None:
    panels = [
        ("completion_rate", "Completion rate", 100, "%"),
        ("sla_rate", "On-time SLA rate", 100, "%"),
        ("operator_min_per_completed", "Operator min / completed", 1, ""),
        ("cost_per_completed", "Cost / completed ($)", 1, ""),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=180)
    for ax, (key, label, scale, suffix) in zip(axes.flat, panels):
        for name in STRATEGY_ORDER:
            weeks = trajectories[name]
            x = [(week["day_start"] + week["day_end"]) / 2 for week in weeks]
            y = [week[key] * scale for week in weeks]
            ax.plot(x, y, marker="o", markersize=3.5, linewidth=2.3,
                    color=COLORS[name], label=LABELS[name])
        for gate_day in (30, 60, 90):
            ax.axvline(gate_day, color="#CBD5E1", linestyle="--",
                       linewidth=1.0)
        ax.set_xlim(0, 92)
        ax.set_xlabel("Deployment day (weekly means; dashed = gates)")
        ax.set_ylabel(suffix or label)
        ax.set_title(label, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("90-day trajectories: ramp, learning, and mature operations",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_gate_chart(summary: dict, path: Path) -> None:
    gates = [("day30", "Day 30"), ("day60", "Day 60"), ("day90", "Day 90"),
             ("all_gates", "All gates")]
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=180)
    x = np.arange(len(gates))
    width = 0.24
    for offset, name in enumerate(STRATEGY_ORDER):
        values = [100 * summary[name][f"gate_{gate}_pass_rate"]
                  for gate, _ in gates]
        errors = []
        for gate, _ in gates:
            low, high = summary[name][f"gate_{gate}_pass_wilson95"]
            errors.append([max(0.0, values[gates.index((gate, dict(gates)[gate]))]
                               - 100 * low),
                           max(0.0, 100 * high
                               - values[gates.index((gate, dict(gates)[gate]))])])
        bars = ax.bar(x + (offset - 1) * width, values, width=width,
                      color=COLORS[name], label=LABELS[name],
                      yerr=np.array(errors).T, capsize=3,
                      error_kw={"elinewidth": 1.1, "ecolor": NAVY})
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 2.0,
                    f"{value:.0f}%", ha="center", fontsize=9.5,
                    weight="bold", color=NAVY)
    ax.set_xticks(x, [label for _, label in gates])
    ax.set_ylabel("Deployments passing gate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Expansion gate pass rates (Wilson 95% intervals)",
                 fontsize=14, weight="bold", color=NAVY)
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_operator_chart(summary: dict, path: Path) -> None:
    panels = [
        ("operator_wait_min_per_intervention",
         "Mean operator queue wait / intervention (min)"),
        ("operator_wait_p90_min", "Daily p90 queue wait, 90th pct (min)"),
        ("operator_fte", "Average operators on shift (FTE)"),
        ("operator_utilization", "Hands-on operator utilization"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=180)
    for ax, (key, label) in zip(axes.flat, panels):
        scale = 100 if key == "operator_utilization" else 1
        values = [summary[name][key] * scale for name in STRATEGY_ORDER]
        bars = ax.bar([LABELS[name] for name in STRATEGY_ORDER], values,
                      color=[COLORS[name] for name in STRATEGY_ORDER],
                      width=0.58)
        ax.set_title(label, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        upper = max(values) * 1.22 if max(values) else 1
        ax.set_ylim(0, upper)
        for bar, value in zip(bars, values):
            text = f"{value:.1f}%" if scale == 100 else f"{value:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + upper * 0.03,
                    text, ha="center", fontsize=10, weight="bold", color=NAVY)
    fig.suptitle("Finite operator capacity: queue wait is separate from hands-on minutes",
                 fontsize=13.5, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_pareto_chart(pareto: dict, path: Path) -> None:
    causes = [row["cause"] for row in pareto["adaptive_ops"]]
    labels = [cause.replace("_", " ").title() for cause in causes]
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=180)
    y = np.arange(len(causes))
    height = 0.24
    for offset, name in enumerate(STRATEGY_ORDER):
        by_cause = {row["cause"]: row for row in pareto[name]}
        values = [by_cause[cause]["operator_min_per_deployment"]
                  for cause in causes]
        ax.barh(y + (offset - 1) * height, values, height=height,
                color=COLORS[name], label=LABELS[name])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Hands-on operator minutes per 90-day deployment")
    ax.set_title("Operator-burden Pareto by cause and strategy",
                 fontsize=14, weight="bold", color=NAVY)
    ax.grid(axis="x", color=LIGHT, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_chart(sensitivity_summary: dict, path: Path) -> None:
    titles = {
        "operator_staffing": "Operator staffing",
        "map_drift": "Map drift rate",
        "regression_severity": "Release regression severity",
        "demand_growth": "Demand growth",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=180)
    for ax, (parameter, title) in zip(axes.flat, titles.items()):
        levels = list(sensitivity_summary[parameter].keys())
        x = np.arange(len(levels))
        for name in STRATEGY_ORDER:
            y = [100 * sensitivity_summary[parameter][level][name]
                 ["gate_all_gates_pass_rate"] for level in levels]
            ax.plot(x, y, marker="o", linewidth=2.4, color=COLORS[name],
                    label=LABELS[name])
            for xi, yi in zip(x, y):
                ax.text(xi, yi + 2.2, f"{yi:.0f}%", ha="center",
                        fontsize=8.5, color=COLORS[name], weight="bold")
        ax.set_xticks(x, levels, fontsize=9)
        ax.set_ylim(-4, 104)
        ax.set_ylabel("All-gates pass rate (%)")
        ax.set_title(title, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Sensitivity: what moves the expansion decision?",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_deployment_gif(path: Path, daily_means: dict) -> None:
    """Animate 90 days: site map with robots plus strategy trajectories."""
    layout = get_layout("construction")
    fig, (ax_map, ax_chart) = plt.subplots(
        1, 2, figsize=(13, 5.6), dpi=130,
        gridspec_kw={"width_ratios": [1.25, 1.0]})
    _draw_layout(ax_map, layout, title=False)
    ax_map.set_title("Construction floor: fleet in operation",
                     fontsize=12, weight="bold", color=NAVY)
    robot_colors = [TEAL, "#2563EB", "#D97706"]
    dots = [ax_map.scatter([], [], s=180, color=color, edgecolors="white",
                           linewidths=1.4, zorder=10)
            for color in robot_colors]
    status = ax_map.text(
        1, HEIGHT - 2, "", fontsize=10, color="white",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=NAVY, alpha=0.9),
        zorder=12)
    checkpoints = [node.cell for node in layout.checkpoints]
    # Deterministic robot itineraries along real route polylines.
    itineraries = []
    for robot in range(3):
        points = []
        current = layout.docks[robot].node_id
        for step in range(90):
            destination = layout.checkpoints[
                (step * 5 + robot * 6) % len(checkpoints)].node_id
            route = layout.route(current, destination)
            points.append(np.array(route.cells, dtype=float))
            current = destination
        itineraries.append(points)

    lines = {}
    for name in STRATEGY_ORDER:
        line, = ax_chart.plot([], [], linewidth=2.4, color=COLORS[name],
                              label=LABELS[name])
        lines[name] = line
    for gate_day in (30, 60, 90):
        ax_chart.axvline(gate_day, color="#CBD5E1", linestyle="--",
                         linewidth=1.0)
        ax_chart.text(gate_day, 101.2, f"Day {gate_day}", ha="center",
                      fontsize=8.5, color=GRAY)
    ax_chart.set_xlim(0, 92)
    ax_chart.set_ylim(78, 103)
    ax_chart.set_xlabel("Deployment day")
    ax_chart.set_ylabel("Mean daily completion (%)")
    ax_chart.set_title("Completion trajectory by strategy",
                       fontsize=12, weight="bold", color=NAVY)
    _style(ax_chart)
    ax_chart.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("90-day autonomous inspection deployment",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    def update(day_index: int):
        day = day_index + 1
        for robot in range(3):
            points = itineraries[robot][day_index]
            fraction = ((day_index * 7 + robot * 3) % 10) / 10.0
            index = min(len(points) - 1,
                        int(fraction * (len(points) - 1)))
            dots[robot].set_offsets([points[index]])
        scheduled = daily_means["adaptive_ops"][day_index]["scheduled_tasks"]
        status.set_text(f"Day {day} of 90   adaptive scheduled tasks "
                        f"{scheduled:.0f}")
        for name in STRATEGY_ORDER:
            days = daily_means[name][:day]
            x = [item["day"] for item in days]
            y = [100 * item["completion_rate"] for item in days]
            lines[name].set_data(x, y)
        return dots + list(lines.values()) + [status]

    animation = FuncAnimation(fig, update, frames=90, interval=120,
                              blit=False)
    animation.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)


def make_dashboard(path: Path, summary: dict, pareto: dict) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    rows_spec = [
        ("Completion rate", "completion_rate", pct),
        ("On-time SLA rate", "sla_rate", pct),
        ("Completed tasks / deployment", "completed_tasks",
         lambda v: f"{v:,.0f}"),
        ("Interventions / task", "interventions_per_task",
         lambda v: f"{v:.3f}"),
        ("Operator min / completed", "operator_min_per_completed",
         lambda v: f"{v:.2f}"),
        ("Operator queue wait / intervention", 
         "operator_wait_min_per_intervention", lambda v: f"{v:.2f} min"),
        ("Cost / completed inspection", "cost_per_completed",
         lambda v: f"${v:.2f}"),
        ("Mature cost / completed (Days 61-90)",
         "mature_cost_per_completed", lambda v: f"${v:.2f}"),
        ("All-gates pass rate", "gate_all_gates_pass_rate", pct),
        ("Steady-state share", "steady_state_share", pct),
    ]
    rows = "".join(
        "<tr><td>" + html.escape(label) + "</td>" + "".join(
            f"<td>{formatter(summary[name][key])}</td>"
            for name in STRATEGY_ORDER) + "</tr>"
        for label, key, formatter in rows_spec)
    pareto_rows = "".join(
        f"<tr><td>{html.escape(row['cause'].replace('_', ' ').title())}</td>"
        f"<td>{row['incidents']:,.0f}</td>"
        f"<td>{row['interventions']:,.0f}</td>"
        f"<td>{row['operator_min_per_deployment']:,.0f}</td>"
        f"<td>{100 * row['operator_min_share']:.1f}%</td></tr>"
        for row in pareto["adaptive_ops"])
    headers = "".join(f"<th>{html.escape(STRATEGIES[name].label)}</th>"
                      for name in STRATEGY_ORDER)
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Autonomous Site Inspection Simulator v3 Dashboard</title>
<style>
body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f1f5f9;color:#1e293b}}
main{{max-width:1180px;margin:auto;padding:32px}}
h1,h2{{color:#17365d}} .card{{background:white;border-radius:16px;padding:24px;margin:20px 0;box-shadow:0 8px 28px #0f172a14}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:11px;border-bottom:1px solid #e2e8f0;text-align:left}}
img{{width:100%;border-radius:12px}} .note{{color:#64748b;line-height:1.55}}
</style></head><body><main>
<h1>Autonomous Site Inspection Deployment Simulator v3</h1>
<p class="note">90-day deployment simulation across warehouse, construction, and industrial
layouts. Three deployment strategies replay identical paired latent scenarios: demand noise,
task pools, incident draws, map drift, release severities, and robot failures. Route exposure
comes from A* paths on occupancy grids; incident, staffing, and cost inputs are explicit
planning assumptions, not field measurements.</p>
<section class="card"><h2>Strategy comparison</h2>
<table><tr><th>Metric</th>{headers}</tr>{rows}</table>
<img src="media/v3/strategy-comparison.png" alt="Strategy comparison charts"></section>
<section class="card"><h2>90-day deployment</h2>
<img src="media/v3/deployment-90-day.gif" alt="Animated 90-day deployment"></section>
<section class="card"><h2>Trajectories</h2>
<img src="media/v3/trajectories.png" alt="90-day trajectories"></section>
<section class="card"><h2>Expansion gates</h2>
<img src="media/v3/gate-pass-rates.png" alt="Gate pass rates"></section>
<section class="card"><h2>Operator capacity</h2>
<img src="media/v3/operator-queue.png" alt="Operator queue and staffing charts"></section>
<section class="card"><h2>Sensitivity</h2>
<img src="media/v3/sensitivity.png" alt="Sensitivity charts"></section>
<section class="card"><h2>Operator-burden Pareto (adaptive operations)</h2>
<table><tr><th>Cause</th><th>Incidents</th><th>Interventions</th>
<th>Operator min / deployment</th><th>Share</th></tr>{pareto_rows}</table>
<img src="media/v3/failure-pareto.png" alt="Failure Pareto chart"></section>
</main></body></html>"""
    path.write_text(document)


def make_v3_pdf(path: Path, summary: dict, design: dict) -> None:
    """One-page v3 summary PDF; the v2 PDF is preserved separately."""
    adaptive = summary["adaptive_ops"]
    conservative = summary["conservative"]
    accelerated = summary["accelerated"]
    fig = plt.figure(figsize=(8.5, 11), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 850)
    ax.set_ylim(0, 1100)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 1002), 850, 98, boxstyle="square,pad=0",
                                facecolor=NAVY, edgecolor=NAVY))
    ax.text(48, 1062, "Autonomous Site Inspection", fontsize=22,
            weight="bold", color="white", va="center")
    ax.text(48, 1032, "Deployment Simulator v3", fontsize=22,
            weight="bold", color="white", va="center")
    ax.text(802, 1062, "Nihar Srikantappa", fontsize=13, weight="bold",
            color="white", ha="right", va="center")
    ax.text(802, 1038, "Technical Program Management", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")
    ax.text(802, 1018, "Enterprise AI Deployment", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")

    ax.text(48, 972, "90-day deployment simulation", fontsize=13,
            weight="bold", color=NAVY)
    purpose = (
        f"{design['deployments_per_strategy']} paired 90-day deployments per "
        f"strategy across warehouse, construction, and industrial layouts "
        f"({design['replications_per_layout']} per layout). Conservative "
        "supervised ramp, accelerated unattended ramp, and adaptive "
        "operations replay identical demand, incident, map-drift, release, "
        "and robot-failure draws.")
    ax.text(48, 946, "\n".join(textwrap.wrap(purpose, 92)), fontsize=10.5,
            color="#1F2937", va="top", linespacing=1.35)

    metrics = [
        (f"{100 * adaptive['gate_all_gates_pass_rate']:.0f}%",
         "adaptive all-gates pass"),
        (f"{100 * adaptive['completion_rate']:.1f}%",
         "adaptive completion"),
        (f"\\${accelerated['mature_cost_per_completed']:.2f}",
         "accelerated mature cost"),
        (f"{accelerated['completed_tasks']:,.0f}",
         "accelerated completed / deployment"),
    ]
    x = 48
    for value, label in metrics:
        ax.add_patch(FancyBboxPatch(
            (x, 774), 174, 82, boxstyle="round,pad=6,rounding_size=10",
            facecolor="#E8F3F1", edgecolor="#C7E4DE"))
        ax.text(x + 87, 829, value, fontsize=20, weight="bold", color=NAVY,
                ha="center", va="center")
        ax.text(x + 87, 798, "\n".join(textwrap.wrap(label, 24)),
                fontsize=8.5, color=GRAY, ha="center", va="center")
        x += 190

    ax.text(48, 742, "What the simulation shows", fontsize=13,
            weight="bold", color=NAVY)
    bullets = [
        f"Adaptive operations passes all Day 30/60/90 gates in "
        f"{100 * adaptive['gate_all_gates_pass_rate']:.0f}% of deployments, "
        f"versus {100 * conservative['gate_all_gates_pass_rate']:.0f}% "
        f"conservative and {100 * accelerated['gate_all_gates_pass_rate']:.0f}% "
        "accelerated. Safety is an absolute gate: any collision fails it.",
        f"Accelerated ramp completes the most inspections "
        f"({accelerated['completed_tasks']:,.0f} per deployment) at the "
        f"lowest mature cost (\\${accelerated['mature_cost_per_completed']:.2f} "
        "per completed), but thin late staffing, early unattended operation, "
        "and full-fleet releases leave operator queues and gate risk high.",
        f"Adaptive operations costs more per completed inspection "
        f"(\\${adaptive['cost_per_completed']:.2f} over 90 days; "
        f"\\${adaptive['mature_cost_per_completed']:.2f} mature) because it "
        "pays for a spare robot, frequent map refreshes, preventive "
        "maintenance, and release staffing. The return is gate reliability.",
        f"Conservative ramp protects quality with supervision through Day 60, "
        f"but slower demand growth completes fewer inspections "
        f"({conservative['completed_tasks']:,.0f} per deployment) and early "
        "fixed staffing makes 90-day unit cost the highest of the three.",
        "Operator queue wait is measured separately from hands-on minutes: "
        "staffing coverage, not just intervention count, decides whether "
        "recoverable incidents become SLA failures.",
    ]
    y = 714
    for item in bullets:
        wrapped = textwrap.wrap(item, 96)
        ax.text(48, y, "•", fontsize=11, color=TEAL, weight="bold", va="top")
        ax.text(68, y, "\n".join(wrapped), fontsize=10.2, color="#1F2937",
                va="top", linespacing=1.3)
        y -= 30 if len(wrapped) == 1 else 45 if len(wrapped) == 2 else 60

    ax.add_patch(FancyBboxPatch(
        (48, 250), 754, 118, boxstyle="round,pad=10,rounding_size=12",
        facecolor=NAVY, edgecolor=NAVY))
    ax.text(72, 342, "Deployment lesson", fontsize=13, weight="bold",
            color="white")
    lesson = (
        "Ramp speed buys throughput. Operating discipline buys the right to "
        "expand. Map refresh cadence, release controls, maintenance posture, "
        "and operator staffing decide whether Day 90 evidence supports "
        "expansion or remediation.")
    ax.text(72, 316, "\n".join(textwrap.wrap(lesson, 94)), fontsize=10.3,
            color="#E2E8F0", va="top", linespacing=1.35)

    ax.add_patch(FancyBboxPatch(
        (48, 150), 754, 76, boxstyle="round,pad=8,rounding_size=10",
        facecolor="#EEF4F7", edgecolor="#D7E3EA"))
    demonstrates = (
        "What this demonstrates: stage-gate design, paired Monte Carlo "
        "comparison, operator-capacity planning, map and release management, "
        "maintenance strategy, and expansion decision analysis.")
    ax.text(68, 208, "\n".join(textwrap.wrap(demonstrates, 96)), fontsize=10,
            color="#1F2937", va="top", linespacing=1.3)

    footer = (
        "Scope: deployment and operations simulation. Route exposure from "
        "occupancy-grid shortest paths; demand, incidents, map drift, "
        "releases, queues, maintenance, learning, and costs from explicit "
        "planning assumptions, not field measurements or customer ROI.")
    ax.text(48, 122, "\n".join(textwrap.wrap(footer, 112)), fontsize=8.3,
            color=GRAY, va="top", linespacing=1.3)
    ax.text(48, 42, "December 2026", fontsize=8.5, color=GRAY)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
