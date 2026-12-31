"""Charts, split-screen animation, dashboard, and PDF for Simulation v4."""
from __future__ import annotations

import base64
import html
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from .exploration import POLICIES, POLICY_ORDER
from .layouts import HEIGHT, WIDTH, get_layout
from .visuals import NAVY, TEAL

COLORS = {"nearest_wait": "#2563EB", "info_reroute": "#D97706",
          "risk_adaptive": TEAL}
LABELS = {name: POLICIES[name].label for name in POLICY_ORDER}
SHORT = {"nearest_wait": "Nearest +\nwait-first",
         "info_reroute": "Max info +\nreroute-first",
         "risk_adaptive": "Risk-aware\nadaptive"}
LIGHT = "#E2E8F0"
GRAY = "#64748B"


def _style(ax) -> None:
    ax.grid(axis="y", color=LIGHT, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _bar_panel(ax, summary: dict, key: str, title: str,
               scale: float = 1.0, suffix: str = "") -> None:
    values = [(summary[name][key] or 0) * scale for name in POLICY_ORDER]
    errors = []
    for name in POLICY_ORDER:
        low, high = summary[name][f"{key}_bootstrap95"]
        value = (summary[name][key] or 0) * scale
        errors.append([max(0.0, value - low * scale),
                       max(0.0, high * scale - value)])
    bars = ax.bar([SHORT[name] for name in POLICY_ORDER], values,
                  color=[COLORS[name] for name in POLICY_ORDER], width=0.58,
                  yerr=np.array(errors).T, capsize=4,
                  error_kw={"elinewidth": 1.1, "ecolor": NAVY})
    ax.set_title(title, fontsize=11, weight="bold", color=NAVY)
    _style(ax)
    upper = max(values) * 1.24 if max(values) else 1
    ax.set_ylim(0, upper)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, value in zip(bars, values):
        text = (f"{value:.1f}{suffix}" if scale == 100 or value >= 10
                else f"{value:.2f}{suffix}")
        ax.text(bar.get_x() + bar.get_width() / 2, value + upper * 0.03,
                text, ha="center", fontsize=9.5, weight="bold", color=NAVY)


def make_policy_chart(summary: dict, path: Path) -> None:
    panels = [
        ("coverage_final", "Reachable coverage", 100, "%"),
        ("checkpoints_inspected", "Checkpoints inspected / mission", 1, ""),
        ("time_to_90pct_coverage_min", "Time to 90% coverage (min)", 1, ""),
        ("distance_m", "Distance travelled (m)", 1, ""),
        ("yield_wait_min", "Human yield wait (min)", 1, ""),
        ("map_accuracy", "Belief-map accuracy", 100, "%"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), dpi=180)
    for ax, (key, title, scale, suffix) in zip(axes.flat, panels):
        _bar_panel(ax, summary, key, title, scale, suffix)
    fig.suptitle("Unknown-environment exploration: coverage, work, travel, and belief quality",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_trajectory_chart(trajectories: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=180)
    panels = [
        ("coverage", "Reachable coverage", 100, "%"),
        ("checkpoints_inspected", "Checkpoints inspected", 1, "count"),
        ("belief_accuracy", "Belief-map accuracy", 100, "%"),
    ]
    for ax, (key, title, scale, ylabel) in zip(axes, panels):
        for name in POLICY_ORDER:
            series = trajectories[name]
            ax.plot([p["minute"] for p in series],
                    [p[key] * scale for p in series],
                    linewidth=2.4, color=COLORS[name], label=LABELS[name])
        ax.set_xlabel("Mission minute")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Belief and productive work build together over the mission",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_human_chart(summary: dict, path: Path) -> None:
    panels = [
        ("near_misses", "Near misses / mission"),
        ("collisions", "Collisions / mission"),
        ("yield_count", "Yield episodes / mission"),
        ("checkpoint_deferrals", "Checkpoint deferrals / mission"),
        ("pull_aside_events", "Pull-aside events / mission"),
        ("interventions", "Interventions / mission"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), dpi=180)
    for ax, (key, title) in zip(axes.flat, panels):
        _bar_panel(ax, summary, key, title)
    fig.suptitle("Dynamic humans: safety, yielding, deferral, and escalation",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_decision_chart(decision_rows: list[dict], path: Path) -> None:
    outcomes = ["wait", "reroute", "defer", "escalate"]
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=180)
    x = np.arange(len(outcomes))
    width = 0.24
    lookup = {(row["policy"], row["outcome"]): row["events_per_mission"]
              for row in decision_rows}
    for offset, name in enumerate(POLICY_ORDER):
        values = [lookup.get((name, outcome), 0) for outcome in outcomes]
        bars = ax.bar(x + (offset - 1) * width, values, width=width,
                      color=COLORS[name], label=LABELS[name])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.08,
                    f"{value:.1f}", ha="center", fontsize=9,
                    weight="bold", color=NAVY)
    ax.set_xticks(x, [outcome.title() for outcome in outcomes])
    ax.set_ylabel("Events per mission")
    ax.set_title("Blocked-path decision outcomes",
                 fontsize=14, weight="bold", color=NAVY)
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_chart(sensitivity: dict, path: Path) -> None:
    titles = {
        "sensor_radius_m": "Sensor radius",
        "localization_drift": "Localization drift",
        "human_count": "Human count",
        "change_cells": "Dynamic-change cells",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=180)
    for ax, (parameter, title) in zip(axes.flat, titles.items()):
        levels = list(sensitivity[parameter].keys())
        x = np.arange(len(levels))
        for name in POLICY_ORDER:
            y = [sensitivity[parameter][level][name]["checkpoints_inspected"]
                 for level in levels]
            ax.plot(x, y, marker="o", linewidth=2.4, color=COLORS[name],
                    label=LABELS[name])
            for xi, yi in zip(x, y):
                ax.text(xi, yi + 0.18, f"{yi:.1f}", ha="center",
                        fontsize=8.5, color=COLORS[name], weight="bold")
        ax.set_xticks(x, levels)
        ax.set_ylim(12, 19)
        ax.set_ylabel("Checkpoints inspected / mission")
        ax.set_title(title, fontsize=11, weight="bold", color=NAVY)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Sensitivity: what changes productive exploration?",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_belief_chart(summary: dict, path: Path) -> None:
    panels = [
        ("false_free_rate", "False-free belief rate", 100, "%"),
        ("false_blocked_rate", "False-blocked belief rate", 100, "%"),
        ("localization_error_p95_m", "Localization error p95 (m)", 1, ""),
        ("revisit_share", "Revisit distance share", 100, "%"),
        ("stale_belief_events", "Stale-belief events / mission", 1, ""),
        ("safety_stops", "Safety stops / mission", 1, ""),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), dpi=180)
    for ax, (key, title, scale, suffix) in zip(axes.flat, panels):
        _bar_panel(ax, summary, key, title, scale, suffix)
    fig.suptitle("Belief quality: where reality and the robot's map diverge",
                 fontsize=14, weight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_exploration_gif(path: Path, sample_result) -> None:
    layout = get_layout(sample_result.layout_id)
    frames = sample_result.frames
    if not frames:
        raise ValueError("sample result has no frames")
    true_grid = np.zeros((HEIGHT, WIDTH))
    for x, y in layout.narrow:
        true_grid[y, x] = 1
    for x, y in layout.blocked:
        true_grid[y, x] = 2
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=130)
    true_cmap = ListedColormap(["#F8FAFC", "#FEF3C7", "#334155"])
    belief_cmap = ListedColormap(["#1E293B", "#ECFDF5", "#64748B"])
    axes[0].imshow(true_grid, origin="lower", cmap=true_cmap,
                   vmin=0, vmax=2, interpolation="nearest")
    belief_image = axes[1].imshow(frames[0]["belief"], origin="lower",
                                  cmap=belief_cmap, vmin=0, vmax=2,
                                  interpolation="nearest")
    checkpoint_xy = {node.node_id: node.cell for node in layout.checkpoints}
    for ax, title in zip(axes, ["True site (hidden from robot)",
                                "Robot belief map"]):
        ax.set_title(title, fontsize=12, weight="bold", color=NAVY)
        ax.set_xlim(-1, WIDTH)
        ax.set_ylim(-1, HEIGHT)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].scatter([cell[0] for cell in checkpoint_xy.values()],
                    [cell[1] for cell in checkpoint_xy.values()],
                    s=34, color=TEAL, edgecolors="white", linewidths=0.7,
                    zorder=5)
    discovered_scatter = axes[1].scatter([], [], s=42, color="#F59E0B",
                                         edgecolors="white", linewidths=0.8,
                                         zorder=6)
    inspected_scatter = axes[1].scatter([], [], s=52, color=TEAL,
                                        edgecolors="white", linewidths=0.8,
                                        zorder=7)
    robot_dots = [ax.scatter([], [], s=150, color="#DC2626",
                             edgecolors="white", linewidths=1.3, zorder=10)
                  for ax in axes]
    human_dots = [ax.scatter([], [], s=95, color="#7C3AED",
                             edgecolors="white", linewidths=1.0, zorder=9)
                  for ax in axes]
    status = fig.text(0.5, 0.035, "", ha="center", fontsize=11,
                      weight="bold", color=NAVY,
                      bbox=dict(boxstyle="round,pad=0.45",
                                facecolor="#E8F3F1", edgecolor="#C7E4DE"))
    fig.suptitle("Unknown-environment exploration: reality versus belief",
                 fontsize=15, weight="bold", color=NAVY, y=0.98)
    fig.text(0.5, 0.925,
             "Red robot  |  purple people / tracked people  |  teal inspected  |  "
             "orange discovered  |  dark unknown  |  slate believed blocked",
             ha="center", fontsize=9, color=NAVY)
    fig.tight_layout(rect=(0, 0.08, 1, 0.90))

    def update(index: int):
        frame = frames[index]
        belief_image.set_data(frame["belief"])
        robot_cell = (frame["robot"][0] / 0.5 - 0.5,
                      frame["robot"][1] / 0.5 - 0.5)
        for dot in robot_dots:
            dot.set_offsets([robot_cell])
        human_cells = [(x / 0.5 - 0.5, y / 0.5 - 0.5)
                       for x, y, _ in frame["humans"]]
        track_cells = [(x / 0.5 - 0.5, y / 0.5 - 0.5)
                       for x, y in frame.get("track_positions", [])]
        human_dots[0].set_offsets(
            human_cells if human_cells else np.empty((0, 2)))
        human_dots[1].set_offsets(
            track_cells if track_cells else np.empty((0, 2)))
        discovered = [checkpoint_xy[item] for item in frame["discovered"]
                      if item not in frame["inspected"]]
        inspected = [checkpoint_xy[item] for item in frame["inspected"]]
        discovered_scatter.set_offsets(
            discovered if discovered else np.empty((0, 2)))
        inspected_scatter.set_offsets(
            inspected if inspected else np.empty((0, 2)))
        status.set_text(
            f"Minute {frame['t_s'] / 60:.0f}  |  coverage "
            f"{100 * frame['coverage']:.0f}%  |  discovered "
            f"{len(frame['discovered'])}/18  |  inspected "
            f"{len(frame['inspected'])}/18"
            + ("  |  site change active" if frame["change_active"] else ""))
        return [belief_image, discovered_scatter, inspected_scatter,
                status, *robot_dots, *human_dots]

    animation = FuncAnimation(fig, update, frames=len(frames),
                              interval=110, blit=False)
    animation.save(path, writer=PillowWriter(fps=9))
    plt.close(fig)


def _data_uri(path: Path) -> str:
    mime = "image/gif" if path.suffix == ".gif" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{encoded}"


def make_dashboard(path: Path, summary: dict, media_dir: Path) -> None:
    rows_spec = [
        ("Reachable coverage", "coverage_final", lambda v: f"{100*v:.1f}%"),
        ("Checkpoints inspected", "checkpoints_inspected", lambda v: f"{v:.1f}"),
        ("Time to 90% coverage", "time_to_90pct_coverage_min",
         lambda v: "not reached" if v is None else f"{v:.1f} min"),
        ("Distance travelled", "distance_m", lambda v: f"{v:.0f} m"),
        ("Yield wait", "yield_wait_min", lambda v: f"{v:.1f} min"),
        ("Near misses", "near_misses", lambda v: f"{v:.1f}"),
        ("Collisions", "collisions", lambda v: f"{v:.2f}"),
        ("Safety-gate pass", "safety_gate_pass", lambda v: f"{100*v:.1f}%"),
        ("Belief-map accuracy", "map_accuracy", lambda v: f"{100*v:.1f}%"),
        ("Interventions", "interventions", lambda v: f"{v:.1f}"),
    ]
    rows = "".join(
        "<tr><td>" + html.escape(label) + "</td>" + "".join(
            f"<td>{formatter(summary[name][key])}</td>"
            for name in POLICY_ORDER) + "</tr>"
        for label, key, formatter in rows_spec)
    headers = "".join(f"<th>{html.escape(LABELS[name])}</th>"
                      for name in POLICY_ORDER)
    images = [
        ("unknown-environment-exploration.gif", "Reality versus belief"),
        ("policy-comparison.png", "Policy comparison"),
        ("trajectories.png", "Coverage and inspection trajectories"),
        ("human-interaction.png", "Dynamic human interaction"),
        ("decision-outcomes.png", "Blocked-path decisions"),
        ("belief-quality.png", "Belief quality"),
        ("sensitivity.png", "Sensitivity"),
    ]
    sections = "".join(
        f'<section class="card"><h2>{html.escape(title)}</h2>'
        f'<img src="{_data_uri(media_dir / filename)}" '
        f'alt="{html.escape(title)}"></section>'
        for filename, title in images if (media_dir / filename).exists())
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Autonomous Site Inspection Simulator v4 Dashboard</title>
<style>
body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f1f5f9;color:#1e293b}}
main{{max-width:1180px;margin:auto;padding:32px}} h1,h2{{color:#17365d}}
.card{{background:white;border-radius:16px;padding:24px;margin:20px 0;box-shadow:0 8px 28px #0f172a14}}
table{{width:100%;border-collapse:collapse}} th,td{{padding:11px;border-bottom:1px solid #e2e8f0;text-align:left}}
img{{width:100%;border-radius:12px}} .note{{color:#64748b;line-height:1.55}}
</style></head><body><main>
<h1>Autonomous Site Inspection Deployment Simulator v4</h1>
<p class="note">Unknown-environment exploration with dynamic humans. The robot starts with no
site map, GPS, predefined route, cloud connection, or checkpoint locations. It builds a belief
map through occluded sensing, discovers inspection work, yields or reroutes around people, and
adapts when the site changes. This is a belief-state deployment simulation, not production
perception, SLAM, physics, or a learned world model.</p>
<section class="card"><h2>Policy comparison</h2>
<table><tr><th>Metric</th>{headers}</tr>{rows}</table></section>
{sections}
</main></body></html>"""
    path.write_text(document)


def make_v4_pdf(path: Path, summary: dict, design: dict) -> None:
    risk = summary["risk_adaptive"]
    nearest = summary["nearest_wait"]
    info = summary["info_reroute"]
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
    ax.text(48, 1032, "Deployment Simulator v4", fontsize=22,
            weight="bold", color="white", va="center")
    ax.text(802, 1062, "Nihar Srikantappa", fontsize=13, weight="bold",
            color="white", ha="right", va="center")
    ax.text(802, 1038, "Technical Program Management", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")
    ax.text(802, 1018, "Enterprise AI Deployment", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")
    ax.text(48, 972, "Unknown-environment exploration with dynamic humans",
            fontsize=13, weight="bold", color=NAVY)
    purpose = (
        f"{design['missions_per_policy']} paired 90-minute missions per policy "
        f"across warehouse, construction, and industrial layouts "
        f"({design['replications_per_layout']} per layout). The robot starts "
        "with no site map, GPS, predefined route, cloud connection, or "
        "checkpoint locations; it builds belief through occluded sensing, "
        "discovers inspection work, responds to people, and adapts to a "
        "mid-mission site change.")
    ax.text(48, 946, "\n".join(textwrap.wrap(purpose, 92)), fontsize=10.5,
            color="#1F2937", va="top", linespacing=1.35)
    metrics = [
        (f"{100 * risk['coverage_final']:.0f}%", "risk-aware coverage"),
        (f"{risk['checkpoints_inspected']:.1f}/18", "risk-aware inspected"),
        (f"{info['yield_wait_min']:.1f} min", "reroute-first yield wait"),
        (f"{nearest['near_misses']:.1f}", "wait-first near misses"),
    ]
    x = 48
    for value, label in metrics:
        ax.add_patch(FancyBboxPatch(
            (x, 774), 174, 82, boxstyle="round,pad=6,rounding_size=10",
            facecolor="#E8F3F1", edgecolor="#C7E4DE"))
        ax.text(x + 87, 829, value, fontsize=19, weight="bold", color=NAVY,
                ha="center", va="center")
        ax.text(x + 87, 798, "\n".join(textwrap.wrap(label, 24)),
                fontsize=8.5, color=GRAY, ha="center", va="center")
        x += 190
    ax.text(48, 742, "What the simulation shows", fontsize=13,
            weight="bold", color=NAVY)
    bullets = [
        (f"Risk-aware adaptive exploration reaches "
         f"{100 * risk['coverage_final']:.1f}% reachable coverage and inspects "
         f"{risk['checkpoints_inspected']:.1f} of 18 checkpoints per mission, "
         f"with {risk['yield_wait_min']:.1f} minutes of human yield wait."),
        (f"Maximum-information reroute-first inspects "
         f"{info['checkpoints_inspected']:.1f} checkpoints and waits only "
         f"{info['yield_wait_min']:.1f} minutes for people, but travels "
         f"{info['distance_m']:.0f} m and records {info['near_misses']:.1f} "
         "near misses per mission."),
        (f"Nearest-frontier wait-first inspects "
         f"{nearest['checkpoints_inspected']:.1f} checkpoints with "
         f"{nearest['yield_wait_min']:.1f} minutes of yield wait and "
         f"{nearest['collisions']:.2f} collisions per mission. Any collision "
         "stops the mission and fails the safety gate."),
        ("The deployment tradeoff is belief speed versus operational "
         "friction: exploring aggressively discovers work sooner, while "
         "waiting, rerouting, deferring, and pulling aside determine how "
         "much of the mission remains productive around people."),
        ("Temporary human occupancy is tracked separately from the static "
         "belief map. A person in a doorway is not written into the map as "
         "a permanent wall."),
    ]
    y = 714
    for item in bullets:
        wrapped = textwrap.wrap(item, 96)
        ax.text(48, y, "•", fontsize=11, color=TEAL, weight="bold", va="top")
        ax.text(68, y, "\n".join(wrapped), fontsize=10.2, color="#1F2937",
                va="top", linespacing=1.3)
        y -= 30 if len(wrapped) == 1 else 45 if len(wrapped) == 2 else 60
    ax.text(48, 458, "Policy comparison", fontsize=13, weight="bold",
            color=NAVY)
    headers = ["Policy", "Coverage", "Inspected", "Yield wait",
               "Near misses", "Collisions"]
    xs = [48, 360, 455, 545, 650, 750]
    for x, header in zip(xs, headers):
        ax.text(x, 436, header, fontsize=8.5, weight="bold", color=NAVY)
    labels = {"nearest_wait": "Nearest + wait-first",
              "info_reroute": "Max info + reroute-first",
              "risk_adaptive": "Risk-aware adaptive"}
    for row, name in enumerate(POLICY_ORDER):
        item = summary[name]
        y = 414 - row * 21
        values = [labels[name], f"{100 * item['coverage_final']:.1f}%",
                  f"{item['checkpoints_inspected']:.1f}/18",
                  f"{item['yield_wait_min']:.1f} min",
                  f"{item['near_misses']:.1f}",
                  f"{item['collisions']:.2f}"]
        for x, value in zip(xs, values):
            ax.text(x, y, value, fontsize=9, color="#1F2937")
    ax.add_patch(FancyBboxPatch(
        (48, 225), 754, 118, boxstyle="round,pad=10,rounding_size=12",
        facecolor=NAVY, edgecolor=NAVY))
    ax.text(72, 317, "Deployment lesson", fontsize=13, weight="bold",
            color="white")
    lesson = (
        "Autonomy failures often begin as belief failures. The robot must "
        "keep correcting its picture of the site, its own position, and the "
        "people moving through it, then decide when belief is good enough "
        "to act rather than waiting for perfect knowledge.")
    ax.text(72, 291, "\n".join(textwrap.wrap(lesson, 94)), fontsize=10.3,
            color="#E2E8F0", va="top", linespacing=1.35)
    ax.add_patch(FancyBboxPatch(
        (48, 125), 754, 76, boxstyle="round,pad=8,rounding_size=10",
        facecolor="#EEF4F7", edgecolor="#D7E3EA"))
    demonstrates = (
        "What this demonstrates: frontier exploration, belief-state "
        "management, human-aware yielding and rerouting, stale-map "
        "recovery, paired Monte Carlo comparison, and deployment metrics "
        "for exploration-versus-inspection tradeoffs.")
    ax.text(68, 183, "\n".join(textwrap.wrap(demonstrates, 96)), fontsize=10,
            color="#1F2937", va="top", linespacing=1.3)
    footer = (
        "Scope: belief-state deployment simulation with explicit sensing, "
        "localization, human-motion, and site-change assumptions. It does "
        "not simulate production perception, SLAM, physics, human intent, "
        "or a learned world model, and results are not field measurements.")
    ax.text(48, 97, "\n".join(textwrap.wrap(footer, 112)), fontsize=8.3,
            color=GRAY, va="top", linespacing=1.3)
    ax.text(48, 30, "December 2026", fontsize=8.5, color=GRAY)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
