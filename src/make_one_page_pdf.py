#!/usr/bin/env python3
"""Create a one-page Simulation v2 summary PDF."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Autonomous_Site_Inspection_Deployment_Simulator.pdf"
SUMMARY = ROOT / "results" / "v2" / "summary.json"
LAYOUTS = ROOT / "media" / "v2" / "layouts.png"

NAVY = "#17365D"
TEAL = "#0F766E"
LIGHT = "#EEF4F7"
GRAY = "#475569"
ACCENT = "#E8F3F1"


def main() -> None:
    payload = json.loads(SUMMARY.read_text())
    baseline = payload["headline_summary"]["baseline"]
    adaptive = payload["headline_summary"]["adaptive"]
    fleet = payload["fleet_summary"]["adaptive"]

    fig = plt.figure(figsize=(8.5, 11), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 850)
    ax.set_ylim(0, 1100)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (0, 1002), 850, 98, boxstyle="square,pad=0",
        facecolor=NAVY, edgecolor=NAVY))
    ax.text(48, 1062, "Autonomous Site Inspection", fontsize=22,
            weight="bold", color="white", va="center")
    ax.text(48, 1032, "Deployment Simulator v2", fontsize=22,
            weight="bold", color="white", va="center")
    ax.text(802, 1062, "Nihar Srikantappa", fontsize=13, weight="bold",
            color="white", ha="right", va="center")
    ax.text(802, 1038, "Technical Program Management", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")
    ax.text(802, 1018, "Enterprise AI Deployment", fontsize=10.5,
            color="#D7E6F2", ha="right", va="center")

    ax.text(48, 972, "Monte Carlo fleet operations", fontsize=13,
            weight="bold", color=NAVY)
    purpose = (
        "108 paired shifts across warehouse, construction, and industrial "
        "layouts; 112 scheduled inspection tasks per shift; 12,096 scheduled "
        "tasks per policy. Baseline FIFO operations are compared with an "
        "adaptive deployment policy under identical demand and incident draws."
    )
    ax.text(48, 946, "\n".join(textwrap.wrap(purpose, 92)), fontsize=10.5,
            color="#1F2937", va="top", linespacing=1.35)

    image = mpimg.imread(LAYOUTS)
    ax.imshow(image, extent=(48, 802, 690, 875), aspect="auto", zorder=1)
    ax.add_patch(FancyBboxPatch(
        (48, 690), 754, 185, boxstyle="round,pad=4,rounding_size=8",
        facecolor="none", edgecolor="#CBD5E1", linewidth=1.2, zorder=2))
    ax.text(48, 672,
            "Three spatial layouts with checkpoints, charging docks, narrow passages, and exclusion zones.",
            fontsize=8.8, color=GRAY)

    metrics = [
        (f"{100 * adaptive['completion_rate']:.1f}%", "adaptive completion"),
        (f"{100 * adaptive['sla_rate']:.1f}%", "adaptive on-time SLA"),
        (f"{adaptive['throughput_per_shift']:.1f}", "tasks / shift"),
        (f"${adaptive['cost_per_completed']:.2f}", "cost / completed"),
    ]
    x = 48
    for value, label in metrics:
        ax.add_patch(FancyBboxPatch(
            (x, 560), 174, 82, boxstyle="round,pad=6,rounding_size=10",
            facecolor=ACCENT, edgecolor="#C7E4DE"))
        ax.text(x + 87, 615, value, fontsize=21, weight="bold", color=NAVY,
                ha="center", va="center")
        ax.text(x + 87, 584, label, fontsize=8.7, color=GRAY,
                ha="center", va="center")
        x += 190

    ax.text(48, 528, "Policy comparison", fontsize=13, weight="bold",
            color=NAVY)
    comparison = [
        f"SLA improved from {100 * baseline['sla_rate']:.1f}% to "
        f"{100 * adaptive['sla_rate']:.1f}% with priority-aware assignment, "
        "battery reserves, rerouting, traffic staggering, and priority-specific escalation.",
        f"Operator burden fell from {baseline['operator_min_per_completed']:.2f} "
        f"to {adaptive['operator_min_per_completed']:.2f} minutes per completed inspection, "
        "even though earlier escalation increased counted interventions per task.",
        f"Traffic delay fell from {baseline['traffic_delay_min']:.1f} to "
        f"{adaptive['traffic_delay_min']:.1f} minutes per shift; downtime rose "
        "because the adaptive policy charges earlier and more often.",
        "Temporary blockages, stale-map unreachable checkpoints, and localization "
        "drift dominate operator burden. Frequent dynamic obstacles usually recover without help.",
    ]
    y = 500
    for item in comparison:
        wrapped = textwrap.wrap(item, 96)
        ax.text(48, y, "•", fontsize=11, color=TEAL, weight="bold", va="top")
        ax.text(68, y, "\n".join(wrapped), fontsize=10.2, color="#1F2937",
                va="top", linespacing=1.3)
        y -= 30 if len(wrapped) == 1 else 45

    ax.add_patch(FancyBboxPatch(
        (48, 190), 754, 118, boxstyle="round,pad=10,rounding_size=12",
        facecolor=NAVY, edgecolor=NAVY))
    ax.text(72, 282, "Fleet-size finding", fontsize=13, weight="bold",
            color="white")
    fleet_text = (
        f"Three robots are the capacity knee: {100 * fleet['3']['completion_rate']:.1f}% "
        f"completion and {100 * fleet['3']['sla_rate']:.1f}% SLA at "
        f"${fleet['3']['cost_per_completed']:.2f} per completed inspection. "
        f"A fourth robot raises SLA to {100 * fleet['4']['sla_rate']:.1f}%, "
        f"but cost rises to ${fleet['4']['cost_per_completed']:.2f}."
    )
    ax.text(72, 256, "\n".join(textwrap.wrap(fleet_text, 94)), fontsize=10.3,
            color="#E2E8F0", va="top", linespacing=1.35)

    ax.add_patch(FancyBboxPatch(
        (48, 112), 754, 62, boxstyle="round,pad=8,rounding_size=10",
        facecolor=LIGHT, edgecolor="#D7E3EA"))
    demonstrates = (
        "What this demonstrates: acceptance criteria, failure injection, paired "
        "policy comparison, intervention economics, fleet-capacity planning, "
        "and deployment readiness trade-offs."
    )
    ax.text(68, 158, "\n".join(textwrap.wrap(demonstrates, 96)), fontsize=10,
            color="#1F2937", va="top", linespacing=1.3)

    footer = (
        "Scope: spatial routes from occupancy-grid shortest paths; queues, battery, "
        "traffic, incidents, recovery, and escalation from a discrete-event operational "
        "model. Incident and cost inputs are explicit planning assumptions, not field measurements."
    )
    ax.text(48, 88, "\n".join(textwrap.wrap(footer, 112)), fontsize=8.3,
            color=GRAY, va="top", linespacing=1.3)
    ax.text(48, 28, "December 2026", fontsize=8.5, color=GRAY)

    fig.savefig(OUT, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
