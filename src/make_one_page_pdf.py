#!/usr/bin/env python3
"""Create a one-page project summary PDF for applications and LinkedIn."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Autonomous_Site_Inspection_Deployment_Simulator.pdf"
MAP = ROOT / "media" / "mission_map.png"

NAVY = "#17365D"
TEAL = "#0F766E"
LIGHT = "#EEF4F7"
GRAY = "#475569"
ACCENT = "#E8F3F1"

fig = plt.figure(figsize=(8.5, 11), dpi=200)
fig.patch.set_facecolor("white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 850)
ax.set_ylim(0, 1100)
ax.axis("off")

# Header
ax.add_patch(FancyBboxPatch((0, 1002), 850, 98, boxstyle="square,pad=0", facecolor=NAVY, edgecolor=NAVY))
ax.text(48, 1062, "Autonomous Site Inspection", fontsize=25, weight="bold", color="white", va="center")
ax.text(48, 1032, "Deployment Simulator", fontsize=25, weight="bold", color="white", va="center")
ax.text(802, 1062, "Nihar Srikantappa", fontsize=13, weight="bold", color="white", ha="right", va="center")
ax.text(802, 1038, "Technical Program Management", fontsize=10.5, color="#D7E6F2", ha="right", va="center")
ax.text(802, 1018, "Enterprise AI Deployment", fontsize=10.5, color="#D7E6F2", ha="right", va="center")

# Purpose
ax.text(48, 972, "Purpose", fontsize=13, weight="bold", color=NAVY)
purpose = (
    "Built to understand how autonomy programs succeed or fail after the demo: "
    "mission design, failure behavior, operator interventions, recovery rules, "
    "and customer acceptance criteria."
)
ax.text(48, 946, "\n".join(textwrap.wrap(purpose, 92)), fontsize=10.5, color="#1F2937", va="top", linespacing=1.35)

# Mission image
img = mpimg.imread(MAP)
ax.imshow(img, extent=(48, 430, 610, 875), aspect="auto", zorder=1)
ax.add_patch(FancyBboxPatch((48, 610), 382, 265, boxstyle="round,pad=4,rounding_size=8", facecolor="none", edgecolor="#CBD5E1", linewidth=1.2, zorder=2))
ax.text(48, 592, "Five-checkpoint inspection mission in a mapped indoor site.", fontsize=8.8, color=GRAY)

# Scenario panel
ax.add_patch(FancyBboxPatch((462, 610), 340, 265, boxstyle="round,pad=8,rounding_size=10", facecolor=LIGHT, edgecolor="#D7E3EA"))
ax.text(486, 845, "20-mission test matrix", fontsize=13, weight="bold", color=NAVY)
scenarios = [
    ("Normal route", "4/4 passed"),
    ("Moving obstacle", "4/4 passed"),
    ("Poor localization", "4/4 after recovery"),
    ("Blocked corridor", "3/4 passed"),
    ("Unreachable checkpoint", "4/5 checkpoints, 1 escalation"),
]
y = 812
for name, result in scenarios:
    ax.text(486, y, "•", fontsize=11, color=TEAL, weight="bold")
    ax.text(506, y, name, fontsize=10.3, weight="bold", color="#1F2937")
    ax.text(506, y - 18, result, fontsize=9.3, color=GRAY)
    y -= 43

# Metrics
metrics = [
    ("75%", "mission success"),
    ("92%", "checkpoint completion"),
    ("0.4", "interventions / mission"),
    ("0", "collisions"),
]
x = 48
for value, label in metrics:
    ax.add_patch(FancyBboxPatch((x, 470), 174, 82, boxstyle="round,pad=6,rounding_size=10", facecolor=ACCENT, edgecolor="#C7E4DE"))
    ax.text(x + 87, 525, value, fontsize=21, weight="bold", color=NAVY, ha="center", va="center")
    ax.text(x + 87, 494, label, fontsize=8.7, color=GRAY, ha="center", va="center")
    x += 190

# Findings
ax.text(48, 438, "Key deployment findings", fontsize=13, weight="bold", color=NAVY)
findings = [
    "Yielding to a moving obstacle cost about 7 seconds and avoided contact.",
    "Stop-and-relocalize recovery restored every poor-localization mission.",
    "When a route stayed blocked, correct behavior was retry, escalate, and preserve the rest of the mission.",
    "Obstacle safety margin mattered: none caused collisions under localization error; too much made doorways impassable.",
]
y = 410
for item in findings:
    wrapped = textwrap.wrap(item, 96)
    ax.text(48, y, "•", fontsize=11, color=TEAL, weight="bold", va="top")
    ax.text(68, y, "\n".join(wrapped), fontsize=10.2, color="#1F2937", va="top", linespacing=1.3)
    y -= 30 if len(wrapped) == 1 else 45

# TPM translation
ax.add_patch(FancyBboxPatch((48, 112), 754, 118, boxstyle="round,pad=10,rounding_size=12", facecolor=NAVY, edgecolor=NAVY))
ax.text(72, 204, "What this demonstrates", fontsize=13, weight="bold", color="white")
translation = (
    "Acceptance criteria, failure injection, intervention measurement, one-variable tuning, "
    "escalation design, and honest readiness assessment. The project bridges enterprise AI "
    "deployment experience with robotics program management."
)
ax.text(72, 178, "\n".join(textwrap.wrap(translation, 94)), fontsize=10.3, color="#E2E8F0", va="top", linespacing=1.35)

# Footer / honest scope
footer = (
    "Implementation: Python autonomy simulator plus ROS 2 mission package using Nav2 NavigateToPose, "
    "retry/escalation logging, and metrics capture. Simulation results demonstrate method and deployment "
    "judgment, not field readiness or robotics engineering experience."
)
ax.text(48, 82, "\n".join(textwrap.wrap(footer, 112)), fontsize=8.3, color=GRAY, va="top", linespacing=1.3)
ax.text(48, 28, "December 2026", fontsize=8.5, color=GRAY)

fig.savefig(OUT, format="pdf", bbox_inches="tight", pad_inches=0)
plt.close(fig)
print(OUT)
