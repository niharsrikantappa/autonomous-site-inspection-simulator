#!/usr/bin/env python3
"""Run the 20-mission test matrix + inflation tuning experiment.

Outputs (results/): test_matrix.csv, test_matrix.json, tuning_experiment.csv,
summary.json. Outputs (media/): mission_map.png, metrics_by_scenario.png,
demo_moving_obstacle.gif, demo_blocked_corridor.gif.
All results are from the Python grid simulator (engine=python-grid-sim)
unless a ROS 2/Nav2/Gazebo run is recorded separately in results/ros2/.
"""
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from site_sim import (CHECKPOINTS, SCENARIOS, START, build_static_map,
                      run_mission, run_matrix, CELL, W, H)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MEDIA = os.path.join(ROOT, "media")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MEDIA, exist_ok=True)


def summarise(results):
    by = {}
    for sc in SCENARIOS:
        rs = [r for r in results if r.scenario == sc]
        by[sc] = {
            "runs": len(rs),
            "mission_success_rate": round(
                sum(r.mission_success for r in rs) / len(rs), 3),
            "checkpoint_completion_rate": round(
                sum(r.checkpoints_completed for r in rs) /
                sum(r.checkpoints_total for r in rs), 3),
            "interventions_per_mission": round(
                statistics.mean(r.interventions for r in rs), 2),
            "collisions_total": sum(r.collisions for r in rs),
            "near_misses_total": sum(r.near_misses for r in rs),
            "mean_completion_time_s": round(
                statistics.mean(r.completion_time_s for r in rs), 1),
            "recovery_success_rate": (
                round(sum(r.recovery_successes for r in rs) /
                      sum(r.recovery_attempts for r in rs), 3)
                if sum(r.recovery_attempts for r in rs) else None),
            "mean_path_efficiency_completed": (
                round(statistics.mean(
                    [r.path_efficiency for r in rs
                     if r.path_efficiency is not None]), 3)
                if any(r.path_efficiency is not None for r in rs) else None),
        }
    overall = {
        "runs": len(results),
        "mission_success_rate": round(
            sum(r.mission_success for r in results) / len(results), 3),
        "checkpoint_completion_rate": round(
            sum(r.checkpoints_completed for r in results) /
            sum(r.checkpoints_total for r in results), 3),
        "interventions_per_mission": round(
            statistics.mean(r.interventions for r in results), 2),
        "collisions_total": sum(r.collisions for r in results),
        "near_misses_total": sum(r.near_misses for r in results),
    }
    return {"overall": overall, "by_scenario": by}


def main():
    results = run_matrix(runs_per_scenario=4, inflation=1)
    rows = [r.as_row() for r in results]
    with open(os.path.join(RESULTS, "test_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(RESULTS, "test_matrix.json"), "w") as f:
        json.dump(rows, f, indent=2)
    summary = summarise(results)
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Tuning experiment: costmap inflation radius 0 / 1 / 2 cells
    tune_rows = []
    for infl in (0, 1, 2):
        for sc in ("normal", "poor_localization", "blocked_corridor"):
            seed0 = 1000 + SCENARIOS.index(sc) * 131
            rs = [run_mission(sc, seed0 + i * 17, inflation=infl)
                  for i in range(4)]
            tune_rows.append({
                "inflation_cells": infl, "scenario": sc, "runs": 4,
                "mission_successes": sum(r.mission_success for r in rs),
                "checkpoints_completed": sum(r.checkpoints_completed for r in rs),
                "collisions": sum(r.collisions for r in rs),
                "interventions": sum(r.interventions for r in rs),
                "mean_time_s": round(statistics.mean(
                    r.completion_time_s for r in rs), 1),
            })
    with open(os.path.join(RESULTS, "tuning_experiment.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tune_rows[0].keys()))
        w.writeheader(); w.writerows(tune_rows)

    make_plots(results, summary)
    make_animation("moving_obstacle", 1262,
                   os.path.join(MEDIA, "demo_moving_obstacle.gif"))
    make_animation("blocked_corridor", 1148,
                   os.path.join(MEDIA, "demo_blocked_corridor.gif"))
    make_animation("poor_localization", 1410,
                   os.path.join(MEDIA, "demo_poor_localization.gif"))
    print(json.dumps(summary, indent=2))
    print("tuning:", json.dumps(tune_rows))


def draw_map(ax):
    blocked = build_static_map()
    xs = [c[0] * CELL for c in blocked]
    ys = [c[1] * CELL for c in blocked]
    ax.scatter(xs, ys, s=14, c="#444444", marker="s")
    ax.plot(*START, "go", ms=9, label="Start")
    for name, (x, y) in CHECKPOINTS:
        ax.plot(x, y, "r*", ms=13)
        ax.annotate(name.split()[0], (x, y), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(0, W * CELL); ax.set_ylim(0, H * CELL)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_aspect("equal"); ax.grid(alpha=0.2)


def make_plots(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_map(ax)
    demo = run_mission("normal", 1000, record_trajectory=True)
    ax.plot([p[1] for p in demo.trajectory],
            [p[2] for p in demo.trajectory], "-", lw=1.6,
            label="Normal-scenario trajectory")
    ax.set_title("Site map, checkpoints, and normal-mission trajectory\n"
                 "(Python grid simulator)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "mission_map.png"), dpi=150)
    plt.close(fig)

    labels = [s.replace("_", "\n") for s in SCENARIOS]
    succ = [summary["by_scenario"][s]["mission_success_rate"] * 100
            for s in SCENARIOS]
    cp = [summary["by_scenario"][s]["checkpoint_completion_rate"] * 100
          for s in SCENARIOS]
    inter = [summary["by_scenario"][s]["interventions_per_mission"]
             for s in SCENARIOS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(SCENARIOS))
    axes[0].bar([i - 0.2 for i in x], succ, 0.4, label="Mission success %")
    axes[0].bar([i + 0.2 for i in x], cp, 0.4, label="Checkpoint completion %")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 105); axes[0].legend(fontsize=8)
    axes[0].set_title("Success by scenario (4 runs each)")
    axes[1].bar(list(x), inter, 0.5, color="#c0392b")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_title("Operator interventions per mission")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "metrics_by_scenario.png"), dpi=150)
    plt.close(fig)


def make_animation(scenario, seed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    res = run_mission(scenario, seed, record_trajectory=True)
    traj = res.trajectory
    step = max(1, len(traj) // 220)
    frames = traj[::step]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    draw_map(ax)
    line, = ax.plot([], [], "-", lw=1.4, color="#2471a3")
    dot, = ax.plot([], [], "o", ms=9, color="#2471a3")
    title = ax.set_title("")

    def update(i):
        pts = frames[:i + 1]
        line.set_data([p[1] for p in pts], [p[2] for p in pts])
        if pts:
            dot.set_data([pts[-1][1]], [pts[-1][2]])
            title.set_text(f"{scenario} seed={seed}  t={pts[-1][0]:.0f}s  "
                           f"checkpoints {res.checkpoints_completed}/5  "
                           f"interventions {res.interventions}")
        return line, dot, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=60,
                         blit=False)
    anim.save(path, writer=PillowWriter(fps=16))
    plt.close(fig)
    print(f"animation {path}: {len(frames)} frames, "
          f"success={res.mission_success} cp={res.checkpoints_completed}/5")


if __name__ == "__main__":
    main()
