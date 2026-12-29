#!/usr/bin/env python3
"""Generate dashboard.html from results/ (run after run_matrix.py)."""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def table(rows, cols):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f"<td>{r.get(c, '')}</td>" for c in cols) + "</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def main():
    with open(os.path.join(ROOT, "results", "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(ROOT, "results", "test_matrix.csv")) as f:
        matrix = list(csv.DictReader(f))
    with open(os.path.join(ROOT, "results", "tuning_experiment.csv")) as f:
        tuning = list(csv.DictReader(f))
    o = summary["overall"]
    by_rows = [{"scenario": k, **v} for k, v in summary["by_scenario"].items()]
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Autonomous Site Inspection — Metrics Dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px;color:#1a1a1a}}
table{{border-collapse:collapse;margin:1rem 0;font-size:.85rem}}
th,td{{border:1px solid #ccc;padding:.35rem .6rem;text-align:left}}
th{{background:#eef3f8}} .kpi{{display:inline-block;margin:.5rem 1.5rem .5rem 0}}
.kpi b{{font-size:1.6rem;display:block}} img{{max-width:100%}}
.note{{background:#fff8e1;border:1px solid #e6c860;padding:.8rem;border-radius:6px}}
</style></head><body>
<h1>Autonomous Site Inspection Deployment Simulator</h1>
<p>Five-checkpoint inspection mission &middot; 20-run test matrix &middot;
engine: <b>python-grid-sim</b> (see README for what is/isn't ROS 2/Nav2/Gazebo)</p>
<div>
<span class="kpi"><b>{o['mission_success_rate']*100:.0f}%</b>mission success</span>
<span class="kpi"><b>{o['checkpoint_completion_rate']*100:.0f}%</b>checkpoint completion</span>
<span class="kpi"><b>{o['interventions_per_mission']}</b>interventions / mission</span>
<span class="kpi"><b>{o['collisions_total']}</b>collisions (20 runs)</span>
<span class="kpi"><b>{o['near_misses_total']}</b>near misses</span>
</div>
<h2>Results by scenario</h2>
{table(by_rows, ['scenario','runs','mission_success_rate','checkpoint_completion_rate','interventions_per_mission','collisions_total','mean_completion_time_s','recovery_success_rate'])}
<img src="media/metrics_by_scenario.png" alt="Metrics by scenario">
<h2>Site map and normal-mission trajectory</h2>
<img src="media/mission_map.png" alt="Mission map">
<h2>Demo animations</h2>
<p><img src="media/demo_moving_obstacle.gif" alt="Moving obstacle demo"></p>
<p><img src="media/demo_blocked_corridor.gif" alt="Blocked corridor demo"></p>
<p><img src="media/demo_poor_localization.gif" alt="Poor localization demo"></p>
<h2>Costmap-inflation tuning experiment</h2>
<p>Inflation 0 cells is fastest but collides under localization error;
1 cell is safe; 2 cells makes doorways impassable. This is the classic
Nav2 inflation-radius trade-off, measured rather than asserted.</p>
{table(tuning, ['inflation_cells','scenario','runs','mission_successes','checkpoints_completed','collisions','interventions','mean_time_s'])}
<h2>Full 20-run test matrix</h2>
{table(matrix, ['scenario','seed','mission_success','checkpoints_completed','interventions','collisions','near_misses','completion_time_s','recovery_successes','recovery_attempts','path_efficiency'])}
<p class="note"><b>Honesty note:</b> these numbers come from a deterministic
Python grid simulator that models planning, replanning, localization error,
recovery, and escalation logic. It is not a physics simulator and does not
prove real-robot performance. The ROS 2/Nav2/Gazebo package in
<code>ros2/</code> runs the same mission concept in a physics simulator;
its results, when recorded, live in <code>results/ros2/</code> and are
labelled separately.</p>
</body></html>"""
    out = os.path.join(ROOT, "dashboard.html")
    with open(out, "w") as f:
        f.write(html)
    print(out)


if __name__ == "__main__":
    main()
