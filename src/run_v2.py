#!/usr/bin/env python3
"""Run Simulation v2 experiments and regenerate results, charts, and docs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_sim.analysis import run_experiments  # noqa: E402
from fleet_sim.engine import SimConfig  # noqa: E402
from fleet_sim.layouts import all_layouts, validate_layout  # noqa: E402
from fleet_sim.visuals import (make_dashboard, make_fleet_chart,  # noqa: E402
                               make_layout_map, make_pareto_chart,
                               make_policy_chart, make_sample_gif,
                               make_sensitivity_chart)


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def shift_rows(experiments: dict, config: SimConfig) -> list[dict]:
    rows = []
    for policy, shifts in experiments["headline"].items():
        for shift in shifts:
            rows.append({
                "experiment": "headline",
                "layout": shift.layout_id,
                "seed": shift.seed,
                "policy": policy,
                "fleet_size": shift.fleet_size,
                **shift.metrics(config),
            })
    return rows


def task_rows(experiments: dict) -> list[dict]:
    rows = []
    for policy, shifts in experiments["headline"].items():
        for shift in shifts:
            for task in shift.tasks:
                rows.append({
                    "layout": shift.layout_id,
                    "seed": shift.seed,
                    "policy": policy,
                    "fleet_size": shift.fleet_size,
                    "task_id": task.task_id,
                    "checkpoint": task.checkpoint,
                    "zone": task.zone,
                    "priority": task.priority,
                    "release_min": round(task.release_min, 3),
                    "deadline_min": round(task.deadline_min, 3),
                    "start_min": None if task.start_min is None else round(task.start_min, 3),
                    "finish_min": None if task.finish_min is None else round(task.finish_min, 3),
                    "robot_id": task.robot_id,
                    "status": task.status,
                    "on_time": task.on_time,
                    "travel_distance_m": round(task.travel_distance_m, 2),
                    "traffic_delay_min": round(task.traffic_delay_min, 3),
                    "traffic_conflicts": task.traffic_conflicts,
                    "interventions": task.interventions,
                    "operator_min": round(task.operator_min, 3),
                    "incident_causes": ";".join(i.cause for i in task.incidents),
                })
    return rows


def summary_rows(experiments: dict) -> list[dict]:
    rows = []
    for policy, summary in experiments["headline_summary"].items():
        rows.append({"experiment": "headline", "policy": policy,
                     "fleet_size": 3, **{
                         k: v for k, v in summary.items()
                         if not isinstance(v, tuple)}})
    for policy, sizes in experiments["fleet_summary"].items():
        for size, summary in sizes.items():
            rows.append({"experiment": "fleet_sensitivity", "policy": policy,
                         "fleet_size": int(size), **{
                             k: v for k, v in summary.items()
                             if not isinstance(v, tuple)}})
    for parameter, values in experiments["sensitivity_summary"].items():
        for value, policies in values.items():
            for policy, summary in policies.items():
                rows.append({
                    "experiment": "operational_sensitivity",
                    "parameter": parameter,
                    "parameter_value": float(value),
                    "policy": policy,
                    "fleet_size": 3,
                    **{k: v for k, v in summary.items()
                       if not isinstance(v, tuple)},
                })
    return rows


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def ci_pct(interval) -> str:
    return f"{100 * interval[0]:.1f}% to {100 * interval[1]:.1f}%"


def write_report(path: Path, experiments: dict, runtime: float) -> None:
    summary = experiments["headline_summary"]
    deltas = experiments["paired_deltas"]
    fleet = experiments["fleet_summary"]
    pareto = experiments["pareto"]["adaptive"]
    layout_rows = []
    for layout in all_layouts():
        base = experiments["headline_by_layout"][layout.layout_id]["baseline"]
        adapt = experiments["headline_by_layout"][layout.layout_id]["adaptive"]
        layout_rows.append(
            f"| {layout.name} | {pct(base['completion_rate'])} | "
            f"{pct(adapt['completion_rate'])} | {pct(base['sla_rate'])} | "
            f"{pct(adapt['sla_rate'])} | "
            f"{base['interventions_per_task']:.3f} | "
            f"{adapt['interventions_per_task']:.3f} |")
    fleet_rows = []
    for size in (1, 2, 3, 4):
        base = fleet["baseline"][str(size)]
        adapt = fleet["adaptive"][str(size)]
        fleet_rows.append(
            f"| {size} | {pct(base['completion_rate'])} | "
            f"{pct(adapt['completion_rate'])} | {pct(adapt['sla_rate'])} | "
            f"${base['cost_per_completed']:.2f} | "
            f"${adapt['cost_per_completed']:.2f} | "
            f"{adapt['throughput_per_shift']:.1f} |")
    pareto_rows = [
        f"| {row['cause'].replace('_', ' ').title()} | {row['incidents']:,} | "
        f"{row['interventions']:,} | {row['operator_min']:,.0f} | "
        f"{100 * row['operator_min_share']:.1f}% |"
        for row in pareto
    ]
    report = f"""# Simulation v2 Experiment Report

## Question

How do fleet size and deployment policy affect inspection completion, SLA
performance, operator burden, traffic delay, downtime, and cost when robots
operate across changing warehouse, construction, and industrial sites?

## Experiment design

- **Headline experiment:** 3 layouts × 36 paired shifts per layout × 112
  scheduled inspection tasks per shift, with a fleet of 3 robots.
- **Denominator:** 12,096 scheduled tasks per policy; 24,192 task instances
  across the baseline and adaptive policies.
- **Paired seeds:** both policies replay identical task releases, priorities,
  checkpoints, latent incident draws, starting battery, and degraded/failed
  robot conditions.
- **Fleet sensitivity:** fleets of 1, 2, 3, and 4 robots on 72 paired shifts
  per fleet-policy combination.
- **Operational sensitivity:** escalation wait, dynamic-obstacle density,
  and localization error each varied at three levels.
- **Runtime:** {runtime:.1f} seconds for experiments and generated outputs on
  the development machine.

Spatial route distance, narrow-passage exposure, and bottleneck identity
come from A* paths on three occupancy-grid layouts. Queues, battery,
charging, traffic reservations, incidents, recovery, and escalation are a
discrete-event operational model layered on those routes. Incident rates are
explicit assumptions for comparing policies, not measured field prevalence.

## Headline results

| Metric | Baseline FIFO | Adaptive deployment | Paired delta |
|---|---:|---:|---:|
| Completion rate | {pct(summary['baseline']['completion_rate'])} | {pct(summary['adaptive']['completion_rate'])} | {100 * deltas['completion_rate']['mean_delta']:+.2f} pp |
| Completion Wilson 95% CI | {ci_pct(summary['baseline']['completion_rate_wilson95'])} | {ci_pct(summary['adaptive']['completion_rate_wilson95'])} | — |
| On-time SLA rate | {pct(summary['baseline']['sla_rate'])} | {pct(summary['adaptive']['sla_rate'])} | {100 * deltas['sla_rate']['mean_delta']:+.2f} pp |
| SLA Wilson 95% CI | {ci_pct(summary['baseline']['sla_rate_wilson95'])} | {ci_pct(summary['adaptive']['sla_rate_wilson95'])} | — |
| Throughput per shift | {summary['baseline']['throughput_per_shift']:.1f} | {summary['adaptive']['throughput_per_shift']:.1f} | {deltas['throughput_per_shift']['mean_delta']:+.2f} |
| Interventions per task | {summary['baseline']['interventions_per_task']:.3f} | {summary['adaptive']['interventions_per_task']:.3f} | {deltas['interventions_per_task']['mean_delta']:+.3f} |
| Auto-recovery rate | {pct(summary['baseline']['auto_recovery_rate'])} | {pct(summary['adaptive']['auto_recovery_rate'])} | {100 * deltas['auto_recovery_rate']['mean_delta']:+.2f} pp |
| Operator min per completed | {summary['baseline']['operator_min_per_completed']:.2f} | {summary['adaptive']['operator_min_per_completed']:.2f} | {deltas['operator_min_per_completed']['mean_delta']:+.2f} |
| Cost per completed inspection | ${summary['baseline']['cost_per_completed']:.2f} | ${summary['adaptive']['cost_per_completed']:.2f} | ${deltas['cost_per_completed']['mean_delta']:+.2f} |
| Traffic delay per shift | {summary['baseline']['traffic_delay_min']:.1f} min | {summary['adaptive']['traffic_delay_min']:.1f} min | {deltas['traffic_delay_min']['mean_delta']:+.1f} min |
| Downtime per shift | {summary['baseline']['downtime_min']:.1f} min | {summary['adaptive']['downtime_min']:.1f} min | {deltas['downtime_min']['mean_delta']:+.1f} min |
| Collisions | {summary['baseline']['collisions'] * summary['baseline']['shifts']:.0f} | {summary['adaptive']['collisions'] * summary['adaptive']['shifts']:.0f} | {deltas['collisions']['mean_delta']:+.3f} per shift |
| Near misses | {summary['baseline']['near_misses'] * summary['baseline']['shifts']:.0f} | {summary['adaptive']['near_misses'] * summary['adaptive']['shifts']:.0f} | {deltas['near_misses']['mean_delta']:+.3f} per shift |

Paired shift-level bootstrap intervals for every delta are stored in
`results/v2/summary.json`. Wilson intervals describe pooled task outcomes;
bootstrap intervals better reflect shift-to-shift clustering.

## Results by layout

| Layout | Baseline completion | Adaptive completion | Baseline SLA | Adaptive SLA | Baseline interventions/task | Adaptive interventions/task |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(layout_rows)}

## Fleet-size trade-off

| Robots | Baseline completion | Adaptive completion | Adaptive SLA | Baseline cost/completed | Adaptive cost/completed | Adaptive throughput/shift |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(fleet_rows)}

The fleet sweep is the capacity-planning result: it shows where another
robot buys completion and SLA headroom, and where fixed fleet cost and
traffic coordination begin to dominate the marginal gain.

## Failure Pareto: adaptive policy

| Cause | Incidents | Interventions | Operator minutes | Share of operator burden |
|---|---:|---:|---:|---:|
{chr(10).join(pareto_rows)}

## Interpretation

1. **Policy matters before fleet size.** Priority-aware assignment,
   risk-aware routing choices, battery reserves, traffic staggering, and
   priority-specific escalation change outcomes without adding hardware.
2. **Operator burden is the scaling constraint.** Completion alone hides the
   labor required to sustain it. Interventions per task, operator minutes
   per completed inspection, and failure Pareto share should gate expansion.
3. **Traffic is an operations problem, not only a navigation problem.**
   Doorways and narrow passages become shared resources once several robots
   work the same site. Reservation and staggering policies belong in the
   deployment design.
4. **Battery policy is a scheduling policy.** Reactive charging protects the
   current task but can remove capacity at the wrong time. Reserves and
   opportunistic charging trade a small amount of immediate availability for
   fewer low-battery disruptions.
5. **Escalation thresholds need tuning by priority.** Escalating every delay
   quickly burns operator attention; waiting too long converts recoverable
   incidents into SLA failures. The sensitivity sweep makes that trade-off
   visible.
6. **Layout changes the answer.** Construction conditions combine dynamic
   obstacles, localization risk, and connectivity risk. A pilot that works
   in a warehouse should not be assumed to scale unchanged to a fit-out floor.
7. **Escalation timing is a real trade-off.** Waiting longer before engaging
   an operator reduces interventions and operator minutes, but SLA falls.
   Escalating too quickly protects deadlines while consuming scarce operator
   attention on incidents that would have recovered.
8. **Localization quality matters more than dynamic-obstacle density for
   operator burden in this model.** Dynamic obstacles are frequent but
   usually recover; localization incidents create longer delays and more
   operator work as error rises.

## Deployment recommendations

- Gate expansion on completion, SLA, interventions per operating hour,
  operator minutes per completed inspection, and cost per completed
  inspection together, not on mission success alone.
- Instrument bottleneck delay separately from autonomy failure so site
  layout and traffic management do not get misdiagnosed as perception or
  planning defects.
- Set different escalation clocks for priority and routine inspections.
- Reserve battery for the next task plus a return-to-dock margin, and charge
  opportunistically during low-queue periods.
- Treat the fourth robot as a capacity decision requiring evidence from
  queue delay, SLA misses, and traffic conflicts, not as an automatic fix.
- Re-run the experiment with site-specific task demand, route geometry,
  incident rates, labor cost, and robot fixed cost before using it for a
  real deployment decision.

## Limitations

- Incident probabilities, recovery probabilities, service times, and costs
  are documented planning assumptions, not field measurements.
- The spatial layer uses occupancy grids and shortest paths. It does not
  simulate LiDAR, SLAM, perception, vehicle dynamics, or human behavior.
- Traffic is modeled through bottleneck reservations, not continuous
  multi-agent motion planning.
- Synthetic task demand is stationary within each shift and does not model
  weekly seasonality, customer behavior, or map updates over multiple days.
- Results compare policies under shared assumptions. They do not prove
  production readiness or predict a specific customer's return on investment.
"""
    path.write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="small smoke run instead of headline sample sizes")
    parser.add_argument("--no-gif", action="store_true",
                        help="skip animated sample shift")
    args = parser.parse_args()
    started = time.perf_counter()
    for layout in all_layouts():
        problems = validate_layout(layout)
        if problems:
            raise SystemExit(f"invalid layout {layout.layout_id}: {problems}")

    config = SimConfig()
    if args.quick:
        experiments = run_experiments(
            config, headline_shifts=3, fleet_shifts=2, sensitivity_shifts=2)
    else:
        experiments = run_experiments(config)

    results_dir = ROOT / "results" / "v2"
    media_dir = ROOT / "media" / "v2"
    results_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    write_csv(results_dir / "headline_shifts.csv",
              shift_rows(experiments, config))
    write_csv(results_dir / "headline_tasks.csv", task_rows(experiments))
    write_csv(results_dir / "experiment_summary.csv",
              summary_rows(experiments))
    pareto_rows = []
    for policy, rows in experiments["pareto"].items():
        pareto_rows.extend({"policy": policy, **row} for row in rows)
    write_csv(results_dir / "failure_pareto.csv", pareto_rows)

    make_layout_map(media_dir / "layouts.png")
    make_policy_chart(experiments["headline_summary"],
                      media_dir / "policy-comparison.png")
    make_fleet_chart(experiments["fleet_summary"],
                     media_dir / "fleet-sensitivity.png")
    make_sensitivity_chart(experiments["sensitivity_summary"],
                           media_dir / "operational-sensitivity.png")
    make_pareto_chart(experiments["pareto"],
                      media_dir / "failure-pareto.png")
    sample_metrics = None
    if not args.no_gif:
        sample_metrics = make_sample_gif(
            media_dir / "sample-fleet-shift.gif", config)
    make_dashboard(ROOT / "dashboard_v2.html",
                   experiments["headline_summary"],
                   experiments["paired_deltas"], experiments["pareto"])

    runtime = time.perf_counter() - started
    payload = {
        "version": "2.0",
        "runtime_seconds": runtime,
        "config": asdict(config),
        "headline_design": {
            "layouts": [layout.layout_id for layout in all_layouts()],
            "paired_shifts_per_layout": (
                experiments["headline_summary"]["baseline"]["shifts"] // 3),
            "tasks_per_shift": config.tasks_per_shift,
            "scheduled_tasks_per_policy": (
                experiments["headline_summary"]["baseline"]["scheduled_tasks"]),
            "fleet_size": 3,
        },
        "headline_summary": experiments["headline_summary"],
        "headline_by_layout": experiments["headline_by_layout"],
        "paired_deltas_adaptive_minus_baseline": experiments["paired_deltas"],
        "fleet_summary": experiments["fleet_summary"],
        "sensitivity_summary": experiments["sensitivity_summary"],
        "failure_pareto": experiments["pareto"],
        "sample_shift_metrics": sample_metrics,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(jsonable(payload), indent=2))
    write_report(ROOT / "docs" / "v2-experiment-report.md",
                 experiments, runtime)
    print(json.dumps({
        "runtime_seconds": round(runtime, 2),
        "scheduled_tasks_per_policy": payload["headline_design"]
        ["scheduled_tasks_per_policy"],
        "baseline_completion": experiments["headline_summary"]
        ["baseline"]["completion_rate"],
        "adaptive_completion": experiments["headline_summary"]
        ["adaptive"]["completion_rate"],
        "baseline_sla": experiments["headline_summary"]["baseline"]["sla_rate"],
        "adaptive_sla": experiments["headline_summary"]["adaptive"]["sla_rate"],
    }, indent=2))


if __name__ == "__main__":
    main()
