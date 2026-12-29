#!/usr/bin/env python3
"""Run Simulation v3 and regenerate results, charts, dashboard, report, PDF.

Headline design: 3 layouts x 72 paired 90-day deployments per layout x
3 deployment strategies.  Sensitivity sweeps reuse paired latent scenarios
at 18 deployments per layout.  v1 and v2 outputs are not touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_sim.deployment import (  # noqa: E402
    GATES, STRATEGIES, STRATEGY_ORDER, DeploymentConfig, DeploymentResult,
    failure_pareto, paired_strategy_deltas, run_headline, run_sensitivity,
    summarize_deployments, weekly_trajectories)
from fleet_sim.deployment_visuals import (  # noqa: E402
    make_dashboard, make_deployment_gif, make_gate_chart,
    make_operator_chart, make_pareto_chart, make_sensitivity_chart,
    make_strategy_chart, make_trajectory_chart, make_v3_pdf)
from fleet_sim.layouts import all_layouts, validate_layout  # noqa: E402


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


def deployment_rows(results: dict[str, list[DeploymentResult]]) -> list[dict]:
    rows = []
    for name in STRATEGY_ORDER:
        for result in results[name]:
            rows.append({
                "layout": result.layout_id,
                "replication": result.replication,
                "seed": result.seed,
                "strategy": name,
                "steady_state_day": result.steady_state_day,
                "gate_day30": result.gates["day30"],
                "gate_day60": result.gates["day60"],
                "gate_day90": result.gates["day90"],
                "gate_all_gates": result.gates["all_gates"],
                **{key: (round(value, 6) if isinstance(value, float) else value)
                   for key, value in result.totals().items()},
            })
    return rows


def weekly_rows(trajectories: dict) -> list[dict]:
    rows = []
    for name in STRATEGY_ORDER:
        for week in trajectories[name]:
            rows.append({"strategy": name, **week})
    return rows


def daily_mean_rows(results: dict[str, list[DeploymentResult]]) -> dict:
    """Mean daily metrics per strategy, for the animated deployment."""
    output = {}
    for name in STRATEGY_ORDER:
        deployments = results[name]
        days = []
        for day_index in range(90):
            records = [result.daily[day_index] for result in deployments]
            days.append({
                "day": day_index + 1,
                "scheduled_tasks": statistics.fmean(
                    r["scheduled_tasks"] for r in records),
                "completion_rate": (
                    sum(r["completed_tasks"] for r in records)
                    / sum(r["scheduled_tasks"] for r in records)),
                "sla_rate": (
                    sum(r["on_time_tasks"] for r in records)
                    / sum(r["scheduled_tasks"] for r in records)),
            })
        output[name] = days
    return output


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def write_report(path: Path, payload: dict, runtime: float) -> None:
    summary = payload["headline_summary"]
    design = payload["headline_design"]
    sensitivity = payload["sensitivity_summary"]
    pareto = payload["failure_pareto"]["adaptive_ops"]
    names = {name: STRATEGIES[name].label for name in STRATEGY_ORDER}

    def row(label: str, key: str, formatter) -> str:
        cells = " | ".join(formatter(summary[name][key])
                            for name in STRATEGY_ORDER)
        return f"| {label} | {cells} |"

    headline_rows = "\n".join([
        row("Scheduled tasks / deployment", "scheduled_tasks",
            lambda v: f"{v:,.0f}"),
        row("Completed tasks / deployment", "completed_tasks",
            lambda v: f"{v:,.0f}"),
        row("Completion rate", "completion_rate", pct),
        row("On-time SLA rate", "sla_rate", pct),
        row("Interventions / task", "interventions_per_task",
            lambda v: f"{v:.3f}"),
        row("Auto-recovery rate", "auto_recovery_rate", pct),
        row("Operator min / completed", "operator_min_per_completed",
            lambda v: f"{v:.2f}"),
        row("Operator queue wait / intervention",
            "operator_wait_min_per_intervention", lambda v: f"{v:.2f} min"),
        row("Average operators on shift", "operator_fte",
            lambda v: f"{v:.2f}"),
        row("Hands-on operator utilization", "operator_utilization", pct),
        row("Collisions / deployment", "collisions", lambda v: f"{v:.2f}"),
        row("Near misses / deployment", "near_misses", lambda v: f"{v:.1f}"),
        row("Safety stops / deployment", "safety_stops",
            lambda v: f"{v:.1f}"),
        row("Availability", "availability", pct),
        row("90-day cost / deployment", "total_cost",
            lambda v: f"${v:,.0f}"),
        row("Cost / completed (90 days)", "cost_per_completed",
            lambda v: f"${v:.2f}"),
        row("Mature cost / completed (Days 61-90)",
            "mature_cost_per_completed", lambda v: f"${v:.2f}"),
        row("Findings acted on", "findings_acted_rate", pct),
        row("Steady-state share", "steady_state_share", pct),
        row("Median steady-state day", "steady_state_median_day",
            lambda v: "not reached" if v is None else f"{v:.0f}"),
    ])
    gate_rows = "\n".join(
        row(label, f"gate_{gate}_pass_rate", pct)
        for gate, label in (("day30", "Day 30 gate"),
                            ("day60", "Day 60 gate"),
                            ("day90", "Day 90 gate"),
                            ("all_gates", "All gates jointly")))
    layout_rows = []
    for layout in all_layouts():
        cells = []
        for name in STRATEGY_ORDER:
            item = payload["headline_by_layout"][layout.layout_id][name]
            cells.append(
                f"{pct(item['completion_rate'])} / {pct(item['sla_rate'])} / "
                f"{pct(item['gate_all_gates_pass_rate'])}")
        layout_rows.append(f"| {layout.name} | " + " | ".join(cells) + " |")
    pareto_rows = "\n".join(
        f"| {item['cause'].replace('_', ' ').title()} | "
        f"{item['incidents']:,.0f} | {item['interventions']:,.0f} | "
        f"{item['operator_min_per_deployment']:,.0f} | "
        f"{100 * item['operator_min_share']:.1f}% |"
        for item in pareto)
    sensitivity_rows = []
    for parameter, levels in sensitivity.items():
        for level, strategies in levels.items():
            cells = " | ".join(
                pct(strategies[name]["gate_all_gates_pass_rate"])
                for name in STRATEGY_ORDER)
            sensitivity_rows.append(
                f"| {parameter.replace('_', ' ').title()} | {level} | {cells} |")
    header = " | ".join(names[name] for name in STRATEGY_ORDER)
    report = f"""# Simulation v3 Experiment Report

## Question

Can an autonomous inspection deployment reach steady state and pass Day 30,
Day 60, and Day 90 expansion gates over 90 operating days, and which
deployment strategy earns expansion at acceptable cost and operator burden?

## Experiment design

- **Headline experiment:** 3 layouts (warehouse, construction floor,
  industrial facility) x {design['replications_per_layout']} paired 90-day
  deployments per layout x 3 strategies =
  {design['deployments_per_strategy']} deployments per strategy,
  {design['deployments_per_strategy'] * 3} deployments in total.
- **Paired latent scenarios:** every strategy replays identical demand
  noise, task pools, incident uniforms, map-drift draws, software-release
  severities, and robot-failure draws for a given layout and replication.
- **Scheduled-task denominators (pooled):** conservative
  {summary['conservative']['scheduled_tasks_total']:,.0f}, accelerated
  {summary['accelerated']['scheduled_tasks_total']:,.0f}, adaptive operations
  {summary['adaptive_ops']['scheduled_tasks_total']:,.0f}. Denominators
  differ because ramp speed is part of each strategy.
- **Sensitivity:** operator staffing, map drift, release regression
  severity, and demand growth, each at three levels on
  {design['sensitivity_replications_per_layout']} paired deployments per
  layout.
- **Runtime:** {runtime:.1f} seconds for experiments and generated outputs
  on the development machine.
- **Uncertainty:** deployment-level bootstrap intervals resample whole
  90-day deployments, preserving day and task clustering. Gate pass rates
  carry Wilson intervals. Paired strategy deltas are in
  `results/v3/summary.json`.

Route distance, narrow-passage exposure, and checkpoint risk come from A*
paths on the v2 occupancy-grid layouts. Demand, incidents, map drift,
releases, operator queues, maintenance, learning, and costs are explicit
planning assumptions for comparing strategies, not field measurements.

## Headline results (90 days unless stated)

| Metric | {header} |
|---|---:|---:|---:|
{headline_rows}

## Expansion gates

Gate windows: Days 17-30, Days 47-60, and mature Days 61-90. Safety is
absolute at every gate: any collision in the deployment to date fails it.
Day 90 thresholds follow the pilot plan: completion at least 98%, SLA at
least 90%, interventions per task at most 0.15, operator minutes per
completed inspection at most 1.5, mature cost per completed inspection at
most $12, and findings acted on at least 50%.

| Gate | {header} |
|---|---:|---:|---:|
{gate_rows}

## Results by layout

Completion / SLA / all-gates pass rate:

| Layout | {header} |
|---|---|---|---|
{chr(10).join(layout_rows)}

## Operator-burden Pareto (adaptive operations)

| Cause | Incidents | Interventions | Operator min / deployment | Share |
|---|---:|---:|---:|---:|
{pareto_rows}

## Sensitivity: all-gates pass rate

| Parameter | Level | {header} |
|---|---|---:|---:|---:|
{chr(10).join(sensitivity_rows)}

## Interpretation

1. **Ramp speed buys throughput; operating discipline buys expansion.**
   The accelerated ramp schedules and completes the most inspections at the
   lowest mature unit cost, but early unattended operation, thin late
   staffing, and full-fleet software releases concentrate operator queues,
   safety events, and gate failures.
2. **Adaptive operations pays for reliability.** A spare robot, ten-day map
   refresh cadence, preventive maintenance, canary releases with fast
   rollback, and release staffing raise unit cost. The return is the
   highest gate pass rate and the strongest completion and SLA.
3. **Conservative supervision protects quality but strands fixed cost.**
   Supervision through Day 60 and a slower ramp complete fewer inspections,
   so early staffing and platform costs are spread over less output.
4. **Operator capacity is a queue, not a minute count.** Hands-on operator
   minutes understate the staffing requirement. When interventions arrive
   in bursts, finite operator capacity adds queue wait that converts
   recoverable incidents into SLA misses, which is why wait is reported
   separately from hands-on time.
5. **Map staleness and releases are program risks, not just autonomy
   defects.** Stale-map and localization burden grows between refreshes,
   and a bad release can erase weeks of learning until rollback. Refresh
   cadence and release controls belong in the deployment plan and budget.
6. **Safety gates bind.** Because any collision fails every gate, small
   differences in contact-risk exposure compound over 90 days into large
   differences in expansion readiness. Throughput cannot trade against it.
7. **Steady state is earned, not scheduled.** The steady-state definition
   (14-day completion, SLA, intervention, and operator-burden criteria that
   also hold for the following window) separates deployments that merely
   reach Day 90 from deployments operating repeatably.

## Deployment recommendations

- Gate expansion on the joint evidence pack: safety log, completion, SLA,
  interventions per task and per operating hour, operator queue wait,
  hands-on operator minutes, availability, findings acted on, and mature
  cost per completed inspection.
- Staff remote operations for burst arrival, not average utilization, and
  add surge coverage during software-release windows.
- Budget map refreshes as recurring operations with an owner and cadence,
  and trend stale-map burden between refreshes.
- Roll releases out canary-first with a pre-agreed rollback trigger;
  measure regression exposure days as a program KPI.
- Treat the spare robot and preventive maintenance as gate insurance:
  compare their cost against the expansion value of avoided downtime.
- Replace every planning assumption with site-measured demand, incident,
  staffing, and cost inputs before using the model for a real expansion
  decision.

## Limitations

- Incident probabilities, recovery rates, demand, staffing, and costs are
  documented planning assumptions, not field measurements or customer ROI.
- The spatial layer uses occupancy grids and shortest paths. It does not
  simulate LiDAR, SLAM, perception, vehicle dynamics, or human behavior.
- Within-day dispatch is a deployment-level model: robot assignment,
  incident delay, and the operator queue are explicit, while charging is
  amortized and traffic reservations from v2 are represented through
  narrow-passage exposure rather than continuous multi-agent motion.
- Findings acted on is a simple adoption model, not customer behavior data.
- Results compare strategies under shared assumptions. They do not prove
  production readiness or predict a specific site's expansion outcome.
"""
    path.write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="small smoke run instead of headline sample sizes")
    parser.add_argument("--no-gif", action="store_true",
                        help="skip animated 90-day deployment")
    args = parser.parse_args()
    started = time.perf_counter()
    for layout in all_layouts():
        problems = validate_layout(layout)
        if problems:
            raise SystemExit(f"invalid layout {layout.layout_id}: {problems}")

    config = DeploymentConfig()
    replications = 6 if args.quick else 72
    sensitivity_replications = 4 if args.quick else 18
    results = run_headline(replications, config)
    sensitivity = run_sensitivity(sensitivity_replications, config)

    summary = {name: summarize_deployments(results[name])
               for name in STRATEGY_ORDER}
    by_layout = {}
    for layout in all_layouts():
        by_layout[layout.layout_id] = {
            name: summarize_deployments(
                [r for r in results[name] if r.layout_id == layout.layout_id])
            for name in STRATEGY_ORDER}
    sensitivity_summary = {
        parameter: {
            level: {name: summarize_deployments(strategies[name])
                    for name in STRATEGY_ORDER}
            for level, strategies in levels.items()}
        for parameter, levels in sensitivity.items()}
    pareto = {name: failure_pareto(results[name])
              for name in STRATEGY_ORDER}
    trajectories = weekly_trajectories(results)
    design = {
        "layouts": [layout.layout_id for layout in all_layouts()],
        "replications_per_layout": replications,
        "deployments_per_strategy": replications * 3,
        "days_per_deployment": config.days,
        "sensitivity_replications_per_layout": sensitivity_replications,
        "strategies": list(STRATEGY_ORDER),
    }
    runtime = time.perf_counter() - started
    payload = {
        "version": "3.0",
        "runtime_seconds": runtime,
        "config": asdict(config),
        "strategies": {name: asdict(STRATEGIES[name])
                       for name in STRATEGY_ORDER},
        "gates": asdict(GATES),
        "headline_design": design,
        "headline_summary": summary,
        "headline_by_layout": by_layout,
        "paired_deltas": paired_strategy_deltas(results),
        "sensitivity_summary": sensitivity_summary,
        "failure_pareto": pareto,
        "weekly_trajectories": trajectories,
    }

    results_dir = ROOT / "results" / "v3"
    media_dir = ROOT / "media" / "v3"
    results_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "deployments.csv", deployment_rows(results))
    write_csv(results_dir / "weekly_trajectories.csv",
              weekly_rows(trajectories))
    gate_rows = []
    for name in STRATEGY_ORDER:
        for gate in ("day30", "day60", "day90", "all_gates"):
            gate_rows.append({
                "strategy": name,
                "gate": gate,
                "deployments": summary[name]["deployments"],
                "passes": summary[name][f"gate_{gate}_passes"],
                "pass_rate": summary[name][f"gate_{gate}_pass_rate"],
                "wilson95_low": summary[name][f"gate_{gate}_pass_wilson95"][0],
                "wilson95_high": summary[name][f"gate_{gate}_pass_wilson95"][1],
            })
    write_csv(results_dir / "gate_summary.csv", gate_rows)
    sensitivity_rows = []
    for parameter, levels in sensitivity_summary.items():
        for level, strategies in levels.items():
            for name in STRATEGY_ORDER:
                item = strategies[name]
                sensitivity_rows.append({
                    "parameter": parameter,
                    "level": level,
                    "strategy": name,
                    "deployments": item["deployments"],
                    "completion_rate": item["completion_rate"],
                    "sla_rate": item["sla_rate"],
                    "interventions_per_task": item["interventions_per_task"],
                    "operator_min_per_completed":
                        item["operator_min_per_completed"],
                    "operator_wait_min_per_intervention":
                        item["operator_wait_min_per_intervention"],
                    "cost_per_completed": item["cost_per_completed"],
                    "gate_all_gates_pass_rate":
                        item["gate_all_gates_pass_rate"],
                })
    write_csv(results_dir / "sensitivity_summary.csv", sensitivity_rows)
    pareto_rows = []
    for name in STRATEGY_ORDER:
        pareto_rows.extend({"strategy": name, **row} for row in pareto[name])
    write_csv(results_dir / "failure_pareto.csv", pareto_rows)

    make_strategy_chart(summary, media_dir / "strategy-comparison.png")
    make_trajectory_chart(trajectories, media_dir / "trajectories.png")
    make_gate_chart(summary, media_dir / "gate-pass-rates.png")
    make_operator_chart(summary, media_dir / "operator-queue.png")
    make_pareto_chart(pareto, media_dir / "failure-pareto.png")
    make_sensitivity_chart(sensitivity_summary,
                           media_dir / "sensitivity.png")
    if not args.no_gif:
        make_deployment_gif(media_dir / "deployment-90-day.gif",
                            daily_mean_rows(results))
    make_dashboard(ROOT / "dashboard_v3.html", summary, pareto)
    payload["runtime_seconds"] = time.perf_counter() - started
    (results_dir / "summary.json").write_text(
        json.dumps(jsonable(payload), indent=2))
    write_report(ROOT / "docs" / "v3-experiment-report.md", payload,
                 payload["runtime_seconds"])
    make_v3_pdf(ROOT / "Autonomous_Site_Inspection_Deployment_Simulator_v3.pdf",
                summary, design)
    print(json.dumps({
        "runtime_seconds": round(payload["runtime_seconds"], 2),
        "deployments_per_strategy": design["deployments_per_strategy"],
        **{name: {
            "completion_rate": round(summary[name]["completion_rate"], 4),
            "sla_rate": round(summary[name]["sla_rate"], 4),
            "all_gates_pass_rate": round(
                summary[name]["gate_all_gates_pass_rate"], 4),
            "cost_per_completed": round(
                summary[name]["cost_per_completed"], 2),
        } for name in STRATEGY_ORDER},
    }, indent=2))


if __name__ == "__main__":
    main()
