#!/usr/bin/env python3
"""Run Simulation v4 and regenerate results, charts, dashboard, docs, PDF.

Headline design: 3 layouts x 15 paired 90-minute missions per layout x
3 exploration/human-response policies.  Sensitivity sweeps use the first
6 paired replications per layout at every level, with the base level
taken from the matching headline subset.  v1-v3 outputs are not touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_sim.exploration import (  # noqa: E402
    POLICIES, POLICY_ORDER, SENSITIVITY_LEVELS, ExplorationConfig,
    MissionResult, decision_outcome_summary, generate_latent, paired_deltas,
    sensitivity_config, sensitivity_paired_deltas, simulate_mission,
    summarize_results, trajectory_summary)
from fleet_sim.exploration_visuals import (  # noqa: E402
    make_belief_chart, make_dashboard, make_decision_chart,
    make_exploration_gif, make_human_chart, make_policy_chart,
    make_sensitivity_chart, make_trajectory_chart, make_v4_pdf)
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


def _run_job(job: tuple) -> list[MissionResult]:
    layout_id, replication, config = job
    latent = generate_latent(layout_id, replication, config.mission_minutes)
    return [simulate_mission(layout_id, replication, policy, config, latent)
            for policy in POLICY_ORDER]


def run_jobs(jobs: list[tuple], workers: int) -> list[MissionResult]:
    if workers <= 1:
        nested = [_run_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            nested = list(executor.map(_run_job, jobs))
    return [result for group in nested for result in group]


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def write_design(path: Path, design: dict, runtime: float) -> None:
    text = f"""# Simulation v4 Design, Assumptions, and Limitations

## Purpose

Simulation v1 starts with a prior map and tests one mission. Simulation v4
removes that assumption. The robot is dropped at a site entrance with no
site map, GPS, predefined route, cloud connection, or checkpoint
locations. It has general autonomy priors: frontier exploration, local
safety behavior, task management, and human-aware yielding. The question is
how safely and efficiently it can build belief about an unknown, changing,
human-populated site, discover inspection work, and transition from
exploration to productive operation.

## Architecture

```text
Hidden true site (warehouse | construction | industrial)
  static geometry | 18 hidden checkpoints | mid-mission site change
  dynamic humans: crossing | lingering | head-on | unpredictable
                |
                v
Occluded sensing (base radius 4 m) + localization drift
                |
                v
Robot belief state
  unknown / free / blocked cells + confidence
  estimated pose + uncertainty
  human tracks + near-term predicted occupancy
  discovered / deferred / inspected checkpoints
                |
                v
Frontier exploration + inspection task choice
  nearest + wait-first | max-information + reroute-first |
  risk-aware adaptive
                |
                v
Yield / wait / pull aside / reroute / defer / revisit / escalate
```

## Experiment design

- **Headline:** 3 layouts x {design['replications_per_layout']} paired
  90-minute missions per layout x 3 policies =
  {design['missions_per_policy']} missions per policy,
  {design['missions_per_policy'] * 3} missions in total.
- **Layouts:** the v2 warehouse, construction floor, and industrial
  facility occupancy grids (42 m x 28 m, 0.5 m cells, 18 checkpoints).
  The layouts are hidden true environments; the robot begins with an
  unknown belief map except for local sensing at the entrance dock.
- **Paired latent scenarios:** policies replay identical site-change
  timing/cells, human routes and schedules, localization increments,
  checkpoint priorities, and cell/time sensor-noise draws. Human motion can
  diverge after interaction with the robot because people sidestep or pause;
  the latent intent and schedule are paired.
- **Sensitivity:** sensor radius, localization drift, human count, and
  dynamic-change size at three levels. Every level uses
  {design['sensitivity_replications_per_layout']} paired replications per
  layout ({design['sensitivity_replications_per_layout'] * 3} missions per
  policy per level); the base level is the matching headline subset, not
  the full headline sample. Level-minus-base paired deltas use common
  latent scenarios.
- **Runtime:** {runtime:.1f} seconds for experiments and generated outputs
  on the development machine.
- **Uncertainty:** mission-level bootstrap intervals resample whole
  missions. Coverage-threshold and collision-free shares carry Wilson
  intervals. Paired policy deltas are in `results/v4/summary.json`.

## Belief, sensing, and localization

- Belief cells are unknown, free, or blocked, with confidence that rises
  with repeated observation and falls on conflict.
- Sensing uses 96 occluded rays to a base radius of 4 m. Walls block the
  view. Checkpoints are discovered only when their cell is observed.
- Sensor noise is a small distance-dependent false-observation rate.
  Identical cell/time draws pair across policies.
- Estimated pose drifts through paired random-walk increments scaled by
  layout localization risk. Observations are written into belief at the
  estimated pose, so localization error can shift walls and checkpoints in
  the belief map.
- Low-confidence blocked cells remain traversable at higher route risk;
  confidently blocked cells carry a one-cell safety inflation.
- If belief fragmentation leaves no known-free route to a frontier, the
  robot may cautiously traverse unknown cells at high planning cost and
  reduced speed while sensing. Confidently blocked cells remain
  prohibited in that fallback.

## Policies

### Nearest frontier + wait-first

Chooses nearby frontiers, inspects discovered checkpoints within a broad
radius, yields early around people, and waits longest before rerouting or
deferring. It is cautious and locally tidy, but can spend mission time
waiting or clearing low-value pockets.

### Maximum information + reroute-first

Chooses frontiers with the largest expected unknown-area gain, delays most
inspections until coverage is high or a checkpoint is very close, yields
late, and reroutes quickly around people. It can discover work fast, but
travels farther and accepts tighter human proximity.

### Risk-aware adaptive

Balances information gain, travel distance, route risk, and localization
uncertainty. It inspects nearby discovered checkpoints while continuing to
explore, slows near people, and chooses among waiting, pulling aside,
rerouting, deferring, and revisiting based on blockage duration and
alternative work.

## Dynamic humans and site change

- Base missions include four people. Sensitivity uses two, four, and
  seven.
- Human patterns are crossing, lingering in a doorway or checkpoint
  threshold, head-on in constrained space, and unpredictable stop/turn.
- The robot observes people only within sensing range and line of sight.
  Human velocity is estimated from noisy observations with an alpha-beta
  filter; true human velocity is never used by the tracker. Tracks coast
  with growing uncertainty during occlusion and expire after 12 seconds.
- Motion integrates in 0.5-second substeps. Collision and near-miss
  evaluation use swept robot/human segments, so agents cannot cross
  between endpoints without being measured. The robot safety layer slows
  or stops from predicted clearance and time to collision under every
  policy; policies differ in desired clearance, nominal speed, and
  wait/reroute/defer choices.
- People are reciprocal physical agents. Crossing, lingering, head-on,
  and unpredictable people choose among continuing, slowing, stopping,
  and sidestepping based on swept clearance from the robot and other
  people. Unpredictable means stop, turn, or linger, not walking through
  the robot.
- During inspection dwell, a close predicted approach pauses the
  inspection, preserves completed dwell, pulls aside through a route
  checked against predicted human occupancy, then resumes or defers the
  checkpoint. Pull-aside routes do not relax the safety threshold.
- Temporary human occupancy is never written into the static belief map.
- A mid-mission staged-material change blocks three bottleneck cells in
  the base case. Belief becomes stale until the robot observes the change
  or its safety layer stops and replans. Sensitivity uses zero, three, and
  six changed cells.

## Metrics and denominators

- **Coverage:** observed cells in the initial reachable-free denominator
  divided by all initially reachable free cells. Blocked-cell observation
  is reported through observed area and map accuracy, not coverage.
- **Map accuracy:** correctly classified observed belief cells divided by
  all observed belief cells, compared with current true static geometry.
  Humans are excluded from static-map accuracy.
- **Checkpoint rates:** discovered or inspected checkpoints divided by 18
  hidden checkpoints per mission.
- **Productive inspection share:** inspection dwell minutes divided by the
  90-minute mission cap. Exploration travel is necessary work and is
  reported separately.
- **Near miss:** swept true robot-human centre distance below 0.68 m
  while moving, or below 0.58 m during inspection dwell, counted once per
  close-encounter episode until separation exceeds 1.05 m.
- **Collision and safety gate:** swept centre distance below 0.38 m, or
  static contact under high localization error, is a deployment-ending
  failure. The mission stops immediately for review/intervention and the
  policy fails the safety gate for that mission regardless of coverage or
  productivity. Safety is not traded against throughput.
- **Abandoned discovered checkpoints:** discovered but not inspected by
  mission end. Undiscovered checkpoints are reported separately.
- **Revisit share:** distance travelled in previously visited cells
  divided by total distance.

## Limitations

- Grid-level belief simulation, not production perception, SLAM, physics,
  or a learned world model.
- Human motion is bounded scripted behavior with sidestep/pause rules; it
  does not model intent, gestures, language, or crowd psychology.
- Sensor, localization, human-density, inspection-dwell, and site-change
  inputs are explicit planning assumptions, not field measurements.
- One robot, one entrance, no battery constraint, no multi-robot belief
  sharing, and no semantic object recognition.
- Results compare exploration and human-response policies under shared
  assumptions. They do not prove site readiness or customer ROI.

## How to run

```bash
python3 src/run_v4.py
python3 -m unittest discover -s tests -v
```

For a fast smoke run:

```bash
python3 src/run_v4.py --quick --no-gif
```
"""
    path.write_text(text)


def write_report(path: Path, payload: dict, runtime: float) -> None:
    summary = payload["headline_summary"]
    design = payload["headline_design"]
    sensitivity = payload["sensitivity_summary"]
    names = {name: POLICIES[name].label for name in POLICY_ORDER}

    def row(label: str, key: str, formatter) -> str:
        cells = " | ".join(formatter(summary[name][key])
                            for name in POLICY_ORDER)
        return f"| {label} | {cells} |"

    def minutes(value):
        return "not reached" if value is None else f"{value:.1f} min"

    headline_rows = "\n".join([
        row("Reachable coverage", "coverage_final", pct),
        row("Checkpoints discovered", "checkpoints_discovered",
            lambda v: f"{v:.1f} / 18"),
        row("Checkpoints inspected", "checkpoints_inspected",
            lambda v: f"{v:.1f} / 18"),
        row("Time to first inspection", "time_to_first_inspection_min",
            minutes),
        row("Time to 80% coverage", "time_to_80pct_coverage_min", minutes),
        row("Time to 90% coverage", "time_to_90pct_coverage_min", minutes),
        row("Distance travelled", "distance_m", lambda v: f"{v:.0f} m"),
        row("Revisit distance share", "revisit_share", pct),
        row("Exploration travel", "exploration_travel_min", minutes),
        row("Inspection dwell", "inspection_dwell_min", minutes),
        row("Human yield wait", "yield_wait_min", minutes),
        row("Near misses / mission", "near_misses", lambda v: f"{v:.1f}"),
        row("Collisions / mission", "collisions", lambda v: f"{v:.2f}"),
        row("Collision-free missions", "collision_free_rate", pct),
        row("Safety-gate pass rate", "safety_gate_pass", pct),
        row("Deployment-ending failures", "deployment_ending_failure",
            lambda v: f"{v:.2f}"),
        row("Checkpoint deferrals", "checkpoint_deferrals",
            lambda v: f"{v:.1f}"),
        row("Abandoned discovered checkpoints",
            "abandoned_discovered_checkpoints", lambda v: f"{v:.1f}"),
        row("Belief-map accuracy", "map_accuracy", pct),
        row("False-free belief rate", "false_free_rate", pct),
        row("False-blocked belief rate", "false_blocked_rate", pct),
        row("Localization error p95", "localization_error_p95_m",
            lambda v: f"{v:.2f} m"),
        row("Stale-belief events", "stale_belief_events",
            lambda v: f"{v:.1f}"),
        row("Safety stops", "safety_stops", lambda v: f"{v:.1f}"),
        row("Interventions", "interventions", lambda v: f"{v:.1f}"),
        row("Escalations", "escalations", lambda v: f"{v:.2f}"),
        row("Inspection pauses", "inspection_pauses", lambda v: f"{v:.1f}"),
        row("Elapsed mission time", "elapsed_minutes", minutes),
    ])
    layout_rows = []
    for layout in all_layouts():
        cells = []
        for name in POLICY_ORDER:
            item = payload["headline_by_layout"][layout.layout_id][name]
            cells.append(
                f"{pct(item['coverage_final'])} / "
                f"{item['checkpoints_inspected']:.1f} / "
                f"{item['yield_wait_min']:.1f} min")
        layout_rows.append(f"| {layout.name} | " + " | ".join(cells) + " |")
    sensitivity_rows = []
    for parameter, levels in sensitivity.items():
        for level, policies in levels.items():
            cells = " | ".join(
                f"{policies[name]['checkpoints_inspected']:.1f} / "
                f"{pct(policies[name]['coverage_final'])}"
                for name in POLICY_ORDER)
            sensitivity_rows.append(
                f"| {parameter.replace('_', ' ').title()} | {level} | {cells} |")
    header = " | ".join(names[name] for name in POLICY_ORDER)
    risk = summary["risk_adaptive"]
    nearest = summary["nearest_wait"]
    info = summary["info_reroute"]
    report = f"""# Simulation v4 Experiment Report

## Question

How safely and efficiently can a robot dropped into an unknown, changing,
human-populated site build belief, discover inspection work, adapt, and
transition from exploration to productive operation without a prior site
map, GPS, predefined route, cloud connection, or checkpoint locations?

## Experiment design

- **Headline:** 3 layouts x {design['replications_per_layout']} paired
  90-minute missions per layout x 3 policies =
  {design['missions_per_policy']} missions per policy,
  {design['missions_per_policy'] * 3} missions in total.
- **Paired latent scenarios:** identical site-change timing/cells, human
  routes/schedules, localization increments, checkpoint priorities, and
  cell/time sensor-noise draws across policies.
- **Sensitivity:** sensor radius, localization drift, human count, and
  dynamic-change size. Every level uses
  {design['sensitivity_replications_per_layout']} paired replications per
  layout; base is the matching headline subset, not the full headline
  sample. Paired level-minus-base deltas are in `summary.json`.
- **Runtime:** {runtime:.1f} seconds for experiments and generated outputs
  on the development machine.
- **Uncertainty:** mission-level bootstrap intervals and Wilson intervals
  are in `results/v4/summary.json`, with paired policy deltas.

## Headline results

| Metric | {header} |
|---|---:|---:|---:|
{headline_rows}

Risk-aware adaptive exploration reaches {pct(risk['coverage_final'])}
reachable coverage and inspects {risk['checkpoints_inspected']:.1f} of 18
checkpoints per mission, with {risk['yield_wait_min']:.1f} minutes of human
yield wait, {risk['near_misses']:.1f} near misses, and
{risk['collisions']:.2f} collisions per mission.

Maximum-information reroute-first reaches {pct(info['coverage_final'])}
coverage and inspects {info['checkpoints_inspected']:.1f} checkpoints,
while travelling {info['distance_m']:.0f} m and waiting
{info['yield_wait_min']:.1f} minutes for people. Its tradeoff is travel,
tighter human proximity, and delayed inspection while coverage is built.

Nearest-frontier wait-first reaches {pct(nearest['coverage_final'])}
coverage and inspects {nearest['checkpoints_inspected']:.1f} checkpoints,
with {nearest['yield_wait_min']:.1f} minutes of yield wait. Waiting did
not guarantee safety in this model: a stationary robot can remain in a
worker's path. Pulling aside, rerouting, deferring, and revisiting are
what convert patience into progress.

Safety is a hard gate, not a productivity trade. Any policy with a
collision in this sample fails the gate for those missions and stops for
review, regardless of coverage or inspections. A zero-collision sample
passes this simulation gate; it is not proof of field safety.

## Results by layout

Cells show coverage / checkpoints inspected / human yield wait.

| Layout | {header} |
|---|---:|---:|---:|
{chr(10).join(layout_rows)}

## Sensitivity

Cells show checkpoints inspected / reachable coverage.

| Parameter | Level | {header} |
|---|---|---:|---:|---:|
{chr(10).join(sensitivity_rows)}

## Interpretation

The central tradeoff is belief speed versus operational friction.
Exploring aggressively can build coverage sooner, but it can also create
long travel paths, delayed inspections, and abandoned discovered work.
Waiting can preserve trust, but waiting in the wrong place blocks both
the robot and the worker and can leave the robot exposed to a person who
changes direction. Sensitivity levels use 18 missions per policy and
matched latent scenarios, but that remains a modest sample: small or
nonmonotonic level differences should not be read as dose-response
without the paired intervals in `summary.json`. The useful policy
question is not simply how fast the map fills in. It is how quickly the
robot reaches enough belief to do productive work, how it behaves while
belief is still wrong, and whether temporary human occupancy is handled
as a dynamic decision rather than written into the static map.

## Limitations

This is a belief-state deployment simulation with explicit sensing,
localization, human-motion, and site-change assumptions. It does not
simulate production perception, SLAM, physics, human intent, or a learned
world model. Results compare policies under shared assumptions and are
not field measurements, prevalence estimates, or proof of site readiness.
"""
    path.write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--replications", type=int, default=None)
    parser.add_argument("--sensitivity-replications", type=int, default=None)
    parser.add_argument("--workers", type=int,
                        default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    started = time.time()
    replications = args.replications or (2 if args.quick else 15)
    sensitivity_replications = (
        args.sensitivity_replications or (1 if args.quick else 6))
    base_config = ExplorationConfig()
    for layout in all_layouts():
        problems = validate_layout(layout)
        if problems:
            raise RuntimeError(f"layout {layout.layout_id}: {problems}")
    layout_ids = [layout.layout_id for layout in all_layouts()]
    headline_jobs = [(layout_id, replication, base_config)
                     for layout_id in layout_ids
                     for replication in range(replications)]
    headline = run_jobs(headline_jobs, args.workers)
    sensitivity_results: dict[str, dict[str, list[MissionResult]]] = {}
    sensitivity_jobs: dict[tuple[str, str], list[tuple]] = {}
    for parameter, levels in SENSITIVITY_LEVELS.items():
        sensitivity_results[parameter] = {}
        for level in levels:
            label = str(level)
            if level == levels[1]:
                subset = [result for result in headline
                          if result.replication < sensitivity_replications]
                sensitivity_results[parameter][label] = subset
            else:
                config = sensitivity_config(base_config, parameter, level)
                sensitivity_jobs[(parameter, label)] = [
                    (layout_id, replication, config)
                    for layout_id in layout_ids
                    for replication in range(sensitivity_replications)]
    for (parameter, label), jobs in sensitivity_jobs.items():
        sensitivity_results[parameter][label] = run_jobs(jobs, args.workers)
    sensitivity_results = {
        parameter: {str(level): sensitivity_results[parameter][str(level)]
                    for level in SENSITIVITY_LEVELS[parameter]}
        for parameter in SENSITIVITY_LEVELS
    }
    summary = summarize_results(headline)
    by_layout = {}
    for layout_id in layout_ids:
        by_layout[layout_id] = summarize_results(
            [result for result in headline if result.layout_id == layout_id])
    sensitivity_summary = {
        parameter: {level: summarize_results(results)
                    for level, results in levels.items()}
        for parameter, levels in sensitivity_results.items()
    }
    trajectories = trajectory_summary(headline)
    decisions = decision_outcome_summary(headline)
    design = {
        "layouts": layout_ids,
        "replications_per_layout": replications,
        "missions_per_policy": replications * len(layout_ids),
        "sensitivity_replications_per_layout": sensitivity_replications,
        "mission_minutes": base_config.mission_minutes,
        "base_config": asdict(base_config),
        "policies": {name: asdict(POLICIES[name]) for name in POLICY_ORDER},
        "sensitivity_levels": {
            key: list(value) for key, value in SENSITIVITY_LEVELS.items()},
    }
    payload = {
        "headline_design": design,
        "headline_summary": summary,
        "headline_by_layout": by_layout,
        "paired_deltas": paired_deltas(headline),
        "sensitivity_summary": sensitivity_summary,
        "sensitivity_paired_deltas": sensitivity_paired_deltas(
            sensitivity_results,
            {parameter: levels[1] for parameter, levels in SENSITIVITY_LEVELS.items()}),
        "trajectories": trajectories,
        "decision_outcomes": decisions,
    }
    results_dir = ROOT / "results" / "v4"
    media_dir = ROOT / "media" / "v4"
    docs_dir = ROOT / "docs"
    results_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "missions.csv",
              [result.row() for result in headline])
    trajectory_rows = []
    for policy in POLICY_ORDER:
        for point in trajectories[policy]:
            trajectory_rows.append({"policy": policy, **point})
    write_csv(results_dir / "trajectories.csv", trajectory_rows)
    sensitivity_rows = []
    for parameter, levels in sensitivity_summary.items():
        for level, policies in levels.items():
            for policy in POLICY_ORDER:
                item = policies[policy]
                sensitivity_rows.append({
                    "parameter": parameter,
                    "level": level,
                    "policy": policy,
                    "missions": item["missions"],
                    "coverage_final": item["coverage_final"],
                    "checkpoints_inspected": item["checkpoints_inspected"],
                    "yield_wait_min": item["yield_wait_min"],
                    "near_misses": item["near_misses"],
                    "collisions": item["collisions"],
                    "map_accuracy": item["map_accuracy"],
                    "safety_gate_pass": item["safety_gate_pass"],
                    "coverage_final_ci_low": item["coverage_final_bootstrap95"][0],
                    "coverage_final_ci_high": item["coverage_final_bootstrap95"][1],
                    "checkpoints_inspected_ci_low": item["checkpoints_inspected_bootstrap95"][0],
                    "checkpoints_inspected_ci_high": item["checkpoints_inspected_bootstrap95"][1],
                    "collisions_ci_low": item["collisions_bootstrap95"][0],
                    "collisions_ci_high": item["collisions_bootstrap95"][1],
                })
    write_csv(results_dir / "sensitivity_summary.csv", sensitivity_rows)
    write_csv(results_dir / "decision_outcomes.csv", decisions)
    (results_dir / "summary.json").write_text(
        json.dumps(jsonable(payload), indent=2) + "\n")
    make_policy_chart(summary, media_dir / "policy-comparison.png")
    make_trajectory_chart(trajectories, media_dir / "trajectories.png")
    make_human_chart(summary, media_dir / "human-interaction.png")
    make_decision_chart(decisions, media_dir / "decision-outcomes.png")
    make_belief_chart(summary, media_dir / "belief-quality.png")
    make_sensitivity_chart(sensitivity_summary,
                           media_dir / "sensitivity.png")
    if not args.no_gif:
        sample_latent = generate_latent("construction", 0,
                                        base_config.mission_minutes)
        sample = simulate_mission(
            "construction", 0, "risk_adaptive", base_config, sample_latent,
            record_frames=True)
        make_exploration_gif(
            media_dir / "unknown-environment-exploration.gif", sample)
    make_dashboard(ROOT / "dashboard_v4.html", summary, media_dir)
    make_v4_pdf(
        ROOT / "Autonomous_Site_Inspection_Deployment_Simulator_v4.pdf",
        summary, design)
    runtime = time.time() - started
    write_design(docs_dir / "v4-design.md", design, runtime)
    write_report(docs_dir / "v4-experiment-report.md", payload, runtime)
    print(f"Simulation v4 complete in {runtime:.1f}s")
    print(f"Headline missions: {len(headline)} "
          f"({design['missions_per_policy']} per policy)")
    for policy in POLICY_ORDER:
        item = summary[policy]
        print(
            f"{POLICIES[policy].label}: coverage "
            f"{100 * item['coverage_final']:.1f}%, inspected "
            f"{item['checkpoints_inspected']:.1f}/18, yield wait "
            f"{item['yield_wait_min']:.1f} min, near misses "
            f"{item['near_misses']:.1f}, collisions "
            f"{item['collisions']:.2f}")


if __name__ == "__main__":
    main()
