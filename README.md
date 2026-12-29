# Autonomous Site Inspection Deployment Simulator

A Monte Carlo fleet-operations simulation exploring how inspection robots
perform across warehouse, construction, and industrial sites when queues,
priorities, battery limits, traffic conflicts, dynamic obstacles, localization
drift, connectivity loss, and robot failures interact over a full shift.

**Simulation v2 headline:** 3 layouts × 36 paired shifts per layout × 112
scheduled inspection tasks per shift, with a fleet of three robots. That is
**12,096 scheduled tasks per policy** and 24,192 task instances across the
baseline and adaptive policies. Both policies replay identical task releases,
priorities, latent incident draws, starting battery, and robot-condition
scenarios.

![Sample fleet shift](media/v2/sample-fleet-shift.gif)

## Headline results

| Metric | Baseline FIFO | Adaptive deployment | Paired delta |
|---|---:|---:|---:|
| Completion rate | 97.7% | **98.7%** | +0.98 pp |
| On-time SLA rate | 81.6% | **92.7%** | +11.05 pp |
| Throughput per shift | 101.6 | **107.0** | +5.38 tasks |
| Interventions per task | **0.111** | 0.121 | +0.010 |
| Auto-recovery rate | 78.1% | **90.3%** | +12.20 pp |
| Operator minutes per completed inspection | 1.37 | **1.16** | −0.22 min |
| Cost per completed inspection | $5.09 | **$4.87** | −$0.21 |
| Traffic delay per shift | 7.7 min | **1.8 min** | −5.9 min |
| Downtime per shift | **340.9 min** | 370.5 min | +29.6 min |
| Collisions across 108 shifts | 14 | **0** | −0.130 per shift |
| Near misses across 108 shifts | 329 | **171** | −1.463 per shift |

The adaptive policy is not a free win. It escalates sooner, charges earlier,
and drives slightly more slowly for safety. That produces more counted
interventions and more downtime, while substantially improving SLA
performance, recovery, operator burden per completed inspection, traffic
delay, and cost under the stated assumptions.

Completion Wilson 95% intervals are 97.5% to 98.0% for baseline and 98.5% to
98.9% for adaptive. SLA Wilson intervals are 80.9% to 82.3% and 92.2% to
93.1%. Paired shift-level bootstrap intervals for all deltas are in
[`results/v2/summary.json`](results/v2/summary.json).

![Policy comparison](media/v2/policy-comparison.png)

## What v2 models

- **Three spatial layouts:** warehouse, construction floor, and industrial
  facility, each with 18 checkpoints, four charging docks, narrow passages,
  and site-specific risk multipliers.
- **Fleet operations:** 1 to 4 robots, task queues, priority inspections,
  SLA deadlines, assignment policies, traffic reservations at bottlenecks,
  battery drain, dock capacity, opportunistic charging, degraded robots, and
  hard robot failures.
- **Dynamic conditions:** moving obstacles, temporary blockages, localization
  drift, sensor dropout, connectivity loss, stale-map unreachable checkpoints,
  collisions, and near misses.
- **Policy comparison:** baseline FIFO and nearest-robot assignment versus
  priority/SLA-aware assignment, risk-aware routing choices, battery reserves,
  traffic staggering, rerouting, and priority-specific escalation.
- **Sensitivity analysis:** fleet size, escalation wait, dynamic-obstacle
  density, and localization quality.
- **Deployment economics:** throughput, interventions per task and operating
  hour, operator minutes, downtime, and cost per completed inspection with
  explicit labor and platform-cost assumptions.

![Site layouts](media/v2/layouts.png)

## Fleet-size finding

| Robots | Adaptive completion | Adaptive SLA | Adaptive cost/completed | Adaptive throughput/shift |
|---:|---:|---:|---:|---:|
| 1 | 38.8% | 13.2% | $5.36 | 39.7 |
| 2 | 76.6% | 40.3% | $4.45 | 78.2 |
| 3 | 98.9% | 93.3% | $4.78 | 107.2 |
| 4 | 99.3% | 98.8% | $6.11 | 110.8 |

Three robots are the capacity knee in this workload. The fourth robot buys
SLA headroom, but at a materially higher cost per completed inspection.
Two robots look cheaper per completion only because a large share of demand
is never completed on time.

![Fleet sensitivity](media/v2/fleet-sensitivity.png)

## Failure Pareto

Temporary blockages, stale-map unreachable checkpoints, and localization
drift dominate operator burden under the adaptive policy. Dynamic obstacles
are frequent but usually recover without operator help. That distinction is
the deployment lesson: incident count alone is a poor expansion gate;
operator minutes and mission damage identify what to fix first.

![Failure Pareto](media/v2/failure-pareto.png)

## Scope

This is a deployment and operations simulation, not a production autonomy
stack. Spatial routes come from shortest paths on occupancy grids. Queues,
battery, traffic reservations, incidents, recovery, and escalation are a
discrete-event operational model layered on those routes.

Incident probabilities, recovery rates, service times, and costs are explicit
planning assumptions for comparing policies. They are not field measurements
or estimates of real-world prevalence. The model does not simulate LiDAR,
SLAM, perception, vehicle dynamics, or human behavior.

## Portfolio sequence

1. **Autonomous Site Inspection Deployment Simulator:** how autonomy missions
   fail, recover, and scale across a fleet.
2. [90-Day Autonomous Inspection Pilot Plan](https://github.com/niharsrikantappa/autonomous-inspection-pilot-plan):
   how to deploy with a customer.
3. [Autonomy Telemetry and Incident Triage Analyzer](https://github.com/niharsrikantappa/autonomy-telemetry-incident-triage):
   how to diagnose operations and decide what to fix first.

## Run Simulation v2

```bash
python3 src/run_v2.py
python3 -m unittest discover -s tests -v
```

The full experiment and generated outputs take about one minute on the
development machine. For a fast smoke run:

```bash
python3 src/run_v2.py --quick --no-gif
```

Requirements: Python 3.10+, matplotlib, NumPy, and Pillow for charts and the
animated sample shift. The simulation engine itself uses the standard library.

## v2 outputs

- [`docs/v2-design.md`](docs/v2-design.md) — architecture, assumptions,
  policy definitions, cost model, and limitations
- [`docs/v2-experiment-report.md`](docs/v2-experiment-report.md) — full
  findings, layout results, fleet trade-offs, Pareto, and recommendations
- [`dashboard_v2.html`](dashboard_v2.html) — visual dashboard
- [`results/v2/summary.json`](results/v2/summary.json) — headline, fleet,
  sensitivity, paired-delta, and Pareto results with confidence intervals
- [`results/v2/headline_shifts.csv`](results/v2/headline_shifts.csv) —
  shift-level metrics and seeds
- [`results/v2/headline_tasks.csv`](results/v2/headline_tasks.csv) —
  task-level outcomes for both policies
- [`results/v2/experiment_summary.csv`](results/v2/experiment_summary.csv) —
  headline, fleet, and sensitivity summaries
- [`results/v2/failure_pareto.csv`](results/v2/failure_pareto.csv) —
  incidents, interventions, and operator burden by cause
- `media/v2/` — layout maps, policy/fleet/sensitivity/Pareto charts, and the
  animated sample fleet shift

## Repository layout

- `src/fleet_sim/layouts.py` — occupancy-grid layouts, bottlenecks, A*,
  cached shortest-path routes, layout validation
- `src/fleet_sim/engine.py` — paired scenario generation and discrete-event
  fleet operations
- `src/fleet_sim/analysis.py` — experiments, Wilson intervals, paired
  bootstrap deltas, failure Pareto
- `src/fleet_sim/visuals.py` — charts, dashboard, animated sample shift
- `src/run_v2.py` — experiment CLI and generated-output pipeline
- `tests/test_fleet_sim.py` — layout, route, assignment, battery, escalation,
  reproducibility, denominator, and statistics tests

## v1 controlled acceptance-test baseline

Simulation v1 remains in the repository as the controlled baseline: one
robot, five checkpoints in a 16 m × 11 m indoor site, and 20 missions across
normal, blocked-corridor, moving-obstacle, poor-localization, and
unreachable-checkpoint scenarios.

v1 measured results:

- Mission success **75%**
- Checkpoint completion **92%**
- Interventions **0.4 per mission**
- Collisions **0**
- Normal, moving-obstacle, and poor-localization scenarios: **4/4 success**
- Blocked corridor: **3/4**, with the never-clears seed escalating correctly
- Unreachable checkpoint: **4/5 checkpoints** and one intervention per run
- Obstacle-inflation sweep: no margin caused collisions under localization
  error, the middle setting was safe, and excessive margin made doorways
  impassable

The v1 Python grid simulator models A* planning, sensed-obstacle replanning,
localization error and relocalize recovery, moving-obstacle yielding, stuck
detection, retry/escalation rules, and mission metrics. The companion ROS 2
package contains a Nav2 `NavigateToPose` mission runner with retry/escalation
logging, launch file, and checkpoint configuration. See
[`docs/ros2-setup.md`](docs/ros2-setup.md) for setup and run status.

Run v1 with:

```bash
python3 src/site_sim.py
python3 src/run_matrix.py
python3 src/make_dashboard.py
```

## Limitations

Simulation success is not field readiness. The value of the project is the
deployment method: explicit acceptance criteria, failure injection, paired
policy comparison, intervention measurement, fleet-capacity analysis, and
honest escalation trade-offs. A real pilot should replace the assumed demand,
incident, recovery, labor, and platform-cost inputs with site-specific data
before using the model for an expansion decision.
