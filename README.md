# Autonomous Site Inspection Deployment Simulator

A Monte Carlo deployment simulation exploring whether an autonomous
inspection deployment can reach steady state and pass Day 30, Day 60, and
Day 90 expansion gates across warehouse, construction, and industrial
sites. Demand ramp and weekly seasonality, map drift and refresh, software
releases with regressions and rollback, a finite remote-operator queue,
maintenance and repair, learning, and supervised versus limited-unattended
phases interact over 90 operating days.

**Simulation v3 headline:** 3 layouts x 72 paired 90-day deployments per
layout x 3 deployment strategies = **216 deployments per strategy**.
Conservative supervised ramp, accelerated unattended ramp, and adaptive
operations replay identical demand noise, task pools, incident draws,
map-drift draws, release severities, and robot-failure draws. Scheduled-task
denominators differ because ramp speed is part of each strategy:
1,313,708 conservative, 1,765,507 accelerated, and 1,605,229 adaptive
operations scheduled tasks pooled across deployments.

![90-day deployment](media/v3/deployment-90-day.gif)

## v3 headline results

| Metric (90 days unless stated) | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---:|---:|---:|
| Completed tasks / deployment | 5,970 | **7,853** | 7,360 |
| Completion rate | 98.2% | 96.1% | **99.0%** |
| On-time SLA rate | 97.2% | 90.3% | **98.2%** |
| Interventions / task | **0.101** | 0.166 | 0.120 |
| Operator min / completed | **1.35** | 2.18 | 1.43 |
| Operator queue wait / intervention | **0.93 min** | 3.02 min | 1.26 min |
| Collisions / deployment | 0.29 | 0.92 | **0.16** |
| Cost / completed | $18.30 | **$11.97** | $16.15 |
| Mature cost / completed (Days 61-90) | $10.34 | **$9.04** | $10.76 |
| Day 30 gate pass rate | **94.9%** | 18.1% | 94.0% |
| Day 60 gate pass rate | 55.6% | 0.0% | 55.6% |
| Day 90 gate pass rate | 46.3% | 0.0% | **75.9%** |
| All gates jointly | 32.4% | 0.0% | **49.1%** |
| Steady-state share (median day) | 39.4% (Day 29) | 0.0% | **40.3% (Day 34)** |

Ramp speed buys throughput; operating discipline buys expansion. The
accelerated ramp completes the most inspections at the lowest unit cost,
but early unattended operation, thin late staffing, and full-fleet software
releases leave operator queues, safety events, and gate failures high.
Adaptive operations pays for a spare robot, ten-day map refresh cadence,
preventive maintenance, canary releases with fast rollback, and release
staffing. Its unit cost is higher, and its expansion evidence is strongest.
The conservative ramp protects quality with supervision through Day 60, but
slower demand growth spreads fixed staffing and platform cost over fewer
completed inspections.

Safety is an absolute gate at Day 30, Day 60, and Day 90: any collision in
the deployment to date fails it. Day 90 thresholds follow the pilot plan:
completion at least 98%, SLA at least 90%, interventions per task at most
0.15, operator minutes per completed inspection at most 1.5, mature cost
per completed inspection at most $12, and findings acted on at least 50%.

![Strategy comparison](media/v3/strategy-comparison.png)

![90-day trajectories](media/v3/trajectories.png)

![Gate pass rates](media/v3/gate-pass-rates.png)

## What v3 models

- **Demand ramp and seasonality:** mature demand of 112 scheduled
  inspections per day, strategy-specific ramp anchors, weekly seasonality
  for seven-day operation, and paired day-to-day noise.
- **Map drift and refresh:** staleness accumulates daily at a
  layout-specific rate; stale-map and localization burden scale with it.
  Scheduled refreshes reset staleness at a cost and downtime.
- **Software releases:** releases on Days 21, 45, and 69 carry paired
  latent severities. Adoption delay, exposed fleet fraction, and rollback
  speed differ by strategy; regressions add incidents and degrade recovery
  until mitigated.
- **Finite operator queue:** interventions request remote-operator help
  from a finite FIFO server pool. Queue wait delays tasks and is reported
  separately from hands-on operator minutes, with staffing FTE and
  utilization alongside.
- **Maintenance and spare posture:** preventive maintenance cadence,
  unplanned failures that rise with time since maintenance, multi-day
  repair, and a paid spare robot under adaptive operations.
- **Learning:** bounded, diminishing-returns improvement in incident
  rates, recovery, and findings acted on as routes and procedures mature.
- **Operating phases and safety stops:** supervised versus
  limited-unattended envelopes, safety speed, collisions, near misses, and
  safety-stop downtime. Safety is a hard gate, not a throughput trade.
- **Sensitivity:** operator staffing, map drift, regression severity, and
  demand growth, each at three levels on paired scenarios. Adding an
  operator collapses queue wait but breaks the mature cost gate; map drift
  and demand growth move gate pass rates materially.

![Operator queue](media/v3/operator-queue.png)

![Sensitivity](media/v3/sensitivity.png)

## Scope

This is a deployment and operations simulation, not a production autonomy
stack. Route distance, narrow-passage exposure, and checkpoint risk come
from A* paths on occupancy grids. Demand, incidents, map drift, releases,
operator queues, maintenance, learning, staffing, and costs are explicit
planning assumptions for comparing deployment strategies. They are not
field measurements, estimates of real-world prevalence, or customer ROI.
The model does not simulate LiDAR, SLAM, perception, vehicle dynamics, or
human behavior.

## Portfolio sequence

1. **Autonomous Site Inspection Deployment Simulator:** how autonomy
   missions fail, recover, scale across a fleet, and earn expansion over
   90 days.
2. [90-Day Autonomous Inspection Pilot Plan](https://github.com/niharsrikantappa/autonomous-inspection-pilot-plan):
   how to deploy with a customer.
3. [Autonomy Telemetry and Incident Triage Analyzer](https://github.com/niharsrikantappa/autonomy-telemetry-incident-triage):
   how to diagnose operations and decide what to fix first.

## Run Simulation v3

```bash
python3 src/run_v3.py
python3 -m unittest discover -s tests -v
```

The full headline and sensitivity experiments with generated outputs take
about three minutes on the development machine. For a fast smoke run:

```bash
python3 src/run_v3.py --quick --no-gif
```

Requirements: Python 3.10+, matplotlib, NumPy, and Pillow for charts, the
animated deployment, and the PDF.

## v3 outputs

- [`docs/v3-design.md`](docs/v3-design.md) — architecture, assumptions,
  strategy definitions, gates, cost model, and limitations
- [`docs/v3-experiment-report.md`](docs/v3-experiment-report.md) — full
  findings by strategy and layout, gate results, Pareto, sensitivity,
  recommendations, and limitations
- [`dashboard_v3.html`](dashboard_v3.html) — visual dashboard
- [`Autonomous_Site_Inspection_Deployment_Simulator_v3.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v3.pdf)
  — one-page v3 summary
- [`results/v3/summary.json`](results/v3/summary.json) — design, headline
  and by-layout summaries with bootstrap intervals, paired deltas,
  sensitivity summaries, Pareto, and weekly trajectories
- [`results/v3/deployments.csv`](results/v3/deployments.csv) — one row per
  deployment with gate outcomes and denominators
- [`results/v3/weekly_trajectories.csv`](results/v3/weekly_trajectories.csv),
  [`results/v3/gate_summary.csv`](results/v3/gate_summary.csv),
  [`results/v3/sensitivity_summary.csv`](results/v3/sensitivity_summary.csv),
  [`results/v3/failure_pareto.csv`](results/v3/failure_pareto.csv)
- `media/v3/` — strategy comparison, trajectories, gate pass rates,
  operator queue, failure Pareto, sensitivity, and the animated 90-day
  deployment

## Repository layout

- `src/fleet_sim/layouts.py` — occupancy-grid layouts, bottlenecks, A*,
  cached shortest-path routes, layout validation
- `src/fleet_sim/engine.py` — v2 paired shift scenarios and discrete-event
  fleet operations
- `src/fleet_sim/analysis.py` — v2 experiments and statistics
- `src/fleet_sim/visuals.py` — v2 charts, dashboard, animated sample shift
- `src/fleet_sim/deployment.py` — v3 90-day deployment model, strategies,
  gates, experiments, and statistics
- `src/fleet_sim/deployment_visuals.py` — v3 charts, animated deployment,
  dashboard, and one-page PDF
- `src/run_v2.py`, `src/run_v3.py` — deterministic experiment pipelines
- `tests/test_fleet_sim.py`, `tests/test_deployment_v3.py` — layout,
  engine, deployment, queue, gate, pairing, and statistics tests

## Simulation v2: fleet operations over a shift

**Simulation v2 headline:** 3 layouts x 36 paired shifts per layout x 112
scheduled inspection tasks per shift, with a fleet of three robots. That is
**12,096 scheduled tasks per policy** and 24,192 task instances across the
baseline and adaptive policies. Both policies replay identical task
releases, priorities, latent incident draws, starting battery, and
robot-condition scenarios.

![Sample fleet shift](media/v2/sample-fleet-shift.gif)

### v2 headline results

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

### What v2 models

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

### Fleet-size finding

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

### v2 failure Pareto

Temporary blockages, stale-map unreachable checkpoints, and localization
drift dominate operator burden under the adaptive policy. Dynamic obstacles
are frequent but usually recover without operator help. That distinction is
the deployment lesson: incident count alone is a poor expansion gate;
operator minutes and mission damage identify what to fix first.

![Failure Pareto](media/v2/failure-pareto.png)

### v2 scope

This is a deployment and operations simulation, not a production autonomy
stack. Spatial routes come from shortest paths on occupancy grids. Queues,
battery, traffic reservations, incidents, recovery, and escalation are a
discrete-event operational model layered on those routes.

Incident probabilities, recovery rates, service times, and costs are explicit
planning assumptions for comparing policies. They are not field measurements
or estimates of real-world prevalence. The model does not simulate LiDAR,
SLAM, perception, vehicle dynamics, or human behavior.

### Run Simulation v2

```bash
python3 src/run_v2.py
python3 src/run_v2.py --quick --no-gif
```

v2 outputs: [`docs/v2-design.md`](docs/v2-design.md),
[`docs/v2-experiment-report.md`](docs/v2-experiment-report.md),
[`dashboard_v2.html`](dashboard_v2.html),
[`results/v2/summary.json`](results/v2/summary.json),
[`results/v2/headline_shifts.csv`](results/v2/headline_shifts.csv),
[`results/v2/headline_tasks.csv`](results/v2/headline_tasks.csv),
[`results/v2/experiment_summary.csv`](results/v2/experiment_summary.csv),
[`results/v2/failure_pareto.csv`](results/v2/failure_pareto.csv), and
`media/v2/` charts and the animated sample fleet shift. The v2 one-page
summary is
[`Autonomous_Site_Inspection_Deployment_Simulator.pdf`](Autonomous_Site_Inspection_Deployment_Simulator.pdf).

## Simulation v1: controlled acceptance-test baseline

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
strategy comparison, intervention and operator-queue measurement,
fleet-capacity analysis, stage gates, and honest cost trade-offs. A real
pilot should replace the assumed demand, incident, map-drift, release,
staffing, labor, and platform-cost inputs with site-specific data before
using the model for an expansion decision.
