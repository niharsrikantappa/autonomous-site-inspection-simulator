# Simulation v3 Design, Assumptions, and Limitations

## Purpose

Simulation v1 is a controlled acceptance-test baseline: one robot, one
mapped site, five checkpoints, and five named failure scenarios. Simulation
v2 asks what happens when several robots complete a full shift of inspection
work. Simulation v3 asks the deployment question that follows:

**Can an autonomous inspection deployment reach steady state and pass
Day 30, Day 60, and Day 90 expansion gates over 90 operating days, and
which deployment strategy earns expansion at acceptable cost and operator
burden?**

## Architecture

```text
Three occupancy-grid layouts (reused from v2)
  warehouse | construction floor | industrial facility
                |
                v
A* route matrix per layout
  distance | narrow-passage exposure | checkpoint risk
                |
                v
Paired latent 90-day scenarios
  demand noise | task pool | incident uniforms | map drift
  release severities | robot-failure draws
                |
                v
Day-level deployment model (90 operating days)
  demand ramp + weekly seasonality | map staleness + refresh
  software releases + regression + rollback | learning
  finite operator queue | maintenance + repair + spare posture
  supervised vs limited-unattended phases | safety stops
                |
                v
Strategy, gate, and sensitivity experiments
  deployment-level bootstrap | Wilson gate intervals | paired deltas
```

The spatial and stochastic layers remain distinct. Route distance,
narrow-passage exposure, and checkpoint risk are sampled from the actual
route matrix of each layout. Incident probabilities, recovery rates,
staffing, and costs are explicit planning assumptions for comparing
deployment strategies under shared conditions. They are not field
measurements or estimates of real-world prevalence.

## Experiment design

- **Headline:** 3 layouts x 72 paired 90-day deployments per layout x
  3 strategies = 216 deployments per strategy, 648 deployments in total.
- **Paired latent scenarios:** for a given layout and replication, every
  strategy replays identical demand noise, task pools, incident uniforms,
  map-drift draws, software-release severities, and robot-failure draws.
  Scheduled-task denominators differ because ramp speed is part of each
  strategy; denominators are reported pooled and per deployment.
- **Sensitivity:** operator staffing (-1 / base / +1 operator), map drift
  (0.6x / base / 1.6x), release regression severity (0.5x / base / 1.8x),
  and demand growth (0.9x / base / 1.1x), each on 18 paired deployments
  per layout (54 per strategy per level).
- **Uncertainty:** bootstrap intervals resample whole 90-day deployments,
  preserving day and task clustering. Gate pass rates carry Wilson 95%
  intervals. Strategy deltas are paired by layout and replication.

## Demand model

Mature demand is 112 scheduled inspections per operating day, matching the
v2 shift workload for a three-robot fleet. Daily scheduled demand is:

```text
mature demand x strategy ramp fraction x weekly seasonality x paired noise
```

Weekly seasonality reflects seven-day operation with a weekend dip
(Monday 1.06 down to Sunday 0.68). Day-to-day noise is lognormal with
sigma 0.07 and is paired across strategies. Task releases are spread over
the first seven hours with paired burstiness; about 22% are priority
inspections with a 60-minute SLA, routine inspections carry 120 minutes.

## Deployment strategies

| Dimension | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---|---|---|
| Ramp (fraction of mature demand) | 32% Day 1, 55% Day 30, 78% Day 60, 92% Day 90 | 55% Day 1, 85% Day 30, 100% Day 60 | 45% Day 1, 72% Day 30, 92% Day 60, 100% Day 75 |
| Supervised until | Day 60 | Day 30 | Day 45 |
| Operators on shift | 2, then 1 after Day 60 | 2 launch, then 1 after Day 30 | 2, then 1 after Day 45, +1 surge during release regressions |
| Map refresh | Every 21 days | Every 21 days | Every 10 days |
| Preventive maintenance | Every 30 days | Every 45 days | Every 21 days, staggered |
| Spare robot | No | No | Yes (paid platform cost daily) |
| Software releases (Days 21/45/69) | Adopt after 7 days, 70% exposure, rollback in 3 days | Adopt immediately, full exposure, rollback in 5 days | Adopt after 2 days, 35% canary exposure, rollback in 2 days |
| Escalation wait | 8.0 min routine / 6.0 priority | 6.0 / 5.0 | 6.5 / 3.5 |
| Safety speed factor | 0.92 | 1.00 | 0.94 |
| Learning strength / tau | 24% / 40 days | 18% / 55 days | 26% / 38 days |

Trade-offs are deliberate. Adaptive operations pays for the spare robot,
frequent map refreshes, preventive maintenance, and release staffing, so
its unit cost is not the lowest. The accelerated ramp completes the most
inspections at the lowest mature unit cost, but carries gate, safety, and
operator-queue risk. The conservative ramp protects quality with
supervision, but slower demand growth spreads fixed staffing and platform
cost over fewer completed inspections.

## Day-level mechanisms

- **Map drift and refresh.** Staleness accumulates daily at a
  layout-specific rate (construction fastest, warehouse slowest) with
  paired noise. Stale-map and localization incident probabilities scale
  with staleness. A scheduled refresh resets staleness to a
  strategy-specific residual, costs $450, and takes 30 robot-minutes.
- **Software releases.** Releases land on Days 21, 45, and 69 with paired
  latent severities. While a regression is active it adds a
  software-regression incident cause and degrades localization, sensor,
  and connectivity recovery. Strategies differ in adoption delay, exposed
  fleet fraction, and days until rollback or mitigation removes it.
- **Finite operator queue.** Interventions request remote-operator help
  during the task. Operators are a finite FIFO server pool; queue wait is
  added to task duration (affecting SLA) and reported separately from
  hands-on operator minutes. Staffing FTE and hands-on utilization are
  reported alongside wait.
- **Maintenance and repair.** Preventive maintenance takes one robot out
  for part of a day on a strategy cadence and resets the health clock.
  Unplanned failure probability rises with days since maintenance; repair
  takes one to three days. Adaptive operations swaps in a spare robot
  after checks; other strategies run short-handed.
- **Learning.** Incident rates fall with a bounded, diminishing-returns
  learning curve as routes, site procedures, and escalation improve.
  Recovery probability and findings acted on improve with the same curve.
- **Supervised versus limited-unattended phases.** Supervision reduces
  dynamic-obstacle exposure and contact risk and carries a daily premium.
  After the supervised phase, operation is limited-unattended inside the
  modeled envelope with remote operators on shift.
- **Safety stops.** Collisions and severe near misses stop operations for
  review (45 robot-minutes each). Safety is a hard gate, never traded
  against throughput.

## Incident model

Seven causes are modeled per task: dynamic obstacle, temporary blockage,
localization drift, sensor dropout, connectivity loss, stale-map
unreachable, and software regression, plus day-level robot failure.
Occurrence probability depends on route distance, narrow-passage exposure,
checkpoint risk, layout risk multipliers, map staleness, regression level,
supervision, and learning. Delay, recovery, escalation, and operator
minutes follow the v2 incident-resolution structure, adapted to strategy
escalation clocks. Collisions and near misses are conditional outcomes of
serious dynamic, localization, or sensor incidents, scaled by supervision
and safety speed; they are modeled risk events, not contact physics.

Within-day dispatch assigns released tasks to available robots with
priority-aware ordering, adds incident delay and operator queue wait to
task duration, and counts completion and SLA against task deadlines.
Charging is amortized into task cycle time; charging downtime is reported
as its own cause. Traffic reservations from v2 are represented through
narrow-passage exposure rather than continuous multi-agent motion.

## Gates and steady state

Gate windows are Days 17-30, Days 47-60, and mature Days 61-90, aligned
with the
[90-day pilot plan](https://github.com/niharsrikantappa/autonomous-inspection-pilot-plan)
stage gates. Safety is absolute at every gate: any collision in the
deployment to date fails it.

| Gate | Thresholds |
|---|---|
| Day 30 | Completion >= 95%, SLA >= 85%, interventions/task <= 0.16, auto-recovery >= 80%, zero collisions |
| Day 60 | Completion >= 97%, SLA >= 90%, interventions/task <= 0.14, operator min/completed <= 1.5, availability >= 95%, zero collisions |
| Day 90 | Completion >= 98%, SLA >= 90%, interventions/task <= 0.15, operator min/completed <= 1.5, mature cost/completed <= $12, findings acted on >= 50%, zero collisions |

Day 90 thresholds follow the pilot plan base case. Early gates are set so
a deployment must show repeatability before earning a wider operating
envelope, not merely survive the ramp.

**Steady state** is the first day a 14-day window reaches completion
>= 98.5%, SLA >= 94%, interventions/task <= 0.12, and operator
minutes/completed <= 1.25, with the following 14 days (or the remainder)
also satisfying the criteria. Share reaching steady state and median day
are reported; deployments that never reach it are counted, not dropped.

## Cost model

Daily cost includes robot platform allocation ($145 per robot-day,
including the spare when a strategy carries one), operator staffing at
$48 per loaded hour for every operator on shift (coverage cost, not only
hands-on minutes), a $120 supervision premium on supervised days, map
refreshes ($450), preventive maintenance ($180), repair parts ($350 per
unplanned failure), and release management ($600 per adopted release).
Cost per completed inspection is reported over 90 days and for the mature
Days 61-90 run rate. The model excludes site integration, customer labor,
insurance, financing beyond the platform allocation, and program
management overhead. Absolute dollars are a planning comparison, not a
customer quote or ROI forecast.

## Outputs

- `results/v3/summary.json` — design, strategies, gates, headline and
  by-layout summaries with bootstrap intervals, paired deltas, sensitivity
  summaries, failure Pareto, weekly trajectories
- `results/v3/deployments.csv` — one row per deployment with gate outcomes
- `results/v3/weekly_trajectories.csv` — weekly means by strategy
- `results/v3/gate_summary.csv`, `results/v3/sensitivity_summary.csv`,
  `results/v3/failure_pareto.csv`
- `media/v3/` — strategy comparison, trajectories, gate pass rates,
  operator queue, failure Pareto, sensitivity, animated 90-day deployment
- `dashboard_v3.html` — standalone dashboard
- `Autonomous_Site_Inspection_Deployment_Simulator_v3.pdf` — one-page
  summary (the v2 PDF is preserved)

## How to run

```bash
python3 src/run_v3.py
python3 -m unittest discover -s tests -v
```

For a fast smoke run:

```bash
python3 src/run_v3.py --quick --no-gif
```

Requirements: Python 3.10+, matplotlib, NumPy, and Pillow for charts, the
animated deployment, and the PDF.

## Limitations

- Incident probabilities, recovery rates, demand, staffing, and costs are
  documented planning assumptions, not field measurements.
- No LiDAR ray-casting, SLAM, perception, vehicle dynamics, or human
  behavior model. Contact risk is a modeled event rate, not physics.
- Within-day dispatch is deployment-level: charging is amortized, traffic
  is narrow-passage exposure, and operator requests are ordered by task
  dispatch rather than a full remote-operations event stream.
- Findings acted on is a simple adoption model tied to review cadence and
  learning, not customer behavior data.
- Map drift is a scalar staleness state, not a map representation;
  software regression is an intensity level, not a code change.
- A favorable simulation result is evidence for a pilot design and gate
  structure, not proof of production readiness or a specific site's
  expansion outcome.
