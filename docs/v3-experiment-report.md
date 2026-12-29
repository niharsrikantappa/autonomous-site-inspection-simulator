# Simulation v3 Experiment Report

## Question

Can an autonomous inspection deployment reach steady state and pass Day 30,
Day 60, and Day 90 expansion gates over 90 operating days, and which
deployment strategy earns expansion at acceptable cost and operator burden?

## Experiment design

- **Headline experiment:** 3 layouts (warehouse, construction floor,
  industrial facility) x 72 paired 90-day
  deployments per layout x 3 strategies =
  216 deployments per strategy,
  648 deployments in total.
- **Paired latent scenarios:** every strategy replays identical demand
  noise, task pools, incident uniforms, map-drift draws, software-release
  severities, and robot-failure draws for a given layout and replication.
- **Scheduled-task denominators (pooled):** conservative
  1,313,708, accelerated
  1,765,507, adaptive operations
  1,605,229. Denominators
  differ because ramp speed is part of each strategy.
- **Sensitivity:** operator staffing, map drift, release regression
  severity, and demand growth, each at three levels on
  18 paired deployments per
  layout.
- **Runtime:** 193.1 seconds for experiments and generated outputs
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

| Metric | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---:|---:|---:|
| Scheduled tasks / deployment | 6,082 | 8,174 | 7,432 |
| Completed tasks / deployment | 5,970 | 7,853 | 7,360 |
| Completion rate | 98.2% | 96.1% | 99.0% |
| On-time SLA rate | 97.2% | 90.3% | 98.2% |
| Interventions / task | 0.101 | 0.166 | 0.120 |
| Auto-recovery rate | 87.3% | 86.2% | 91.2% |
| Operator min / completed | 1.35 | 2.18 | 1.43 |
| Operator queue wait / intervention | 0.93 min | 3.02 min | 1.26 min |
| Average operators on shift | 1.67 | 1.33 | 1.56 |
| Hands-on operator utilization | 11.2% | 29.7% | 15.6% |
| Collisions / deployment | 0.29 | 0.92 | 0.16 |
| Near misses / deployment | 37.0 | 126.6 | 47.8 |
| Safety stops / deployment | 9.9 | 16.0 | 12.2 |
| Availability | 98.0% | 97.8% | 97.8% |
| 90-day cost / deployment | $109,222 | $94,039 | $118,825 |
| Cost / completed (90 days) | $18.30 | $11.97 | $16.15 |
| Mature cost / completed (Days 61-90) | $10.34 | $9.04 | $10.76 |
| Findings acted on | 56.7% | 50.3% | 63.5% |
| Steady-state share | 39.4% | 0.0% | 40.3% |
| Median steady-state day | 29 | not reached | 34 |

## Expansion gates

Gate windows: Days 17-30, Days 47-60, and mature Days 61-90. Safety is
absolute at every gate: any collision in the deployment to date fails it.
Day 90 thresholds follow the pilot plan: completion at least 98%, SLA at
least 90%, interventions per task at most 0.15, operator minutes per
completed inspection at most 1.5, mature cost per completed inspection at
most $12, and findings acted on at least 50%.

| Gate | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---:|---:|---:|
| Day 30 gate | 94.9% | 18.1% | 94.0% |
| Day 60 gate | 55.6% | 0.0% | 55.6% |
| Day 90 gate | 46.3% | 0.0% | 75.9% |
| All gates jointly | 32.4% | 0.0% | 49.1% |

## Results by layout

Completion / SLA / all-gates pass rate:

| Layout | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---|---|---|
| Warehouse | 98.6% / 97.9% / 61.1% | 97.0% / 93.1% / 0.0% | 99.2% / 98.6% / 81.9% |
| Construction floor | 97.8% / 96.9% / 6.9% | 95.1% / 87.4% / 0.0% | 98.9% / 97.7% / 16.7% |
| Industrial facility | 98.1% / 97.0% / 29.2% | 96.1% / 90.3% / 0.0% | 99.0% / 98.2% / 48.6% |

## Operator-burden Pareto (adaptive operations)

| Cause | Incidents | Interventions | Operator min / deployment | Share |
|---|---:|---:|---:|---:|
| Temporary Blockage | 87,110 | 61,695 | 3,123 | 29.6% |
| Localization Drift | 105,321 | 38,722 | 2,123 | 20.1% |
| Stale Map Unreachable | 31,459 | 29,794 | 1,906 | 18.1% |
| Connectivity Loss | 69,138 | 35,589 | 1,805 | 17.1% |
| Sensor Dropout | 60,582 | 15,677 | 961 | 9.1% |
| Dynamic Obstacle | 167,008 | 7,976 | 464 | 4.4% |
| Software Regression | 2,214 | 1,656 | 101 | 1.0% |
| Robot Failure | 739 | 739 | 62 | 0.6% |

## Sensitivity: all-gates pass rate

| Parameter | Level | Conservative supervised ramp | Accelerated unattended ramp | Adaptive operations |
|---|---|---:|---:|---:|
| Operator Staffing | -1 operator | 29.6% | 0.0% | 40.7% |
| Operator Staffing | base | 29.6% | 0.0% | 40.7% |
| Operator Staffing | +1 operator | 0.0% | 0.0% | 0.0% |
| Map Drift | 0.6x drift | 42.6% | 0.0% | 57.4% |
| Map Drift | base | 29.6% | 0.0% | 40.7% |
| Map Drift | 1.6x drift | 16.7% | 0.0% | 25.9% |
| Regression Severity | 0.5x severity | 35.2% | 0.0% | 44.4% |
| Regression Severity | base | 29.6% | 0.0% | 40.7% |
| Regression Severity | 1.8x severity | 22.2% | 0.0% | 38.9% |
| Demand Growth | 0.9x demand | 33.3% | 0.0% | 25.9% |
| Demand Growth | base | 29.6% | 0.0% | 40.7% |
| Demand Growth | 1.1x demand | 18.5% | 0.0% | 27.8% |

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
