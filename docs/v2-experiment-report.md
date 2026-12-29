# Simulation v2 Experiment Report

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
- **Runtime:** 67.5 seconds for experiments and generated outputs on
  the development machine.

Spatial route distance, narrow-passage exposure, and bottleneck identity
come from A* paths on three occupancy-grid layouts. Queues, battery,
charging, traffic reservations, incidents, recovery, and escalation are a
discrete-event operational model layered on those routes. Incident rates are
explicit assumptions for comparing policies, not measured field prevalence.

## Headline results

| Metric | Baseline FIFO | Adaptive deployment | Paired delta |
|---|---:|---:|---:|
| Completion rate | 97.7% | 98.7% | +0.98 pp |
| Completion Wilson 95% CI | 97.5% to 98.0% | 98.5% to 98.9% | — |
| On-time SLA rate | 81.6% | 92.7% | +11.05 pp |
| SLA Wilson 95% CI | 80.9% to 82.3% | 92.2% to 93.1% | — |
| Throughput per shift | 101.6 | 107.0 | +5.38 |
| Interventions per task | 0.111 | 0.121 | +0.010 |
| Auto-recovery rate | 78.1% | 90.3% | +12.20 pp |
| Operator min per completed | 1.37 | 1.16 | -0.22 |
| Cost per completed inspection | $5.09 | $4.87 | $-0.21 |
| Traffic delay per shift | 7.7 min | 1.8 min | -5.9 min |
| Downtime per shift | 340.9 min | 370.5 min | +29.6 min |
| Collisions | 14 | 0 | -0.130 per shift |
| Near misses | 329 | 171 | -1.463 per shift |

Paired shift-level bootstrap intervals for every delta are stored in
`results/v2/summary.json`. Wilson intervals describe pooled task outcomes;
bootstrap intervals better reflect shift-to-shift clustering.

## Results by layout

| Layout | Baseline completion | Adaptive completion | Baseline SLA | Adaptive SLA | Baseline interventions/task | Adaptive interventions/task |
|---|---:|---:|---:|---:|---:|---:|
| Warehouse | 97.5% | 98.8% | 81.5% | 93.1% | 0.109 | 0.110 |
| Construction floor | 98.2% | 99.0% | 82.1% | 93.0% | 0.115 | 0.128 |
| Industrial facility | 97.5% | 98.4% | 81.3% | 92.0% | 0.110 | 0.125 |

## Fleet-size trade-off

| Robots | Baseline completion | Adaptive completion | Adaptive SLA | Baseline cost/completed | Adaptive cost/completed | Adaptive throughput/shift |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36.7% | 38.8% | 13.2% | $6.14 | $5.36 | 39.7 |
| 2 | 72.9% | 76.6% | 40.3% | $4.87 | $4.45 | 78.2 |
| 3 | 98.0% | 98.9% | 93.3% | $4.95 | $4.78 | 107.2 |
| 4 | 98.4% | 99.3% | 98.8% | $6.31 | $6.11 | 110.8 |

The fleet sweep is the capacity-planning result: it shows where another
robot buys completion and SLA headroom, and where fixed fleet cost and
traffic coordination begin to dominate the marginal gain.

## Failure Pareto: adaptive policy

| Cause | Incidents | Interventions | Operator minutes | Share of operator burden |
|---|---:|---:|---:|---:|
| Temporary Blockage | 626 | 430 | 3,631 | 26.3% |
| Stale Map Unreachable | 263 | 246 | 2,705 | 19.6% |
| Localization Drift | 875 | 281 | 2,565 | 18.6% |
| Connectivity Loss | 507 | 253 | 2,127 | 15.4% |
| Robot Failure | 121 | 121 | 1,452 | 10.5% |
| Sensor Dropout | 411 | 78 | 797 | 5.8% |
| Dynamic Obstacle | 915 | 54 | 521 | 3.8% |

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
