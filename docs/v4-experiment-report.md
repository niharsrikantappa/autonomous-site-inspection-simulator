# Simulation v4 Experiment Report

## Question

How safely and efficiently can a robot dropped into an unknown, changing,
human-populated site build belief, discover inspection work, adapt, and
transition from exploration to productive operation without a prior site
map, GPS, predefined route, cloud connection, or checkpoint locations?

## Experiment design

- **Headline:** 3 layouts x 15 paired
  90-minute missions per layout x 3 policies =
  45 missions per policy,
  135 missions in total.
- **Paired latent scenarios:** identical site-change timing/cells, human
  routes/schedules, localization increments, checkpoint priorities, and
  cell/time sensor-noise draws across policies.
- **Sensitivity:** sensor radius, localization drift, human count, and
  dynamic-change size. Every level uses
  6 paired replications per
  layout; base is the matching headline subset, not the full headline
  sample. Paired level-minus-base deltas are in `summary.json`.
- **Runtime:** 1457.3 seconds for experiments and generated outputs
  on the development machine.
- **Uncertainty:** mission-level bootstrap intervals and Wilson intervals
  are in `results/v4/summary.json`, with paired policy deltas.

## Headline results

| Metric | Nearest frontier + wait-first | Maximum information + reroute-first | Risk-aware adaptive |
|---|---:|---:|---:|
| Reachable coverage | 95.0% | 94.5% | 95.8% |
| Checkpoints discovered | 17.5 / 18 | 17.7 / 18 | 17.7 / 18 |
| Checkpoints inspected | 17.2 / 18 | 17.4 / 18 | 17.5 / 18 |
| Time to first inspection | 2.5 min | 2.5 min | 2.4 min |
| Time to 80% coverage | 52.5 min | 45.6 min | 54.7 min |
| Time to 90% coverage | 62.3 min | 59.5 min | 61.8 min |
| Distance travelled | 408 m | 672 m | 467 m |
| Revisit distance share | 19.8% | 35.8% | 24.4% |
| Exploration travel | 11.1 min | 15.2 min | 12.5 min |
| Inspection dwell | 40.1 min | 40.6 min | 40.9 min |
| Human yield wait | 17.8 min | 10.6 min | 14.9 min |
| Near misses / mission | 0.4 | 1.6 | 0.7 |
| Collisions / mission | 0.00 | 0.00 | 0.00 |
| Collision-free missions | 100.0% | 100.0% | 100.0% |
| Safety-gate pass rate | 100.0% | 100.0% | 100.0% |
| Deployment-ending failures | 0.00 | 0.00 | 0.00 |
| Checkpoint deferrals | 1.3 | 0.7 | 1.1 |
| Abandoned discovered checkpoints | 0.3 | 0.2 | 0.2 |
| Belief-map accuracy | 97.7% | 97.5% | 97.4% |
| False-free belief rate | 1.4% | 1.6% | 1.7% |
| False-blocked belief rate | 7.1% | 7.7% | 7.4% |
| Localization error p95 | 0.44 m | 0.42 m | 0.43 m |
| Stale-belief events | 2.0 | 2.7 | 2.3 |
| Safety stops | 3.5 | 10.6 | 3.5 |
| Interventions | 2.3 | 2.3 | 2.4 |
| Escalations | 2.33 | 2.33 | 2.44 |
| Inspection pauses | 17.3 | 13.3 | 17.2 |
| Elapsed mission time | 75.2 min | 73.0 min | 73.9 min |

Risk-aware adaptive exploration reaches 95.8%
reachable coverage and inspects 17.5 of 18
checkpoints per mission, with 14.9 minutes of human
yield wait, 0.7 near misses, and
0.00 collisions per mission.

Maximum-information reroute-first reaches 94.5%
coverage and inspects 17.4 checkpoints,
while travelling 672 m and waiting
10.6 minutes for people. Its tradeoff is travel,
tighter human proximity, and delayed inspection while coverage is built.

Nearest-frontier wait-first reaches 95.0%
coverage and inspects 17.2 checkpoints,
with 17.8 minutes of yield wait. Waiting did
not guarantee safety in this model: a stationary robot can remain in a
worker's path. Pulling aside, rerouting, deferring, and revisiting are
what convert patience into progress.

Safety is a hard gate, not a productivity trade. Any policy with a
collision in this sample fails the gate for those missions and stops for
review, regardless of coverage or inspections. A zero-collision sample
passes this simulation gate; it is not proof of field safety.

## Results by layout

Cells show coverage / checkpoints inspected / human yield wait.

| Layout | Nearest frontier + wait-first | Maximum information + reroute-first | Risk-aware adaptive |
|---|---:|---:|---:|
| Warehouse | 95.7% / 17.3 / 17.8 min | 95.2% / 17.8 / 11.4 min | 92.7% / 17.0 / 19.9 min |
| Construction floor | 93.9% / 17.3 / 14.8 min | 96.6% / 18.0 / 5.0 min | 97.0% / 17.9 / 10.6 min |
| Industrial facility | 95.5% / 16.9 / 20.8 min | 91.8% / 16.5 / 15.4 min | 97.8% / 17.7 / 14.1 min |

## Sensitivity

Cells show checkpoints inspected / reachable coverage.

| Parameter | Level | Nearest frontier + wait-first | Maximum information + reroute-first | Risk-aware adaptive |
|---|---|---:|---:|---:|
| Sensor Radius M | 3.0 | 15.4 / 85.5% | 15.7 / 84.7% | 16.5 / 90.9% |
| Sensor Radius M | 4.0 | 17.2 / 96.1% | 17.9 / 95.7% | 17.1 / 94.4% |
| Sensor Radius M | 5.0 | 16.9 / 94.4% | 16.8 / 96.3% | 17.4 / 95.3% |
| Localization Drift | 0.5 | 16.6 / 93.6% | 17.9 / 95.7% | 17.7 / 96.1% |
| Localization Drift | 1.0 | 17.2 / 96.1% | 17.9 / 95.7% | 17.1 / 94.4% |
| Localization Drift | 1.8 | 16.8 / 93.1% | 15.4 / 86.8% | 16.9 / 93.2% |
| Human Count | 2 | 18.0 / 97.3% | 18.0 / 95.6% | 17.9 / 97.0% |
| Human Count | 4 | 17.2 / 96.1% | 17.9 / 95.7% | 17.1 / 94.4% |
| Human Count | 7 | 15.4 / 87.9% | 17.8 / 95.5% | 15.8 / 89.7% |
| Change Cells | 0 | 17.5 / 96.8% | 18.0 / 96.1% | 17.8 / 96.9% |
| Change Cells | 3 | 17.2 / 96.1% | 17.9 / 95.7% | 17.1 / 94.4% |
| Change Cells | 6 | 17.1 / 94.9% | 17.7 / 95.3% | 17.2 / 95.4% |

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
