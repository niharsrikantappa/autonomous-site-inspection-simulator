# Autonomous Site Inspection Deployment Simulator

A belief-state deployment simulation for a robot dropped into an unknown,
changing, human-populated site. The robot starts at an entrance with no
site map, GPS, predefined route, cloud connection, or checkpoint
locations. It has general autonomy priors: frontier exploration, local
safety behavior, inspection task management, and human-aware yielding.
The question is how safely and efficiently it can build belief, discover
inspection work, adapt, and transition from exploration to productive
operation.

## Simulation v5.7: closed-loop counterfactual experiment

V5.7 replaces repeated V5.3 offline relabeling with closed-loop
counterfactual data from states actually visited by V5.5, V5.4, and
exploratory interventions from V5.5 states. The dataset has 4,978
examples, 1,080 decision groups, and 9,956 rollouts from 108 behavior
missions. Continuations use V5.5/V5.4, hard congestion/coverage/wait
states are targeted, and the selected three-member ensemble fine-tunes
last-layer only from V5.5. Safety shield, clearance, yield distance,
TTC logic, and collision definitions are unchanged. Selection used
90 disjoint validation missions/policy plus a 90-mission confirmation
round for the top two variants.

Result: negative KPI result with recovery from V5.6. Across 144 paired
core missions per policy, learned V5.7 kept zero observed collisions
in every suite, reached utility 146.7, coverage 86.4%, inspected
15.1, distance 451 m, wait 23.2 minutes, near misses 0.90/mission,
and deferrals 2.6/mission. Five of eight KPI gates pass; utility,
wait, and coverage miss. Fresh57 utility was 136.1 versus V5.5 129.0
and V5.4 114.8, but V5.4 remains the utility/distance champion and
V5.5 remains the balanced wait/coverage/safety challenger.

![V5.7 policy comparison](media/v5_7/policy-comparison.png)

![V5.7 distance wait frontier](media/v5_7/distance-wait-frontier.png)

Run V5.7:

```bash
.venv/bin/python src/run_v57.py run --family warehouse --seed 1078000 --checkpoint checkpoints/v5_7/best_model.pt
.venv/bin/python src/run_v57.py generate --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py select --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py confirm --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py evaluate --config configs/v5_7.yaml --checkpoint checkpoints/v5_7/best_model.pt
```

V5.7 outputs: [`docs/v5-7-experiment-report.md`](docs/v5-7-experiment-report.md),
[`docs/v5-7-model-card.md`](docs/v5-7-model-card.md),
[`dashboard_v5_7.html`](dashboard_v5_7.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_7.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_7.pdf),
`results/v5_7/`, `media/v5_7/`, and `checkpoints/v5_7/best_model.pt`.

## Simulation v5.6: pace-aware KPI-recovery experiment

V5.6 fine-tunes from V5.5 with completion/coverage-aware relabeled
training labels and observable pace routing: score pressure adapts to
accumulated wait, travelled distance, belief-known coverage deficit,
late completion pressure, and route efficiency. Safety shield,
clearance, yield distance, TTC logic, and collision definitions are
unchanged. Selection used 90 disjoint validation missions/policy.

Result: negative result. Across 144 paired core missions per policy,
learned V5.6 kept zero observed collisions in every suite and cut
distance to 437 m, but utility fell to 141.8, wait rose to 27.0
minutes, coverage fell to 85.2%, inspections fell to 14.6, and near
misses were 1.09/mission. Only 3 of 8 KPI gates pass, and fresh56
suites were worse. V5.4 remains the utility/distance champion and
V5.5 remains the balanced wait/coverage/safety challenger.

![V5.6 policy comparison](media/v5_6/policy-comparison.png)

![V5.6 distance wait frontier](media/v5_6/distance-wait-frontier.png)

Run V5.6:

```bash
.venv/bin/python src/run_v56.py run --family warehouse --seed 1064000 --checkpoint checkpoints/v5_6/best_model.pt
.venv/bin/python src/run_v56.py generate --config configs/v5_6.yaml
.venv/bin/python src/run_v56.py select --config configs/v5_6.yaml
.venv/bin/python src/run_v56.py evaluate --config configs/v5_6.yaml --checkpoint checkpoints/v5_6/best_model.pt
```

V5.6 outputs: [`docs/v5-6-experiment-report.md`](docs/v5-6-experiment-report.md),
[`docs/v5-6-model-card.md`](docs/v5-6-model-card.md),
[`dashboard_v5_6.html`](dashboard_v5_6.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_6.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_6.pdf),
`results/v5_6/`, `media/v5_6/`, and `checkpoints/v5_6/best_model.pt`.

## Simulation v5.5: wait/coverage-recovery experiment

V5.5 spends part of V5.4's distance headroom to buy back wait and
coverage without weakening safety: wait-aware relabeled training
labels, an expected-wait score penalty, an elapsed-time coverage
bonus, adaptive commitment that abandons congested targets sooner,
and a congestion-aware deferral budget. The three-member ensemble
starts from V5.4; safety shield, clearance, yield distance, TTC logic,
and collision definitions are unchanged.

Result: frontier moved, KPI gates not all met. Across 144 paired final
missions per policy, learned V5.5 kept zero observed collisions in
every suite, cut wait to 22.7 minutes (V5.4: 24.5), raised coverage to
87.0% (V5.4: 85.8%) and inspections to 15.2, and reduced near misses
to 0.93/mission, with distance 465 m inside the 470 m gate and
deferrals 2.5/mission. Five of eight KPI gates pass; utility (148.0
versus 148.4), wait (22.7 versus 22.5), and coverage (87.0% versus
87.5%) miss narrowly. V5.4 remains the utility/distance champion;
V5.5 is the balanced wait/coverage/safety challenger.

![V5.5 policy comparison](media/v5_5/policy-comparison.png)

![V5.5 distance wait frontier](media/v5_5/distance-wait-frontier.png)

Run V5.5:

```bash
.venv/bin/python src/run_v55.py run --family warehouse --seed 1054000 --checkpoint checkpoints/v5_5/best_model.pt
.venv/bin/python src/run_v55.py generate --config configs/v5_5.yaml
.venv/bin/python src/run_v55.py select --config configs/v5_5.yaml
.venv/bin/python src/run_v55.py evaluate --config configs/v5_5.yaml --checkpoint checkpoints/v5_5/best_model.pt
```

V5.5 outputs: [`docs/v5-5-experiment-report.md`](docs/v5-5-experiment-report.md),
[`docs/v5-5-model-card.md`](docs/v5-5-model-card.md),
[`dashboard_v5_5.html`](dashboard_v5_5.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_5.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_5.pdf),
`results/v5_5/`, `media/v5_5/`, and `checkpoints/v5_5/best_model.pt`.

## Simulation v5.4: distance-recovery experiment

V5.4 diagnoses V5.3's distance regression (deferrals doubled; exposure
pruning steered the robot to farther low-exposure targets) and reverses
it without weakening safety: distance-aware pruning protects nearby
efficient candidates, adjusted scores penalize estimated metres and
DEFER actions, a deferral budget masks DEFER after 8 deferrals, and
training labels are relabeled from stored V5.3 counterfactual components
with higher distance/deferral weights. The three-member ensemble starts
from V5.3; safety shield, clearance, yield distance, TTC logic, and
collision definitions are unchanged.

Result: distance recovery with a wait/coverage tradeoff. Across 144
paired final missions per policy, learned V5.4 kept zero observed
collisions, travelled 440 m (below V5.1's 470 m and V5.3's 528 m), and
reached the highest utility (148.4), with near misses 1.08/mission and
deferrals down to 2.5/mission. Wait returned to 24.5 minutes (V5.3:
21.5) and coverage was 85.8% (V5.3: 87.5%), so V5.4 is the
utility/distance/safety champion and V5.3 remains the wait/coverage
challenger.

![V5.4 policy comparison](media/v5_4/policy-comparison.png)

![V5.4 distance wait frontier](media/v5_4/distance-wait-frontier.png)

Run V5.4:

```bash
.venv/bin/python src/run_v54.py run --family warehouse --seed 1041000 --checkpoint checkpoints/v5_4/best_model.pt
.venv/bin/python src/run_v54.py generate --config configs/v5_4.yaml
.venv/bin/python src/run_v54.py select --config configs/v5_4.yaml
.venv/bin/python src/run_v54.py evaluate --config configs/v5_4.yaml --checkpoint checkpoints/v5_4/best_model.pt
```

V5.4 outputs: [`docs/v5-4-experiment-report.md`](docs/v5-4-experiment-report.md),
[`docs/v5-4-model-card.md`](docs/v5-4-model-card.md),
[`dashboard_v5_4.html`](dashboard_v5_4.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_4.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_4.pdf),
`results/v5_4/`, `media/v5_4/`, and `checkpoints/v5_4/best_model.pt`.

## Simulation v5.3: trajectory-aware champion/challenger experiment

V5.3 reverses V5.2 candidate expansion. It freezes the V5.1 candidate set
and safety shield, prunes movement candidates by predicted human-trajectory
exposure, adds 24 observable trajectory features (109 total), denoises
counterfactual labels across 60/180/300 second horizons and continuation
policies, and uses a three-member ensemble with uncertainty fallback.
Safety parameters and collision definitions are unchanged.

Result: qualified improvement. Across 144 paired final missions per policy,
learned V5.3 kept zero observed collisions, matched V5.1 near misses at
1.05/mission, improved coverage to 88.3% and inspections to 15.4, and cut
wait from 25.7 to 22.3 minutes, with utility tied at about 146. Distance
regressed from 457 m to 523 m, so V5.1 remains the distance/utility
champion and V5.3 is the wait/coverage challenger. Rejected candidates
fell to 33.8/mission and uncertainty fallbacks were 6.1/mission.

![V5.3 policy comparison](media/v5_3/policy-comparison.png)

![V5.3 distance wait frontier](media/v5_3/distance-wait-frontier.png)

Run V5.3:

```bash
.venv/bin/python src/run_v53.py run --family warehouse --seed 1021000 --checkpoint checkpoints/v5_3/best_model.pt
.venv/bin/python src/run_v53.py generate --config configs/v5_3.yaml
.venv/bin/python src/run_v53.py select --config configs/v5_3.yaml
.venv/bin/python src/run_v53.py evaluate --config configs/v5_3.yaml --checkpoint checkpoints/v5_3/best_model.pt
```

V5.3 outputs: [`docs/v5-3-experiment-report.md`](docs/v5-3-experiment-report.md),
[`docs/v5-3-model-card.md`](docs/v5-3-model-card.md),
[`dashboard_v5_3.html`](dashboard_v5_3.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_3.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_3.pdf),
`results/v5_3/`, `media/v5_3/`, and `checkpoints/v5_3/best_model.pt`.

## Simulation v5.2: congestion-aware wait-reduction experiment

V5.2 tests whether congestion-diverse candidates, route-congestion
features, earlier reroute/defer timing, anti-wait masking, targeted
counterfactual data, and a validation-selected congestion prior can reduce
learned-policy wait without weakening safety. It preserves V1-V5.1, the
V5.1 candidate safety filter, and the independent V4 physical safety hard
gate. Speed factor, yield distance, desired human distance, dynamic
inflation, TTC logic, swept-path checks, and collision definitions are
unchanged.

The result is negative as a generalization claim. Learned V5.2 retained
zero observed collisions in all 144 final missions, but across the full
1,008-mission paired benchmark it waited longer, travelled farther,
covered less, inspected fewer checkpoints, and recorded more near misses
than learned V5.1. Validation suggested a wait reduction; final reused and
fresh suites did not confirm it. No final-suite result was used to tune the
selected checkpoint or controller.

Held-out procedural in-distribution, 18 paired missions per policy:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions/mission |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 109.4 | 82.2% | 14.3 | 473 m | 19.9 min | 0.39 | 0.056 |
| Max info + reroute | 134.5 | 91.0% | 16.1 | 760 m | 13.1 min | 2.22 | 0.000 |
| Risk-aware | 106.8 | 85.8% | 15.1 | 567 m | 11.8 min | 0.78 | 0.056 |
| Hybrid V5.1 | 100.8 | 82.1% | 14.7 | 678 m | 8.7 min | 0.44 | 0.056 |
| Hybrid V5.2 | 84.3 | 80.2% | 13.9 | 747 m | 11.6 min | 1.17 | 0.056 |
| Learned V5.1 | 154.1 | 89.3% | 15.6 | 453 m | 26.2 min | 1.39 | 0.000 |
| Learned V5.2 | 86.6 | 76.7% | 13.3 | 741 m | 24.5 min | 1.06 | 0.000 |

On this suite V5.2 wait was 1.8 minutes lower paired, but the 95% CI was
-9.0 to +5.9 minutes, while utility fell 67.5 points paired (CI -118.5 to
-25.9) and distance rose 288 m (CI +94 to +514). Across all 144 missions
per policy, learned V5.2 versus V5.1 changed utility by -40.2 (CI -52.0 to
-28.7), coverage by -7.6 percentage points, inspected checkpoints by -1.4,
distance by +229 m, wait by +1.1 minutes (CI -1.0 to +3.4), and near
misses by +0.63/mission (CI +0.34 to +0.91). Collisions remained zero for
both learned policies. Zero observed collisions is not proof of zero risk,
and shielded performance is not intrinsic model safety.

![V5.2 policy comparison](media/v5_2/policy-comparison.png)

![V5.2 distance wait frontier](media/v5_2/distance-wait-frontier.png)

![V5.2 generalization](media/v5_2/generalization.png)

Run V5.2:

```bash
.venv/bin/python src/run_v52.py run --family warehouse --seed 960000 --checkpoint checkpoints/v5_2/best_model.pt
.venv/bin/python src/run_v52.py pipeline --config configs/v5_2.yaml
.venv/bin/python src/run_v52.py select --config configs/v5_2.yaml
.venv/bin/python src/run_v52.py evaluate --config configs/v5_2.yaml --checkpoint checkpoints/v5_2/best_model.pt
```

V5.2 outputs: [`docs/v5-2-experiment-report.md`](docs/v5-2-experiment-report.md),
[`docs/v5-2-model-card.md`](docs/v5-2-model-card.md),
[`dashboard_v5_2.html`](dashboard_v5_2.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_2.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_2.pdf),
`results/v5_2/`, `media/v5_2/`, and `checkpoints/v5_2/best_model.pt`.
Generated dataset and evaluation shards are local artifacts; committed
manifests, mission CSVs, summaries, and failure analysis record the result.

## Simulation v5.1: wait/reroute and stress-safety iteration

V5.1 audits why the V5 learned policy waited and why stress collisions still
occurred. The main findings were train/closed-loop candidate mismatch, no
explicit reroute/pull-aside/revisit/yield actions, WAIT/STOP looping,
constant-zero controller-history features in training that became large in
closed loop, a short hybrid-continuation label that underpriced waiting,
hybrid cautious-mode latching, and a candidate safety filter that ignored
pose uncertainty and degraded sensing.

V5.1 adds matched candidate generation, explicit congestion actions,
anti-wait masking, repaired history features, 11,926 targeted
counterfactual examples from 162 behavior missions, a 240-second
wait-calibrated reward, degraded-sensing safety filtering, and a tuned
hybrid supervisor. The independent physical safety hard gate is unchanged.

Final paired evaluation: 1,008 missions, 7 policies, reused V5 suites plus
fresh procedural/OOD/original/stress suites. Checkpoint and controller
selection used separate validation seeds.

Held-out procedural in-distribution, 18 paired missions per policy:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions/mission |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 109.4 | 82.2% | 14.3 | 473 m | 19.9 min | 0.39 | 0.056 |
| Max info + reroute | 134.5 | 91.0% | 16.1 | 760 m | 13.1 min | 2.22 | 0.000 |
| Risk-aware | 106.8 | 85.8% | 15.1 | 567 m | 11.8 min | 0.78 | 0.056 |
| Hybrid V5 | 84.1 | 82.6% | 14.6 | 541 m | 13.2 min | 0.72 | 0.056 |
| Hybrid V5.1 | 100.8 | 82.1% | 14.7 | 678 m | 8.7 min | 0.44 | 0.056 |
| Learned V5 rerun | 126.9 | 88.5% | 13.8 | 456 m | 31.4 min | 0.72 | 0.111 |
| Learned V5.1 | 154.1 | 89.3% | 15.6 | 453 m | 26.2 min | 1.39 | 0.000 |

Learned V5.1 improves the frontier versus the V5 learned rerun: utility
+27.3 paired (95% CI -5.5 to +59.7), wait -5.2 min (CI -14.3 to +3.5),
inspected +1.8, and no collisions in this suite. Versus max-info, it saves
307 m paired but still waits 13.1 min longer; utility +19.7 is not
statistically resolved (CI -19.0 to +71.7). Across all 144 final learned
V5.1 missions there were zero observed collisions, including localization
and sensor stress, but that is not proof of zero risk. Wait remains the
main weakness under high-human, combined, localization, and sensor stress.

![V5.1 policy comparison](media/v5_1/policy-comparison.png)

![V5.1 distance wait frontier](media/v5_1/distance-wait-frontier.png)

![V5.1 generalization](media/v5_1/generalization.png)

Run V5.1:

```bash
.venv/bin/python src/run_v51.py run --family warehouse --seed 870000 --checkpoint checkpoints/v5_1/best_model.pt
.venv/bin/python src/run_v51.py pipeline --config configs/v5_1.yaml
```

V5.1 outputs: [`docs/v5-1-experiment-report.md`](docs/v5-1-experiment-report.md),
[`dashboard_v5_1.html`](dashboard_v5_1.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5_1.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5_1.pdf),
`results/v5_1/`, `media/v5_1/`, and `checkpoints/v5_1/best_model.pt`.

## Simulation v5: learned adaptive autonomy

V5 adds procedural warehouse, construction, and industrial environments, a
rule-based hybrid supervisor with hysteresis, minimum dwell time, cooldown,
and target commitment, and an action-conditioned PyTorch MLP trained from
counterfactual simulator rollouts. The model scores candidate explore,
inspect, wait, defer, escalate, and stop actions from observable belief,
track, task, route, and history features only. An independent safety filter
and the v4 physical safety layer remain authoritative; any collision stops
the mission and fails the hard safety gate.

Dataset: **22,859 counterfactual examples**, 5,203 decision groups, 359
unique environments/missions, split by environment/scenario seed range.
Model: **85 -> 256 -> 256 -> 128 -> 1**, 121,345 parameters. Test pairwise
ranking accuracy is 0.623 and OOD-layout ranking accuracy is 0.648.

Held-out procedural in-distribution evaluation, 18 paired missions per policy:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Collisions/mission |
|---|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 109.4 | 82.2% | 14.3 | 473 m | 19.9 min | 0.056 |
| Max info + reroute | 134.5 | 91.0% | 16.1 | 760 m | 13.1 min | 0.000 |
| Risk-aware | 106.8 | 85.8% | 15.1 | 567 m | 11.8 min | 0.056 |
| Hybrid | 84.1 | 82.6% | 14.6 | 541 m | 13.2 min | 0.056 |
| Learned MLP | 146.1 | 88.4% | 14.8 | 446 m | 31.8 min | 0.000 |

The learned policy saves 314 m versus maximum-information reroute-first in
paired comparison, but waits 18.7 minutes longer; the utility difference is
not statistically resolved at this sample size. It underperforms heuristics
on OOD structural layouts, original v4 layouts, and stress suites, and
collisions still occur under localization and sensor stress. V5 is therefore
a mixed result: learned tactical scoring can improve the distance side of
the frontier, but the current model is wait-heavy and not yet a general
replacement for the strongest heuristic.

![V5 policy comparison](media/v5/policy-comparison.png)

![V5 distance wait frontier](media/v5/distance-wait-frontier.png)

![V5 generalization](media/v5/generalization.png)

Run V5:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-v5.txt
.venv/bin/python src/run_v5.py smoke
.venv/bin/python src/run_v5.py pipeline --config configs/v5.yaml
.venv/bin/python src/run_v5.py run --family warehouse --seed 500000 --checkpoint checkpoints/v5/best_model.pt
```

V5 outputs: [`docs/v5-architecture.md`](docs/v5-architecture.md),
[`docs/v5-experiment-report.md`](docs/v5-experiment-report.md),
[`docs/v5-model-card.md`](docs/v5-model-card.md),
[`dashboard_v5.html`](dashboard_v5.html),
[`Autonomous_Site_Inspection_Deployment_Simulator_v5.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v5.pdf),
`results/v5/`, `media/v5/`, and `checkpoints/v5/best_model.pt`.
Generated dataset shards are local artifacts; the committed manifest records
schema, splits, counts, config hash, and throughput.

**Simulation v4 headline:** 3 layouts x 15 paired 90-minute missions per
layout x 3 exploration/human-response policies = **45 missions per
policy**, 135 missions in total. Warehouse, construction, and industrial
layouts are hidden true environments. Policies replay identical
site-change timing and cells, human routes and schedules, localization
increments, checkpoint priorities, and cell/time sensor-noise draws.

![Unknown-environment exploration](media/v4/unknown-environment-exploration.gif)

## v4 headline results

| Metric | Nearest frontier + wait-first | Maximum information + reroute-first | Risk-aware adaptive |
|---|---:|---:|---:|
| Reachable coverage | 95.0% | 94.5% | 95.8% |
| Checkpoints discovered | 17.5 / 18 | 17.7 / 18 | 17.7 / 18 |
| Checkpoints inspected | 17.2 / 18 | 17.4 / 18 | 17.5 / 18 |
| Time to first inspection | 2.5 min | 2.5 min | 2.4 min |
| Time to 80% coverage | 52.5 min | 45.6 min | 54.7 min |
| Distance travelled | 408 m | 672 m | 467 m |
| Revisit distance share | 19.8% | 35.8% | 24.4% |
| Human yield wait | 17.8 min | 10.6 min | 14.9 min |
| Near misses / mission | 0.4 | 1.6 | 0.7 |
| Collisions / mission | 0.00 | 0.00 | 0.00 |
| Collision-free missions | 100.0% | 100.0% | 100.0% |
| Safety-gate pass rate | 100.0% | 100.0% | 100.0% |
| Abandoned discovered checkpoints | 0.3 | 0.2 | 0.2 |
| Belief-map accuracy | 97.7% | 97.5% | 97.4% |
| Interventions / mission | 2.3 | 2.3 | 2.4 |
| Escalations / mission | 2.3 | 2.3 | 2.4 |
| Inspection pauses / mission | 17.3 | 13.3 | 17.2 |

Safety is treated as a hard gate, not a metric traded for coverage or
productivity. A collision stops the mission immediately for review and
is recorded as a deployment-ending failure. All three policies pass
the gate in the 45-mission headline sample, but that is not proof of
field safety: sensitivity cases still produce collisions, especially
maximum-information reroute-first under 1.8x localization drift
(0.28 collisions/mission, 72.2% safety-gate pass).

Risk-aware adaptive exploration reaches the highest coverage and
inspects the most checkpoints, but it does not win every metric. It
waits 14.9 minutes for people and reaches 80% coverage latest.
Maximum-information reroute-first builds coverage fastest and waits
least, while travelling 672 m, revisiting more, and recording more
near misses. Nearest-frontier wait-first is nearly as productive as
risk-aware adaptive and travels least, but waits longest. The
deployment lesson is that waiting is not automatically safe: a
stationary robot can remain in a worker's path. Pulling aside,
rerouting, deferring, pausing inspection, and revisiting convert
patience into progress.

![Policy comparison](media/v4/policy-comparison.png)

![Coverage and inspection trajectories](media/v4/trajectories.png)

![Human interaction and safety](media/v4/human-interaction.png)

## What v4 models

- **Unknown belief state:** unknown/free/blocked cells with confidence,
  estimated pose with localization drift, human tracks with near-term
  predicted occupancy, and discovered/deferred/inspected checkpoint state.
- **Occluded sensing:** base 4 m sensing radius, line-of-sight blockage,
  distance-dependent false observations, and checkpoints hidden until
  observed.
- **Frontier exploration:** reachable known-free cells adjacent to unknown
  space are clustered and scored by information gain, travel, route risk,
  and localization uncertainty under three policies.
- **Exploration versus inspection:** discovered checkpoints can be
  inspected now, deferred, and revisited. Inspection dwell is 140 seconds.
- **Dynamic humans:** crossing, lingering in doorways or checkpoint
  thresholds, head-on encounters, and unpredictable stop/turn behavior.
  Motion integrates in 0.5-second substeps with swept robot/human path
  checks and time-to-collision slowing. People reciprocally slow, stop,
  or sidestep; unpredictable means stop/turn/linger, not walking through
  the robot. Human-track velocity is estimated from observations only,
  with occlusion, noise, coasting, and track aging. The robot can slow,
  yield, wait, pull aside on a dynamically safe route, reroute, defer,
  pause and resume inspection, revisit, or escalate. Temporary human
  occupancy is never written into the static belief map.
- **Dynamic site change:** staged material blocks bottleneck cells
  mid-mission. Belief becomes stale until observed, then the robot replans.
- **Sensitivity:** sensor radius, localization drift, human count, and
  dynamic-change size. Every level uses 18 missions per policy
  (6 paired replications per layout); the base level is the matching
  headline subset, not the full 45-mission headline sample. Paired
  level-minus-base deltas and intervals are in `summary.json`. Small or
  nonmonotonic differences should not be read as dose-response.

![Decision outcomes](media/v4/decision-outcomes.png)

![Belief quality](media/v4/belief-quality.png)

![Sensitivity](media/v4/sensitivity.png)

## v4 scope

This is a belief-state deployment simulation, not production perception,
SLAM, physics, human-intent modeling, or a learned world model. Sensor,
localization, human-motion, inspection-dwell, and site-change inputs are
explicit planning assumptions. Results compare exploration and
human-response policies under shared assumptions; they are not field
measurements, prevalence estimates, or proof of site readiness.

## Run Simulation v4

```bash
python3 src/run_v4.py --workers 4
python3 -m unittest discover -s tests -v
```

The full headline and sensitivity experiments with generated outputs take
about 24 minutes with `--workers 4` on the development machine. For a fast smoke
run:

```bash
python3 src/run_v4.py --quick --no-gif
```

Requirements: Python 3.10+, matplotlib, NumPy, and Pillow for charts, the
animated exploration, dashboard, and PDF.

## v4 outputs

- [`docs/v4-design.md`](docs/v4-design.md) — architecture, assumptions,
  policy definitions, metric denominators, and limitations
- [`docs/v4-experiment-report.md`](docs/v4-experiment-report.md) — full
  findings by policy and layout, sensitivity, interpretation, and
  limitations
- [`dashboard_v4.html`](dashboard_v4.html) — standalone visual dashboard
- [`Autonomous_Site_Inspection_Deployment_Simulator_v4.pdf`](Autonomous_Site_Inspection_Deployment_Simulator_v4.pdf)
  — one-page v4 summary
- [`results/v4/summary.json`](results/v4/summary.json) — design, headline
  and by-layout summaries with bootstrap/Wilson intervals, paired deltas,
  sensitivity summaries, trajectories, and decision outcomes
- [`results/v4/missions.csv`](results/v4/missions.csv) — one row per
  headline mission
- [`results/v4/trajectories.csv`](results/v4/trajectories.csv),
  [`results/v4/sensitivity_summary.csv`](results/v4/sensitivity_summary.csv),
  [`results/v4/decision_outcomes.csv`](results/v4/decision_outcomes.csv)
- `media/v4/` — split-screen true-site versus belief-map animation, policy
  comparison, trajectories, human interaction, decision outcomes, belief
  quality, and sensitivity charts

## Simulation v3: 90-day deployment and expansion gates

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

1. **Autonomous Site Inspection Deployment Simulator:** how a robot builds
   belief in an unknown site, how autonomy missions fail and recover, how
   operations scale across a fleet, and how a deployment earns expansion
   over 90 days.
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
- `src/fleet_sim/exploration.py` — v4 belief-state exploration, occluded
  sensing, localization drift, dynamic humans, site change, policies, and
  statistics
- `src/fleet_sim/exploration_visuals.py` — v4 charts, split-screen
  true-versus-belief animation, dashboard, and one-page PDF
- `src/run_v2.py`, `src/run_v3.py`, `src/run_v4.py` — deterministic
  experiment pipelines
- `tests/test_fleet_sim.py`, `tests/test_deployment_v3.py`,
  `tests/test_exploration_v4.py` — layout, engine, deployment, queue,
  gate, belief, pairing, and statistics tests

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
strategy comparison, belief and human-interaction measurement,
intervention and operator-queue measurement, fleet-capacity analysis,
stage gates, and honest cost trade-offs. A real pilot should replace the
assumed sensing, localization, human-motion, demand, incident, map-drift,
release, staffing, labor, and platform-cost inputs with site-specific data
before using the model for an expansion decision.
