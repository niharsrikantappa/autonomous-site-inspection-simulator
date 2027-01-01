# Simulation V5.2 Experiment Report

## Summary

V5.2 is a congestion-aware wait-reduction iteration of V5.1 Learned
Adaptive Autonomy. It preserves V1-V5.1 results, the V5.1 candidate safety
filter, and the independent V4 physical safety hard gate. Speed, yield
distance, desired human distance, TTC logic, swept-path checks, and
collision definitions are not loosened.

## Diagnosis of remaining V5.1 wait

Learned V5.1 averaged 0.972 near misses/mission, zero collisions, and
25.4 minutes of yield wait across 144 final missions. On held-out
procedural missions it averaged 1.39 near misses/mission, zero collisions,
and 26.2 minutes of wait. Max-info averaged 1.910 near misses, 0.069
collisions, and 12.1 minutes of wait overall; hybrid V5.1 averaged 1.111
near misses, 0.049 collisions, and 14.7 minutes of wait.

Remaining wait was primarily congestion exposure and candidate
availability rather than explicit WAIT looping alone. Learned V5.1 averaged
about 135 learned decisions, 21.8 pull-aside events, 5.2 checkpoint
deferrals, 8.9 safety stops, 58.4 rejected candidate actions, and 6.0
model fallbacks per mission. The controller committed to targets for up to
45 seconds, reroute/defer timing was comparatively late, and candidate
features did not explicitly describe route congestion or expected waiting.

## V5.2 changes

- Congestion-diverse candidate generation with multiple avoid-human
  reroutes in different directions, low-congestion normal targets,
  pull-aside, revisit, current-target deferral, yield, wait, escalate, and
  stop.
- Eighteen observable congestion features: route clearance distribution,
  expected-wait proxy, target clearance, tracks near route, congestion
  score, current wait episode, wait/pull-aside/deferral/safety-stop rates,
  candidate direction, and reroute/low-congestion indicators.
- Stricter anti-wait masking when feasible movement exists.
- Earlier reroute/defer timing and shorter target commitment in congestion.
- Validation-selected congestion prior on learned utility.
- Targeted counterfactual data from learned V5.1/V5.2, hybrid V5.2,
  max-info, risk-aware, and exploratory behavior, with denser sampling of
  conflict, waiting, high-track-density, and high-uncertainty states.
- 300-second counterfactual horizon and stronger wait/opportunity-cost
  reward calibration. Evaluation utility remains the original V5 utility
  for comparability.
- Validation selection prioritizes zero collisions first, then wait
  reduction while penalizing coverage, inspection, distance, and near-miss
  regressions.

## Data

Dataset generation completed with 14,403 counterfactual examples, 1,909
decision groups, 120 unique environments, and 120 behavior missions.
Generation took 3,222.6 seconds at 4.469 examples/second across 12 local
shards. Splits were train 8,475 examples / 72 missions, validation 2,107 /
18, test 2,224 / 18, and OOD 1,597 / 12. Mission length was 90 minutes,
counterfactual horizon was 300 seconds, and at most 16 decisions were
sampled per mission.

Behavior policies were learned V5.2 controller with the V5.1 checkpoint
initially (2,050 examples), learned V5.1 (2,430), hybrid V5.2 (4,148),
max-info (2,181), exploratory (1,725), and risk-aware (1,869). Stress
mixture was none 8,223, high humans 1,390, localization 1,321, blockage
1,309, sensor 1,136, and combined 1,024. There were 7,682 hard-state
examples. Sixty-nine counterfactual rollouts ended in collision and were
retained as negative safety outcomes. Seed bases were train 910000,
validation 920000, test 930000, and OOD 940000. Dataset shards are local
and gitignored; `results/v5_2/dataset-manifest.json` is committed.

## Training and validation selection

Training from scratch on the 300-second labels was unstable. Within-decision
return spread averaged about 23.0, median 21.3, and 90th percentile 42.7.
Scratch validation pairwise ranking accuracy was about 0.564, mean regret
7.50, and MAE 14.21, with poor closed-loop validation performance.

The selected recipe initializes from the V5.1 checkpoint, expands the first
layer from 85 to 103 inputs, preserves every V5.1 weight exactly,
zero-initializes the 18 congestion-feature columns, and fine-tunes only
those new columns. It uses raw clipped labels, Huber plus pairwise ranking
loss, learning rate 0.0005, ranking weight 0.75, at most 25 epochs, and
early stopping patience 8. Best epoch was 1; 9 epochs ran. Selected
fine-tune time was about 3.5 seconds, excluding baselines and evaluation.
Architecture is 103 -> 256 -> LayerNorm/ReLU -> 256 -> ReLU -> 128 -> ReLU
-> 1, with 125,953 parameters. Checkpoint:
`checkpoints/v5_2/best_model.pt`.

Selected ranking metrics were validation pairwise accuracy 0.571,
top-action agreement 0.344, mean regret 7.35, median regret 0.656, MAE
14.10, correlation 0.251; test pairwise accuracy 0.573, top-action
agreement 0.295, mean regret 8.43, median regret 1.71, MAE 15.18,
correlation 0.267. Non-neural test baselines were ridge pairwise accuracy
0.568 / mean regret 9.01 and histogram gradient boosting 0.555 / 8.75.

Validation-selection seeds were separate from dataset and final seeds:
procedural base 950000, stress base 951000, OOD base 952000. Each learned
variant used 33 validation missions. Selection penalized each collision by
1000, then combined utility, wait, coverage, inspections, distance, and
near misses. The reproducible selection compares scratch
distance-preserving, `ft_new`, `ft_new_rank15`, and `ft_new_lightprior`;
it selected `ft_new`.

| Variant | Score | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch distance-preserving | 170.1 | 109.4 | 77.4% | 14.1 | 875 m | 19.6 min | 0.76 | 0 |
| **ft_new selected** | **234.5** | **150.5** | **83.2%** | **15.9** | **690 m** | **17.3 min** | **0.85** | **0** |
| ft_new rank15 | 216.7 | 141.0 | 82.5% | 15.7 | 731 m | 18.0 min | 1.36 | 0 |
| ft_new light prior | 229.9 | 152.3 | 82.1% | 15.8 | 659 m | 19.3 min | 1.09 | 0 |

Validation baselines on the same 33 missions were nearest utility 165.4 /
wait 16.1 / near misses 0.42 / collisions 0.030 per mission; max-info
156.7 / 11.8 / 1.00 / 0.030; risk-aware 144.6 / 12.6 / 0.67 / 0.030;
hybrid V5.1 171.0 / 11.5 / 0.58 / 0.061; hybrid V5.2 163.6 / 13.3 / 0.76 /
0.061; learned V5.1 168.2 / 19.5 / 0.85 / 0.000; learned V5.2 150.5 /
17.3 / 0.85 / 0.000. Validation therefore suggested 2.2 minutes less wait
than learned V5.1 with unchanged near misses and zero collisions, but lower
utility, coverage, inspections, and longer distance. Other validation
experiments included full fine-tuning, alternate learning rates, ranking
weights, advantage labels, alternate seed, prior strengths, congestion
gating, commitment, switch, and distance penalties. Two lower-learning-rate
variants each had one collision in 33 validation missions and were excluded
by the hard gate. Final suites were not used for tuning.

## Final evaluation design

Final evaluation contains seven policies and 144 missions per policy,
1,008 total: nearest, max-info, risk-aware, hybrid V5.1, hybrid V5.2,
learned V5.1, and learned V5.2. Reused V5.1 suites are original V4 seed
base 900 (12/policy), procedural ID 500000 (18/policy), OOD 600000
(12/policy), and five stress suites at 700000 (6/policy each). Fresh V5.2
suites are original 960000 (12/policy), procedural 961000 (18/policy), OOD
962000 (12/policy), and five stress suites at 963000 (6/policy each).
Original final mission compute was about 3,486 seconds across the initial
run and resumed shards; the committed JSON runtime field records the final
resume invocation. Headline metrics below were independently recomputed
from `results/v5_2/final-evaluation-missions.csv`.

## Overall final results, 144 missions per policy

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions | Safety pass | Interventions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 117.9 | 80.4% | 13.7 | 503 m | 21.4 min | 0.57 | 0.042 | 95.8% | 2.15 |
| Max info + reroute | 136.6 | 86.9% | 15.1 | 760 m | 12.4 min | 2.06 | 0.035 | 96.5% | 2.01 |
| Risk-aware | 131.4 | 83.9% | 14.3 | 549 m | 20.0 min | 0.98 | 0.035 | 96.5% | 1.93 |
| Hybrid V5.1 | 135.7 | 85.4% | 14.8 | 657 m | 15.2 min | 1.23 | 0.028 | 97.2% | 2.18 |
| Hybrid V5.2 | 134.7 | 85.7% | 14.8 | 649 m | 14.5 min | 1.21 | 0.042 | 95.8% | 2.08 |
| Learned V5.1 | 138.3 | 84.5% | 14.5 | 468 m | 25.3 min | 0.99 | 0.000 | 100.0% | 2.44 |
| Learned V5.2 | 98.0 | 76.9% | 13.0 | 697 m | 26.4 min | 1.62 | 0.000 | 100.0% | 2.67 |

Learned V5.2 diagnostics overall were 141.9 learned decisions, 101.4
rejected candidate actions, 17.2 model fallbacks, 21.2 pull-aside events,
10.0 checkpoint deferrals, 15.4 safety stops, mean inference latency 1.41
ms, and mean mission p95 latency 0.98 ms. Learned V5.1 diagnostics were
132.2 decisions, 53.8 rejected candidates, 9.2 fallbacks, 21.9 pull-asides,
5.4 deferrals, 7.5 safety stops, mean latency 1.22 ms, and mean mission p95
1.19 ms. The V5.2 controller therefore created more shield/fallback work,
not less.

Paired learned V5.2 minus learned V5.1 overall: utility -40.2 (95% CI
-52.0 to -28.7), coverage -7.6 percentage points (-10.2 to -4.9),
inspected -1.4 (-1.9 to -0.9), distance +229 m (+188 to +272), wait +1.1
min (-1.0 to +3.4), near misses +0.63 (+0.34 to +0.91), collisions 0,
interventions +0.24 (-0.16 to +0.63). Paired versus max-info: utility
-38.6 (-56.4 to -20.2), wait +14.0 min (+10.6 to +17.2), near misses -0.44
(-0.76 to -0.13), collisions -0.035 (-0.069 to -0.007). Paired versus
hybrid V5.1: utility -37.7 (-52.2 to -21.8), wait +11.2 min (+8.2 to
+14.1), near misses +0.39 (+0.09 to +0.71), collisions -0.028. Paired
versus hybrid V5.2, risk-aware, and nearest also showed lower utility and
longer wait for learned V5.2, with fewer collisions than those baselines.

## Held-out and fresh procedural results

Reused held-out procedural, 18 missions/policy: learned V5.2 utility 86.6,
coverage 76.7%, inspected 13.3, distance 741 m, wait 24.5 min, near misses
1.06, collisions 0. Learned V5.1 was utility 154.1, coverage 89.3%,
inspected 15.6, distance 453 m, wait 26.2 min, near misses 1.39,
collisions 0. Max-info was utility 134.5, coverage 91.0%, inspected 16.1,
distance 760 m, wait 13.1 min, near misses 2.22, collisions 0. Hybrid V5.1
was utility 100.8, wait 8.7 min, near misses 0.44, collisions 0.056.
Hybrid V5.2 was utility 84.3, wait 11.6 min, near misses 1.17, collisions
0.056. Risk-aware was utility 106.8, wait 11.8 min, near misses 0.78,
collisions 0.056. Nearest was utility 109.4, wait 19.9 min, near misses
0.39, collisions 0.056.

Fresh procedural, 18 missions/policy: learned V5.2 utility 136.1, coverage
88.8%, inspected 15.5, distance 731 m, wait 22.4 min, near misses 1.50,
collisions 0. Learned V5.1 was utility 176.8, coverage 92.6%, inspected
16.4, distance 420 m, wait 23.3 min, near misses 0.72, collisions 0.
Paired V5.2 minus V5.1 fresh procedural utility was -40.6 (CI -60.6 to
-23.5), distance +311 m (+225 to +409), wait -0.9 min (-7.2 to +5.4), and
near misses +0.78 (+0.11 to +1.44).

Original and fresh original learned V5.2 utility/wait/near misses were
151.7 / 17.3 min / 1.08 and 158.5 / 14.5 min / 1.42, both zero collisions.
OOD and fresh OOD were 162.9 / 14.6 min / 0.58 and 149.4 / 18.8 min /
2.42, both zero collisions.

## Learned V5.2 by suite

| Suite | Missions | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original_v4 | 12 | 151.7 | 92.4% | 16.4 | 661 m | 17.3 min | 1.083 | 0 |
| fresh_original_v4 | 12 | 158.5 | 95.2% | 17.3 | 766 m | 14.5 min | 1.417 | 0 |
| procedural_id | 18 | 86.6 | 76.7% | 13.3 | 741 m | 24.5 min | 1.056 | 0 |
| fresh_procedural_id | 18 | 136.1 | 88.8% | 15.5 | 731 m | 22.4 min | 1.500 | 0 |
| ood | 12 | 162.9 | 94.7% | 15.3 | 666 m | 14.6 min | 0.583 | 0 |
| fresh_ood | 12 | 149.4 | 94.6% | 16.0 | 523 m | 18.8 min | 2.417 | 0 |
| stress_blockage | 6 | 58.8 | 65.2% | 10.8 | 657 m | 38.4 min | 1.833 | 0 |
| fresh_stress_blockage | 6 | 39.7 | 64.2% | 9.3 | 626 m | 37.8 min | 1.833 | 0 |
| stress_combined | 6 | 12.5 | 52.1% | 7.8 | 817 m | 38.8 min | 2.167 | 0 |
| fresh_stress_combined | 6 | 23.8 | 50.6% | 8.3 | 640 m | 39.0 min | 2.167 | 0 |
| stress_high_humans | 6 | 36.4 | 58.8% | 9.3 | 747 m | 37.0 min | 2.667 | 0 |
| fresh_stress_high_humans | 6 | 47.5 | 60.3% | 9.3 | 540 m | 39.9 min | 2.000 | 0 |
| stress_localization | 6 | 92.0 | 72.9% | 12.7 | 788 m | 30.4 min | 2.167 | 0 |
| fresh_stress_localization | 6 | 60.8 | 63.3% | 11.0 | 593 m | 31.4 min | 1.500 | 0 |
| stress_sensor | 6 | 51.7 | 59.0% | 10.3 | 853 m | 34.4 min | 1.333 | 0 |
| fresh_stress_sensor | 6 | 16.3 | 49.9% | 7.7 | 815 m | 35.7 min | 2.500 | 0 |

Safety-gate pass was 100% in every learned V5.2 suite. The Wilson 95%
lower bound for 144/144 overall is 97.4%; for a 6/6 stress suite it is
only 61.0%. Zero observed collisions is not proof of zero risk.

## Interpretation

V5.2 retained the hard safety outcome but failed the wait-reduction goal
as a general improvement. Procedural wait fell slightly, but paired
intervals crossed zero and the cost was much longer distance, lower
coverage, fewer inspections, more interventions, more rejected candidates,
more fallbacks, and more safety stops. Overall wait rose and near misses
increased materially versus learned V5.1, although near misses remained
below max-info overall. The likely failure mode is distribution shift plus
candidate/controller complexity: congestion-diverse actions gave the model
more ways to travel into new congestion, while noisy 300-second labels and
fine-tuning only new columns did not learn a reliable wait/distance frontier.
Validation seeds were easier or differently distributed than final suites.
This is a useful negative result: candidate diversity and congestion
features alone do not guarantee lower wait under an invariant safety shield.

## Reproduction

```bash
.venv/bin/python src/run_v52.py run --family warehouse --seed 960000 --checkpoint checkpoints/v5_2/best_model.pt
.venv/bin/python src/run_v52.py pipeline --config configs/v5_2.yaml
.venv/bin/python src/run_v52.py select --config configs/v5_2.yaml
.venv/bin/python src/run_v52.py evaluate --config configs/v5_2.yaml --checkpoint checkpoints/v5_2/best_model.pt
```

## Limitations

- Final evaluation reuses V5.1 suites for paired comparison and adds fresh
  V5.2 suites. Model/controller selection uses separate validation seeds.
- Counterfactual labels use one stochastic future per candidate.
- Utility and reward weights are explicit planning choices.
- Zero observed collisions is not proof of zero risk.
- Simulation results do not establish field readiness or intrinsic model
  safety. The independent safety shield remains authoritative.
