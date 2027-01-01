# Simulation V5 Experiment Report

## Summary

V5 implements both a rule-based hybrid supervisor and a learned
action-conditioned MLP trained from counterfactual rollouts. The learned
policy improves the distance side of the frontier and has the highest mean
utility on held-out procedural in-distribution missions, but it waits much
longer than the strongest heuristic and does not generalize as well to OOD
structural patterns, original V4 layouts, or stress suites. This is a mixed
result, not a clean learned-policy win.

Safety remains a hard gate. The learned policy had zero collisions on
procedural ID, OOD, and original V4 evaluation suites, but collisions still
occurred under localization and sensor stress. Zero observed collisions in a
suite is not proof of zero collision risk.

## Dataset

- 22,859 counterfactual state-action examples
- 5,203 decision groups
- 22,859 counterfactual rollouts
- 359 unique environments and 359 unique behavior missions
- Splits by disjoint environment/scenario seed ranges:
  train 15,322; validation 2,849; test 2,929; OOD 1,759
- Families: warehouse 7,186; construction 7,842; industrial 7,831
- Behavior policies: nearest, maximum-information, risk-aware, hybrid,
  randomized heuristic, and exploratory
- Horizon: 180 seconds with hybrid continuation
- Generation runtime: 3,658.5 seconds wall time on the development machine
  (about 6.25 examples/second with three workers under a shared-CPU cap)

At the measured throughput, 100,000 examples would require roughly 4.4 hours
of generation and 1,000,000 examples roughly 44 hours, before evaluation.
That was not justified for this iteration. The dataset is therefore a
complete end-to-end research dataset, not a million-example training corpus.

24 counterfactual rollouts ended in collision. Those examples were retained
as negative safety outcomes rather than filtered out.

## Model and training

- Input: 85 observable state-action features
- Architecture: 85 -> 256 -> LayerNorm/ReLU -> 256 -> ReLU -> 128 -> ReLU -> 1
- Parameters: 121,345
- Loss: Huber plus within-decision pairwise ranking loss
- Label clipping for fitting: [-25, 35]; reported metrics use unclipped labels
- Best validation epoch: 11 in the first training run; the final checkpoint
  was retrained with ranking weight 1.0, learning rate 0.0005, and label
  clipping after validation closed-loop diagnosis
- Training time for final checkpoint: about 15 seconds on CPU
- Checkpoint: `checkpoints/v5/best_model.pt`

Held-out ranking:

| Split | Pairwise ranking accuracy | Mean decision regret | MAE |
|---|---:|---:|---:|
| Validation | 0.651 | 2.69 | 5.13 |
| Test | 0.623 | 3.60 | 5.13 |
| OOD layouts | 0.648 | 3.17 | 4.75 |

Non-neural baselines on the test split: ridge ranking accuracy 0.599;
histogram gradient boosting 0.616. The MLP ranking accuracy was 0.623.
The MLP advantage over gradient boosting is small.

## Closed-loop evaluation

Evaluation used paired latent scenarios across five policies: nearest +
wait-first, maximum-information + reroute-first, risk-aware adaptive, hybrid,
and learned MLP. Suites were original V4 layouts, held-out procedural ID,
OOD structural patterns, and five stress suites. Total: 360 missions,
72 per policy. Evaluation runtime was 1,388 seconds for the final run.

### Held-out procedural in-distribution, 18 missions per policy

| Policy | Utility | Coverage | Inspected | Distance m | Wait min | Near misses | Collisions/mission | Safety pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 109.4 | 82.2% | 14.3 | 473 | 19.9 | 0.39 | 0.056 | 94.4% |
| Max info + reroute | 134.5 | 91.0% | 16.1 | 760 | 13.1 | 2.22 | 0.000 | 100% |
| Risk-aware | 106.8 | 85.8% | 15.1 | 567 | 11.8 | 0.78 | 0.056 | 94.4% |
| Hybrid | 84.1 | 82.6% | 14.6 | 541 | 13.2 | 0.72 | 0.056 | 94.4% |
| Learned MLP | 146.1 | 88.4% | 14.8 | 446 | 31.8 | 0.72 | 0.000 | 100% |

Paired learned minus maximum-information: utility +11.6
(95% bootstrap CI -36.5 to +70.0), distance -314 m
(CI -490 to -175), wait +18.7 min (CI +8.5 to +28.1),
coverage -2.6 percentage points, inspected -1.3, near misses -1.17.
The utility difference is not statistically resolved at 18 paired missions.
The distance saving and wait increase are the clear frontier trade.

### Generalization

| Suite | Missions/policy | Strongest heuristic utility | Hybrid utility | Learned utility | Learned collisions/mission |
|---|---:|---:|---:|---:|---:|
| OOD structural | 12 | 204.2 max-info | 202.8 | 185.5 | 0.000 |
| Original V4 | 12 | 196.0 risk-aware | 192.6 | 164.7 | 0.000 |
| Stress blockage | 6 | 126.3 risk-aware | 76.1 | 70.4 | 0.000 |
| Stress combined | 6 | 83.0 max-info | 77.5 | 48.4 | 0.000 |
| Stress high humans | 6 | 149.6 max-info | 101.8 | 71.1 | 0.000 |
| Stress localization | 6 | 108.6 nearest | 103.4 | 50.3 | 0.167 |
| Stress sensor | 6 | 116.7 max-info | 101.1 | 77.1 | 0.167 |

The learned policy is wait-heavy under stress. It often preserves distance
and near-miss performance by yielding or choosing conservative targets, but
coverage and inspections fall.

## Iteration record

The first learned model chose WAIT in about 36% of logged decisions. WAIT and
STOP were then masked unless a tracked person was in conflict or no movement
candidate was feasible, because those actions are human-yield/safety actions,
not idle exploration actions. Training was also changed to stronger ranking
loss and clipped fitting labels. On a separate 9-mission validation
closed-loop suite, learned utility improved from 139.5 to 154.6, coverage
from 87.2% to 89.8%, inspected checkpoints from 14.7 to 15.6, and wait fell
from 40.0 to 32.9 minutes, with zero collisions in both versions.

The hybrid baseline was also corrected during development: physical safety
parameters are invariant across modes after an early version inherited
maximum-information mode's faster/closer-yielding profile and produced a
collision in a procedural test scenario. Target commitment and cautious-mode
anti-latching were added to reduce strategy thrashing. Even after those
fixes, hybrid underperformed on procedural ID missions, mainly through mode
switching and wait/reroute timing rather than safety-profile weakening.

## Ablations

Held-out test pairwise ranking accuracy:

| Ablation | Ranking accuracy |
|---|---:|
| Full final model | 0.623 |
| 25% training data | 0.596 |
| 50% training data | 0.598 |
| Small model, 36,097 parameters | 0.602 |
| No ranking loss | 0.605 |
| No human features | 0.609 |
| No localization features | 0.609 |
| No history features | 0.614 |

More data helps ranking. Feature-group ablations do not collapse performance,
which suggests the current features are redundant and the bottleneck is
label noise, horizon choice, candidate quality, and closed-loop distribution
shift rather than one missing feature group.

## Failure analysis

Worst learned missions concentrate in industrial layouts under combined,
localization, sensor, and high-human stress. The common pattern is long
yield waiting, low coverage, and few inspections; in localization/sensor
stress, collisions still occur despite the safety filter and physical safety
layer. Safety overrides averaged roughly 33 to 42 rejected unsafe proposals
per learned mission across suites, so the shield is doing substantial work.
The learned policy should not be described as intrinsically safe.

## Limitations

- Procedural layouts reuse the fixed 84 x 56 V4 grid.
- Human behavior, sensing, localization, and site change are simulation
  assumptions, not field measurements.
- Counterfactual labels use one stochastic future per candidate and a
  180-second hybrid continuation; label noise is material.
- Utility weights are explicit planning choices. A different wait/distance
  tradeoff can change the ranking.
- Evaluation suites are small, especially stress suites at six missions per
  policy. Confidence intervals are wide.
- No reinforcement learning, learned perception, learned SLAM, or production
  autonomy claim is made.
- Results do not establish field readiness.

## Reproduction and inference

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-v5.txt
.venv/bin/python src/run_v5.py pipeline --config configs/v5.yaml
.venv/bin/python src/run_v5.py run --family warehouse --seed 500000
.venv/bin/python -m unittest discover -s tests -v
```

Inference from the committed checkpoint does not require retraining:

```bash
.venv/bin/python src/run_v5.py run --family warehouse --seed 500000 --checkpoint checkpoints/v5/best_model.pt
```
