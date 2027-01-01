# Simulation V5.3 experiment report

## Verdict

V5.3 is a qualified improvement, not a clean champion replacement. Across
144 paired final missions per policy it kept zero observed collisions,
matched learned V5.1 near misses at 1.05/mission, improved coverage and
inspections, and cut yield wait from 25.7 to 22.3 minutes. Utility was
effectively tied. The cost was distance: 523 m versus 457 m for V5.1.
V5.3 is therefore the wait/coverage challenger that meets the primary
safety and wait gates; V5.1 remains the distance and utility champion.
No safety parameter was weakened.

## Diagnosis from V5.2

V5.2 expanded the candidate set with congestion-diverse routes. That gave
the policy more ways to travel into new congestion, raised rejected
candidates to about 101/mission and fallbacks to about 17/mission in its
final benchmark, and did not generalize. V5.3 reverses that direction:
it starts from the frozen V5.1 candidate set and safety shield, prunes
movement candidates by predicted human-trajectory exposure, and caps the
tactical set at eight actions.

## Changes

- 24 observable trajectory features added to the 85 V5.1 features, for 109
  total: predicted clearance and route overlap at 15/30/60 seconds,
  arrival-time overlap, expected-wait proxy, uncertainty, crossing,
  lingering, head-on and doorway-blocking scores, predicted TTC proxy,
  exposure, and pruned-candidate count. Features use tracked humans,
  estimated pose, belief geometry, and discovered task state only.
  Leakage tests mutate hidden state while holding observable state fixed.
- Candidate pruning protects the current target, high-value checkpoint or
  revisit actions, pull-aside, and at least two movement options.
- Labels average hybrid-V5.1 and risk-aware continuations over 60/180/300
  second horizons, with a scaled full-mission blend on a hard-state subset
  and label-only penalties for repeated pull-asides, target thrashing, and
  deferral loops. Evaluation utility is unchanged.
- Three-member bootstrap ensemble initialized from V5.1 with zero-initialized
  trajectory-feature columns. Selected variant fine-tunes first and last
  layers with light pruning. Ensemble disagreement can trigger fallback to
  a risk-aware avoid-human target; uncertainty and OOD fallbacks are logged
  separately from shield rejections.
- OOD detection excludes two sparse features whose near-zero training
  variance produced max|z| above 50 without indicating an unusable state.
  Inputs remain z-clipped before inference.

## Data and compute

- 7,650 counterfactual examples, 1,645 decision groups, 15,300 rollouts,
  138 behavior missions/environments.
- Splits: train 3,894, validation 1,323, test 1,348, OOD 1,085 examples.
- Mixture: one-third ordinary procedural, two-thirds stress across
  high-human, localization, sensor, blockage, and combined conditions.
- 52 counterfactual rollouts ended in collision and were retained.
- Generation took about 4,895 seconds across two runs after a runtime
  restart; six completed shards were resumed from disk.
- Selected checkpoint: `checkpoints/v5_3/best_model.pt`, 127,489 parameters
  per ensemble member, 109 inputs, three members.

## Validation selection

Seven variants were evaluated paired against learned V5.1 on 63 disjoint
validation missions per policy (24 procedural, 9 OOD, 30 stress). Selection
hard-penalized collisions, near-miss regression, coverage/inspection loss,
shield rejections, and fallbacks before rewarding utility, wait, and
distance. Final suites were not used for tuning.

Selected `first_last_light` validation: utility 114.3, coverage 80.5%,
inspected 14.0, distance 468 m, wait 26.8 min, near misses 1.37,
collisions 0, rejected candidates 42.6/mission, uncertainty fallbacks
2.7/mission. Champion V5.1 on the same validation missions: utility 128.4,
coverage 80.3%, inspected 14.2, distance 423 m, wait 28.1 min, near
misses 1.63, collisions 0.

Two variants recorded one validation collision each and were rejected by
the selection score.

## Shadow comparison

On 288 held-out test decision groups with identical states and candidate
sets, V5.3 top-action agreement with V5.1 was 87.8%. Mean chosen-route
exposure fell from 0.858 to 0.755. Mean ensemble disagreement was 0.777.
Shadow actions were not executed.

## Final benchmark

1,008 paired missions, seven policies, 144 missions per policy, reusing
V5.1 suites plus fresh original/procedural/OOD/stress suites.

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 130.2 | 83.6% | 14.4 | 505 m | 24.1 min | 0.57 | 0.028 |
| Max info + reroute | 132.0 | 88.3% | 15.3 | 733 m | 13.9 min | 2.00 | 0.021 |
| Risk-aware | 142.7 | 86.1% | 14.9 | 559 m | 19.9 min | 0.88 | 0.028 |
| Hybrid V5.1 | 143.1 | 88.1% | 15.4 | 648 m | 15.4 min | 1.31 | 0.035 |
| Learned V5.1 | 146.0 | 86.3% | 15.1 | 457 m | 25.7 min | 1.05 | 0.000 |
| Learned V5.2 | 110.0 | 80.0% | 13.7 | 676 m | 26.1 min | 1.57 | 0.000 |
| Learned V5.3 | 145.9 | 88.3% | 15.4 | 523 m | 22.3 min | 1.05 | 0.000 |

Paired V5.3 minus V5.1 overall: utility -0.2 (95% CI -10.6 to +11.1),
coverage +2.0 points (CI -0.3 to +4.5), inspected +0.33 (CI -0.11 to
+0.81), distance +66 m (CI +34 to +101), wait -3.4 min (CI -5.9 to -1.0),
near misses 0.00 (CI -0.24 to +0.23), collisions 0.

Paired V5.3 minus V5.2: utility +35.9, coverage +8.3 points, inspected
+1.69, distance -153 m, wait -3.8 min, near misses -0.52, collisions 0.

Diagnostics for V5.3: 121.8 learned decisions/mission, 33.8 rejected
candidates/mission, 6.1 uncertainty fallbacks/mission, 0 OOD fallbacks,
52.7 pruned candidates/mission, mean ensemble disagreement 0.52, mean
inference latency 2.22 ms. Rejected candidates and fallbacks are both
below V5.1 and far below V5.2 diagnostics.

Near misses by suite for V5.3 ranged from 0.25/mission on reused original
V4 layouts to 2.33/mission on reused high-human stress. Combined stress
remained hard: 2.17 near misses/mission fresh and 1.17 reused, with wait
near 40 minutes. Zero observed collisions in 144 missions is not proof of
zero risk, and shielded performance is not intrinsic model safety.

## Limitations

- Distance regressed materially versus V5.1; utility did not improve.
- Wait remains far above max-info and hybrid policies, which trade wait
  for distance, near misses, or collisions.
- Trajectory prediction is constant-velocity with uncertainty growth, not
  learned human intent.
- Checkpoint deferrals rose to 13.1/mission versus 6.1 for V5.1.
- Results are simulation-only with reciprocal human avoidance; no field,
  hardware, ROS 2/Nav2 physics, or production autonomy claim follows.

## Commands

```bash
.venv/bin/python src/run_v53.py run --family warehouse --seed 1021000 --checkpoint checkpoints/v5_3/best_model.pt
.venv/bin/python src/run_v53.py generate --config configs/v5_3.yaml
.venv/bin/python src/run_v53.py select --config configs/v5_3.yaml
.venv/bin/python src/run_v53.py evaluate --config configs/v5_3.yaml --checkpoint checkpoints/v5_3/best_model.pt
```
