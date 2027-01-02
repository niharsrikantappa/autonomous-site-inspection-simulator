# Simulation V5.7 experiment report: closed-loop counterfactuals

## Verdict

Negative KPI result, with a real recovery from V5.6: **5 of 8 KPI
gates pass** on the 144 paired core missions. Learned V5.7 kept zero
observed collisions in every core and fresh57 suite, improved utility
to 146.7 from V5.6's 141.8, cut wait to 23.2 minutes from 27.0, and
raised coverage to 86.4% from 85.2%. It still misses utility, wait,
and coverage, and it does not beat V5.4 utility 148.4 or V5.5 utility
148.0 on core. V5.4 remains the utility/distance champion and V5.5
remains the balanced wait/coverage/safety challenger. V5.7 should not
replace either champion without a new, separately validated iteration.

The closed-loop hypothesis is partly supported. Fresh57 utility is
136.1 versus V5.5 129.0 and V5.4 114.8, and across all 180 final
missions/policy V5.7 utility is 144.6 versus V5.5 144.2. The core
benchmark, which is the KPI benchmark, still does not pass.

## KPI gate table (144 paired core missions)

| KPI | Gate | V5.7 | Pass |
|---|---:|---:|---|
| Collisions/mission | 0 | 0.000 | yes |
| Near misses/mission | <= 1.08 | 0.90 | yes |
| Utility | >= 148.4 | 146.7 | **no** |
| Distance | <= 470 m | 451 m | yes |
| Wait | <= 22.5 min | 23.2 min | **no** |
| Coverage | >= 87.5% | 86.4% | **no** |
| Inspected | >= 15.0 | 15.1 | yes |
| Deferrals/mission | <= 5.0 | 2.6 | yes |

Stretch gates: distance <= 450 m misses by 1 m and near misses
<= 1.00 passes; utility >= 150, wait <= 21.5 min, and coverage
>= 88% do not pass.

Paired core differences are not statistically decisive against the
champions. V5.7 minus V5.5: utility -1.3 (95% CI -7.2 to +4.2),
coverage -0.6 points (CI -2.1 to +0.6), distance -13.5 m
(CI -29.4 to +0.8), wait +0.4 min (CI -0.8 to +1.6), near misses
-0.03 (CI -0.13 to +0.09), collisions 0. V5.7 minus V5.4: utility
-1.6 (CI -10.2 to +6.0), coverage +0.5 points, distance +11.4 m,
wait -1.4 min, near misses -0.17, collisions 0, interventions
+0.44/mission (CI +0.12 to +0.78).

## Diagnosis and changes

V5.4, V5.5, and V5.6 repeatedly relabeled stored V5.3
counterfactuals. Their training states came from V5.1, V5.2, hybrid,
heuristic, and exploratory behavior, with hybrid/risk continuations.
V5.7 changes the data distribution instead of adding another pace or
score-routing layer.

The controller is the V5.5 controller with a new ensemble. Candidate
generation, safety shield, clearance, yield distance, TTC logic,
candidate safety filter, WAIT/STOP masking, and collision definitions
are invariant. Observable features only are used; no hidden layout,
undiscovered checkpoint, true human state, true pose, or latent future
is a model input.

Closed-loop dataset:

- 108 behavior missions: train 60, validation 18, test 18, OOD 12.
- 4,978 candidate examples, 1,080 decision groups, 9,956
  counterfactual rollouts.
- Split examples: train 2,762, validation 837, test 827, OOD 552.
- Behavior examples: learned V5.5 3,026, learned V5.4 1,039,
  exploratory interventions from V5.5 states 913.
- Stress examples: none 2,219, high humans 734, localization 732,
  sensor 498, blockage 386, combined 409.
- Hard-state examples: 2,945 (59.2%), targeted at human conflict/TTC,
  waiting, recent wait, wait pace above budget, coverage deficit, late
  discovered work, pose uncertainty, and multiple human tracks.
- Every feasible candidate was continued under V5.5 with weight 0.65
  and V5.4 with weight 0.35. Horizons were 60/180/300 seconds weighted
  0.25/0.35/0.40, with full-mission return blended at 15% on a
  hard-state subset.
- Direct label weights: inspection 14.5, information 0.032/m2,
  time 0.35/min, distance 0.030/m, wait 2.35/min, intervention 5.0,
  near miss 5.5, deferral 1.00, safety stop 2.5, collision 175,
  pull-aside 0.45, target switch 0.20.
- Two counterfactual rollouts contained collisions and received the
  collision penalty. Behavior missions themselves had zero collisions.
- Generation took 4,472.9 seconds with three workers, about
  1.11 examples/second. Shards are resumable and gitignored; the
  manifest is retained in `results/v5_7/dataset-manifest.json`.

Feature drift versus V5.3 was material but not extreme. Largest
standardized mean shifts were mode_risk 0.72, pruned candidate count
0.54, mode_info 0.49, previous yield 0.31, remaining fraction 0.30,
elapsed fraction 0.30, strategy switches 0.28, discovered count 0.28,
near misses 0.26, and interventions 0.25. This supports the
distribution-shift diagnosis: champion closed-loop states are earlier,
less mode-switched, and less intervention-heavy than the offline V5.3
state mix.

Training used a three-member ensemble initialized from V5.5,
decision-group bootstrap, hard-state weight 1.35, ranking weight 0.85,
and L2-SP anchoring to champion weights. Nine predefined variants were
selected on 90 disjoint validation missions/policy: 36 procedural,
45 stress, and 9 OOD, paired against V5.4/V5.5 with KPI-margin
shortfall penalties and a collision hard penalty.

Validation results showed severe fine-tuning instability:

| Variant | Utility | Coverage | Distance | Wait | Near | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| closed_base | 131.6 | 81.0% | 411 m | 31.8 | 1.43 | 3.82 |
| closed_calm | 133.1 | 79.5% | 438 m | 32.7 | 1.40 | 4.48 |
| closed_last | 144.2 | 83.0% | 442 m | 30.2 | 1.19 | 2.33 |
| closed_replay | 130.2 | 81.7% | 421 m | 31.2 | 1.32 | 4.93 |
| closed_wait | 133.7 | 81.3% | 424 m | 32.9 | 1.20 | 3.18 |
| closed_coverage | 131.7 | 84.2% | 454 m | 29.4 | 1.21 | 4.64 |
| closed_distance | 143.2 | 83.0% | 441 m | 30.3 | 1.32 | 3.29 |
| closed_hard | 138.3 | 81.9% | 434 m | 31.0 | 1.50 | 2.87 |
| closed_all | 144.5 | 83.6% | 412 m | 30.8 | 1.27 | 0.01 |
| V5.4 champion | 141.5 | 81.5% | 411 m | 31.6 | 1.03 | 0.14 |
| V5.5 champion | 140.6 | 82.7% | 427 m | 31.5 | 1.30 | 1.40 |

First/last-layer variants mostly degraded the champion. Last-layer-only
and all-layer low-learning-rate anchored variants were the top two and
were separated by less than one score point. A confirmation round
therefore added 90 paired missions/policy on disjoint seeds for
closed_last, closed_all, V5.4, and V5.5 before any final evaluation.
Combined 180 validation missions/policy selected closed_last:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.4 | 142.8 | 83.8% | 14.8 | 435 m | 28.5 | 0.94 | 0.006 |
| V5.5 | 145.7 | 85.2% | 15.1 | 467 m | 26.8 | 1.12 | 0.000 |
| closed_last | 149.9 | 85.7% | 15.2 | 466 m | 26.4 | 1.02 | 0.000 |
| closed_all | 140.2 | 84.3% | 14.7 | 434 m | 28.9 | 1.21 | 0.000 |

Selected closed_last training: last-layer only, learning rate 0.00025,
anchor weight 0.002, member best epochs 3, 3, and 19. Held-out
closed-loop validation ranking accuracy was 0.612, mean decision
regret 3.04, MAE 8.40. Test ranking accuracy was 0.625, regret 1.59,
MAE 8.45. Label noise remains high.

Same-state shadow analysis on 180 held-out test decision groups found
100% raw top-action agreement with V5.5 and identical mean chosen
exposure 0.688. Closed-loop differences therefore come mainly from
score margins interacting with controller penalties, hysteresis,
uncertainty fallback, and state evolution, not from a wholesale change
in raw argmax preferences on sampled test states.

## Final benchmark

1,980 missions: 144 core paired missions/policy plus 36 fresh57
missions/policy (procedural, OOD, combined stress), eleven policies.
Unchanged policies on core suites reuse exact V5.6 core rows because
the simulator is deterministic and fresh56 rows are excluded; V5.7 ran
live on core, and every policy ran live on fresh57.

Core benchmark:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 121.7 | 81.7% | 13.7 | 499 m | 24.9 | 0.58 | 0.021 |
| Max info + reroute | 134.2 | 89.3% | 15.2 | 737 m | 13.2 | 2.15 | 0.007 |
| Risk-aware | 127.8 | 85.3% | 14.5 | 528 m | 20.3 | 0.95 | 0.021 |
| Hybrid V5.1 | 124.9 | 85.7% | 14.6 | 604 m | 18.0 | 1.28 | 0.021 |
| Learned V5.1 | 137.1 | 85.7% | 14.7 | 470 m | 24.9 | 1.10 | 0.000 |
| Learned V5.2 | 99.4 | 79.2% | 13.3 | 667 m | 26.1 | 1.40 | 0.000 |
| Learned V5.3 | 135.8 | 87.5% | 15.0 | 528 m | 21.5 | 1.12 | 0.000 |
| Learned V5.4 | 148.4 | 85.8% | 14.8 | 440 m | 24.5 | 1.08 | 0.000 |
| Learned V5.5 | 148.0 | 87.0% | 15.2 | 465 m | 22.7 | 0.93 | 0.000 |
| Learned V5.6 | 141.8 | 85.2% | 14.6 | 437 m | 27.0 | 1.09 | 0.000 |
| Learned V5.7 | 146.7 | 86.4% | 15.1 | 451 m | 23.2 | 0.90 | 0.000 |

Fresh57 suites, 36 missions/policy:

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned V5.1 | 137.4 | 86.0% | 15.3 | 407 m | 23.2 | 1.06 | 0.000 |
| Learned V5.3 | 131.1 | 86.9% | 15.1 | 464 m | 20.5 | 1.03 | 0.000 |
| Learned V5.4 | 114.8 | 82.3% | 14.1 | 385 m | 22.2 | 0.78 | 0.000 |
| Learned V5.5 | 129.0 | 82.5% | 14.4 | 388 m | 26.6 | 1.19 | 0.000 |
| Learned V5.6 | 137.6 | 85.9% | 14.3 | 387 m | 29.4 | 1.06 | 0.000 |
| Learned V5.7 | 136.1 | 83.0% | 14.5 | 388 m | 27.6 | 1.33 | 0.000 |

Paired fresh57 V5.7 minus V5.5: utility +7.1 (CI -2.4 to +22.9),
coverage +0.6 points, distance +0.3 m, wait +1.0 min, near misses
+0.14, collisions 0. Paired fresh57 V5.7 minus V5.4: utility +21.3
(CI -14.7 to +68.9), wait +5.4 min (CI +0.7 to +10.5), near misses
+0.56 (CI +0.14 to +1.00), collisions 0. Fresh57 is small and
stress-heavy; it does not override the core KPI result.

Safety diagnostics: V5.7 collisions were zero in every core and
fresh57 suite, including OOD and combined stress. Core near misses
were 0.90/mission, safety stops 8.11/mission, model fallbacks
1.88/mission, rejected unsafe candidates 48.0/mission, pruned
candidates 26.6/mission, and ensemble disagreement 1.19. Fresh57 near
misses rose to 1.33/mission, with fallbacks 0.64/mission and safety
stops 7.81/mission. Zero observed collisions in 180 V5.7 final
missions is a sample result, not proof of zero risk or field safety.

## Limitations

This is a negative KPI result. Closed-loop data improved the frontier
relative to V5.6 and fresh57 utility, but core utility, wait, and
coverage still miss. Training data are much smaller than V5.3:
2,762 train examples from 60 missions, with 59.2% hard states and a
stress-heavy mix. Continuations under V5.5/V5.4 can entrench champion
bias. Variant outcomes varied from utility 130.2 to 144.5 on the same
validation suites, and closed_all collapsed on confirmation after
nearly winning initial validation. Fine-tuning instability remains the
main risk.

No second DAgger round was run. Confirmation already justified the
selected checkpoint before final evaluation; using final core/fresh57
results to choose another round or variant would contaminate the
benchmark. A future iteration should predefine a larger closed-loop
round from the selected policy, more train missions, seed-averaged
ensembles, and a separate confirmation block before final evaluation.

Human prediction remains constant-velocity. Shielded performance is
not intrinsic model safety. Simulation-only evidence.

## Commands

```bash
.venv/bin/python src/run_v57.py run --family warehouse --seed 1078000 --checkpoint checkpoints/v5_7/best_model.pt
.venv/bin/python src/run_v57.py generate --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py select --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py confirm --config configs/v5_7.yaml
.venv/bin/python src/run_v57.py evaluate --config configs/v5_7.yaml --checkpoint checkpoints/v5_7/best_model.pt
```
