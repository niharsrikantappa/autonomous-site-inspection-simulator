# Simulation V5.6 experiment report: pace-aware KPI recovery

## Verdict

Negative result: **3 of 8 KPI gates pass** on the 144 paired core
missions. Learned V5.6 kept zero observed collisions in every suite
and reduced distance to 437 m, but utility fell to 141.8, wait rose
to 27.0 minutes, coverage fell to 85.2%, inspections fell to 14.6,
and near misses were 1.09/mission. V5.4 remains the utility/distance
champion and V5.5 remains the balanced wait/coverage/safety
challenger. V5.6 should not replace either champion.

## KPI gate table (144 paired core missions)

| KPI | Gate | V5.6 | Pass |
|---|---:|---:|---|
| Collisions/mission | 0 | 0.000 | yes |
| Near misses/mission | <= 1.08 | 1.09 | **no** |
| Utility | >= 148.4 | 141.8 | **no** |
| Distance | <= 470 m | 437 m | yes |
| Wait | <= 22.5 min | 27.0 min | **no** |
| Coverage | >= 87.5% | 85.2% | **no** |
| Inspected | >= 15.0 | 14.6 | **no** |
| Deferrals/mission | <= 5.0 | 3.6 | yes |

Stretch gates: distance <= 450 m passes; utility >= 150, wait
<= 21.5 min, coverage >= 88%, and near misses <= 1.00 do not.
Statistical bar not met: paired wait versus V5.4 is +2.4 min
(95% CI +0.4 to +4.5), so V5.6 is significantly worse on wait;
utility versus V5.4 is -6.6 (CI -14.1 to +0.4) and distance is
-2.7 m (CI -24.2 to +18.4).

## Diagnosis and changes

V5.5 missed utility, wait, and coverage narrowly with static score
penalties. V5.6 therefore fine-tuned the three-member ensemble from
V5.5 on stored V5.3 counterfactual components relabeled with distance
extra 0.028/m, deferral extra 1.10, wait extra 0.55/min, inspection
extra 0.70, and coverage extra 0.0045/m2 for the selected variant.
The controller routes pressure by observable mission pace: accumulated
wait versus a 22.5-minute budget, travelled distance versus a 470 m
budget, belief-known fraction versus elapsed time, late completion
pressure, and route-efficiency bonuses. Candidate generation, safety
shield, clearance, yield distance, TTC logic, candidate safety filter,
and collision definitions are invariant.

Selection used a larger disjoint validation set than V5.5: 90
missions/policy (36 procedural, 45 stress, 9 OOD), paired against
V5.4/V5.5, with KPI-margin shortfall penalties. Nine predefined
variants were evaluated. Four controller-only round-2 variants were
then added after validation diagnostics and selected on the same
validation suites before any final evaluation; none beat the selected
pace_balanced variant (validation utility 135.9, coverage 82.8%,
distance 484 m, wait 27.6 min, near misses 1.02, collisions 0).
Validation champions were V5.4 utility 133.4/wait 28.1 and V5.5
utility 133.5/wait 25.4, so validation already warned that wait was
not recovered; the score rewarded utility/coverage/near-miss gains
enough to select pace_balanced anyway. That selection tradeoff did
not generalize to the core benchmark.

## Final benchmark

1,800 missions: 144 core paired missions/policy plus 36 fresh56
missions/policy (procedural, OOD, combined stress), ten policies.
Unchanged policies on core suites reuse exact V5.5 rows because the
simulator is deterministic; V5.6 ran live on core and fresh56, and
every policy ran live on fresh56.

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 121.7 | 81.7% | 13.7 | 499 m | 24.9 min | 0.58 | 0.021 |
| Max info + reroute | 134.2 | 89.3% | 15.2 | 737 m | 13.2 min | 2.15 | 0.007 |
| Risk-aware | 127.8 | 85.3% | 14.5 | 528 m | 20.3 min | 0.95 | 0.021 |
| Hybrid V5.1 | 124.9 | 85.7% | 14.6 | 604 m | 18.0 min | 1.28 | 0.021 |
| Learned V5.1 | 137.1 | 85.7% | 14.7 | 470 m | 24.9 min | 1.10 | 0.000 |
| Learned V5.2 | 99.4 | 79.2% | 13.3 | 667 m | 26.1 min | 1.40 | 0.000 |
| Learned V5.3 | 135.8 | 87.5% | 15.0 | 528 m | 21.5 min | 1.12 | 0.000 |
| Learned V5.4 | 148.4 | 85.8% | 14.8 | 440 m | 24.5 min | 1.08 | 0.000 |
| Learned V5.5 | 148.0 | 87.0% | 15.2 | 465 m | 22.7 min | 0.93 | 0.000 |
| Learned V5.6 | 141.8 | 85.2% | 14.6 | 437 m | 27.0 min | 1.09 | 0.000 |

Paired V5.6 minus V5.5: utility -6.3 (CI -15.3 to +3.7), coverage
-1.8 points, inspected -0.51 (CI -0.98 to -0.06), distance -27.6 m
(CI -53.9 to -1.9), wait +4.2 min (CI +1.8 to +6.7), near misses
+0.16, collisions 0, deferrals +1.0.

Fresh56 suites (36 missions/policy) were worse: V5.6 utility 108.0,
coverage 84.0%, inspected 13.9, distance 349 m, wait 35.6 min, near
misses 1.33, collisions 0, versus V5.5 utility 131.3 and V5.4 utility
134.2. Paired fresh utility versus V5.4 is -26.2 (CI -52.7 to -3.7).

Near misses by suite for V5.6 ranged from 0.42 to 3.00; collisions
were zero in every core and fresh56 suite, including OOD and combined
stress. Diagnostics on core: model fallbacks 0.0/mission, pruned
candidates and rejected candidates remain logged in the final CSV,
deferrals 3.6/mission. Shadow comparison on 288 held-out decision
groups: 92.7% top-action agreement with V5.5 and mean chosen exposure
0.769 versus 0.779.

## Limitations

This is a negative frontier result, not a gate pass. Relabeled offline
counterfactuals still contain no V5.6 closed-loop states, and repeated
fine-tuning from V5.5 may have degraded the champion trunk; variant
utility varied widely on validation (113.5 to 137.0). Round-2 variants
were motivated by validation diagnostics, although final suites were
not used for selection. Human prediction remains constant-velocity.
Zero observed collisions in 180 V5.6 missions is not proof of zero
risk, and shielded performance is not intrinsic model safety.
Simulation-only evidence.

## Commands

```bash
.venv/bin/python src/run_v56.py run --family warehouse --seed 1064000 --checkpoint checkpoints/v5_6/best_model.pt
.venv/bin/python src/run_v56.py generate --config configs/v5_6.yaml
.venv/bin/python src/run_v56.py select --config configs/v5_6.yaml
.venv/bin/python src/run_v56.py evaluate --config configs/v5_6.yaml --checkpoint checkpoints/v5_6/best_model.pt
```
