# Simulation V5.4 experiment report: distance recovery

## Verdict

Distance recovery achieved; wait/coverage partially traded back. Across
144 paired final missions per policy, learned V5.4 kept zero observed
collisions, travelled 440 m (below V5.1's 470 m and V5.3's 528 m), and
reached the highest mean utility (148.4). Wait returned to 24.5 minutes,
near V5.1's 24.9 and above V5.3's 21.5, and coverage was 85.8% versus
V5.3's 87.5%. V5.4 is the utility/distance/safety champion; V5.3 remains
the wait/coverage challenger.

## Diagnosis of V5.3 distance regression

V5.3 cut wait but travelled 523 m versus V5.1's 457 m on its final
suites. Checkpoint deferrals doubled (6.1 to 13.1/mission), pull-asides
and reroutes rose, and trajectory-exposure pruning (52.7
candidates/mission) plus the exposure penalty steered the robot toward
farther low-exposure targets whose revisit loops repaid the wait saving
in metres. On V5.4 final suites the same pattern is sharper: V5.3
deferrals 16.8/mission versus V5.1's 7.0.

## Changes

Safety shield, clearance, yield distance, TTC logic, candidate safety
filter, and collision definitions are invariant from V5.1/V5.3.

- Distance-aware pruning: exposure pruning no longer removes nearby
  efficient candidates; far detours into congestion are still pruned.
  Pruned candidates fell to 26.5/mission.
- Explicit adjusted-score penalties: 0.020 per estimated metre and
  1.25 per DEFER action; deferral budget of 8 masks DEFER while
  movement is feasible. Deferrals fell to 2.5/mission.
- Stronger target commitment (hysteresis 0.85) and
  efficiency-weighted uncertainty fallback. Fallbacks fell to
  0.17/mission; rejected candidates 46.1/mission.
- Training labels relabeled from stored V5.3 counterfactual components
  (7,650 examples, 138 missions): extra distance weight 0.030/m and
  extra deferral weight 1.50, wait weight unchanged. Three-member
  ensemble initialized from V5.3 members, first/last-layer fine-tuning
  with decision-group bootstrap. No new rollouts were generated.
- Selection on disjoint validation seeds (54 missions/policy, paired
  vs V5.1/V5.3) with collision, near-miss, wait, coverage, and
  inspection constraint penalties, then utility - 2.5*wait -
  0.08*distance. Selected variant: dist_base_calm. One variant
  (dist_base) had a validation collision and was penalized out.

## Final benchmark

1,152 paired missions, eight policies, 144 missions/policy: reused
original/procedural/OOD/stress suites plus fresh suites. Selection used
separate validation seeds; final suites were not used for tuning.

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

Paired V5.4 minus V5.1: utility +11.3 (95% CI +1.4 to +21.6), distance
-29.7 m (CI -56.3 to -4.8), wait -0.4 min (CI -2.7 to +2.0), coverage
+0.1 points, inspected +0.10, near misses -0.03, collisions 0,
interventions -0.35, deferrals -4.4.

Paired V5.4 minus V5.3: utility +12.5 (CI +3.2 to +21.9), distance
-88.1 m (CI -122.5 to -55.0), wait +3.0 min (CI +0.8 to +5.2), coverage
-1.7 points, inspected -0.18, near misses -0.04, collisions 0,
deferrals -14.3.

Near misses by suite (V5.4): original 0.75, fresh original 0.33,
procedural 0.56, fresh procedural 1.17, OOD 0.25, fresh OOD 0.50,
stress blockage 1.33, fresh blockage 1.33, combined 1.67, fresh
combined 2.83, high humans 2.33, fresh high humans 1.17, localization
2.33, fresh localization 1.00, sensor 1.33, fresh sensor 1.67.
Collisions were zero in every suite.

Shadow comparison on 288 held-out decision groups (model scores only,
without controller penalties): 83.0% top-action agreement with V5.1,
mean chosen exposure 0.777 versus 0.858, DEFER chosen 4 times versus 9.

## Limitations

Wait and coverage regressed versus V5.3; the frontier moved rather than
dominating. Labels are relabeled V5.3 counterfactuals, so no new
closed-loop states from V5.4 behavior were trained on. Human prediction
remains constant-velocity. Zero observed collisions in 144 missions is
not proof of zero risk, and shielded performance is not intrinsic model
safety. Simulation-only evidence.

## Commands

```bash
.venv/bin/python src/run_v54.py run --family warehouse --seed 1041000 --checkpoint checkpoints/v5_4/best_model.pt
.venv/bin/python src/run_v54.py generate --config configs/v5_4.yaml
.venv/bin/python src/run_v54.py select --config configs/v5_4.yaml
.venv/bin/python src/run_v54.py evaluate --config configs/v5_4.yaml --checkpoint checkpoints/v5_4/best_model.pt
```
