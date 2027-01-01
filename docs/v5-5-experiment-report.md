# Simulation V5.5 experiment report: wait/coverage recovery

## Verdict

Frontier moved, KPI gates not all met: **5 of 8 gates pass** on the 144
paired final missions. Learned V5.5 kept zero observed collisions in
every suite, cut wait to 22.7 minutes (V5.4: 24.5), raised coverage to
87.0% (V5.4: 85.8%) and inspections to 15.2, and reduced near misses to
0.93/mission, while distance rose to 465 m, inside the 470 m gate.
Three gates miss narrowly: utility 148.0 versus 148.4 required, wait
22.7 versus 22.5, coverage 87.0% versus 87.5%. V5.4 remains the
utility/distance champion; V5.5 is the balanced wait/coverage/safety
challenger, and it dominates V5.3 on utility, distance, near misses,
and deferrals at slightly higher wait.

## KPI gate table (144 paired final missions)

| KPI | Gate | V5.5 | Pass |
|---|---:|---:|---|
| Collisions/mission | 0 | 0.000 | yes |
| Near misses/mission | <= 1.08 | 0.93 | yes |
| Utility | >= 148.4 | 148.0 | **no** |
| Distance | <= 470 m | 465 m | yes |
| Wait | <= 22.5 min | 22.7 min | **no** |
| Coverage | >= 87.5% | 87.0% | **no** |
| Inspected | >= 15.0 | 15.2 | yes |
| Deferrals/mission | <= 5.0 | 2.5 | yes |

Stretch gates: near misses <= 1.00 passes (0.93); utility >= 150,
distance <= 450 m, wait <= 21.5 min, and coverage >= 88% do not.
Statistical bar: paired wait versus V5.4 is -1.8 min with 95% CI
-4.1 to +0.5, so the wait improvement is not statistically resolved;
utility delta -0.4 (CI -8.6 to +7.5) is a tie; distance delta
+24.9 m (CI +3.7 to +47.7) is a real, gate-bounded cost.

## Diagnosis of V5.4 wait/coverage loss

V5.4 recovered distance by collapsing deferrals to 2.5/mission
(V5.3: 16.8) with a deferral budget/penalty and stronger commitment
(hysteresis 0.85). The robot stays committed to congested targets and
pays yield wait instead of switching to productive work, and the
distance penalty discounts farther checkpoints that would raise
coverage. Wait returned to 24.5 min and coverage fell to 85.8%.

## Changes

Safety shield, clearance, yield distance, TTC logic, candidate safety
filter, and collision definitions are invariant from V5.1/V5.3/V5.4.

- Wait-aware labels relabeled from stored V5.3 counterfactual
  components (7,650 examples, 138 missions): extra wait weight
  0.35/min, distance extra 0.030/m and deferral extra 1.25 retained
  as guardrails. Three-member ensemble initialized from V5.4 members,
  first/last-layer fine-tuning with decision-group bootstrap. No new
  rollouts were generated.
- Controller: explicit expected-wait penalty from observable
  trajectory metrics, coverage/inspection bonus growing with elapsed
  mission fraction, adaptive commitment (hysteresis shrinks when the
  current target's trajectory exposure is high), congestion-aware
  deferral budget (larger near a human conflict, capped late in the
  mission), moderated distance penalty (0.034/m adjusted score), and
  a balanced fallback.
- Selection on disjoint validation seeds (54 missions/policy, paired
  vs V5.3/V5.4) with collision, near-miss, deferral-cap, distance,
  wait, coverage, and inspection constraint penalties. Nine variants
  were evaluated; a second guardrail round was added after the first
  final run showed 22.8 uncertainty fallbacks/mission, and selection
  remained on the same validation suites and score. Selected variant:
  guard_dist2 (validation utility 139.7, coverage 87%, distance
  434 m, wait 27.6 min, near misses 1.11, collisions 0, fallbacks
  4.2/mission). Final suites were not used for selection.
- The simulator is deterministic (verified by exact rerun), so
  unchanged policies on the V5.4 final suites reuse their exact
  paired rows; V5.5 ran live on every suite and every policy ran live
  on the fresh V5.5 suites.

## Final benchmark

1,620 missions: 144 core paired missions/policy (the V5.4 final
suites) plus 36 fresh V5.5 missions/policy (procedural, OOD, combined
stress), nine policies.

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

Paired V5.5 minus V5.4: utility -0.4 (95% CI -8.6 to +7.5), coverage
+1.2 points, inspected +0.36, distance +24.9 m (CI +3.7 to +47.7),
wait -1.8 min (CI -4.1 to +0.5), near misses -0.15, collisions 0,
deferrals +0.01, interventions +0.46.

Paired V5.5 minus V5.3: utility +12.2 (CI +0.9 to +23.1), coverage
-0.5 points, inspected +0.18, distance -63.2 m (CI -97.5 to -29.3),
wait +1.2 min, near misses -0.19, collisions 0, deferrals -14.3.

Fresh V5.5 suites (36 missions/policy): V5.5 utility 143.0, coverage
88.0%, inspected 14.8, distance 427 m, wait 22.9 min, near misses
0.78, collisions 0, versus V5.4 utility 129.5, coverage 86.9%,
distance 405 m, wait 24.1 min, near misses 1.00. Paired fresh utility
delta +13.5 (CI -6.3 to +38.5).

Near misses by suite (V5.5) ranged from 0.17 (OOD) to 2.17 (fresh
high humans); collisions were zero in every suite, including fresh
OOD and combined stress. Diagnostics: fallbacks 3.4/mission (first
round: 22.8), pruned candidates 26.2, rejected candidates 45.4,
safety stops 8.0, interventions 2.9, inference latency 3.0 ms mean.

Shadow comparison on 288 held-out decision groups (model scores only,
without controller penalties): 94.4% top-action agreement with V5.4,
mean chosen exposure 0.779 versus 0.777.

## Limitations

Three KPI gates miss narrowly, so this is a frontier move, not a gate
pass; the wait improvement versus V5.4 is not statistically resolved
at 144 missions. Labels are relabeled offline counterfactuals, so no
new closed-loop states from V5.5 behavior were trained on. A second
variant round was motivated by final-run fallback diagnostics,
although selection stayed on disjoint validation suites. Human
prediction remains constant-velocity. Zero observed collisions in
180 V5.5 missions is not proof of zero risk, and shielded performance
is not intrinsic model safety. Simulation-only evidence.

## Commands

```bash
.venv/bin/python src/run_v55.py run --family warehouse --seed 1054000 --checkpoint checkpoints/v5_5/best_model.pt
.venv/bin/python src/run_v55.py generate --config configs/v5_5.yaml
.venv/bin/python src/run_v55.py select --config configs/v5_5.yaml
.venv/bin/python src/run_v55.py evaluate --config configs/v5_5.yaml --checkpoint checkpoints/v5_5/best_model.pt
```
