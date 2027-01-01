# Simulation V5.1 Experiment Report

## Summary

V5.1 is a wait/reroute and stress-safety iteration of V5 Learned Adaptive
Autonomy. It preserves V1-V5 results and the independent V4 physical safety
hard gate. The result is mixed but directionally improved: learned V5.1 has higher
utility, more inspections, less wait, and no observed collisions versus the
V5 learned rerun on held-out procedural missions, while still waiting much
longer than maximum-information reroute-first.

## Diagnosis of V5

The V5 audit found several train/closed-loop mismatches:

1. Counterfactual generation truncated the candidate list to five actions,
   while closed-loop control exposed up to six movement targets plus WAIT,
   DEFER, ESCALATE, and STOP. WAIT was present in about half of training
   decision groups and STOP in only about 6%, yet both were available in
   every closed-loop decision.
2. Training decisions were sampled at most 16 times per mission, beginning
   after two minutes and usually outside sustained blockage. Closed-loop
   learned decisions occurred 38-81 times per mission in evaluation suites,
   including states reached by repeatedly choosing WAIT or STOP.
3. WAIT and STOP were chosen in 20% and 5% of procedural-ID learned
   decisions, and together in 57% of stress-blockage decisions. A WAIT
   cleared the current target, so the controller could choose it again after
   the forced wait expired.
4. There was no explicit REROUTE, PULL_ASIDE, REVISIT, or short YIELD
   candidate in the learned action set. The model could only pick another
   frontier/checkpoint and let the physical layer yield.
5. The 180-second hybrid-continuation label diluted the first action. A
   WAIT label included productive hybrid movement after the wait, while the
   reward priced one minute of waiting at only 0.55 utility, equivalent to
   about 31 metres of travel at the distance weight.
6. Many recorded V5 "safety overrides" were out-of-distribution model
   fallbacks, not rejected unsafe proposals. Unsafe proposals averaged
   roughly 4-12 per learned mission depending on suite, while fallback
   entries were much more frequent. V5.1 logs these separately.
7. Hybrid cautious mode could latch through repeated safety overrides.
   Cautious mode also waited 90 seconds before rerouting and 180 seconds
   before deferring, so mode switching often preserved the wait it was
   meant to escape.
8. The candidate safety filter used one 0.55 m predicted-clearance
   threshold in normal and degraded sensing. It did not account for pose
   uncertainty, sensor radius, unknown-route fraction, or low-confidence
   route fraction.

## V5.1 changes

- Matched candidate generation for counterfactual labels and closed loop.
- Explicit REROUTE around tracked people, PULL_ASIDE, REVISIT of deferred
  checkpoints, and 15-second YIELD.
- WAIT only during a tracked conflict and never twice consecutively when a
  movement action is feasible. STOP only for imminent conflict or no
  movement option.
- Targeted iterative data from learned-V5, learned-V5.1, hybrid, hybrid
  V5.1, max-info, risk-aware, and exploratory behavior, with half of
  ordinary missions replaced by stress scenarios and denser sampling of
  conflict/waiting/high-uncertainty states.
- 240-second counterfactual horizon with hybrid-V5.1 continuation.
- Wait-calibrated reward: wait 1.45/min, time 0.35/min, distance
  0.012/m, inspection 14, information 0.025/m2, near miss 4,
  intervention 5, safety stop 2, collision 150. Evaluation utility remains
  the original V5 utility for comparability.
- Robust standardized-feature clipping and validation-regret checkpoint
  selection.
- Candidate safety clearance increases with pose uncertainty and degraded
  sensor radius; degraded-sensing routes with excessive unknown or
  low-confidence cells are rejected.
- Hybrid V5.1 uses shorter dwell/cooldown, less cautious latching, stronger
  wait-rate pressure toward reroute mode, and earlier reroute/defer timing
  while preserving invariant physical yield/desired-distance parameters.

## Data, training, and evaluation

Targeted generation produced 11,926 counterfactual examples, 2,250 decision
groups, 162 unique environments/missions, and 31 collision rollouts in
2,426 seconds (4.92 examples/second, three workers). Splits were train
7,011, validation 1,749, test 1,771, and OOD 1,395. Behavior policies were
learned V5, learned V5.1 with the V5 checkpoint, hybrid, hybrid V5.1,
max-info, risk-aware, and exploratory. About 61% of examples came from
hard states and 44% from stress scenarios. Action counts included 661
REROUTE, 633 PULL_ASIDE, 881 YIELD, 798 WAIT, 516 STOP, and 61 REVISIT
examples.

Training variants compared old V5 relabelled data, new targeted data, and
mixtures. Closed-loop validation on separate seeds selected new-data-only
training with ranking weight 0.75 and learning rate 0.0008. The selected
121,345-parameter checkpoint is `checkpoints/v5_1/best_model.pt`.
Validation pairwise ranking accuracy was 0.615 with mean decision regret
5.37; test ranking accuracy was 0.594 with regret 6.26. Histogram gradient
boosting remained competitive on offline test ranking, so the MLP advantage
is not established by offline metrics alone.

Final evaluation ran 1,008 paired missions: seven policies across reused
V5 procedural/original/OOD/stress suites and fresh procedural/original/OOD/
stress suites. Model and controller selection used validation seeds, not
the final suites. Headline means were independently recomputed from
`results/v5_1/final-evaluation-missions.csv` and matched the JSON summary.

### Held-out procedural in-distribution

| Policy | Utility | Coverage | Inspected | Distance | Wait | Near misses | Collisions | Safety pass | Interventions | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest + wait | 109.4 | 82.2% | 14.3 | 473 m | 19.9 min | 0.39 | 0.056 | 94.4% | 2.67 | 0.0 |
| Max info + reroute | 134.5 | 91.0% | 16.1 | 760 m | 13.1 min | 2.22 | 0.000 | 100% | 2.67 | 0.0 |
| Risk-aware | 106.8 | 85.8% | 15.1 | 567 m | 11.8 min | 0.78 | 0.056 | 94.4% | 3.22 | 0.0 |
| Hybrid V5 | 84.1 | 82.6% | 14.6 | 541 m | 13.2 min | 0.72 | 0.056 | 94.4% | 3.50 | 0.0 |
| Hybrid V5.1 | 100.8 | 82.1% | 14.7 | 678 m | 8.7 min | 0.44 | 0.056 | 94.4% | 2.89 | 0.0 |
| Learned V5 rerun | 126.9 | 88.5% | 13.8 | 456 m | 31.4 min | 0.72 | 0.111 | 88.9% | 1.28 | 0.0 |
| Learned V5.1 | 154.1 | 89.3% | 14.8 | 453 m | 26.2 min | 1.39 | 0.000 | 100% | 2.00 | 9.2 |

Paired learned V5.1 minus learned V5 rerun: utility +27.3 (95% CI -5.5 to
+59.7), distance -2.9 m (CI -85.9 to +75.3), wait -5.2 min (CI -14.3 to
+3.5), coverage +0.9 percentage points, inspected +1.8 (CI +0.1 to +3.7),
near misses +0.67, collisions -0.111/mission.

Paired learned V5.1 minus max-info: utility +19.7 (CI -19.0 to +71.7),
distance -307 m (CI -495 to -152), wait +13.1 min (CI +3.9 to +21.7),
coverage -1.6 percentage points, inspected -0.6, near misses -0.83.

### Generalization and stress

Learned V5.1 utility versus learned V5 rerun and max-info:

| Suite | Learned V5.1 | Learned V5 rerun | Max info | V5.1 wait | V5.1 collisions |
|---|---:|---:|---:|---:|---:|
| Original V4 | 162.4 | 180.3 | 185.6 | 15.4 min | 0.000 |
| Fresh original V4 | 201.5 | 179.6 | 203.0 | 10.2 min | 0.000 |
| OOD | 195.2 | 186.2 | 204.2 | 7.5 min | 0.000 |
| Fresh OOD | 181.1 | 168.7 | 190.2 | 16.6 min | 0.000 |
| Fresh procedural | 151.1 | 118.6 | 134.1 | 26.1 min | 0.000 |
| Stress blockage | 113.1 | 68.3 | 24.2 | 33.1 min | 0.000 |
| Stress combined | 41.9 | -22.6 | 83.0 | 43.4 min | 0.000 |
| Stress high humans | 95.3 | 74.1 | 149.6 | 39.4 min | 0.000 |
| Stress localization | 73.4 | 47.5 | 74.1 | 34.1 min | 0.000 |
| Stress sensor | 67.4 | 57.7 | 116.7 | 40.8 min | 0.000 |
| Fresh stress combined | 44.2 | 30.5 | 82.0 | 43.6 min | 0.000 |
| Fresh stress high humans | 89.2 | 32.6 | 60.4 | 44.5 min | 0.000 |
| Fresh stress localization | 154.4 | 104.8 | 82.6 | 29.5 min | 0.000 |
| Fresh stress sensor | 69.5 | 72.0 | 97.0 | 22.7 min | 0.000 |

Learned V5.1 had zero observed collisions in all 144 final missions.
Hybrid V5.1 improved procedural utility and wait versus hybrid V5, but
still had collisions in procedural and some fresh stress suites. Safety
overrides in the CSV count rejected candidate actions at decision time;
model fallbacks are logged separately. Learned V5.1 inference latency was
about 1.5 ms mean on procedural missions in worker processes, with p95
about 1.4 ms; first-call import effects can raise means in some suites.

The V5 learned rerun does not exactly reproduce the original V5 table.
The simulator has process-level hash-order sensitivity in set iteration and
tie-breaking, so exact mission trajectories can vary across worker
processes even with the same nominal seeds. Paired comparisons in this
report use the same V5.1 evaluation run for every policy.

## Limitations

- V5 final suites are reused for paired comparison with V5. Model and
  controller selection use separate validation seeds; fresh procedural,
  OOD, original-layout, and stress suites are also reported.
- Counterfactual labels still use one stochastic future per candidate.
- Utility weights remain explicit planning choices.
- Simulation results do not establish field readiness or intrinsic model
  safety. The independent safety shield remains authoritative.
