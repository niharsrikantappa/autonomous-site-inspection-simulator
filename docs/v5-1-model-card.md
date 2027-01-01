# Simulation V5.1 Model Card

## Model

Action-conditioned MLP utility estimator for tactical robot exploration and
inspection decisions in the V4 belief-state simulator.

- Checkpoint: `checkpoints/v5_1/best_model.pt`
- Architecture: 85 -> 256 -> 256 -> 128 -> 1
- Parameters: 121,345
- Output: estimated downstream mission utility for one candidate action,
  not a success probability and not a safety certification

## Intended use

Research comparison of learned tactical action selection against fixed and
hybrid heuristics inside this simulator, behind an independent candidate
safety filter and physical safety layer.

## Not intended for

Real robot control, field deployment, safety assurance, or claims about
production autonomy. Simulation results do not establish readiness.

## Training data

11,926 targeted counterfactual examples from 162 behavior missions,
including learned-policy visited states, high-wait/blockage states, and
localization/sensor/high-human/combined stress. Candidate generation and
WAIT/STOP masking match closed-loop V5.1 control. Features are observable
belief/track/task/candidate/history state only; hidden layout, undiscovered
checkpoints, true humans/futures, true pose, true localization error, and
reachable denominators are excluded and covered by the V5 leakage test.

## Performance

Validation pairwise ranking accuracy 0.615; test ranking accuracy 0.594.
Closed-loop learned V5.1 improved utility, inspections, wait, and observed
collisions versus the V5 learned rerun on held-out procedural missions,
but still waits much longer than maximum-information reroute-first and
underperforms it on several stress suites. Zero observed collisions in
144 final learned V5.1 missions is a sample result, not proof of zero risk.

## Safety

Candidate safety clearance increases with pose uncertainty and degraded
sensor radius; degraded routes with excessive unknown or low-confidence
cells are rejected. The V4 physical safety layer remains authoritative.
Any collision stops the mission and fails the hard safety gate. Performance
is shielded performance, not intrinsic model safety. Model fallbacks and
rejected unsafe candidates are logged separately.

## Limitations and risks

Wait-heavy behavior under stress, distribution shift, one stochastic future
per counterfactual candidate, fixed grid geometry, simulated
humans/sensing/localization, small stress suites, utility-weight
sensitivity, and process-level hash-order trajectory variance. Monitor
fallback rate, rejected candidates, wait, coverage, inspections, near
misses, collisions, and OOD feature drift before further iteration.
