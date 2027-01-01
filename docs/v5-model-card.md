# Simulation V5 Model Card

## Model

Action-conditioned MLP utility estimator for tactical robot exploration and
inspection decisions in the V4 belief-state simulator.

- Checkpoint: `checkpoints/v5/best_model.pt`
- Architecture: 85 -> 256 -> 256 -> 128 -> 1
- Parameters: 121,345
- Output: estimated downstream mission utility for one candidate action,
  not a success probability and not a safety certification

## Intended use

Research comparison of learned tactical action selection against fixed and
hybrid heuristics inside this simulator, behind an independent safety filter
and physical safety layer.

## Not intended for

Real robot control, field deployment, safety assurance, or claims about
production autonomy. Simulation results do not establish readiness.

## Training data

22,859 counterfactual examples from 359 procedural environments/missions,
split by environment/scenario seed range into train, validation, test, and
OOD sets. Features are observable belief/track/task/candidate/history state
only. Hidden layout, undiscovered checkpoints, true humans/futures, true
pose, true localization error, and reachable denominators are excluded and
covered by a leakage test.

## Performance

Test pairwise ranking accuracy 0.623; OOD-layout ranking accuracy 0.648.
Closed-loop learned utility was highest on held-out procedural ID missions
but with much longer waiting than maximum-information reroute-first, and it
underperformed heuristics on OOD, original V4, and stress suites.

## Safety

Candidate safety filtering rejects confidently blocked routes and routes
with predicted human clearance below 0.55 m. The V4 physical safety layer
remains authoritative. Any collision stops the mission and fails the hard
safety gate. Learned-policy collisions still occurred under localization
and sensor stress. Safety overrides are frequent, so performance is shielded
performance, not intrinsic model safety.

## Limitations and risks

Wait-heavy behavior, distribution shift, short-horizon label noise, fixed
grid geometry, simulated humans/sensing/localization, small evaluation
suites, and utility-weight sensitivity. Monitor override rate, wait time,
coverage, inspections, near misses, collisions, and OOD feature drift before
any further iteration.
