# Simulation V5.2 Model Card

## Model

Action-conditioned MLP scoring observable state-action pairs for tactical
autonomous site-inspection decisions. Input dimension is 103: the 85 V5
belief/track/task/route/history features plus 18 V5.2 congestion features.
Architecture is 103 -> 256 -> LayerNorm/ReLU -> 256 -> ReLU -> 128 ->
ReLU -> 1.

## Intended use

Simulation research and portfolio evaluation of learned tactical
decision-making under an independent safety shield. Not intended for
real-world robot control or deployment-readiness claims.

## Training data

Targeted synthetic counterfactual rollouts from procedural and stress
environments. Features use belief, confidence, estimated pose,
pose-uncertainty proxy, human tracks, discovered task state, candidate
route summaries, congestion summaries, and controller history only. Hidden
layout geometry, undiscovered checkpoints, true human state, future events,
true pose error, and reachable-area denominators are excluded from
inference features.

## Safety

Candidate actions pass the V5.1 safety filter. Physical execution remains
under the V4 safety layer. Any collision stops the mission, records an
intervention, marks a deployment-ending failure, and fails the hard safety
gate. Shielded performance must not be described as intrinsic model safety.

## Evaluation

Validation selection used separate seeds and 33 missions per learned
variant. Selected `ft_new` validation utility was 150.5, coverage 83.2%,
inspected 15.9, distance 690 m, wait 17.3 min, near misses 0.85, and zero
collisions. Final evaluation used 1,008 paired missions across seven
policies, reused V5.1 suites, and fresh V5.2 suites.

Learned V5.2 overall final results across 144 missions were utility 98.0,
coverage 76.9%, inspected 13.0, distance 697 m, wait 26.4 min, near misses
1.62/mission, collisions 0, safety-gate pass 100%, interventions 2.67,
rejected candidate actions 101.4/mission, model fallbacks 17.2/mission,
mean inference latency 1.41 ms, and mean mission p95 latency 0.98 ms.
Held-out procedural results were utility 86.6, coverage 76.7%, inspected
13.3, distance 741 m, wait 24.5 min, near misses 1.06, collisions 0.
Fresh procedural results were utility 136.1, coverage 88.8%, inspected
15.5, distance 731 m, wait 22.4 min, near misses 1.50, collisions 0.

Versus learned V5.1 overall, V5.2 utility fell 40.2 paired, distance rose
229 m, wait rose 1.1 min with CI crossing zero, and near misses rose
0.63/mission. V5.2 therefore retained zero observed collisions but did not
generalize as a wait-reduction improvement. Do not present V5.2 as the best
learned policy; learned V5.1 remains stronger on the final benchmark.

## Limitations

Zero observed collisions in a finite simulation sample is not proof of zero
collision risk. The Wilson 95% lower bound for 144/144 safety-gate passes
is 97.4%, and small stress suites have much wider uncertainty. Near misses
increased versus learned V5.1. Safety overrides, fallbacks, wait, coverage,
inspections, and distance must be reported alongside utility. Counterfactual
labels use one stochastic future per candidate and are noisy at the
300-second horizon. Validation and final distributions differed enough that
validation wait gains did not generalize. Simulation results do not
establish field readiness or intrinsic model safety.
