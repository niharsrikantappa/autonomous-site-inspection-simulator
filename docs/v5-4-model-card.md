# Simulation V5.4 model card

## Model

Three-member bootstrap ensemble of action-conditioned MLPs, 109
observable features, initialized from the V5.3 ensemble and fine-tuned
(first/last layers) on V5.3 counterfactual labels relabeled with higher
distance (extra 0.030/m) and deferral (extra 1.50) weights. Controller
adds distance/deferral score penalties, a deferral budget of 8,
distance-aware exposure pruning, and efficiency-weighted fallback.
Checkpoint: `checkpoints/v5_4/best_model.pt`.

## Intended use

Simulation research on tactical inspection decisions under unknown maps,
dynamic humans, localization/sensor degradation, and blockage. Not for
field deployment, safety certification, or production autonomy.

## Safety architecture

Candidate safety filtering, predicted human occupancy, TTC logic,
swept-path checks, clearance, yield distance, and collision definitions
are inherited unchanged from V5.1/V4. Any collision fails the mission
safety gate. Shield rejections, uncertainty fallbacks, and OOD fallbacks
are logged separately.

## Training data

7,650 stored V5.3 counterfactual examples from 138 simulated behavior
missions, relabeled from stored components; no new rollouts. No hidden
humans, true pose, undiscovered checkpoints, or latent futures are model
inputs.

## Performance

Final paired benchmark, 144 missions/policy: utility 148.4, coverage
85.8%, inspected 14.8, distance 440 m, wait 24.5 min, near misses
1.08/mission, zero observed collisions. Versus V5.1, utility +11.3 and
distance -29.7 m paired. Versus V5.3, distance -88.1 m and utility
+12.5, while wait rose 3.0 minutes and coverage fell 1.7 points.
Validation ranking: pairwise accuracy 0.687, top-action agreement
0.486.

## Limitations and risks

Simulation-only; relabeled offline data without V5.4 closed-loop states;
constant-velocity human prediction; wait/coverage tradeoff versus V5.3;
zero observed collisions is not proof of zero risk. Do not deploy
without independent safety validation, hardware testing, and
human-factors review.
