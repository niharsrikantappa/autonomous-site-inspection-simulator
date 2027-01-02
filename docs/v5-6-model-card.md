# Simulation V5.6 model card

## Model

Three-member bootstrap ensemble of action-conditioned MLPs, 109
observable features, initialized from the V5.5 ensemble and fine-tuned
(first/last layers) on V5.3 counterfactual labels relabeled for the
selected pace_balanced variant with distance extra 0.028/m, deferral
extra 1.10, wait extra 0.55/min, inspection extra 0.70, and coverage
extra 0.0045/m2. Controller adds observable pace routing for wait,
distance, belief-known coverage deficit, late completion, and route
efficiency. Checkpoint: `checkpoints/v5_6/best_model.pt`
(selected variant: pace_balanced).

## Intended use

Simulation research on tactical inspection decisions under unknown maps,
dynamic humans, localization/sensor degradation, and blockage. Not for
field deployment, safety certification, or production autonomy. V5.6 is
a negative result and should not replace V5.4/V5.5 champions.

## Safety architecture

Candidate safety filtering, predicted human occupancy, TTC logic,
swept-path checks, clearance, yield distance, and collision definitions
are inherited unchanged from V5.1/V4. Any collision fails the mission
safety gate. Shield rejections, uncertainty fallbacks, and OOD fallbacks
are logged separately.

## Training data

7,650 stored V5.3 counterfactual examples from 138 simulated behavior
missions, relabeled from stored components; no new rollouts and no
V5.6 closed-loop states. No hidden humans, true pose, undiscovered
checkpoints, or latent futures are model inputs.

## Performance

Core paired benchmark, 144 missions/policy: utility 141.8, coverage
85.2%, inspected 14.6, distance 437 m, wait 27.0 min, near misses
1.09/mission, deferrals 3.6/mission, zero observed collisions. Three
of eight KPI gates pass. Versus V5.5, distance -27.6 m paired but wait
+4.2 min and inspected -0.51. Fresh56 utility 108.0 versus V5.5 131.3.
Validation ranking for selected variant: pairwise accuracy 0.678,
top-action agreement 0.476.

## Limitations and risks

Simulation-only; negative KPI result; relabeled offline data without
V5.6 closed-loop states; repeated fine-tuning instability; round-2
selection on validation diagnostics; constant-velocity human
prediction; zero observed collisions is not proof of zero risk. Do not
deploy without independent safety validation, hardware testing, and
human-factors review.
