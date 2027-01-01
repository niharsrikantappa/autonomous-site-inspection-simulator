# Simulation V5.5 model card

## Model

Three-member bootstrap ensemble of action-conditioned MLPs, 109
observable features, initialized from the V5.4 ensemble and fine-tuned
(first/last layers) on V5.3 counterfactual labels relabeled with extra
wait weight (0.35/min) while retaining distance (extra 0.030/m) and
deferral (extra 1.25) guardrails. Controller adds an expected-wait
penalty, elapsed-time coverage bonus, adaptive commitment under
congestion, a congestion-aware deferral budget, and a balanced
fallback. Checkpoint: `checkpoints/v5_5/best_model.pt`
(selected variant: guard_dist2).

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

Core paired benchmark, 144 missions/policy: utility 148.0, coverage
87.0%, inspected 15.2, distance 465 m, wait 22.7 min, near misses
0.93/mission, zero observed collisions. Five of eight KPI gates pass;
utility, wait, and coverage miss narrowly. Versus V5.4, wait -1.8 min
and coverage +1.2 points paired, distance +24.9 m, utility tied.
Versus V5.3, utility +12.2 and distance -63.2 m paired. Fresh V5.5
suites: utility 143.0 versus V5.4's 129.5, zero collisions.
Validation ranking: pairwise accuracy 0.681, top-action agreement
0.476.

## Limitations and risks

Simulation-only; relabeled offline data without V5.5 closed-loop
states; constant-velocity human prediction; KPI gates not all met;
zero observed collisions is not proof of zero risk. Do not deploy
without independent safety validation, hardware testing, and
human-factors review.
