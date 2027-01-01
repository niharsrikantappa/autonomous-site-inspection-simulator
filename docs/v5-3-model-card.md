# Simulation V5.3 model card

## Model

Three-member bootstrap ensemble of action-conditioned MLPs, 109 observable
features, initialized from learned V5.1 with zero-initialized trajectory
columns and first/last-layer fine-tuning. Checkpoint:
`checkpoints/v5_3/best_model.pt`.

## Intended use

Simulation research on tactical inspection decisions under unknown maps,
dynamic humans, localization/sensor degradation, and blockage. Not for
field deployment, safety certification, or production autonomy.

## Safety architecture

The learned policy proposes tactical actions only. Candidate safety
filtering, predicted human occupancy, TTC logic, swept-path checks,
clearance, yield distance, and collision definitions are inherited
unchanged from V5.1/V4. Any collision fails the mission safety gate.
Ensemble disagreement can fall back to a risk-aware target. Shield
rejections, uncertainty fallbacks, and OOD fallbacks are logged separately.

## Training data

7,650 counterfactual examples from 138 simulated behavior missions across
warehouse, construction, and industrial layouts, with two-thirds stress
conditions. Labels average two continuation policies over 60/180/300 second
horizons plus a hard-state full-mission blend. No hidden humans, true pose,
undiscovered checkpoints, or latent futures are model inputs; leakage tests
cover trajectory features.

## Performance

Final paired benchmark, 144 missions/policy: utility 145.9, coverage
88.3%, inspected 15.4, distance 523 m, wait 22.3 min, near misses
1.05/mission, zero observed collisions. Versus V5.1, wait improved
3.4 minutes paired and coverage rose 2.0 points, while distance rose
66 m and utility was tied. Validation ranking: MAE 7.66, pairwise ranking
accuracy 0.670, top-action agreement 0.469.

## Limitations and risks

Simulation-only evidence; constant-velocity human prediction; distance and
deferral regressions; combined-stress wait near 40 minutes; zero observed
collisions is not proof of zero risk. Do not deploy without independent
safety validation, hardware testing, and human-factors review.
