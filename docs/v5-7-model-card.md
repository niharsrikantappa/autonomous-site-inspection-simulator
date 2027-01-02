# Simulation V5.7 model card

## Model

Three-member bootstrap ensemble of action-conditioned MLPs, 109
observable features, initialized from the V5.5 ensemble and fine-tuned
last-layer only on closed-loop counterfactuals from states visited by
V5.5, V5.4, and exploratory interventions from V5.5 states. Selected
variant: closed_last, learning rate 0.00025, ranking weight 0.85,
hard-state weight 1.35, L2-SP anchor weight 0.002. Controller is the
V5.5 controller. Checkpoint: `checkpoints/v5_7/best_model.pt`.

## Intended use

Simulation research on tactical inspection decisions under unknown
maps, dynamic humans, localization/sensor degradation, and blockage.
Not for field deployment, safety certification, or production
autonomy. V5.7 is a negative KPI result and should not replace the
V5.4/V5.5 champions.

## Safety architecture

Candidate safety filtering, predicted human occupancy, TTC logic,
swept-path checks, clearance, yield distance, and collision definitions
are inherited unchanged from V5.5/V5.1/V4. Any collision fails the
mission safety gate. Shield rejections, uncertainty fallbacks, and OOD
fallbacks are logged separately. Safety was not weakened to improve
KPI metrics.

## Training data

4,978 closed-loop counterfactual examples from 108 simulated behavior
missions, 1,080 decision groups, and 9,956 rollouts. Train split:
2,762 examples from 60 missions. Behavior mixture by mission was
60% V5.5, 20% V5.4, and 20% exploratory V5.5. Continuations were
V5.5 weight 0.65 and V5.4 weight 0.35 across 60/180/300 second
horizons, with full-mission return blended at 15% on a hard-state
subset. Hard states were 59.2% of examples. No hidden humans, true
pose, undiscovered checkpoints, or latent futures are model inputs.

Selection used nine predefined variants on 90 disjoint validation
missions/policy. The top two were separated by less than one score
point, so closed_last and closed_all were confirmed on another 90
disjoint missions/policy against V5.4/V5.5. Combined 180 validation
missions/policy selected closed_last. Final suites were not used for
training or selection.

## Performance

Core paired benchmark, 144 missions/policy: utility 146.7, coverage
86.4%, inspected 15.1, distance 451 m, wait 23.2 min, near misses
0.90/mission, deferrals 2.6/mission, zero observed collisions. Five
of eight KPI gates pass; utility, wait, and coverage miss.

Fresh57, 36 missions/policy: utility 136.1, coverage 83.0%,
inspected 14.5, distance 388 m, wait 27.6 min, near misses
1.33/mission, zero observed collisions. Fresh57 utility exceeded
V5.5 and V5.4, but the sample is small and stress-heavy.

Held-out closed-loop validation ranking accuracy was 0.612 with mean
decision regret 3.04. Test ranking accuracy was 0.625 with regret
1.59. Same-state shadow top-action agreement with V5.5 was 100% on
180 test decision groups.

## Limitations and risks

Simulation-only; negative KPI result; small train set; hard-state and
stress oversampling; champion-continuation bias; high label noise;
severe variant and seed instability; constant-velocity human
prediction; zero observed collisions is not proof of zero risk. Do
not deploy without independent safety validation, hardware testing,
and human-factors review.
