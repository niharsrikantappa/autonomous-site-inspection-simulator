# Simulation V5 Architecture: Learned Adaptive Autonomy

## Question

Can a learned tactical policy improve the distance, waiting-time, and safety
frontier over fixed exploration strategies and a rule-based hybrid supervisor,
without weakening the independent safety layer?

V5 replaces the previously planned 180-day deployment extension. It builds
both approaches requested in the design review: a context-adaptive hybrid
baseline and an action-conditioned neural value model trained from
counterfactual simulator rollouts.

## Pipeline

```text
Procedural true site (evaluator only)
        |
        v
V4 belief-state simulator ---- observable belief/tracks/task state
        |                                  |
        |                                  v
        |                         candidate tactical actions
        |                                  |
        |                    +-------------+-------------+
        |                    |                           |
        |             hybrid supervisor          learned MLP scorer
        |                    |                           |
        |                    +-------------+-------------+
        |                                  |
        |                         independent safety filter
        |                                  |
        +---------- physical safety layer + navigation/execution
                                           |
                                  closed-loop metrics
```

Training adds a counterfactual branch: at sampled decision points the
simulator is cloned once per feasible candidate, each candidate is executed,
and a consistent hybrid continuation policy runs for a fixed horizon. The
measured downstream utility becomes the supervised label.

## Separation of truth and belief

Ground truth is used by the simulator physics and evaluator. Inference
features use only:

- belief-map state and confidence;
- estimated pose and an observable pose-uncertainty proxy;
- human tracks estimated from observations;
- discovered, inspected, and deferred checkpoint state;
- mission clock, configuration, and observable mission counters;
- candidate route distance, information gain, risk, priority, and path
  summaries computed on the belief map;
- previous action, mode, and decision history.

The encoder does not read hidden layout geometry, undiscovered checkpoint
locations, true human positions or futures, latent change events, true pose,
true localization error, or reachable-area denominators. A leakage test
mutates hidden layout/latent/true-pose state while holding observable state
fixed and requires identical features.

## Procedural environments

Warehouse, construction, and industrial layouts are generated from seeds on
the existing 84 x 56 grid at 0.5 m per cell. Geometry, entrances, checkpoint
count/locations/priorities, bottlenecks, sensor radius, localization drift,
human count, dynamic-change cells, and inspection duration vary. Every free
cell is reachable from the entrance and every checkpoint is validated.
Out-of-distribution layouts use maze, open-hall, and ring-corridor structural
patterns not used in ordinary training layouts.

The fixed grid is a deliberate reuse constraint. V5 does not claim arbitrary
site dimensions or production perception/SLAM.

## Candidate actions

The tactical interface supports explore, inspect, revisit, wait, yield,
pull-aside, reroute, defer, escalate, and stop action types. Candidate
generation exposes diverse frontier/checkpoint targets plus wait, defer,
escalate, and occasional stop actions. Yield, pull-aside, and reroute remain
available through the existing physical safety and wait-management mechanisms;
the learned layer does not bypass them.

Each candidate carries target, route, estimated duration/distance,
information gain, risk, priority, feasibility, and safety-filter reason.
The MLP scores each state-action pair independently, so candidate ordering
does not change a candidate's score.

## Hybrid baseline

The hybrid supervisor switches among nearest-frontier, maximum-information,
risk-aware, and cautious modes using observable mapped fraction, nearby
tracks, wait rate, uninspected work, conflict time-to-collision, and pose
uncertainty. It uses score hysteresis, a 120-second minimum dwell time, and
a 60-second switching cooldown. Target commitment prevents mode switches
from abandoning a feasible target and causing distance blow-up.

Physical safety parameters are invariant across modes. Switching changes
target scoring and wait/reroute timing only; it never inherits a faster or
closer-yielding safety profile. Cautious mode is slower and more conservative.

## Learned model

The action-conditioned MLP maps an 85-dimensional observable state-action
feature vector through 256, 256, and 128 hidden units to one estimated
downstream utility. Training uses Huber loss plus a within-decision pairwise
ranking loss, AdamW, train-only normalization, validation early stopping,
and the best validation checkpoint. Ridge and histogram gradient boosting
are non-neural baselines.

At inference, feasible candidates are scored in one batch. Hysteresis and
minimum dwell reduce tactical thrashing. Invalid, non-finite, or extreme
out-of-distribution features fall back safely and log an override.

## Safety

Safety is a hard gate, not a reward tradeoff:

1. Candidate routes crossing confidently blocked belief cells are rejected.
2. Candidate routes with predicted human clearance below 0.55 m are rejected.
3. The V4 swept-motion, predicted-occupancy, slowing, stopping, yielding,
   pull-aside, and inspection-pause layer remains authoritative.
4. Any collision stops the mission, records an intervention, marks a
   deployment-ending failure, and fails the safety gate.
5. Unsafe proposed/rejected actions and safety overrides are logged.

A shielded learned policy is not claimed to be intrinsically safe. Override
dependence is reported in evaluation.

## Data and splits

Behavior missions use nearest, maximum-information, risk-aware, hybrid,
randomized-heuristic, and safety-constrained exploratory policies. Decision
points are sampled during missions, cloned per candidate, and rolled forward
for 180 seconds under hybrid continuation.

Train, validation, test, and OOD environments use disjoint seed ranges.
All candidates from one decision stay in one split. The final test split is
not used for model selection.

## Utility

Counterfactual utility rewards priority-weighted inspections and newly
observed area, and penalizes horizon time, distance, waiting, interventions,
near misses, deferrals, safety stops, and collisions. Collision penalty is
large, but the hard safety gate remains separate. Raw metrics are retained
alongside scalar utility so reward-weight choices can be audited.

## Reproduction

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-v5.txt
.venv/bin/python src/run_v5.py smoke
.venv/bin/python src/run_v5.py pipeline --config configs/v5.yaml
.venv/bin/python src/run_v5.py run --family warehouse --seed 500000
.venv/bin/python -m unittest discover -s tests -v
```

Generated Parquet shards are local artifacts; the committed manifest records
counts, splits, schema, config hash, and throughput.
