# Simulation v4 Design, Assumptions, and Limitations

## Purpose

Simulation v1 starts with a prior map and tests one mission. Simulation v4
removes that assumption. The robot is dropped at a site entrance with no
site map, GPS, predefined route, cloud connection, or checkpoint
locations. It has general autonomy priors: frontier exploration, local
safety behavior, task management, and human-aware yielding. The question is
how safely and efficiently it can build belief about an unknown, changing,
human-populated site, discover inspection work, and transition from
exploration to productive operation.

## Architecture

```text
Hidden true site (warehouse | construction | industrial)
  static geometry | 18 hidden checkpoints | mid-mission site change
  dynamic humans: crossing | lingering | head-on | unpredictable
                |
                v
Occluded sensing (base radius 4 m) + localization drift
                |
                v
Robot belief state
  unknown / free / blocked cells + confidence
  estimated pose + uncertainty
  human tracks + near-term predicted occupancy
  discovered / deferred / inspected checkpoints
                |
                v
Frontier exploration + inspection task choice
  nearest + wait-first | max-information + reroute-first |
  risk-aware adaptive
                |
                v
Yield / wait / pull aside / reroute / defer / revisit / escalate
```

## Experiment design

- **Headline:** 3 layouts x 15 paired
  90-minute missions per layout x 3 policies =
  45 missions per policy,
  135 missions in total.
- **Layouts:** the v2 warehouse, construction floor, and industrial
  facility occupancy grids (42 m x 28 m, 0.5 m cells, 18 checkpoints).
  The layouts are hidden true environments; the robot begins with an
  unknown belief map except for local sensing at the entrance dock.
- **Paired latent scenarios:** policies replay identical site-change
  timing/cells, human routes and schedules, localization increments,
  checkpoint priorities, and cell/time sensor-noise draws. Human motion can
  diverge after interaction with the robot because people sidestep or pause;
  the latent intent and schedule are paired.
- **Sensitivity:** sensor radius, localization drift, human count, and
  dynamic-change size at three levels. Every level uses
  6 paired replications per
  layout (18 missions per
  policy per level); the base level is the matching headline subset, not
  the full headline sample. Level-minus-base paired deltas use common
  latent scenarios.
- **Runtime:** 1457.3 seconds for experiments and generated outputs
  on the development machine.
- **Uncertainty:** mission-level bootstrap intervals resample whole
  missions. Coverage-threshold and collision-free shares carry Wilson
  intervals. Paired policy deltas are in `results/v4/summary.json`.

## Belief, sensing, and localization

- Belief cells are unknown, free, or blocked, with confidence that rises
  with repeated observation and falls on conflict.
- Sensing uses 96 occluded rays to a base radius of 4 m. Walls block the
  view. Checkpoints are discovered only when their cell is observed.
- Sensor noise is a small distance-dependent false-observation rate.
  Identical cell/time draws pair across policies.
- Estimated pose drifts through paired random-walk increments scaled by
  layout localization risk. Observations are written into belief at the
  estimated pose, so localization error can shift walls and checkpoints in
  the belief map.
- Low-confidence blocked cells remain traversable at higher route risk;
  confidently blocked cells carry a one-cell safety inflation.
- If belief fragmentation leaves no known-free route to a frontier, the
  robot may cautiously traverse unknown cells at high planning cost and
  reduced speed while sensing. Confidently blocked cells remain
  prohibited in that fallback.

## Policies

### Nearest frontier + wait-first

Chooses nearby frontiers, inspects discovered checkpoints within a broad
radius, yields early around people, and waits longest before rerouting or
deferring. It is cautious and locally tidy, but can spend mission time
waiting or clearing low-value pockets.

### Maximum information + reroute-first

Chooses frontiers with the largest expected unknown-area gain, delays most
inspections until coverage is high or a checkpoint is very close, yields
late, and reroutes quickly around people. It can discover work fast, but
travels farther and accepts tighter human proximity.

### Risk-aware adaptive

Balances information gain, travel distance, route risk, and localization
uncertainty. It inspects nearby discovered checkpoints while continuing to
explore, slows near people, and chooses among waiting, pulling aside,
rerouting, deferring, and revisiting based on blockage duration and
alternative work.

## Dynamic humans and site change

- Base missions include four people. Sensitivity uses two, four, and
  seven.
- Human patterns are crossing, lingering in a doorway or checkpoint
  threshold, head-on in constrained space, and unpredictable stop/turn.
- The robot observes people only within sensing range and line of sight.
  Human velocity is estimated from noisy observations with an alpha-beta
  filter; true human velocity is never used by the tracker. Tracks coast
  with growing uncertainty during occlusion and expire after 12 seconds.
- Motion integrates in 0.5-second substeps. Collision and near-miss
  evaluation use swept robot/human segments, so agents cannot cross
  between endpoints without being measured. The robot safety layer slows
  or stops from predicted clearance and time to collision under every
  policy; policies differ in desired clearance, nominal speed, and
  wait/reroute/defer choices.
- People are reciprocal physical agents. Crossing, lingering, head-on,
  and unpredictable people choose among continuing, slowing, stopping,
  and sidestepping based on swept clearance from the robot and other
  people. Unpredictable means stop, turn, or linger, not walking through
  the robot.
- During inspection dwell, a close predicted approach pauses the
  inspection, preserves completed dwell, pulls aside through a route
  checked against predicted human occupancy, then resumes or defers the
  checkpoint. Pull-aside routes do not relax the safety threshold.
- Temporary human occupancy is never written into the static belief map.
- A mid-mission staged-material change blocks three bottleneck cells in
  the base case. Belief becomes stale until the robot observes the change
  or its safety layer stops and replans. Sensitivity uses zero, three, and
  six changed cells.

## Metrics and denominators

- **Coverage:** observed cells in the initial reachable-free denominator
  divided by all initially reachable free cells. Blocked-cell observation
  is reported through observed area and map accuracy, not coverage.
- **Map accuracy:** correctly classified observed belief cells divided by
  all observed belief cells, compared with current true static geometry.
  Humans are excluded from static-map accuracy.
- **Checkpoint rates:** discovered or inspected checkpoints divided by 18
  hidden checkpoints per mission.
- **Productive inspection share:** inspection dwell minutes divided by the
  90-minute mission cap. Exploration travel is necessary work and is
  reported separately.
- **Near miss:** swept true robot-human centre distance below 0.68 m
  while moving, or below 0.58 m during inspection dwell, counted once per
  close-encounter episode until separation exceeds 1.05 m.
- **Collision and safety gate:** swept centre distance below 0.38 m, or
  static contact under high localization error, is a deployment-ending
  failure. The mission stops immediately for review/intervention and the
  policy fails the safety gate for that mission regardless of coverage or
  productivity. Safety is not traded against throughput.
- **Abandoned discovered checkpoints:** discovered but not inspected by
  mission end. Undiscovered checkpoints are reported separately.
- **Revisit share:** distance travelled in previously visited cells
  divided by total distance.

## Limitations

- Grid-level belief simulation, not production perception, SLAM, physics,
  or a learned world model.
- Human motion is bounded scripted behavior with sidestep/pause rules; it
  does not model intent, gestures, language, or crowd psychology.
- Sensor, localization, human-density, inspection-dwell, and site-change
  inputs are explicit planning assumptions, not field measurements.
- One robot, one entrance, no battery constraint, no multi-robot belief
  sharing, and no semantic object recognition.
- Results compare exploration and human-response policies under shared
  assumptions. They do not prove site readiness or customer ROI.

## How to run

```bash
python3 src/run_v4.py
python3 -m unittest discover -s tests -v
```

For a fast smoke run:

```bash
python3 src/run_v4.py --quick --no-gif
```
