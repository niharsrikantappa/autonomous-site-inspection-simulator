# Deployment-Readiness Memo: Autonomous Site Inspection

**Author:** Nihar Srikantappa (learning project, December 2026)
**Purpose:** Show how I would assess whether an autonomous inspection robot is
ready for a customer site, using a simulation I built and measured.
**Honest scope:** I am not a robotics engineer. This project was built to
learn how autonomy programs fail in deployment and how a Technical Program
Manager should measure readiness. Results below are from a deterministic
Python grid simulator (`engine=python-grid-sim`), plus a ROS 2/Nav2/Gazebo
package for the same mission concept. Simulation success is not field proof.

## Mission and acceptance criteria

Five inspection checkpoints in a 16 m x 11 m indoor site with corridors,
doorways, shelving, and equipment. A mission passes only if all five
checkpoints are reached with zero collisions. Operator interventions,
near misses, completion time, recovery success, and path efficiency are
tracked per run. Twenty runs: five scenarios x four seeds.

## Measured results (20 runs)

- Overall mission success: **75%**; checkpoint completion: **92%**
- Operator interventions: **0.4 per mission**; collisions: **0**; near misses: **0**
- Normal route: 4/4 success, mean 93.0 s, zero interventions
- Moving obstacle (worker crossing): 4/4 success, mean 100.3 s. Yielding
  before entering the worker's lane cost about 7 s per mission and avoided
  all contact.
- Poor initial localization (0.85 m offset): 4/4 success after
  stop-and-relocalize recovery, mean 107.4 s. Recovery worked every time it
  was triggered (6/6 across the scenario).
- Blocked corridor (both doorways obstructed mid-mission): 3/4 success.
  When the blockage cleared within the escalation window, the robot waited,
  replanned, and finished (mean ~168 s for cleared runs). When it never cleared, the robot
  correctly escalated instead of forcing a path, completing only 1/5
  checkpoints with 4 interventions.
- Unreachable checkpoint (crates enclosing CP4, not on the prior map):
  0/4 mission success by design, but 4/5 checkpoints completed every run
  and exactly one intervention per mission. The robot detected the
  unreachable goal, retried, escalated once, and continued the rest of the
  mission instead of aborting everything.

## The tuning lesson (measured, not asserted)

Costmap inflation radius was swept at 0, 1, and 2 cells (0, 0.25, 0.5 m):

- **0 cells:** fastest normal missions (87.4 s) but collisions even on the normal route and 16 collisions across
  four poor-localization runs. No safety margin means localization error
  becomes contact.
- **1 cell:** slightly slower (93.0 s), zero collisions in every scenario.
- **2 cells:** zero collisions but doorways become impassable; only 4/20
  checkpoints completed and 16 interventions per scenario set. Too much
  caution is also a deployment failure.

Readiness implication: safety parameters cannot be tuned on the happy path.
They must be validated under localization error and checked against the
narrowest passage on the customer site.

## Readiness assessment

**Ready for:** a supervised pilot in a mapped indoor site with an operator
on call, provided escalation rules (retry budget, wait window, intervention
definition) are agreed with the customer in advance.

**Not ready for:** unattended operation. The blocked-corridor and
unreachable-checkpoint scenarios show the robot depends on human escalation
when the environment changes beyond its map. That is acceptable in a pilot
only if intervention rate, response time, and mission-abort criteria are
contractual metrics, not surprises.

## What I would require before a customer deployment

1. Site survey: narrowest passage width vs. inflation radius, doorway
   clearances, dynamic-obstacle patterns (workers, carts, forklifts).
2. Localization validation: initial-pose procedure, relocalization triggers,
   and behaviour when confidence drops mid-mission.
3. Escalation contract: retry budget, wait-before-escalate window,
   intervention definition, operator response SLA, partial-mission credit
   (4/5 checkpoints has value; price it that way).
4. Acceptance test matrix agreed with the customer: normal, blocked route,
   moving obstacle, poor localization, unreachable goal, run repeatedly
   with pass thresholds before go-live.
5. Telemetry from day one: interventions per mission, recovery success,
   near misses, and checkpoint completion trended weekly, with a rollback
   trigger if intervention rate exceeds the agreed ceiling.

## Limitations

Grid-world physics, no LiDAR ray-casting, no SLAM, no wheel slip, no sensor
dropout modelling, deterministic seeds. The ROS 2/Nav2/Gazebo package in
`ros2/` is the next fidelity step; a real robot in a real site is the step
after that. I would not quote these percentages to a customer. I would
quote the method: define acceptance criteria, inject failures, measure
interventions, tune one variable at a time, and escalate honestly.
