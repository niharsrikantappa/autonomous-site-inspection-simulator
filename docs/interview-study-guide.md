# Interview Study Guide: Autonomy Deployment for a TPM

How to talk about this project honestly, the concepts behind it, and the
questions FieldAI is likely to ask. Rule: never claim robotics engineering
experience. Claim deployment judgment, measurement discipline, and genuine
technical curiosity, all of which this project actually demonstrates.

## The 60-second project explanation

"I wanted to understand autonomy deployment beyond the program plan, so I
built a site-inspection simulation: a robot completing five checkpoints in
a mapped indoor site. I ran a 20-mission test matrix, normal route,
blocked corridor, a worker crossing its path, poor initial localization,
and an unreachable checkpoint, and measured mission success, checkpoint
completion, operator interventions, collisions, and recovery success.
Overall it completed 92% of checkpoints with zero collisions, and the
failures were instructive: when a corridor stayed blocked or a checkpoint
was enclosed by crates that weren't on the map, the right behaviour was to
retry, then escalate once and finish the rest of the mission. I also swept
the obstacle-inflation safety margin and found zero margin caused
collisions under localization error, while too much margin made doorways
impassable. It taught me that deployment readiness is mostly about failure
behaviour, escalation rules, and acceptance criteria agreed with the
customer, not about the happy-path demo."

## Concepts in plain English

- **LiDAR:** a spinning laser that measures distance to surrounding objects,
  producing a point cloud. It is the robot's primary sense for "what is
  around me right now." Cameras add semantics (what is it?); LiDAR adds
  geometry (where exactly is it?).
- **Odometry:** estimating motion from wheel encoders and inertial sensors.
  Cheap and always available, but drifts over time. Never trust it alone.
- **Localization:** figuring out where the robot is on a known map, usually
  by matching live LiDAR scans against the map (AMCL in Nav2 does this with
  a particle filter: many hypotheses, keep the ones that match). Poor
  initial localization was one of my test scenarios; recovery is
  stop-and-relocalize.
- **Mapping / SLAM:** building the map while localizing within it.
  Simultaneous Localization and Mapping. FieldAI's differentiator is
  operating in unstructured sites without prior maps, GPS, or fixed routes,
  which makes their localization/perception problem harder and their
  deployment story simpler (less site prep).
- **Global planner:** plans a route across the whole map (A* in my sim;
  NavFn/Smac in Nav2). Answers "which corridors?"
- **Local planner / controller:** turns the route into wheel commands while
  avoiding obstacles seen right now (DWB/MPPI in Nav2). Answers "how do I
  move in the next two seconds without hitting anything?"
- **Costmap and inflation:** the planner's grid where cells near obstacles
  carry extra cost. Inflation radius is the safety margin. My tuning
  experiment: 0 = collisions under localization error, 1 cell = safe,
  2 cells = doorways impassable. This is a real Nav2 parameter
  (`inflation_radius`) with exactly this trade-off.
- **Recovery behaviours:** what the robot does when stuck: clear costmap,
  spin, back up, wait, relocalize. Nav2 has a recovery behaviour tree.
  Program question: which recoveries are automatic, which escalate, and
  after how many retries?
- **Intervention rate:** how often a human must help, per mission or per
  operating hour. The single most important deployment-economics metric.
  It determines operator staffing, margin, and whether the product is
  autonomy or teleoperation with extra steps.
- **Perception vs. planning failures:** perception failures = didn't see it
  or misjudged where it is (localization, detection). Planning failures =
  saw it, chose badly (no path, oscillation, over-caution). They have
  different owners, fixes, and test strategies. Always separate them in a
  post-incident review.
- **Sim-to-real gap:** simulation success is necessary, not sufficient.
  Real sites add dust, reflective surfaces, wheel slip, network dead
  zones, and people behaving unpredictably. Readiness claims must be
  staged: sim -> supervised pilot -> unattended operation.

## Likely FieldAI interview questions and honest angles

1. **"You don't have a robotics background. Why you?"**
   Customer deployment is the job: enterprise implementations, production
   AI, stakeholder management, go-live readiness, retention. This project
   shows I did the homework on the autonomy side and know where my
   expertise ends. I am not the person who tunes the planner; I am the
   person who makes sure the deployment succeeds with the customer.

2. **"How would you run a deployment at a construction site?"**
   Site survey, acceptance criteria and test matrix agreed up front,
   supervised pilot, intervention budget, escalation SLA, telemetry from
   day one, weekly metrics review, rollback trigger. (Memo has detail.)

3. **"The robot keeps failing at one customer site. What do you do?"**
   Separate perception vs. planning vs. environment-change failures from
   logs and intervention records. Check whether the site changed, whether
   localization degraded, or whether parameters were tuned for a different
   geometry. Fix one variable, re-run the acceptance matrix, trend
   intervention rate before declaring victory.

4. **"How do you define success for an autonomy program?"**
   Checkpoint/mission completion, interventions per mission, near misses,
   recovery success, time to value for the customer, and renewal. A demo
   is not a metric.

5. **"What happens when the robot can't complete a mission?"**
   Graceful degradation: retry within an agreed window, escalate once,
   complete the rest of the mission, report partial completion honestly.
   My unreachable-checkpoint scenario is the concrete example.

6. **"How technical are you?"**
   SQL daily, enterprise AI deployment and configuration, systems
   integration, UAT and validation. Now: ROS 2/Nav2 concepts, costmaps,
   localization, recovery behaviours, learned by building and measuring.
   Not: writing autonomy algorithms or embedded code. Say this plainly.

## What to study next (in order)

1. Run the ROS 2/Nav2/Gazebo version yourself; set the initial pose in
   RViz, send goals, watch the costmap and recovery behaviours live.
2. Nav2 concepts: behaviour trees, lifecycle nodes, AMCL, DWB vs. MPPI.
3. FieldAI specifics: Field Foundation Models, risk-aware/uncertainty
   reasoning, on-edge operation, Boston Dynamics Spot construction
   deployments, Kajima rollout, Disney Accelerator.
4. CAPM completion, then PSM I, to remove the certification screening gap.
