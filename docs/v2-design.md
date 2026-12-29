# Simulation v2 Design, Assumptions, and Limitations

## Purpose

Simulation v1 is a controlled acceptance-test baseline: one robot, one
mapped site, five checkpoints, and five named failure scenarios across 20
missions. It answers whether a mission can recover from specific faults.

Simulation v2 asks the deployment question that follows: what happens when
several robots must complete a full shift of inspection work across changing
sites, with queues, priorities, battery limits, traffic conflicts, degraded
equipment, and finite operator attention?

## Architecture

```text
Three occupancy-grid layouts
  warehouse | construction floor | industrial facility
                |
                v
Cached shortest-path routes between docks and checkpoints
  distance | narrow-passage exposure | bottleneck identity
                |
                v
Paired Monte Carlo shift scenarios
  task releases | priorities | latent incident draws | robot condition
                |
                v
Discrete-event fleet operations
  assignment | queues | battery/charging | traffic reservations
  incidents | recovery | escalation | operator burden | cost
                |
                v
Policy, fleet-size, and sensitivity experiments
  Wilson intervals | paired shift bootstrap | failure Pareto
```

The spatial and stochastic layers are intentionally distinct:

- **Spatial simulation:** occupancy grids, walls, equipment, exclusion
  zones, narrow passages, checkpoints, docks, and shortest-path routes.
- **Stochastic operational modeling:** task demand, incident occurrence,
  recovery, service time, robot failure, and operator response.

That distinction matters. Route distance and bottleneck exposure are derived
from maps. Incident probabilities are planning assumptions used to compare
policies under shared conditions; they are not field measurements.

## Site layouts

Each layout is a 42 m × 28 m occupancy grid at 0.5 m resolution with 18
inspection checkpoints and four charging docks.

| Layout | Operational character |
|---|---|
| Warehouse | Rack aisles, central cross-aisle, staging areas, dock bank |
| Construction floor | Partitioned rooms, material stacks, hoist lobby, open-riser exclusion zone |
| Industrial facility | Equipment islands, pipe corridors, utility zones, control-room block |

Routes use shortest paths on a one-cell-inflated grid. Each route records
distance, fraction of travel through narrow cells, and the doorways or narrow
passages it crosses. Those bottlenecks become reservable resources in the
fleet model.

## Shift and task model

- One shift lasts 480 minutes.
- Each shift schedules 112 inspection tasks.
- Tasks arrive over the first seven hours with randomized gaps.
- About 22% are priority inspections.
- Priority SLA: 60 minutes from release.
- Routine SLA: 120 minutes from release.
- Inspection service time: 6.5 to 10.5 minutes, excluding travel and delays.
- A task is completed, failed, or incomplete. Completion after the deadline
  counts as completed but not on time.
- Throughput counts tasks completed by the end of the 480-minute shift.

The headline denominator is therefore explicit: 3 layouts × 36 shifts per
layout × 112 tasks = **12,096 scheduled tasks per policy**.

## Fleet model

Fleet sizes of 1, 2, 3, and 4 robots are compared. Robots have:

- a current checkpoint or dock location;
- battery charge, travel drain, service drain, and charging time;
- dock-capacity constraints;
- possible degraded operation: slower travel and higher battery drain;
- possible hard failure during a shift, pausing work and requiring operator
  attention.

In each generated scenario, 35% of shifts include a degraded robot and 35%
include a hard robot failure. The affected robot index is generated before
fleet size is chosen, so a one-robot fleet is exposed only when robot 1 is
the affected unit. This is a stress-test assumption, not a reliability claim.

## Dynamic conditions

Incident probability depends on route distance, narrow-passage exposure,
checkpoint risk, and layout risk multipliers.

| Cause | Operational meaning |
|---|---|
| Dynamic obstacle | Worker, cart, forklift, or other moving traffic |
| Temporary blockage | Staged material or a closed route segment |
| Localization drift | Pose uncertainty requiring stop-and-relocalize behavior |
| Sensor dropout | Temporary loss or degradation of sensing |
| Connectivity loss | Delayed telemetry, remote support, or data delivery |
| Stale map / unreachable | Checkpoint access changed since the prior map |
| Robot failure | Hard failure overlapping an assigned task |

Each incident has a latent severity and recovery draw generated with the
shift scenario. Both policies see the same latent draws. Policy capability
changes recovery probability, rerouting, delay, and escalation timing.

Collisions and near misses are conditional outcomes of serious dynamic,
localization, or sensor incidents. They are modeled as rare operational risk
events, not as contact physics.

## Policies compared

### Baseline FIFO policy

- First-in, first-out task selection
- Nearest available robot
- Reactive charging at a 20% reserve
- Fixed eight-minute escalation wait
- Limited rerouting around temporary blockages
- No traffic staggering
- Standard travel speed

### Adaptive deployment policy

- Priority and SLA-slack-aware assignment with aging to limit starvation
- Assignment score includes travel, narrow-route risk, and battery risk
- 30% battery reserve and opportunistic charging during low-queue periods
- Shorter escalation clock for priority tasks than routine tasks
- Higher reroute probability around temporary blockages
- Bottleneck departure staggering
- Slightly slower safety speed, trading throughput for lower contact risk
- Higher incident-recovery probability from better deployment tooling and
  operating procedures

The adaptive policy is not assumed to win every metric. Charging earlier,
driving more slowly, and escalating sooner can all create costs. The paired
experiment reports those trade-offs.

## Traffic model

Doorways and named narrow passages are shared resources. When a robot is
scheduled to cross one, the engine reserves a short occupancy window. If
another robot already holds that window, the later robot waits and a traffic
conflict is recorded.

This is not continuous multi-agent motion planning. It is a deployment-level
model of the fact that narrow site geometry becomes a capacity constraint
once several robots share a facility.

## Battery and charging model

- Starting charge: 78% to 100%
- Travel drain: 0.035 percentage points per metre
- Service drain: 0.25 percentage points per minute
- Charging rate: 1.1 percentage points per minute
- Dock capacity: two robots charging at once
- Baseline charge target: 80%
- Adaptive charge target: 86%

A robot charges before a task when it cannot complete that task while
preserving the policy reserve. The adaptive policy may also charge during a
short queue when charge is below 45% and the next task is routine.

## Cost model

Cost per completed inspection includes:

- $145 fixed platform/support allocation per robot-shift;
- operator time at $48 per loaded hour;
- a small charging-energy allocation.

It excludes robot purchase financing beyond the fixed allocation, site
integration, customer labor, spare parts, insurance, and program management
overhead. The absolute dollar value is therefore a planning comparison, not
a customer quote. The useful output is how cost changes with fleet size,
policy, and operator burden.

## Statistical design

- Policies are compared on identical paired scenarios.
- Completion and SLA use Wilson 95% intervals on pooled task outcomes.
- Policy deltas use paired shift-level bootstrap intervals, preserving
  shift-to-shift clustering.
- Fleet-size and sensitivity sweeps reuse paired scenarios within each
  comparison.
- Seeds are deterministic and recorded in shift-level results.

## Sensitivity experiments

| Parameter | Levels | Question |
|---|---|---|
| Escalation wait multiplier | 0.6, 1.0, 1.6 | How quickly should operators be engaged? |
| Dynamic obstacle density | 0.6, 1.0, 1.5 | How much does site traffic drive burden? |
| Localization error multiplier | 0.6, 1.0, 1.6 | How sensitive is deployment to pose quality? |
| Fleet size | 1, 2, 3, 4 | Where does another robot stop paying for itself? |

## Limitations

- No LiDAR ray-casting, SLAM, perception, vehicle dynamics, or human
  behavior model.
- Incident and recovery rates are assumptions, not measured prevalence.
- Task demand does not vary by weekday, season, customer maturity, or site
  phase.
- Map updates, software releases, spare-parts logistics, and multi-day
  learning are outside the shift model.
- Operator response is represented by minutes and delay, not by a detailed
  remote-operations staffing queue.
- A favorable simulation result is evidence for a pilot design, not proof
  of production readiness.

## How to run

```bash
python3 src/run_v2.py
python3 -m unittest discover -s tests -v
```

For a fast smoke run:

```bash
python3 src/run_v2.py --quick --no-gif
```
