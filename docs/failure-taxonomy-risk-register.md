# Failure Taxonomy and Risk Register

Derived from the 20-run test matrix and the inflation tuning experiment.
Each failure mode lists how it was detected, how the system recovered, and
the program-management control I would put around it on a customer site.

## Failure taxonomy

| # | Failure mode | Scenario | Detection | Recovery in sim | Measured outcome |
|---|--------------|----------|-----------|-----------------|------------------|
| F1 | Route blocked after mission start (staged material in both doorways) | Blocked corridor | Sensed obstacles enter known map; replan returns no path | Wait-and-rescan retry loop, then escalate | Cleared in window: 3/3 finished. Never cleared: correct escalation, 1/5 checkpoints, 4 interventions |
| F2 | Goal unreachable (crates enclose checkpoint, absent from prior map) | Unreachable checkpoint | Planner fails after sensing enclosure | Retry budget exhausted -> single intervention, continue remaining checkpoints | 4/5 checkpoints every run, exactly 1 intervention/mission |
| F3 | Poor initial localization (0.85 m pose offset) | Poor localization | Estimated-vs-true error exceeds 0.75 m threshold | Stop-and-relocalize, then replan | 4/4 missions succeeded; recovery 6/6 |
| F4 | Moving obstacle crossing path (worker with cart) | Moving obstacle | Obstacle within 1.5 m ahead | Yield before entering lane; clear lane promptly if already in it | 4/4 success, 0 collisions, 0 near misses, +~6 s/mission |
| F5 | No-progress / stuck (pressed against blockage or corner) | Blocked, unreachable | <0.4 m progress in 12 s while commanded to move | Back-off, wait, replan; intervention only after 3 stucks at one checkpoint | Prevented false escalations during legitimate waits |
| F6 | Safety-margin collapse (inflation = 0 under localization error) | Tuning experiment | Contact with static obstacles | Back-off + relocalize + replan | 16 collisions / 4 poor-localization runs at inflation 0; 0 at inflation 1 |
| F7 | Over-conservative tuning (inflation = 2) | Tuning experiment | Planner finds no path through doorways | None possible; escalates | 4/20 checkpoints, 16 interventions: caution as failure |
| F8 | Final-approach miss (path exhausted, true pose outside arrival tolerance) | Poor localization | Waypoints done but checkpoint not reached | Scan-and-relocalize, final approach replan | Recovered without intervention |

## Risk register (customer deployment)

| Risk | Likelihood driver | Impact | Mitigation / control | Owner |
|------|-------------------|--------|----------------------|-------|
| Environment changes faster than map updates (staged material, moved shelving) | Active construction/industrial site | Blocked routes, interventions, missed inspections | Wait/escalate rules in contract; map-refresh cadence; partial-mission credit | TPM + customer ops |
| Localization degradation (feature-poor areas, reflective surfaces, dust) | Site conditions, sensor health | Collisions if safety margin too thin; mission aborts | Inflation validated under localization error; relocalization triggers; initial-pose SOP | Autonomy eng + TPM |
| Human-robot interaction incident | Worker traffic patterns | Safety, trust, program shutdown | Yield behaviour, speed limits near people, near-miss telemetry reviewed weekly | Safety + TPM |
| Escalation overload (operator becomes the product) | Intervention rate above staffing model | Margin collapse, customer churn | Intervention budget per mission in SOW; trend dashboard; rollback trigger | TPM |
| Over-tuning for demo, under-tuning for site | Narrowest passage not surveyed | Robot cannot complete route (F7) | Site survey gate before go-live; acceptance matrix on customer geometry | TPM |
| Silent degradation after go-live | Software updates, site drift | Slow rise in interventions | Weekly metrics review; change-control on nav parameters | TPM + support |
| Connectivity loss (telemetry/remote assist) | Dead zones, network policy | Delayed escalation response | On-edge autonomy; store-and-forward logs; defined offline behaviour | Platform eng |

## Escalation rules used in this project (and why)

- **Retry before escalating:** transient blockages clear; immediate
  escalation wastes operator time. But the wait window must be finite and
  agreed, or the robot waits forever (F1 never-clears case).
- **Intervention is a metric, not a failure of character:** count it,
  price it, trend it. Hiding interventions is how pilots look successful
  until renewal.
- **Partial completion has value:** 4/5 checkpoints with one intervention
  (F2) is a usable inspection. Mission design should degrade gracefully,
  not abort on first failure.
- **Recovery success rate is a readiness metric:** 6/6 relocalizations
  (F3) is evidence; one lucky demo run is not.
