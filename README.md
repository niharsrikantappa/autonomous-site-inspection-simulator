# Autonomous Site Inspection Deployment Simulator

A hands-on autonomy proof project by **Nihar Srikantappa**, built to bridge
the gap between enterprise AI deployment experience and robotics/autonomy
program management (FieldAI Technical Program Manager application).

**Honest scope:** I am learning autonomy deployment; I am not a robotics
engineer and this project does not claim otherwise. It demonstrates mission
design, failure injection, measured acceptance testing, tuning trade-offs,
and escalation-rule design.

## What is real, and what is substitute simulation

| Component | Status |
|-----------|--------|
| Python grid simulator (`src/site_sim.py`) | **Working, measured.** Deterministic occupancy-grid world modelling A* global planning, sensed-obstacle replanning, localization error + relocalize recovery, moving-obstacle yielding, stuck detection, retry/escalation rules, and mission metrics. It is **not** ROS 2, Nav2, or Gazebo and does not simulate physics, LiDAR ray-casting, or SLAM. |
| ROS 2 + Nav2 + Gazebo package (`ros2/site_inspection_mission`) | Real ROS 2 (Jazzy) ament_python package: Nav2 `NavigateToPose` mission runner with retry/escalation logging, launch file, checkpoint config. See `docs/ros2-setup.md` for install/run status on this VM. |
| Results in `results/` | From the Python simulator unless labelled `engine=ros2-nav2-gazebo`. The two are never mixed. |

## Mission

Five inspection checkpoints in a 16 m x 11 m indoor site (corridors,
doorways, shelving, equipment). Pass = all five checkpoints, zero
collisions. Tracked per run: mission success, checkpoint completion,
operator interventions, collisions, near misses, completion time,
recovery attempts/successes, path efficiency, replans, failure modes.

## Scenarios (20 runs = 5 scenarios x 4 seeds)

1. **Normal route** — baseline.
2. **Blocked corridor** — both doorways obstructed mid-mission; clears
   within the escalation window in 3 seeds, never clears in 1.
3. **Moving obstacle** — worker with cart crossing the centre room.
4. **Poor initial localization** — 0.85 m initial pose offset.
5. **Unreachable checkpoint** — crates enclose CP4; not on the prior map.

Plus a **costmap-inflation tuning experiment** (0 / 1 / 2 cells) across
normal, poor-localization, and blocked-corridor scenarios.

## Headline measured results (Python simulator)

- Mission success **75%**, checkpoint completion **92%**, interventions
  **0.4/mission**, collisions **0**, near misses **0** across 20 runs.
- Normal, moving-obstacle, and poor-localization scenarios: 4/4 success.
- Blocked corridor: 3/4 (the never-clears seed escalated correctly).
- Unreachable checkpoint: 0/4 mission success by design, 4/5 checkpoints
  and exactly 1 intervention every run (graceful degradation).
- Inflation sweep: 0 cells = 15 collisions under localization error;
  1 cell = safe; 2 cells = doorways impassable (4/20 checkpoints).

Full detail: `dashboard.html`, `results/test_matrix.csv`,
`docs/deployment-readiness-memo.md`.

## Run it

```bash
cd fieldai-autonomy-proof-project
python3 src/site_sim.py            # 20-run matrix as JSON lines
python3 src/run_matrix.py          # CSV/JSON results + plots + GIF demos
python3 src/make_dashboard.py      # regenerate dashboard.html
```

Requirements: Python 3.10+, matplotlib, Pillow (for plots/animations).
The simulator itself is pure standard library.

## Layout

- `src/site_sim.py` — simulator core (world, A*, controller, scenarios, metrics)
- `src/run_matrix.py` — test matrix + tuning experiment + plots/animations
- `src/make_dashboard.py` — HTML dashboard generator
- `dashboard.html` — metrics dashboard (open in a browser)
- `results/` — test_matrix.csv/json, tuning_experiment.csv, summary.json
- `media/` — mission map, metrics chart, demo GIFs
- `docs/deployment-readiness-memo.md` — readiness assessment
- `docs/failure-taxonomy-risk-register.md` — failure modes + risk register
- `docs/interview-study-guide.md` — concepts + interview preparation
- `docs/ros2-setup.md` — ROS 2/Nav2/Gazebo setup and run status
- `ros2/site_inspection_mission/` — ROS 2 package (mission runner node)

## Limitations

Grid-world physics; no LiDAR ray-casting, SLAM, wheel slip, or sensor
dropout; deterministic seeds; 4 runs per scenario is a demonstration
sample, not statistical proof. Simulation success is not field readiness.
The value is the method: acceptance criteria, failure injection,
intervention measurement, one-variable tuning, honest escalation.
## Generated visual assets

The one-page PDF, mission map, metrics chart, and demo GIFs are generated assets. Run `python3 src/run_matrix.py` and `python3 src/make_one_page_pdf.py` to recreate them locally.
