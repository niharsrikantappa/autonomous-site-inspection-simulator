# ROS 2 / Nav2 / Gazebo: Setup Status and How to Run the Full Stack

## What was attempted on the build VM (Ubuntu 24.04, 4 CPU, ~8 GB RAM)

1. Added the official ROS 2 apt repository (packages.ros.org, Jazzy).
   Note: the VM's default Ubuntu mirror was unreachable through the proxy;
   switching to archive.ubuntu.com fixed apt. The ROS keyring file also
   needed world-readable permissions for apt's sandbox user.
2. `ros-jazzy-navigation2`, `ros-jazzy-nav2-bringup`,
   `ros-jazzy-nav2-map-server`, `ros-jazzy-turtlebot3-gazebo`, and
   `ros-jazzy-ros-gz-sim` are **not installable on this VM**: they depend
   (via image/map libraries) on `libgraphicsmagick1-dev`, `libheif-dev`,
   and `libpoppler-dev` at exact Ubuntu versions, but the VM ships
   patched builds (`1.4+really1.3.46-2+hatch2`, `1.23.3-1+hatch2`,
   `24.02.0-1ubuntu9.11+hatch3`). Downgrading those libraries risked
   breaking VM tooling, so it was not done.
3. Installable and installed: `ros-jazzy-rclpy`, `ros-jazzy-ros2cli`
   (+ run/pkg/launch), `ros-jazzy-nav2-msgs`, `ros-jazzy-geometry-msgs`,
   `python3-colcon-common-extensions`. Nav2 planner/controller/AMCL/
   BT-navigator/behaviors/costmap packages also passed dry-run installs;
   map-server and Gazebo are the blockers for a full physics run.
4. DDS discovery between separate processes did not work on this VM
   (FastDDS, loopback-only networking; tried localhost discovery range
   and a UDP-loopback FastDDS profile). The mock mission therefore runs
   both nodes in one process with a MultiThreadedExecutor.

## What was verified running

- `colcon build` of `ros2/site_inspection_mission` succeeds.
- `ros2/run_mock_mission.py`: real ROS 2 mission_runner node + mock
  NavigateToPose action server. Result (`results/ros2/mock_mission.jsonl`,
  engine=`ros2-mock-nav2`): 4/5 checkpoints, CP2 aborted 3 attempts ->
  1 intervention, remaining checkpoints completed, 24.3 s. This validates
  goal handling, retries, escalation, and metrics logging. It is **not**
  Nav2 or Gazebo performance evidence.

## Run the full Nav2 + Gazebo stack (normal Ubuntu 24.04 machine)

```bash
# 1. Install ROS 2 Jazzy desktop + Nav2 + TurtleBot3 Gazebo
sudo apt install ros-jazzy-desktop ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup ros-jazzy-turtlebot3-gazebo
source /opt/ros/jazzy/setup.bash

# 2. Launch Nav2 with simulated TurtleBot3 (headless:=False opens RViz)
ros2 launch nav2_bringup tb3_simulation_launch.py headless:=False
# In RViz: set "2D Pose Estimate" near (-2.0, -0.5), matching Gazebo.

# 3. Build and run this project's mission node (new terminal)
mkdir -p ~/ros2_ws/src && cp -r ros2/site_inspection_mission ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select site_inspection_mission
source install/setup.bash
ros2 run site_inspection_mission mission_runner --ros-args \
  -p checkpoints_file:=src/site_inspection_mission/config/checkpoints.yaml \
  -p results_file:=ros2_mission.jsonl
```

Verify each checkpoint pose is in free space on your map before running;
an in-obstacle goal will fail and escalate, which is itself a useful test.
Label any such results engine=`ros2-nav2-gazebo` (the node's default).

## Next fidelity steps

1. Full Nav2/Gazebo run on a machine without the library conflicts.
2. Inject failures in Gazebo: spawn a blocking obstacle, offset the
   initial pose, enclose a checkpoint; re-run the same five scenarios.
3. Compare intervention rate and recovery behaviour against the Python
   simulator; expect worse numbers (physics, sensor noise, wheel slip).
4. Only then consider a physical TurtleBot3 in a controlled space.
