#!/usr/bin/env python3
"""Run mission_runner + mock NavigateToPose server in one process.

Why one process: DDS discovery between separate processes did not work on
the build VM (FastDDS, loopback-only networking), so the mock server is
spun in a background thread with a MultiThreadedExecutor while the real
mission_runner node executes in the main thread. The action client/server
interaction, goal handling, retries, escalation, and JSONL logging are
genuine ROS 2; the server is a mock, not Nav2/Gazebo. Results are
labelled engine=ros2-mock-nav2 in the output file wrapper.
"""
import json
import os
import sys
import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mock_nav2_server import MockNav2  # noqa: E402
from site_inspection_mission.mission_runner import MissionRunner  # noqa: E402


def main():
    rclpy.init()
    mock = MockNav2()
    executor = MultiThreadedExecutor()
    executor.add_node(mock)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    mission = MissionRunner()
    # Point parameters at project-relative paths regardless of CWD defaults
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mission.set_parameters([
        rclpy.parameter.Parameter(
            'checkpoints_file',
            value=os.path.join(
                root, 'ros2/site_inspection_mission/config/checkpoints.yaml')),
        rclpy.parameter.Parameter('engine_label', value='ros2-mock-nav2'),
        rclpy.parameter.Parameter(
            'results_file',
            value=os.path.join(root, 'results/ros2/mock_mission.jsonl')),
    ])
    summary = mission.run()
    summary['engine'] = 'ros2-mock-nav2'
    summary['note'] = ('Mission runner is real ROS 2; NavigateToPose server '
                       'is a mock (Nav2/Gazebo unavailable on build VM).')
    out = os.path.join(root, 'results/ros2/mock_mission_summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    mission.destroy_node()
    mock.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
