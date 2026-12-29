#!/usr/bin/env python3
"""Nav2 five-checkpoint inspection mission runner (ROS 2 Jazzy).

Sends NavigateToPose goals to Nav2 sequentially, logs per-checkpoint
success / time / retries to a JSONL file, and applies the same escalation
rule as the Python simulator: retry a failed checkpoint up to N times,
then count an operator intervention and move on.

Usage (after launching Nav2 + Gazebo TurtleBot3 and setting initial pose):
    ros2 run site_inspection_mission mission_runner \
        --ros-args -p checkpoints_file:=config/checkpoints.yaml \
                   -p results_file:=results/ros2_mission.jsonl
"""
import json
import math
import time

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node


def yaw_to_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class MissionRunner(Node):
    def __init__(self):
        super().__init__('site_inspection_mission')
        self.declare_parameter('checkpoints_file', 'config/checkpoints.yaml')
        self.declare_parameter('results_file', 'ros2_mission.jsonl')
        self.declare_parameter('max_retries', 2)
        self.declare_parameter('goal_timeout_s', 180.0)
        self.declare_parameter('engine_label', 'ros2-nav2-gazebo')
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    def run(self):
        cp_file = self.get_parameter('checkpoints_file').value
        results_file = self.get_parameter('results_file').value
        max_retries = int(self.get_parameter('max_retries').value)
        timeout = float(self.get_parameter('goal_timeout_s').value)
        with open(cp_file) as f:
            cfg = yaml.safe_load(f)
        checkpoints = cfg['checkpoints']
        self.get_logger().info('Waiting for Nav2 navigate_to_pose action server...')
        if not self.client.wait_for_server(timeout_sec=60.0):
            self.get_logger().error('Nav2 action server not available; aborting.')
            return {'engine': self.get_parameter('engine_label').value, 'error': 'nav2_unavailable'}
        summary = {'engine': self.get_parameter('engine_label').value, 'checkpoints': [],
                   'interventions': 0, 'mission_success': False}
        mission_t0 = time.time()
        for cp in checkpoints:
            record = {'name': cp['name'], 'x': cp['x'], 'y': cp['y'],
                      'success': False, 'attempts': 0, 'time_s': None}
            t0 = time.time()
            for attempt in range(max_retries + 1):
                record['attempts'] += 1
                if self._send_goal(cp, timeout):
                    record['success'] = True
                    break
                self.get_logger().warn(
                    f"{cp['name']} attempt {attempt + 1} failed")
            record['time_s'] = round(time.time() - t0, 1)
            if not record['success']:
                summary['interventions'] += 1
                self.get_logger().error(
                    f"{cp['name']} unreachable after retries -> intervention")
            summary['checkpoints'].append(record)
        summary['completion_time_s'] = round(time.time() - mission_t0, 1)
        summary['checkpoints_completed'] = sum(
            c['success'] for c in summary['checkpoints'])
        summary['mission_success'] = (
            summary['checkpoints_completed'] == len(checkpoints))
        with open(results_file, 'a') as f:
            f.write(json.dumps(summary) + '\n')
        self.get_logger().info(f"Mission summary: {json.dumps(summary)}")
        return summary

    def _send_goal(self, cp, timeout):
        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(cp['x'])
        pose.pose.position.y = float(cp['y'])
        qx, qy, qz, qw = yaw_to_quat(float(cp.get('yaw', 0.0)))
        pose.pose.orientation.x, pose.pose.orientation.y = qx, qy
        pose.pose.orientation.z, pose.pose.orientation.w = qz, qw
        goal.pose = pose
        send_future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=30.0)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future,
                                         timeout_sec=timeout)
        if not result_future.done():
            handle.cancel_goal_async()
            return False
        return result_future.result().status == GoalStatus.STATUS_SUCCEEDED


def main():
    rclpy.init()
    node = MissionRunner()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
