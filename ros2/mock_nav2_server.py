#!/usr/bin/env python3
"""Mock NavigateToPose action server for validating the mission runner.

HONEST SCOPE: This is NOT Nav2 and NOT Gazebo. It exists because
ros-jazzy-nav2-map-server and ros-jazzy-turtlebot3-gazebo could not be
installed on this VM (dependency conflicts with VM-patched system
libraries; see docs/ros2-setup.md). It lets us verify that the real
ROS 2 mission_runner node builds, discovers the action server, sends
goals, handles success/failure, retries, escalates, and logs metrics.

Behaviour: goals succeed after a simulated travel time proportional to
distance from the previous goal, except goals inside the "enclosed"
rectangle (x>1.2 and y>0.8), which abort, simulating an unreachable
checkpoint. Results from this server must be labelled
engine=ros2-mock-nav2, never presented as Nav2/Gazebo results.
"""
import math
import time

import rclpy
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node


class MockNav2(Node):
    def __init__(self):
        super().__init__('mock_nav2_server')
        self._server = ActionServer(
            self, NavigateToPose, 'navigate_to_pose',
            execute_callback=self.execute,
            goal_callback=lambda req: GoalResponse.ACCEPT,
            cancel_callback=lambda req: CancelResponse.ACCEPT)
        self.prev = (-2.0, -0.5)
        self.get_logger().info('Mock NavigateToPose server ready (NOT Nav2)')

    def execute(self, goal_handle):
        pose = goal_handle.request.pose.pose.position
        x, y = pose.x, pose.y
        result = NavigateToPose.Result()
        if x > 1.2 and y > 0.8:
            self.get_logger().warn(f'Goal ({x:.2f},{y:.2f}) unreachable -> abort')
            time.sleep(1.0)
            goal_handle.abort()
            return result
        dist = math.hypot(x - self.prev[0], y - self.prev[1])
        travel = max(1.0, dist / 0.5)  # 0.5 m/s simulated
        self.get_logger().info(
            f'Goal ({x:.2f},{y:.2f}) dist={dist:.2f}m travel={travel:.1f}s')
        time.sleep(travel)
        self.prev = (x, y)
        goal_handle.succeed()
        return result


def main():
    rclpy.init()
    node = MockNav2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
