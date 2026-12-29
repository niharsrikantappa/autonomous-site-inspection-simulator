from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('checkpoints_file',
                              default_value='config/checkpoints.yaml'),
        DeclareLaunchArgument('results_file',
                              default_value='ros2_mission.jsonl'),
        Node(
            package='site_inspection_mission',
            executable='mission_runner',
            name='site_inspection_mission',
            output='screen',
            parameters=[{
                'checkpoints_file': LaunchConfiguration('checkpoints_file'),
                'results_file': LaunchConfiguration('results_file'),
            }],
        ),
    ])
