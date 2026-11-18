from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def critical_exit(event,context):
    if context.is_shutdown:
        return []
    return [EmitEvent(event=Shutdown(reason='Critical mission perception/control process exited'))]


def generate_launch_description():
    project = LaunchConfiguration('project_dir')
    output = LaunchConfiguration('output_dir')
    nav_params = LaunchConfiguration('nav_params')
    slam_params = LaunchConfiguration('slam_params')
    detector=Node(package='osp_tb4', executable='aruco_depth', name='aruco_depth',
             parameters=[{'use_sim_time': True, 'output_dir': output}], output='screen')
    autopilot=Node(package='autopilot_package', executable='autopilot', name='autopilot',
             parameters=[{'use_sim_time': True, 'output_dir': output,
                          'time_limit': LaunchConfiguration('time_limit'),
                          'mission_mode': LaunchConfiguration('mission_mode'),
                          'autostart': LaunchConfiguration('autostart')}], output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('project_dir'),
        DeclareLaunchArgument('output_dir'),
        DeclareLaunchArgument('nav_params'),
        DeclareLaunchArgument('slam_params'),
        DeclareLaunchArgument('time_limit', default_value='600.0'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('mission_mode', default_value='adaptive'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(
            Path(get_package_share_directory('slam_toolbox'))/'launch/online_async_launch.py')),
            launch_arguments={'use_sim_time': 'true', 'autostart': 'true',
                              'slam_params_file': slam_params}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(
            Path(get_package_share_directory('nav2_bringup'))/'launch/navigation_launch.py')),
            launch_arguments={'use_sim_time': 'true', 'autostart': 'true',
                              'use_composition': 'False', 'params_file': nav_params,
                              'log_level': 'warn'}.items()),
        RegisterEventHandler(OnProcessExit(target_action=detector,on_exit=critical_exit)),
        RegisterEventHandler(OnProcessExit(target_action=autopilot,on_exit=critical_exit)),
        detector,autopilot,
    ])
