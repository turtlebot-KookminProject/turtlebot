from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess
from launch.substitutions import LaunchConfiguration,Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    root=Path(__file__).resolve().parent
    return LaunchDescription([
        DeclareLaunchArgument('world',default_value=str(root/'world.json')),
        DeclareLaunchArgument('log_dir',default_value=str(root/'logs')),
        DeclareLaunchArgument('start',default_value=''),
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'use_sim_time':False,'robot_description':ParameterValue(Command(['xacro ','/opt/ros/jazzy/share/turtlebot4_description/urdf/standard/turtlebot4.urdf.xacro']),value_type=str)}]),
        ExecuteProcess(cmd=['python3',str(root/'launch_node.py'),'--world',LaunchConfiguration('world'),'--log-dir',LaunchConfiguration('log_dir'),'--start-text',LaunchConfiguration('start')],output='screen',additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}),
    ])
