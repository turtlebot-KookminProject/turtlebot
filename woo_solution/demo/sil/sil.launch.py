from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess
from launch.substitutions import LaunchConfiguration,Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

# Found by package name so the same file works with /opt/ros (Ubuntu) and the macOS pixi env.
TB4_XACRO = str(Path(get_package_share_directory('turtlebot4_description')) / 'urdf/standard/turtlebot4.urdf.xacro')

def generate_launch_description():
    root=Path(__file__).resolve().parent
    return LaunchDescription([
        DeclareLaunchArgument('world',default_value=str(root/'world.json')),
        DeclareLaunchArgument('log_dir',default_value=str(root/'logs')),
        DeclareLaunchArgument('start',default_value=''),
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'use_sim_time':False,'robot_description':ParameterValue(Command(['xacro ',TB4_XACRO]),value_type=str)}]),
        ExecuteProcess(cmd=['python3',str(root/'launch_node.py'),'--world',LaunchConfiguration('world'),'--log-dir',LaunchConfiguration('log_dir'),'--start-text',LaunchConfiguration('start')],output='screen',additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}),
    ])
