"""Launch the new demo stack (demo_autopilot + demo_guard + no-backup Nav2) on Isaac Sim."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent,
                            IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ISAAC_DIR = Path(os.path.abspath(__file__)).parent
DEMO_DIR = ISAAC_DIR.parent
SERVERS = [
    ("nav2_controller", "controller_server", [("cmd_vel", "/demo/nav_raw")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_smoother", "smoother_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "/demo/nav_raw")]),
    ("nav2_bt_navigator", "bt_navigator", []),
    (
        "nav2_velocity_smoother",
        "velocity_smoother",
        [("cmd_vel", "/demo/nav_raw"), ("cmd_vel_smoothed", "/demo/smoothed")],
    ),
    ("nav2_collision_monitor", "collision_monitor", []),
]


def setup(context):
    get = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    run = Path(get("run_dir"))
    nav_params = str(run / "nav2_isaac_demo.yaml")
    slam_params = str(run / "slam_isaac_demo.yaml")
    speed, max_w = float(get("speed")), float(get("max_angular"))
    py = os.environ.get("TB4_DEMO_PYTHON", "/usr/bin/python3")
    bt_xml = str(DEMO_DIR / "navigate_no_backup.xml")

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(Path(get_package_share_directory("slam_toolbox")) / "launch/online_async_launch.py")
            ),
            launch_arguments={
                "use_sim_time": "true",
                "autostart": "true",
                "slam_params_file": slam_params,
            }.items(),
        )
    ]
    for pkg, name, remaps in SERVERS:
        extra = [{"default_nav_to_pose_bt_xml": bt_xml}] if name == "bt_navigator" else []
        actions.append(
            Node(
                package=pkg,
                executable=name,
                name=name,
                output="screen",
                parameters=[nav_params, *extra, {"use_sim_time": True}],
                remappings=remaps,
                ros_arguments=["--log-level", "warn"],
            )
        )
    actions.append(
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[
                {
                    "autostart": True,
                    "use_sim_time": True,
                    "bond_timeout": 5.0,
                    "node_names": [s[1] for s in SERVERS],
                }
            ],
        )
    )

    out = str(run)
    shim = Node(
        executable=py,
        arguments=[str(ISAAC_DIR / "isaac_create3_shim.py")],
        name="isaac_create3_shim",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )
    detector = Node(
        package="osp_tb4",
        executable="aruco_depth",
        name="aruco_depth",
        output="screen",
        parameters=[{"use_sim_time": True, "output_dir": out}],
    )
    autopilot = Node(
        executable=py,
        arguments=[str(DEMO_DIR / "demo_autopilot.py")],
        name="autopilot",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "output_dir": out,
                "autostart": get("autostart") == "true",
                "mission_mode": "adaptive",
                "target_count": 3,
                "time_limit": float(get("time_limit")),
                "travel_speed": speed,
                "max_angular": max_w,
            }
        ],
        remappings=[("/cmd_vel", "/demo/mission_stop_twist")],
    )
    guard = Node(
        executable=py,
        arguments=[str(DEMO_DIR / "demo_guard.py")],
        name="demo_guard",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "max_linear": speed,
                "max_angular": max_w,
                "require_mission": True,
            }
        ],
        remappings=[("/cmd_vel", "/demo/cmd_vel_stamped")],
    )
    actions += [shim, detector, autopilot, guard]
    for critical in (shim, detector, autopilot, guard):
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=critical,
                    on_exit=lambda event, ctx: []
                    if ctx.is_shutdown
                    else [EmitEvent(event=Shutdown(reason="critical demo process exited"))],
                )
            )
        )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("run_dir"),
            DeclareLaunchArgument("speed", default_value="0.25"),
            DeclareLaunchArgument("max_angular", default_value="0.7"),
            DeclareLaunchArgument("time_limit", default_value="600.0"),
            DeclareLaunchArgument("autostart", default_value="true"),
            OpaqueFunction(function=setup),
        ]
    )
