"""Regression tests for v3 Nav2 planner/controller and rosbag shutdown parameters."""
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from make_params import NAV2_STACKS, nav_params


class NavParamsV3Tests(unittest.TestCase):
    def test_default_planner_enables_astar(self):
        cfg = nav_params(0.306, 0.40)
        grid_based = cfg["planner_server"]["ros__parameters"]["GridBased"]
        self.assertTrue(grid_based["use_astar"])
        self.assertTrue(grid_based["allow_unknown"])
        self.assertEqual(grid_based["tolerance"], 0.5)

    def test_adaptive_velocity_sets_carrot_collision_time_on_non_mppi(self):
        base = nav_params(0.306, 0.40)
        self.assertEqual(
            base["controller_server"]["ros__parameters"]["FollowPath"][
                "max_allowed_time_to_collision_up_to_carrot"
            ],
            1.0,
        )
        for stack in NAV2_STACKS:
            cfg = nav_params(0.306, 0.40, nav2_stack=stack, adaptive_velocity=True)
            fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            if stack == "smac_mppi":
                self.assertEqual(fp["plugin"], "nav2_mppi_controller::MPPIController")
                self.assertNotIn("max_allowed_time_to_collision_up_to_carrot", fp)
            else:
                self.assertEqual(fp["max_allowed_time_to_collision_up_to_carrot"], 0.7)

    def test_rosbag_record_shutdown_timeouts(self):
        modules = {
            name: Mock()
            for name in (
                "ament_index_python.packages",
                "launch",
                "launch.actions",
                "launch.event_handlers",
                "launch.events",
                "launch.launch_description_sources",
                "launch.substitutions",
                "launch_ros.actions",
            )
        }
        modules["ament_index_python.packages"].get_package_share_directory.return_value = "/share/slam_toolbox"
        modules["launch.substitutions"].LaunchConfiguration.side_effect = lambda key: SimpleNamespace(
            perform=lambda context: context[key]
        )
        defaults = {}
        modules["launch.actions"].DeclareLaunchArgument.side_effect = lambda key, **kw: defaults.update(
            {key: kw.get("default_value")}
        )
        exec_proc = modules["launch.actions"].ExecuteProcess
        with patch.dict(sys.modules, modules), patch.dict(os.environ, TB4_AUTOPILOT_PARAMS="{}"):
            launch = runpy.run_path(str(Path(__file__).with_name("demo.launch.py")))
            launch["generate_launch_description"]()
            launch["setup"](dict(defaults, record="true", run_dir="/tmp/test_v3"))

        bag_calls = [
            call.kwargs
            for call in exec_proc.call_args_list
            if call.kwargs.get("cmd", [])[:3] == ["ros2", "bag", "record"]
        ]
        self.assertEqual(len(bag_calls), 1)
        self.assertEqual(bag_calls[0]["sigterm_timeout"], "12")
        self.assertEqual(bag_calls[0]["sigkill_timeout"], "5")

    def test_global_and_local_scan_self_clearing_and_retopic(self):
        for adaptive in (False, True):
            cfg = nav_params(0.306, 0.40, adaptive_velocity=adaptive, scan_topic="/demo/scan_walled")
            gcm = cfg["global_costmap"]["global_costmap"]["ros__parameters"]
            lcm = cfg["local_costmap"]["local_costmap"]["ros__parameters"]
            gscan = gcm["obstacle_layer"]["scan"]
            lscan = lcm["voxel_layer"]["scan"]
            self.assertLess(gscan["obstacle_max_range"], gscan["raytrace_max_range"])
            self.assertTrue(gscan["inf_is_valid"])
            self.assertEqual(gscan["topic"], "/demo/scan_walled")
            self.assertLess(lscan["obstacle_max_range"], lscan["raytrace_max_range"])
            self.assertTrue(lscan["inf_is_valid"])
            self.assertEqual(lscan["topic"], "/demo/scan_walled")


if __name__ == "__main__":
    unittest.main()
