"""Pre-run cleanup: demo/cleanup.bash (laptop) and robot_demo.bash trim (robot) stop only what they should.

Fake processes carry the real command lines (exec -a) and run as this user. Linux only (pgrep -a, /proc).
Restrict pgrep to the process groups created by each test.
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEANUP = HERE / "cleanup.bash"
ROBOT_DEMO = HERE / "wireless" / "robot_demo.bash"


def spawn(cmdline):
    # argv[0] holds the whole fake command line; /proc/PID/cmdline then reads like the real process.
    return subprocess.Popen(["bash", "-c", 'exec -a "$0" sleep 60', cmdline],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


@unittest.skipUnless(sys.platform.startswith("linux"), "pgrep -a and /proc command lines are Linux behaviour")
class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.procs = {}
        self.runs = tempfile.TemporaryDirectory()
        # Each fake process is a session leader. Run the real pgrep with an extra
        # group filter so shared operator processes can never enter the kill list.
        pgrep = Path(self.runs.name) / "pgrep"
        pgrep.write_text('#!/bin/sh\nexec /usr/bin/pgrep -g "$TB4_TEST_GROUPS" "$@"\n')
        pgrep.chmod(0o700)

    def tearDown(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.kill()
            p.wait()
        self.runs.cleanup()

    def start(self, **cmdlines):
        for name, cmd in cmdlines.items():
            self.procs[name] = spawn(cmd)
        time.sleep(0.3)

    def alive(self):
        time.sleep(0.2)
        for p in self.procs.values():
            p.poll()
        return {n for n, p in self.procs.items() if p.returncode is None}

    def run_script(self, *args, env=None):
        e = dict(os.environ, TB4_DEMO_RUNS=self.runs.name, **(env or {}))
        e["PATH"] = self.runs.name + os.pathsep + e["PATH"]
        e["TB4_TEST_GROUPS"] = ",".join(str(p.pid) for p in self.procs.values())
        return subprocess.run(["bash", *args], capture_output=True, text=True, env=e, timeout=30)

    LAPTOP = dict(
        hung_call="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 service call /mission/abort std_srvs/srv/Trigger {}",
        hz="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 topic hz /scan",
        daemon="/usr/bin/python3 -c from ros2cli.daemon.daemonize import main; main() --name ros2-daemon",
        check="python3 /home/ros/tb4_demo/demo/wireless/wired_check.py --seconds 300",
        rviz="/opt/ros/jazzy/lib/rviz2/rviz2 -d demo.rviz",
        estop="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 topic pub --once -w 0 /demo/estop std_msgs/msg/Bool {data: true}",
        launch="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch demo.launch.py",
        run="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 run tf2_ros static_transform_publisher",
        dashboard="python3 /home/ros/tb4_demo/demo/demo_dashboard.py",
        bridge="/home/ros/tb4_wireless/bin/zenoh-bridge-ros2dds -c vm_bridge_demo.json",
    )
    LAPTOP_STOP = {"hung_call", "hz", "daemon", "check", "rviz"}

    def test_laptop_stops_only_leftovers(self):
        self.start(**self.LAPTOP)
        r = self.run_script(str(CLEANUP))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.alive(), set(self.LAPTOP) - self.LAPTOP_STOP, r.stdout)
        self.assertIn(f"stopped {len(self.LAPTOP_STOP)} process(es)", r.stdout)

    def test_laptop_dry_run_stops_nothing(self):
        self.start(**self.LAPTOP)
        r = self.run_script(str(CLEANUP), "--dry-run")
        self.assertEqual(self.alive(), set(self.LAPTOP), r.stdout)
        self.assertIn(f"dry run, {len(self.LAPTOP_STOP)} process(es)", r.stdout)

    def test_laptop_skips_while_a_stack_runs(self):
        self.start(**self.LAPTOP)
        stack = spawn("ros2 launch demo.launch.py")
        try:
            (Path(self.runs.name) / "current.pid").write_text(str(stack.pid))
            r = self.run_script(str(CLEANUP))
            self.assertIn("a demo stack is running", r.stdout)
            self.assertEqual(self.alive(), set(self.LAPTOP))
        finally:
            stack.kill(); stack.wait()

    ROBOT = dict(
        joy="/opt/ros/jazzy/lib/joy_linux/joy_linux_node --ros-args -r __node:=joy_linux_node -r __ns:=/",
        teleop="/opt/ros/jazzy/lib/teleop_twist_joy/teleop_node --ros-args -r __node:=teleop_twist_joy_node",
        agg="/opt/ros/jazzy/lib/diagnostic_aggregator/aggregator_node --ros-args -r __ns:=/",
        diag="/usr/bin/python3 /opt/ros/jazzy/lib/turtlebot4_diagnostics/diagnostics_updater --ros-args -r __ns:=/",
        daemon="/usr/bin/python3 -c from ros2cli.daemon.daemonize import main; main() --name ros2-daemon",
        bringup="/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch /tmp/turtlebot4.launch.py",
        node="/opt/ros/jazzy/lib/turtlebot4_node/turtlebot4_node --ros-args -r __ns:=/",
        lidar="/opt/ros/jazzy/lib/rplidar_ros/rplidar_composition --ros-args -r __node:=rplidar_composition",
        camera="/opt/ros/jazzy/lib/rclcpp_components/component_container --ros-args -r __node:=oakd_container",
        create3="/opt/ros/jazzy/lib/create3_republisher/create3_republisher --ros-args -r __ns:=/",
        filter="python3 /home/ubuntu/tb4_demo_wireless/robot_cmd_filter.py sessions/current/cmd_filter.jsonl",
    )
    ROBOT_STOP = {"joy", "teleop", "diag", "daemon"}  # agg: its exit shuts the bringup down

    def run_trim(self, *args, env=None):
        # Only the trim function: the case dispatch would first ask the robot's DDS graph for foreign drivers.
        prog = f'source <(sed -n "/^TRIM_RE=/,/^}}/p" "{ROBOT_DEMO}"); trim_processes "$@"'
        return self.run_script("-c", prog, "trim", *args, env=env)

    def test_robot_trim_stops_only_unused_bringup_nodes(self):
        self.start(**self.ROBOT)
        r = self.run_trim()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.alive(), set(self.ROBOT) - self.ROBOT_STOP, r.stdout)

    def test_robot_trim_can_keep_diagnostics(self):
        self.start(**self.ROBOT)
        self.run_trim(env={"TB4_TRIM_KEEP_DIAG": "1"})
        self.assertEqual(self.alive(), set(self.ROBOT) - (self.ROBOT_STOP - {"diag"}))

    def test_robot_trim_dry_run(self):
        self.start(**self.ROBOT)
        r = self.run_trim("--dry-run")
        self.assertEqual(self.alive(), set(self.ROBOT), r.stdout)

    def test_robot_dispatch_has_trim(self):
        text = ROBOT_DEMO.read_text()
        self.assertIn("  trim)\n    refuse_if_foreign", text)


if __name__ == "__main__":
    unittest.main()
