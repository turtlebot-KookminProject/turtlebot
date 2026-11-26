"""No ROS graph: exercise the real launch setup and relay callbacks with in-memory I/O."""
import importlib.util
import json
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from geometry_msgs.msg import Transform, TwistStamped
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

import demo_relay
from reverse_scan import rear_scan_reason


def scan():
    s = LaserScan()
    s.header.frame_id = "laser"
    s.header.stamp.sec = 100
    s.angle_min = -math.pi
    s.angle_increment = math.tau/719
    s.range_min, s.range_max = .164, 12.
    s.ranges = [2.] * 720
    return s


def mount():
    t = Transform()
    t.translation.x = -.04
    t.rotation.z = t.rotation.w = math.sqrt(.5)
    return t


class GeometryTests(unittest.TestCase):
    def test_rear_front_side_and_scanner_offset(self):
        s, tr = scan(), mount()
        self.assertEqual(rear_scan_reason(s, tr), "")
        s.ranges[180] = .18  # forward in base_link, sensor mounted at +90 degrees
        self.assertEqual(rear_scan_reason(s, tr), "")
        s.ranges[539] = .25  # x=-0.29 in base_link
        self.assertEqual(rear_scan_reason(s, tr), "return_in_sweep")
        s.ranges[539] = .28
        self.assertEqual(rear_scan_reason(s, tr), "")
        s.ranges[360] = .19  # beside the swept body
        self.assertEqual(rear_scan_reason(s, tr), "return_in_sweep")

    def test_missing_rear_beam_is_unknown(self):
        for value in [float("inf"), float("nan"), 0., .12, 13.]:
            s = scan()
            s.ranges[539] = value
            self.assertEqual(rear_scan_reason(s, mount()), "unobserved_sweep")

    def test_isolated_rear_beam_dropout_bridged_when_flanked_by_clear_space(self):
        tr = mount()
        for value in [float("inf"), float("nan"), 0., 13.]:
            s = scan()
            for idx in range(538, 541):
                s.ranges[idx] = value  # ~1.5 cm gap at 0.30 m radius
            self.assertEqual(rear_scan_reason(s, tr, max_gap_m=0.025, max_unknown_ratio=0.15), "")
        wide = scan()
        for idx in range(525, 545):
            wide.ranges[idx] = float("inf")  # >= 3 cm wide gap stays blocked
        self.assertEqual(rear_scan_reason(wide, tr, max_gap_m=0.025, max_unknown_ratio=0.15), "unobserved_sweep")
        near_obs = scan()
        near_obs.ranges[538] = 0.28  # clear of limit (~0.25) by only 3 cm (< 5 cm safety margin)
        near_obs.ranges[539] = float("inf")
        self.assertEqual(rear_scan_reason(near_obs, tr, max_gap_m=0.025, max_unknown_ratio=0.15), "unobserved_sweep")
        hit = scan()
        hit.ranges[538] = float("inf")
        hit.ranges[539] = 0.24
        self.assertEqual(rear_scan_reason(hit, tr, max_gap_m=0.025, max_unknown_ratio=0.15), "return_in_sweep")
        noisy = scan()
        for idx in range(420, 660, 2):  # > 15% of rear rays unknown
            noisy.ranges[idx] = float("inf")
        self.assertEqual(rear_scan_reason(noisy, tr, max_gap_m=0.025, max_unknown_ratio=0.15), "unobserved_sweep")

    def test_bad_coverage_and_plane(self):
        s = scan()
        s.ranges = [5.] * 200
        self.assertEqual(rear_scan_reason(s, mount()), "geometry")
        tr = Transform()
        tr.rotation.x = tr.rotation.w = math.sqrt(.5)
        self.assertEqual(rear_scan_reason(scan(), tr), "geometry")

    def test_inverted_and_clockwise_sensor(self):
        s, tr = scan(), Transform()
        tr.rotation.w, tr.rotation.x = 0., 1.
        s.angle_min, s.angle_increment = math.pi, -math.tau/719
        s.ranges[0] = .20
        self.assertEqual(rear_scan_reason(s, tr), "return_in_sweep")


class RelayTests(unittest.TestCase):
    def relay(self, enabled):
        # Only replace clock/transport/TF. Never call rclpy.init or spin.
        node = demo_relay.Relay.__new__(demo_relay.Relay)
        node.create_timer = Mock()
        node.create_subscription = Mock()
        node.create_publisher = Mock(side_effect=lambda *args: Mock())
        node.declare_parameter = lambda k, v: SimpleNamespace(value=enabled if k == "reverse_scan_guard" else v)
        node.get_logger = Mock()
        self.ros_ns = 100_010_000_000
        self.monotonic = 50.
        node.get_clock = lambda: SimpleNamespace(now=lambda: demo_relay.Time(nanoseconds=self.ros_ns))
        node.log_event = Mock()
        with patch.object(demo_relay.Node, "__init__", return_value=None), patch.object(
                demo_relay, "Buffer"), patch.object(demo_relay, "TransformListener"):
            node.__init__()
        node.tf.lookup_transform.return_value.transform = mount()
        clock = patch.object(demo_relay.time, "monotonic", side_effect=lambda: self.monotonic)
        clock.start()
        self.addCleanup(clock.stop)
        return node

    def request(self, node, v=-.06, w=0., source="recovery", frame="base_link"):
        m = TwistStamped()
        m.header.frame_id = frame
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        node.forward(m, source)
        return node.out.publish.call_args.args[0].twist.linear.x

    def test_default_forwards_without_scan_and_keeps_estop_priority(self):
        node = self.relay(False)
        self.assertEqual(node.create_timer.call_count, 1)
        self.assertEqual(self.request(node), -.06)
        count = node.out.publish.call_count
        self.request(node, .20, source="nav2")
        self.assertEqual(node.out.publish.call_count, count)
        node.on_estop(Bool(data=True))
        self.assertEqual(node.out.publish.call_args.args[0].twist.linear.x, 0.)
        self.request(node)
        self.assertEqual(node.out.publish.call_count, count+1)
        node.on_estop(Bool(data=False))
        self.assertEqual(self.request(node), -.06)
        state = json.loads(node.state_pub.publish.call_args.args[0].data)
        self.assertEqual((state["guard"], state["blocked"]), ("none (relay only)", ""))

    def test_disable_or_stop_on_sensor_loss(self):
        node = self.relay(True)
        self.assertEqual(self.request(node), 0.)
        isolated = scan()
        isolated.ranges[539] = float("inf")
        node.on_scan(isolated)
        self.assertEqual(self.request(node), -.06)
        self.monotonic += .291  # deadline from acquisition, independent of another cmd
        node.check_reverse()
        self.assertEqual(node.command, [0., 0.])
        self.assertEqual(node.reverse_blocked, "scan_age")
        self.assertEqual(self.request(node), 0.)

    def test_new_hazard_stops_active_reverse_and_old_clear_cannot_rearm(self):
        node = self.relay(True)
        clear = scan()
        node.on_scan(clear)
        self.assertEqual(self.request(node, w=.3), -.06)
        obstacle = scan()
        obstacle.header.stamp.nanosec = 1
        obstacle.ranges[539] = .25
        node.on_scan(obstacle)
        self.assertEqual(node.command, [0., 0.])
        self.assertEqual(node.reverse_blocked, "return_in_sweep")
        node.on_scan(clear)
        self.assertEqual(self.request(node), 0.)
        self.assertEqual(self.request(node, .20), .20)
        self.request(node, 0., .3)
        self.assertEqual(node.command, [0., .3])

    def test_tf_stamp_speed_and_frame(self):
        node = self.relay(True)
        for sec in (0, 99, 101):
            s = scan()
            s.header.stamp.sec = sec
            node.on_scan(s)
            self.assertEqual(self.request(node), 0.)
        node.on_scan(scan())
        for v, w, frame in [(-.09, 0., "base_link"), (-.06, .31, "base_link"), (-.06, 0., "map")]:
            self.assertEqual(self.request(node, v, w, frame=frame), 0.)
        self.monotonic += .01
        self.assertEqual(self.request(node), -.06)
        node.tf.lookup_transform.side_effect = RuntimeError("missing transform")
        node.on_scan(scan())
        self.assertEqual(node.reverse_blocked, "scan_tf")
        self.assertEqual(node.command, [0., 0.])
        node.on_estop(Bool(data=True))
        node.publish_state()
        self.assertEqual(json.loads(node.state_pub.publish.call_args.args[0].data)["blocked"], "estop")


class LaunchTests(unittest.TestCase):
    def setup_args(self, overrides):
        path = Path(__file__).with_name("demo.launch.py")
        spec = importlib.util.spec_from_file_location("contact_launch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ctx = LaunchContext()
        ctx.launch_configurations["run_dir"] = "/unused"
        for action in module.generate_launch_description().entities:
            if isinstance(action, DeclareLaunchArgument):
                action.execute(ctx)
        with patch.dict(os.environ, {"TB4_AUTOPILOT_PARAMS": json.dumps(overrides)}), patch.object(
                module, "get_package_share_directory", return_value="/unused"), patch.object(
                module, "Node", wraps=module.Node) as nodes:
            module.setup(ctx)
        return {c.kwargs["name"]: c.kwargs for c in nodes.call_args_list}

    def test_isolated_boolean_run_switch(self):
        default = self.setup_args({"foo": 17})
        self.assertEqual(self.setup_args({"foo": 17, "reverse_scan_guard": False}), default)
        enabled = self.setup_args({"foo": 17, "reverse_scan_guard": True})
        self.assertNotIn("prior_room", enabled)
        self.assertNotIn("glass_scan_wall", enabled)
        self.assertTrue(enabled["demo_relay"]["parameters"][0].pop("reverse_scan_guard"))
        self.assertFalse(default["demo_relay"]["parameters"][0].pop("reverse_scan_guard"))
        self.assertEqual(enabled, default)
        self.assertEqual(enabled["autopilot"]["parameters"][0]["foo"], 17)
        self.assertNotIn("reverse_scan_guard", enabled["autopilot"]["parameters"][0])
        for value in ("false", 1, None):
            with self.assertRaisesRegex(ValueError, "JSON boolean"):
                self.setup_args({"reverse_scan_guard": value})


if __name__ == "__main__":
    unittest.main()
