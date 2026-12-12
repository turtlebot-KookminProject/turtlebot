"""Exercise actual detector and demo callbacks with ROS messages, without starting ROS."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException
from visualization_msgs.msg import Marker, MarkerArray

from demo_autopilot import Autopilot, DemoAutopilot
from exposure_timing import ExposureTiming, ns


def stamped(parent, child, stamp, translation, rotation):
    tf = TransformStamped()
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.header.stamp.sec, tf.header.stamp.nanosec = divmod(stamp, 10**9)
    t, q = tf.transform.translation, tf.transform.rotation
    t.x, t.y, t.z = map(float, translation)
    q.x, q.y, q.z, q.w = map(float, rotation.as_quat())
    return tf


class CallbackTests(unittest.TestCase):
    def test_detector_to_demo_frame_and_mode(self):
        fixture_path = Path(__file__).resolve().parents[1]/"ws_src/osp_tb4/test/test_aruco_tf_fallback.py"
        spec = importlib.util.spec_from_file_location("detector_fixture", fixture_path)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        fixture_case = fixture.ArucoTfFallbackTests()
        fixture_case.setUp()
        self.addCleanup(fixture_case.doCleanups)
        hdr = fixture._header(4, 0)
        image_tf = stamped("odom", hdr.frame_id, 4_000_000_000,
                           [0, 0, 0], Rotation.from_quat([-.5,.5,-.5,.5]))
        with patch.dict(os.environ, TB4_EXPOSURE_TIMING="observe"):
            detector = fixture_case._make_node(clock_sec=4.01)
        detector.tf.lookup_transform.return_value = image_tf
        with patch.dict(detector.process_pair.__globals__, Marker=Marker, MarkerArray=MarkerArray):
            fixture_case._run_pair(detector, hdr)
        raw = detector.pub.publish.call_args.args[0]
        self.assertEqual(len(raw.markers), 1)
        msg = raw.markers[0]
        meta = json.loads(msg.text)
        self.assertTrue(meta["exposure"]["camera_tf_exact"])
        self.assertEqual(meta["exposure"]["depth_ns"], ns(hdr.stamp))

        node = object.__new__(DemoAutopilot)
        node.started, node.finished, node.excluded_marker_id = 1., False, -1
        node.strict_marker_tf, node.tracks = False, {}
        node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=4_030_000_000))
        node.tf = Mock()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        node.out = Path(temp.name)
        nominal = stamped("map", "odom", 4_000_000_000, [1.,2.,0.], Rotation.from_euler("z", .65))
        earlier = 3_920_000_000
        effective_map = stamped("map", "odom", earlier, [1.,2.,0.], Rotation.from_euler("z", .65))
        effective_cam = stamped("odom", hdr.frame_id, earlier, [.03,0,0],
                                Rotation.from_euler("z", .04)*Rotation.from_quat([-.5,.5,-.5,.5]))
        def lookup(parent, child, time):
            if time.nanoseconds == 4_000_000_000:
                return nominal
            self.assertEqual(time.nanoseconds, earlier)
            return effective_map if (parent,child) == ("map","odom") else effective_cam
        node.tf.lookup_transform.side_effect = lookup
        def run(mode):
            node.marker_timing = ExposureTiming(mode) if mode else None
            if mode:
                node.marker_timing.frame = hdr.frame_id
                node.marker_timing.fit.lock_ms = -80
            with patch.object(Autopilot, "observations", autospec=True) as downstream:
                node.observations(raw)
                emitted = downstream.call_args.args[1].markers[0]
            p = emitted.pose.position
            self.assertEqual(ns(emitted.header.stamp), ns(hdr.stamp))
            return np.array([p.x,p.y,p.z]), json.loads(emitted.text)["normal_odom"]
        baseline = run(None)
        a = run("observe")
        np.testing.assert_array_equal(a[0], baseline[0])
        np.testing.assert_array_equal(a[1], baseline[1])
        b = run("correct")
        log = [json.loads(l) for l in (node.out/"exposure_timing.jsonl").read_text().splitlines()]
        self.assertEqual([r["reason"] for r in log], ["observed","applied"])
        np.testing.assert_allclose(b[0], log[0]["proposed_map_xyz"])
        self.assertGreater(np.linalg.norm(b[0]-a[0]), .01)
        np.testing.assert_allclose(b[1], Rotation.from_euler("z", .04).apply(a[1]))
        def fallback(parent, child, time):
            if time.nanoseconds:
                raise TransformException("no data")
            return nominal
        node.tf.lookup_transform.side_effect = fallback
        unverified = run("correct")
        np.testing.assert_array_equal(unverified[0], baseline[0])
        last = json.loads((node.out/"exposure_timing.jsonl").read_text().splitlines()[-1])
        self.assertEqual(last["reason"], "stale_or_unverified_tf")
        self.assertTrue(last["nominal_map_fallback"])
        np.testing.assert_array_equal(last["output_map_xyz"], baseline[0])
