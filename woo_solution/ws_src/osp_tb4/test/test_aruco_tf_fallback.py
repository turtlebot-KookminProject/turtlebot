"""Unit tests for TF lookup wait timeout and fresh-frame fallback in aruco_depth."""
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from builtin_interfaces.msg import Time as RosTime
import cv2
import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
from tf2_ros import TransformException

from osp_tb4.core import aruco_components


def _stamp(sec, nanosec):
    return RosTime(sec=sec, nanosec=nanosec)


def _header(sec=1_800_000_000, nanosec=500_000_000, frame='oakd_rgb_camera_optical_frame'):
    return SimpleNamespace(stamp=_stamp(sec, nanosec), frame_id=frame)


def _tf_msg(sec=1_800_000_000, nanosec=500_000_000):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(sec, nanosec)),
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=SimpleNamespace(x=-0.5, y=0.5, z=-0.5, w=0.5),
        ),
    )


def _marker_image():
    dictionary, _, _ = aruco_components()
    make = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
    gray = np.full((200, 320), 244, dtype=np.uint8)
    gray[60:130, 120:190] = make(dictionary, 113, 70)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class ArucoTfFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        params = {'output_dir': self.tmpdir.name, 'rgb_compressed': False}

        class FakeNode:
            def __init__(node, name):
                node.declare_parameter = lambda key, default: SimpleNamespace(value=params.get(key, default))
                node.get_parameter = lambda key: SimpleNamespace(value=params[key])
                node.create_subscription = Mock()
                node.create_publisher = lambda msg_type, topic, qos: Mock(name=topic)
                node.create_timer = Mock()
                node.get_logger = Mock()
                node._clock_ns = int(1_800_000_000.55 * 1_000_000_000)
                node.get_clock = lambda: SimpleNamespace(
                    now=lambda: SimpleNamespace(nanoseconds=node._clock_ns)
                )

        modules = {
            'rclpy.node': SimpleNamespace(Node=FakeNode),
            'rclpy.qos': Mock(),
            'cv_bridge': Mock(),
            'sensor_msgs.msg': Mock(),
            'visualization_msgs.msg': Mock(),
            'tf2_ros': SimpleNamespace(
                Buffer=Mock(),
                TransformListener=Mock(),
                TransformException=TransformException,
            ),
        }
        with patch.dict(sys.modules, modules):
            self.detector_cls = runpy.run_module('osp_tb4.aruco_depth')['ArucoDepth']

    def _make_node(self, clock_sec=1_800_000_000.55):
        node = self.detector_cls()
        node.info(SimpleNamespace(k=[250.0, 0.0, 160.0, 0.0, 250.0, 100.0, 0.0, 0.0, 1.0]))
        node._clock_ns = None if clock_sec is None else int(round(clock_sec * 1_000_000_000))
        return node

    def _run_pair(self, node, header):
        bgr = _marker_image()
        depth_arr = np.full((200, 320), 1000, dtype=np.uint16)
        node.bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding=None: (
            bgr if desired_encoding == 'bgr8' else depth_arr
        )
        rgb_msg = SimpleNamespace(header=header, height=200, width=320)
        depth_msg = SimpleNamespace(header=header, height=200, width=320, encoding='16UC1')
        node.process_pair((header, rgb_msg), depth_msg)

    def test_primary_lookup_passes_exact_50ms_timeout(self):
        node = self._make_node(clock_sec=1_800_000_000.55)
        node.tf.lookup_transform.return_value = _tf_msg(1_800_000_000, 500_000_000)
        hdr = _header(1_800_000_000, 500_000_000)

        self._run_pair(node, hdr)

        node.tf.lookup_transform.assert_called_once_with(
            'odom',
            hdr.frame_id,
            rclpy.time.Time.from_msg(hdr.stamp),
            timeout=rclpy.duration.Duration(seconds=0.05),
        )
        self.assertEqual(node.metrics['tf_fallback_ok'], 0)
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)

    def test_fresh_fallback_succeeds_within_age_and_skew_limits(self):
        # Frame timestamp = ...0.500s, clock = ...0.620s (age 0.12s <= 0.15s),
        # latest TF stamp = ...0.560s (skew 0.06s <= 0.08s).
        node = self._make_node(clock_sec=1_800_000_000.62)
        calls = []

        def lookup(target, source, stamp, timeout=None):
            calls.append((target, source, stamp, timeout))
            if stamp.nanoseconds != 0:
                raise TransformException('late TF')
            return _tf_msg(1_800_000_000, 560_000_000)

        node.tf.lookup_transform.side_effect = lookup
        hdr = _header(1_800_000_000, 500_000_000)

        self._run_pair(node, hdr)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][3], rclpy.duration.Duration(seconds=0.05))
        self.assertEqual(calls[1][2], rclpy.time.Time())
        self.assertIsNone(calls[1][3])
        self.assertEqual(node.metrics['tf_fallback_ok'], 1)
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)

    def test_stale_future_and_missing_clock_rejected_without_fallback(self):
        hdr = _header(1_800_000_000, 500_000_000)
        cases = [
            ('stale_over_150ms', 1_800_000_000.70, False),
            ('future_negative_age', 1_800_000_000.45, False),
            ('missing_clock_method', None, True),
            ('missing_clock_nanoseconds', None, False),
        ]
        for label, clock_sec, delete_clock in cases:
            with self.subTest(label=label):
                node = self._make_node(clock_sec=clock_sec)
                if delete_clock:
                    del node.get_clock
                calls = []

                def lookup(target, source, stamp, timeout=None):
                    calls.append(stamp)
                    if stamp.nanoseconds != 0:
                        raise TransformException('missing exact TF')
                    return _tf_msg(1_800_000_000, 500_000_000)

                node.tf.lookup_transform.side_effect = lookup
                self._run_pair(node, hdr)

                self.assertEqual(len(calls), 1)
                self.assertEqual(node.metrics['tf_fallback_ok'], 0)
                self.assertEqual(node.metrics['tf_failed'], 1)
                self.assertEqual(node.metrics['observations'], 0)

    def test_zero_or_skewed_fallback_tf_stamp_rejected(self):
        hdr = _header(1_800_000_000, 500_000_000)
        cases = [
            ('zero_stamp', (0, 0)),
            ('skew_too_old', (1_800_000_000, 400_000_000)),
            ('skew_too_new', (1_800_000_000, 600_000_000)),
        ]
        for label, (tf_sec, tf_ns) in cases:
            with self.subTest(label=label):
                node = self._make_node(clock_sec=1_800_000_000.55)

                def lookup(target, source, stamp, timeout=None):
                    if stamp.nanoseconds != 0:
                        raise TransformException('missing exact TF')
                    return _tf_msg(tf_sec, tf_ns)

                node.tf.lookup_transform.side_effect = lookup
                self._run_pair(node, hdr)

                self.assertEqual(node.metrics['tf_fallback_ok'], 0)
                self.assertEqual(node.metrics['tf_failed'], 1)
                self.assertEqual(node.metrics['observations'], 0)

    def test_three_arg_mock_compatibility(self):
        hdr = _header(1_800_000_000, 500_000_000)

        class FakeThreeArgTf:
            def __init__(self, fail_exact):
                self.fail_exact = fail_exact
                self.calls = []

            def lookup_transform(self, target, source, stamp):
                self.calls.append((target, source, stamp))
                if self.fail_exact and stamp.nanoseconds != 0:
                    raise TransformException('late TF')
                return _tf_msg(1_800_000_000, 530_000_000)

        node_ok = self._make_node(clock_sec=1_800_000_000.55)
        node_ok.tf = FakeThreeArgTf(fail_exact=False)
        self._run_pair(node_ok, hdr)
        self.assertEqual(len(node_ok.tf.calls), 1)
        self.assertEqual(node_ok.metrics['tf_fallback_ok'], 0)
        self.assertEqual(node_ok.metrics['tf_failed'], 0)
        self.assertEqual(node_ok.metrics['observations'], 1)

        node_fb = self._make_node(clock_sec=1_800_000_000.55)
        node_fb.tf = FakeThreeArgTf(fail_exact=True)
        self._run_pair(node_fb, hdr)
        self.assertEqual(len(node_fb.tf.calls), 2)
        self.assertEqual(node_fb.tf.calls[1][2], rclpy.time.Time())
        self.assertEqual(node_fb.metrics['tf_fallback_ok'], 1)
        self.assertEqual(node_fb.metrics['tf_failed'], 0)
        self.assertEqual(node_fb.metrics['observations'], 1)

    def test_processing_and_tf_wait_latency_uses_pair_arrival_time(self):
        # Clock arrives at +0.12s (<= 0.15s) and ticks +0.06s to +0.18s during lookup wait.
        node = self._make_node(clock_sec=1_800_000_000.62)

        def lookup(target, source, stamp, timeout=None):
            if stamp.nanoseconds != 0:
                node._clock_ns = int(1_800_000_000.68 * 1_000_000_000)
                raise TransformException('late TF')
            return _tf_msg(1_800_000_000, 560_000_000)

        node.tf.lookup_transform.side_effect = lookup
        hdr = _header(1_800_000_000, 500_000_000)
        self._run_pair(node, hdr)

        self.assertEqual(node.metrics['tf_fallback_ok'], 1)
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)

    def test_explicit_arrival_now_s_survives_queue_delay(self):
        # Clock is at +0.22s by worker start, but callback captured arrival_now_s at +0.12s.
        node = self._make_node(clock_sec=1_800_000_000.72)

        def lookup(target, source, stamp, timeout=None):
            if stamp.nanoseconds != 0:
                raise TransformException('late TF')
            return _tf_msg(1_800_000_000, 560_000_000)

        node.tf.lookup_transform.side_effect = lookup
        hdr = _header(1_800_000_000, 500_000_000)
        bgr = _marker_image()
        depth_arr = np.full((200, 320), 1000, dtype=np.uint16)
        node.bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding=None: (
            bgr if desired_encoding == 'bgr8' else depth_arr
        )
        rgb_msg = SimpleNamespace(header=hdr, height=200, width=320)
        depth_msg = SimpleNamespace(header=hdr, height=200, width=320, encoding='16UC1')
        node.process_pair((hdr, rgb_msg), depth_msg, arrival_now_s=1_800_000_000.62)

        self.assertEqual(node.metrics['tf_fallback_ok'], 1)
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)

    def test_v11a12_3_env_150ms_tf_timeout_and_odom_z_drift_immunity(self):
        """TB4_ARUCO_TF_TIMEOUT_S=0.15 raises primary TF timeout to 0.15 s (real 110 ms TF lag),
        and optical-frame validation accepts markers even under +0.503 m raw odom z-drift."""
        import os
        with patch.dict(os.environ, {'TB4_ARUCO_TF_TIMEOUT_S': '0.15'}):
            node = self._make_node(clock_sec=1_800_000_000.55)
        self.assertAlmostEqual(node.tf_lookup_timeout_s, 0.15, places=4)
        tf_drifted = _tf_msg(1_800_000_000, 500_000_000)
        tf_drifted.transform.translation.z = 0.656  # +0.503 m raw odom z-drift (R1)
        node.tf.lookup_transform.return_value = tf_drifted
        hdr = _header(1_800_000_000, 500_000_000)

        self._run_pair(node, hdr)

        node.tf.lookup_transform.assert_called_once_with(
            'odom',
            hdr.frame_id,
            rclpy.time.Time.from_msg(hdr.stamp),
            timeout=rclpy.duration.Duration(seconds=0.15),
        )
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)


if __name__ == '__main__':
    unittest.main()
