"""Exercise detector callbacks and launch wiring locally, with ROS interfaces stubbed."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import numpy.fft  # noqa: F401  load before patch.dict(sys.modules): numpy 2 refuses a second load (macOS env)


def header(frame='oakd_rgb_camera_optical_frame', ns=987654321):
    return SimpleNamespace(stamp=SimpleNamespace(sec=1_800_000_000, nanosec=ns), frame_id=frame)


class DetectorTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.params = {'output_dir': self.directory.name, 'rgb_compressed': True}

        class Node:
            def __init__(node, name):
                node.declare_parameter = lambda key, default: SimpleNamespace(value=self.params.get(key, default))
                node.get_parameter = lambda key: SimpleNamespace(value=self.params[key])
                node.create_subscription = Mock()
                node.create_publisher = lambda message_type, topic, qos: Mock(name=topic)
                node.create_timer = Mock()

        modules = {name: Mock() for name in ('rclpy', 'rclpy.qos', 'cv_bridge', 'sensor_msgs.msg',
                                             'visualization_msgs.msg', 'tf2_ros')}
        # OpenCV 5 reports an empty array instead of None for a blank frame.
        # Real MarkerArray().markers starts empty, unlike a truthy Mock.
        modules['visualization_msgs.msg'].MarkerArray.side_effect = lambda: SimpleNamespace(markers=[])
        modules['rclpy.node'] = SimpleNamespace(Node=Node)
        with patch.dict(sys.modules, modules):
            self.detector = runpy.run_module('osp_tb4.aruco_depth')['ArucoDepth']
        self.sensor = modules['sensor_msgs.msg']
        self.ros = modules['rclpy']
        self.qos = modules['rclpy.qos'].qos_profile_sensor_data
        self.depth = SimpleNamespace(header=header(), width=1280, height=720)

    def test_jpeg_pairs_with_original_header_in_either_order(self):
        for depth_first, (w, h) in [(False, (1920, 1080)), (True, (1280, 720))]:
            with self.subTest(depth_first=depth_first):
                node = self.detector()
                node.create_subscription.assert_any_call(self.sensor.CompressedImage,
                    '/oakd/rgb/preview/image_raw/compressed', node.rgb, self.qos)
                node.process_pair = Mock()
                color = np.full((h, w, 3), (24, 90, 171), np.uint8)
                jpeg = cv2.imencode('.jpg', color)[1]
                rgb = SimpleNamespace(header=header(), data=jpeg.tobytes())
                if depth_first:
                    node.depth(self.depth)
                node.rgb(rgb)
                if not depth_first:
                    node.depth(self.depth)
                node.process_pair.assert_called_once()
                (original, pixels), depth = node.process_pair.call_args.args
                self.assertIs(original, rgb.header)
                self.assertEqual((original.stamp.sec, original.stamp.nanosec, original.frame_id),
                                 (1_800_000_000, 987654321, 'oakd_rgb_camera_optical_frame'))
                self.assertIs(depth, self.depth)
                np.testing.assert_array_equal(pixels, cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
                with patch('time.monotonic', return_value=node.monitoring_start + 5.25):
                    node.save_metrics()
                metrics = json.loads((Path(self.directory.name) / 'perception_metrics.json').read_text())
                for key, value in dict(rgb_received=1, depth_received=1, paired=1, rgb_decode_failed=0,
                                       rgb_width=w, rgb_height=h, depth_width=1280, depth_height=720,
                                       monitoring_interval_s=5.25).items():
                    self.assertEqual(metrics[key], value, key)

    def test_mismatched_frame_or_nanosecond_does_not_pair(self):
        node = self.detector()
        node.process_pair = Mock()
        node.depth(self.depth)
        data = cv2.imencode('.jpg', np.zeros((8, 8, 3), np.uint8))[1].tobytes()
        for mismatch in (header(frame='other_optical_frame'), header(ns=987654320)):
            node.rgb(SimpleNamespace(header=mismatch, data=data))
        node.process_pair.assert_not_called()
        self.assertEqual(node.metrics['paired'], 0)
        self.assertEqual(len(node.pairs.rgb), 2)
        self.assertEqual(len(node.pairs.depth), 1)

    def test_invalid_jpeg_counts_as_received_without_pairing(self):
        node = self.detector()
        node.process_pair = Mock()
        node.depth(self.depth)
        for data in (b'', b'invalid jpeg'):
            node.rgb(SimpleNamespace(header=header(), data=data))
        node.process_pair.assert_not_called()
        self.assertEqual(node.metrics['rgb_received'], 2)
        self.assertEqual(node.metrics['rgb_decode_failed'], 2)
        self.assertIsNone(node.metrics['rgb_width'])
        self.assertFalse(node.pairs.rgb)
        self.assertEqual(len(node.pairs.depth), 1)

    def test_outline_heartbeat_requires_an_exact_pair_and_valid_depth(self):
        self.assertIsNone(self.detector().corner_pair_pub)
        self.params['box_corner_probe'] = True
        with patch.dict(sys.modules, {'std_msgs.msg': SimpleNamespace(Header=type('Header', (), {}))}):
            node = self.detector()
        node.info(SimpleNamespace(k=[1000., 0., 640., 0., 1000., 360., 0., 0., 1.]))
        node.tf.lookup_transform.return_value.transform = SimpleNamespace(
            translation=SimpleNamespace(x=0., y=0., z=0.), rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))
        jpeg = cv2.imencode('.jpg', np.full((720, 1280, 3), 255, np.uint8))[1].tobytes()
        depth = SimpleNamespace(header=header(), height=360, width=640, encoding='16UC1')
        node.bridge.imgmsg_to_cv2.return_value = np.zeros((360, 640), np.uint16)
        node.rgb(SimpleNamespace(header=header(), data=jpeg))
        node.depth(depth)
        node.corner_pair_pub.publish.assert_not_called()
        node.bridge.imgmsg_to_cv2.return_value.fill(1000)
        rgb = SimpleNamespace(header=header(ns=123), data=jpeg)
        node.rgb(rgb)
        node.depth(depth)
        node.corner_pair_pub.publish.assert_not_called()
        depth.header = header(ns=123)
        node.depth(depth)
        node.corner_pair_pub.publish.assert_called_once_with(rgb.header)

    def test_detection_uses_acquisition_stamp_for_tf_and_debug_image(self):
        node = self.detector()
        white = np.full((360, 640), 255, np.uint8)
        aruco = cv2.aruco
        draw_marker = aruco.drawMarker if hasattr(aruco, 'drawMarker') else aruco.generateImageMarker
        white[120:240, 260:380] = draw_marker(node.dictionary, 7, 120)
        rgb = SimpleNamespace(header=header(), data=cv2.imencode('.jpg', white)[1].tobytes())
        depth = SimpleNamespace(header=header(), height=360, width=640, encoding='16UC1')
        node.info(SimpleNamespace(k=[500., 0., 320., 0., 500., 180., 0., 0., 1.]))
        node.bridge.imgmsg_to_cv2.return_value = np.full((360, 640), 1000, np.uint16)
        node.tf.lookup_transform.return_value.transform = SimpleNamespace(
            translation=SimpleNamespace(x=0., y=0., z=0.), rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))
        node.get_logger = Mock()
        node.rgb(rgb)
        node.depth(depth)
        self.assertEqual(node.metrics['candidates'], 1)
        node.bridge.imgmsg_to_cv2.assert_called_once_with(depth, desired_encoding='passthrough')
        self.ros.time.Time.from_msg.assert_called_once_with(rgb.header.stamp)
        self.ros.duration.Duration.assert_called_once_with(seconds=0.05)
        node.tf.lookup_transform.assert_called_once_with(
            'odom', rgb.header.frame_id, self.ros.time.Time.from_msg.return_value,
            timeout=self.ros.duration.Duration.return_value)
        self.assertIs(node.debug.publish.call_args.args[0].header, rgb.header)

    def test_default_raw_subscription_defers_conversion(self):
        del self.params['rgb_compressed']
        node = self.detector()
        self.assertFalse(node.rgb_compressed)
        node.create_subscription.assert_any_call(self.sensor.Image, '/oakd/rgb/preview/image_raw', node.rgb, self.qos)
        node.process_pair = Mock()
        rgb = SimpleNamespace(header=header(), width=640, height=360)
        node.rgb(rgb)
        node.depth(self.depth)
        node.process_pair.assert_called_once_with((rgb.header, rgb), self.depth)
        self.assertEqual(node.metrics['rgb_width'], 640)

    def test_motion_retry_uses_odom_gyro_gate_and_rate_cap(self):
        self.params.update(rgb_compressed=False, motion_published_retry=True, motion_retry_min_interval_s=0.20)
        odometry = SimpleNamespace(Odometry=object)
        with patch.dict(sys.modules, {'nav_msgs': SimpleNamespace(msg=odometry), 'nav_msgs.msg': odometry}):
            node = self.detector()
        node.info(SimpleNamespace(k=[1000., 0., 640., 0., 1000., 360., 0., 0., 1.]))
        frame = np.full((720, 1280, 3), 240, np.uint8)
        depth = SimpleNamespace(header=header(), height=360, width=640, encoding='16UC1')
        node.bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding=None: (
            frame if desired_encoding == 'bgr8' else np.full((360, 640), 1000, np.uint16))
        node.tf.lookup_transform.return_value.transform = SimpleNamespace(
            translation=SimpleNamespace(x=0., y=0., z=0.), rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))
        # Stationary robot: gyro gate rejects instantaneously without calling _estimate.
        h1 = header(ns=500_000_000)
        dep1 = SimpleNamespace(header=h1, height=360, width=640, encoding='16UC1')
        node._on_odom(SimpleNamespace(header=h1, twist=SimpleNamespace(twist=SimpleNamespace(angular=SimpleNamespace(z=0.0)))))
        node.process_pair((h1, SimpleNamespace(header=h1, width=1280, height=720)), dep1)
        self.assertEqual(node.metrics.get('motion_rgb_gyro_gate'), 1)
        self.assertEqual(node.metrics.get('motion_rgb_throttled', 0), 0)
        # Turning robot: passes yaw_rate_z and throttles immediate back-to-back retry at 20 Hz.
        h2 = header(ns=600_000_000)
        dep2 = SimpleNamespace(header=h2, height=360, width=640, encoding='16UC1')
        h3 = header(ns=650_000_000)
        dep3 = SimpleNamespace(header=h3, height=360, width=640, encoding='16UC1')
        node._on_odom(SimpleNamespace(header=h2, twist=SimpleNamespace(twist=SimpleNamespace(angular=SimpleNamespace(z=0.30)))))
        node.process_pair((h2, SimpleNamespace(header=h2, width=1280, height=720)), dep2)
        node.process_pair((h3, SimpleNamespace(header=h3, width=1280, height=720)), dep3)
        self.assertEqual(node.metrics.get('motion_rgb_throttled'), 1)


class LaunchTest(unittest.TestCase):
    def test_transports_with_custom_base_topics(self):
        modules = {name: Mock() for name in (
            'ament_index_python.packages', 'launch', 'launch.actions', 'launch.event_handlers',
            'launch.events', 'launch.launch_description_sources', 'launch.substitutions', 'launch_ros.actions')}
        modules['ament_index_python.packages'].get_package_share_directory.return_value = '/share/slam_toolbox'
        modules['launch.substitutions'].LaunchConfiguration.side_effect = lambda key: SimpleNamespace(
            perform=lambda context: context[key])
        defaults = {}
        modules['launch.actions'].DeclareLaunchArgument.side_effect = lambda key, **kw: defaults.update(
            {key: kw.get('default_value')})
        make_node = modules['launch_ros.actions'].Node
        with patch.dict(sys.modules, modules), patch.dict(os.environ, TB4_AUTOPILOT_PARAMS='{}'):
            launch = runpy.run_path(str(Path(__file__).with_name('demo.launch.py')))
            launch['generate_launch_description']()
            for mode in ('raw', 'rgbjpeg', 'compressed'):
                with self.subTest(mode=mode):
                    make_node.reset_mock()
                    launch['setup'](dict(defaults, camera_transport=mode, run_dir='/tmp/test',
                                         rgb_topic='/custom/rgb', depth_topic='/custom/depth', camera_info_topic='/custom/info'))
                    nodes = {call.kwargs['name']: call.kwargs for call in make_node.call_args_list}
                    direct = mode == 'rgbjpeg'
                    suffix = '/compressed' if direct else ''
                    republish = mode == 'compressed'
                    detector = nodes['aruco_depth']
                    self.assertIs(detector['parameters'][0]['rgb_compressed'], direct)
                    remaps = dict(detector['remappings'])
                    self.assertEqual(remaps['/oakd/rgb/preview/image_raw' + suffix],
                                     '/demo/camera/rgb' if republish else '/custom/rgb' + suffix)
                    self.assertEqual(remaps['/oakd/rgb/camera_info'], '/custom/info')
                    self.assertEqual(remaps['/oakd/stereo/image_raw'],
                                     '/demo/camera/depth' if republish else '/custom/depth')
                    self.assertEqual('rgb_decompress' in nodes, republish)
                    self.assertEqual('depth_decompress' in nodes, republish)
                    if republish:
                        self.assertIn(('in/compressed', '/custom/rgb/compressed'), nodes['rgb_decompress']['remappings'])
                        self.assertIn(('in/compressedDepth', '/custom/depth/compressedDepth'),
                                      nodes['depth_decompress']['remappings'])

    def test_wired_depth_local_relay(self):
        modules = {name: Mock() for name in (
            'ament_index_python.packages', 'launch', 'launch.actions', 'launch.event_handlers',
            'launch.events', 'launch.launch_description_sources', 'launch.substitutions', 'launch_ros.actions')}
        modules['ament_index_python.packages'].get_package_share_directory.return_value = '/share/slam_toolbox'
        modules['launch.substitutions'].LaunchConfiguration.side_effect = lambda key: SimpleNamespace(
            perform=lambda context: context[key])
        defaults = {}
        modules['launch.actions'].DeclareLaunchArgument.side_effect = lambda key, **kw: defaults.update(
            {key: kw.get('default_value')})
        make_node = modules['launch_ros.actions'].Node
        with patch.dict(sys.modules, modules), patch.dict(os.environ, TB4_AUTOPILOT_PARAMS='{}', TB4_WIRED='1'):
            launch = runpy.run_path(str(Path(__file__).with_name('demo.launch.py')))
            launch['generate_launch_description']()
            launch['setup'](dict(defaults, camera_transport='rgbjpeg', run_dir='/tmp/test'))
            nodes = {call.kwargs['name']: call.kwargs for call in make_node.call_args_list}
            self.assertIs(nodes['aruco_depth']['parameters'][0]['depth_local_relay'], True)
            ap_remaps = dict(nodes['autopilot']['remappings'])
            self.assertEqual(ap_remaps['/oakd/stereo/image_raw'], '/demo/depth_for_autopilot')


if __name__ == '__main__':
    unittest.main()
