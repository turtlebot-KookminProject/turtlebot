import io
import json
import tempfile
import unittest
from array import array
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import camera_check


class DepthQualityTest(unittest.TestCase):
    def test_region_ratios_and_inclusive_range_among_valid_pixels(self):
        quality = camera_check.DepthQuality()
        quality.add(np.array([
            [0, 100, 500, 0],
            [0, 300, 1000, 0],
            [4001, 4000, 0, 0],
            [0, 0, 0, 0],
        ], dtype=np.uint16))

        self.assertEqual(quality.summary(), dict(
            frames=1, valid_ratio=6 / 16, lower_third_valid_ratio=2 / 8,
            center_valid_ratio=3 / 4, in_range_ratio_of_valid=4 / 6,
            noise_pixel_pairs=0, median_abs_diff_mm=None,
        ))

    def test_noise_median_pools_overlap_from_consecutive_frames(self):
        quality = camera_check.DepthQuality()
        quality.add(np.array([[1000, 1000, 0], [1000, 1000, 65535]], dtype=np.uint16))
        quality.add(np.array([[1003, 998, 600], [0, 1004, 1]], dtype=np.uint16))
        self.assertEqual(quality.summary()['noise_pixel_pairs'], 4)
        self.assertEqual(quality.summary()['median_abs_diff_mm'], 3.5)

        quality.add(np.array([[1003, 0, 0], [0, 0, 0]], dtype=np.uint16))
        self.assertEqual(quality.summary()['noise_pixel_pairs'], 5)
        self.assertEqual(quality.summary()['median_abs_diff_mm'], 3.0)

    def test_missing_invalid_and_different_size_frames(self):
        quality = camera_check.DepthQuality()
        self.assertIsNone(quality.summary()['valid_ratio'])
        quality.add(np.zeros((2, 2), dtype=np.uint16))
        self.assertEqual(quality.summary()['valid_ratio'], 0.0)
        self.assertIsNone(quality.summary()['in_range_ratio_of_valid'])
        quality.add(np.full((2, 2), 1000, dtype=np.uint16))
        quality.add(np.full((3, 2), 1010, dtype=np.uint16))
        self.assertEqual(quality.summary()['noise_pixel_pairs'], 0)
        self.assertIsNone(quality.summary()['median_abs_diff_mm'])


class RawDepthTest(unittest.TestCase):
    def test_decodes_padded_rows_in_either_byte_order(self):
        depth = [[0, 1000], [300, 65535]]
        for big_endian, dtype in [(0, '<u2'), (1, '>u2')]:
            with self.subTest(big_endian=big_endian):
                data = b''.join(row.tobytes() + b'\xff\xff' for row in np.array(depth, dtype=dtype))
                msg = SimpleNamespace(encoding='16UC1', width=2, height=2, step=6,
                                      is_bigendian=big_endian, data=array('B', data))
                np.testing.assert_array_equal(camera_check.decode_raw_depth(msg), depth)

    def test_rejects_invalid_raw_encoding_layout_or_length(self):
        fields = dict(encoding='16UC1', width=2, height=2, step=4, is_bigendian=0, data=bytes(8))
        for overrides in (dict(encoding='32FC1'), dict(width=0), dict(height=0),
                          dict(step=3), dict(data=bytes(7)), dict(data=bytes(9))):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    camera_check.decode_raw_depth(SimpleNamespace(**(fields | overrides)))


class CameraCheckTransportTest(unittest.TestCase):
    def capture(self, depth_fields, depth_transport=None):
        import cv2

        sensor_types = SimpleNamespace(**{name: object() for name in
                                         ('CameraInfo', 'CompressedImage', 'Image', 'LaserScan')})
        odometry_type = object()
        qos = object()
        subscriptions = {}
        tick = 0
        epoch_ns = 1_700_000_000 * 10**9
        period_ns = 40_000_000
        rgb_topic = '/oakd/rgb/image_raw/compressed'
        depth_topic = '/oakd/stereo/image_raw'
        if depth_transport != 'raw':
            depth_topic += '/compressedDepth'
        info_topic = '/oakd/rgb/camera_info'
        rgb = cv2.imencode('.jpg', np.zeros((720, 1280, 3), np.uint8))[1].tobytes()

        def subscribe(msg_type, topic, callback, profile):
            self.assertIs(profile, qos)
            self.assertNotIn(topic, subscriptions)
            subscriptions[topic] = (msg_type, callback)

        def emit(topic, header, **fields):
            subscriptions[topic][1](SimpleNamespace(header=header, **fields))

        def spin_once(node, timeout_sec):
            nonlocal tick
            tick += 1
            if not 50 < tick < 75:
                return
            sec, nanosec = divmod(epoch_ns + tick * period_ns - 50_000_000, 10**9)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec),
                                     frame_id='oakd_rgb_camera_optical_frame')
            emit('/odom', header)
            if (tick - 51) % 3 == 0:
                emit('/scan', header)
            if tick in (51, 55, 59, 63, 67, 71):
                emit(rgb_topic, header, format='jpeg', data=rgb)
                emit(info_topic, header, width=1280, height=720, k=[800, 0, 640, 0, 800, 360, 0, 0, 1])
                if depth_transport == 'raw' and tick == 71:
                    header = SimpleNamespace(stamp=header.stamp, frame_id='another_optical_frame')
                emit(depth_topic, header, **depth_fields)

        node = SimpleNamespace(create_subscription=subscribe, destroy_node=Mock())
        ros = SimpleNamespace(init=Mock(), create_node=Mock(return_value=node),
                              spin_once=spin_once, try_shutdown=Mock())
        modules = {'rclpy': ros, 'rclpy.qos': SimpleNamespace(qos_profile_sensor_data=qos),
                   'sensor_msgs.msg': sensor_types, 'nav_msgs.msg': SimpleNamespace(Odometry=odometry_type)}
        clock = SimpleNamespace(monotonic=lambda: tick / 25, time_ns=lambda: epoch_ns + tick * period_ns)
        kwargs = {} if depth_transport is None else {'depth_transport': depth_transport}
        with patch.dict('sys.modules', modules), patch.object(camera_check, 'time', clock), \
                patch.object(camera_check, 'snapshot', side_effect=AssertionError('unexpected SSH probe')):
            report = camera_check.measure(1, sil=True, **kwargs)
        node.destroy_node.assert_called_once_with()
        ros.try_shutdown.assert_called_once_with()
        self.assertEqual({topic: entry[0] for topic, entry in subscriptions.items()}, {
            rgb_topic: sensor_types.CompressedImage, info_topic: sensor_types.CameraInfo,
            depth_topic: sensor_types.Image if depth_transport == 'raw' else sensor_types.CompressedImage,
            '/scan': sensor_types.LaserScan, '/odom': odometry_type,
        })
        return report

    def test_measures_compressed_rgb_with_raw_depth(self):
        data = array('B', np.full((720, 1280), 1000, dtype='>u2').tobytes())
        report = self.capture(dict(encoding='16UC1', width=1280, height=720, step=2560,
                                   is_bigendian=1, data=data), depth_transport='raw')
        self.assertEqual(report['verdict'], 'PASS', report['reasons'])
        self.assertEqual(report['resolution'], '1280x720')
        self.assertEqual(report['sizes']['depth'], [1280, 720])
        self.assertEqual(report['sensors']['depth']['count'], 6)
        self.assertEqual(report['exact_pairs'], 5)
        quality = report['depth_quality']
        self.assertEqual(quality['frames'], 6)
        self.assertEqual(quality['valid_ratio'], 1.0)
        self.assertEqual(quality['median_abs_diff_mm'], 0.0)

    def test_compressed_depth_remains_the_default(self):
        import cv2

        png = cv2.imencode('.png', np.full((720, 1280), 1000, np.uint16))[1].tobytes()
        report = self.capture(dict(format='16UC1; compressedDepth png', data=bytes(12) + png))
        self.assertEqual(report['verdict'], 'PASS', report['reasons'])
        self.assertEqual(report['exact_pairs'], 6)
        self.assertEqual(report['depth_quality']['frames'], 6)


class CameraCheckCLITest(unittest.TestCase):
    def compare(self, off, on):
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / name for name in ('a.json', 'b.json'))
            a.write_text(json.dumps(off))
            b.write_text(json.dumps(on))
            output = io.StringIO()
            with patch('sys.argv', ['camera_check.py', '--compare', str(a), str(b)]), redirect_stdout(output):
                self.assertEqual(camera_check.main(), 0)
        return output.getvalue()

    def test_legacy_comparison(self):
        result = self.compare({'resolution': '640x360', 'pi': {'start': {}, 'oakd_pct': 10}},
                              {'resolution': '1280x720', 'verdict': 'PASS'})
        self.assertEqual(result.splitlines(), [
            'metric | A: a.json | B: b.json', 'resolution | 640x360 | 1280x720',
            'pi.oakd_pct | 10 | —', 'verdict | — | PASS',
        ])

    def test_ir_drop_warns_and_prints_quality_metrics(self):
        off = {'ir_dot_ma': 0, 'depth_quality': dict(valid_ratio=0.8, lower_third_valid_ratio=0.6,
                                                    center_valid_ratio=0.9, in_range_ratio_of_valid=0.7,
                                                    median_abs_diff_mm=2.5)}
        on = {'ir_dot_ma': 800, 'depth_quality': {'valid_ratio': 0.75}}
        result = self.compare(off, on)
        for metric in off['depth_quality']:
            self.assertIn(f'depth_quality.{metric} |', result)
        self.assertIn('WARN IR on valid-pixel ratio dropped from 80.00% to 75.00%', result)
        self.assertNotIn('WARN', self.compare({**off, 'ir_dot_ma': 800}, {**on, 'ir_dot_ma': 0}))
        self.assertNotIn('WARN', self.compare(off, {**on, 'ir_dot_ma': 0}))
        self.assertNotIn('WARN', self.compare(off, {**on, 'depth_quality': {'valid_ratio': None}}))
        self.assertNotIn('WARN', self.compare(off, {**on, 'depth_quality': {'valid_ratio': 0.8}}))

    def test_positional_and_sil_comparison(self):
        off = {'depth_quality': {'valid_ratio': 0.9}}
        on = {'depth_quality': {'valid_ratio': 0.8}}
        self.assertIn('WARN', self.compare(off, on))
        passive = {**off, 'sil_mode': 'passive'}
        active = {**on, 'sil_mode': 'active'}
        self.assertIn('WARN SIL active', self.compare(passive, active))
        self.assertNotIn('WARN', self.compare({**off, 'sil_mode': 'none'}, active))

    def test_capture_flags_label_json(self):
        env = {'TB4_CAM_SIL': '1', 'ROS_DOMAIN_ID': '42', 'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST'}
        report = dict(mode='SIL', resolution='640x360', verdict='PASS', reasons=[])
        args = ['camera_check.py', '5', '--ir-dot', '0', '--sil-mode', 'passive', '--depth-transport', 'raw']
        with tempfile.TemporaryDirectory() as directory:
            script = str(Path(directory) / 'camera_check.py')
            with patch.object(camera_check, '__file__', script), patch('sys.argv', args), \
                    patch.dict('os.environ', env, clear=True), redirect_stdout(io.StringIO()), \
                    patch.object(camera_check, 'measure', return_value=report) as measure:
                self.assertEqual(camera_check.main(), 0)
                measure.assert_called_once_with(5, True, 'raw')
            output, = (Path(directory) / 'logs').glob('cam_check_*.json')
            self.assertEqual(json.loads(output.read_text()), {**report, 'ir_dot_ma': 0, 'sil_mode': 'passive'})


if __name__ == '__main__':
    unittest.main()
