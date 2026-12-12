import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

import mac_aruco_depth
from mac_aruco_depth import MacArucoDepth, MacNano, _try_load_local_nano


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.metrics = dict(nano_requests_ok=0, nano_roundtrip_ms_max=0., nano_request_errors=0,
                            opencv_fallback_calls=0)
        self.node = NS(metrics=self.metrics)
        self.local = Mock()
        self.detector = MacNano(self.node, self.local)
        self.header = NS(stamp=NS(sec=33,nanosec=7),frame_id='rgb_optical')
        self.gray = np.zeros((8,16),np.uint8)
        self.detector.begin(self.header)

    def test_original_and_restored_have_distinct_keys_and_same_capture(self):
        def echo(meta, gray, end):
            return dict(meta,markers=[[5,[1,1,6,1,6,6,1,6]]],ms=2.)
        with patch('mac_aruco_depth.exchange',side_effect=echo) as remote:
            for _ in range(2):
                corners,ids,_=self.detector.detectMarkers(self.gray)
                self.assertEqual(ids.tolist(),[[5]])
                self.assertEqual(corners[0].shape,(1,4,2))
            keys=[call.args[0] for call in remote.call_args_list]
        self.assertEqual([k['variant'] for k in keys],['original','restored'])
        self.assertTrue(all(k['key']==[33,7,'rgb_optical'] for k in keys))
        self.local.detectMarkers.assert_not_called()

    def test_wrong_capture_or_outage_invokes_current_image_fallback(self):
        for response in [dict(key=[33,8,'rgb_optical'],shape=[8,16],variant='original',
                              markers=[],ms=1.),TimeoutError()]:
            self.detector.retry_at=0.
            self.detector.begin(self.header)
            with patch('mac_aruco_depth.exchange',side_effect=[response]):
                self.detector.detectMarkers(self.gray)
            self.assertIs(self.local.detectMarkers.call_args.args[0],self.gray)
        self.assertEqual(self.metrics['nano_requests_ok'],0)
        self.assertEqual(self.metrics['opencv_fallback_calls'],2)

    def test_timeout_deadline_and_single_timeout_soft_backoff(self):
        deadlines = []
        def fake_exchange(meta, gray, end):
            deadlines.append(end)
            raise TimeoutError()
        with patch('mac_aruco_depth.exchange', side_effect=fake_exchange):
            t0 = __import__('time').monotonic()
            self.detector.detectMarkers(self.gray)
            self.assertGreaterEqual(deadlines[0] - t0, 0.22)
            # First TimeoutError falls back once without locking out the next capture.
            self.assertLessEqual(self.detector.retry_at, __import__('time').monotonic() + 0.01)
            self.detector.begin(self.header)
            self.detector.detectMarkers(self.gray)
            self.assertGreater(self.detector.retry_at, __import__('time').monotonic() + 0.05)

    def test_missing_directory_uses_long_backoff(self):
        t0 = time.monotonic()
        with patch('mac_aruco_depth.DIRECTORY', Path('/nonexistent_woo_aruco_frames')), \
             patch('mac_aruco_depth.exchange', side_effect=FileNotFoundError()):
            self.detector.detectMarkers(self.gray)
        self.assertGreaterEqual(self.detector.retry_at, t0 + 50.0)
        self.assertEqual(self.metrics['nano_request_errors'], 1)
        self.assertEqual(self.metrics['opencv_fallback_calls'], 1)
        self.local.detectMarkers.assert_called_once()


class LocalNanoTests(unittest.TestCase):
    def setUp(self):
        self.metrics = dict(nano_requests_ok=0, nano_roundtrip_ms_max=0., nano_request_errors=0,
                            opencv_fallback_calls=0)
        self.node = NS(metrics=self.metrics, _metrics_lock=threading.Lock())
        self.fallback = Mock()
        self.local_nano = Mock()
        self.detector = MacNano(self.node, self.fallback, local_nano=self.local_nano)
        self.gray = np.zeros((10, 20), np.uint8)

    def test_local_nano_in_process_detection_and_metrics(self):
        self.local_nano.markers.return_value = [[42, [1., 1., 8., 1., 8., 8., 1., 8.]]]
        with patch('mac_aruco_depth.exchange') as remote:
            corners, ids, rejected = self.detector.detectMarkers(self.gray)
        remote.assert_not_called()
        self.fallback.detectMarkers.assert_not_called()
        self.local_nano.markers.assert_called_once_with(self.gray.tobytes(), 20, 10)
        self.assertEqual(ids.tolist(), [[42]])
        self.assertEqual(corners[0].shape, (1, 4, 2))
        self.assertEqual(rejected, [])
        self.assertEqual(self.metrics['nano_requests_ok'], 1)
        self.assertEqual(self.metrics['nano_request_errors'], 0)
        self.assertEqual(self.metrics['opencv_fallback_calls'], 0)
        self.assertGreaterEqual(self.metrics['nano_roundtrip_ms_last'], 0.)
        self.assertGreaterEqual(self.metrics['nano_roundtrip_ms_max'], self.metrics['nano_roundtrip_ms_last'])
        self.assertGreaterEqual(self.metrics['nano_host_ms_last'], 0.)

        self.local_nano.markers.return_value = []
        corners, ids, _ = self.detector.detectMarkers(self.gray)
        self.assertEqual(corners, [])
        self.assertIsNone(ids)
        self.assertEqual(self.metrics['nano_requests_ok'], 2)
        self.fallback.detectMarkers.assert_not_called()

    def test_local_nano_invalid_output_falls_back_without_backoff_lockout(self):
        invalid_outputs = [
            [[-1, [1., 1., 5., 1., 5., 5., 1., 5.]]],
            [[1024, [1., 1., 5., 1., 5., 5., 1., 5.]]],
            [[True, [1., 1., 5., 1., 5., 5., 1., 5.]]],
            [[7, [float('nan'), 1., 5., 1., 5., 5., 1., 5.]]],
            [[7, [-0.1, 1., 5., 1., 5., 5., 1., 5.]]],
            [[7, [1., 1., 20.0, 1., 5., 5., 1., 5.]]],
        ]
        self.fallback.detectMarkers.return_value = ([], None, [])
        for bad in invalid_outputs:
            with self.subTest(bad=bad):
                self.local_nano.markers.return_value = bad
                self.detector.detectMarkers(self.gray)
        self.assertEqual(self.metrics['nano_requests_ok'], 0)
        self.assertEqual(self.metrics['nano_request_errors'], len(invalid_outputs))
        self.assertEqual(self.metrics['nano_last_error'], 'ValueError')
        self.assertEqual(self.metrics['nano_last_error_detail'], 'invalid Nano result')
        self.assertEqual(self.metrics['opencv_fallback_calls'], len(invalid_outputs))
        self.assertEqual(self.fallback.detectMarkers.call_count, len(invalid_outputs))

        # Subsequent valid frame runs local_nano immediately (no retry_at lockout).
        self.local_nano.markers.return_value = [[5, [1., 1., 6., 1., 6., 6., 1., 6.]]]
        corners, ids, _ = self.detector.detectMarkers(self.gray)
        self.assertEqual(ids.tolist(), [[5]])
        self.assertEqual(corners[0].shape, (1, 4, 2))
        self.assertEqual(self.metrics['nano_requests_ok'], 1)

    def test_local_nano_exception_falls_back_to_opencv(self):
        self.local_nano.markers.side_effect = ValueError('Nano failed to decode frame')
        self.fallback.detectMarkers.return_value = ([], None, [])
        self.detector.detectMarkers(self.gray)
        self.assertEqual(self.metrics['nano_request_errors'], 1)
        self.assertEqual(self.metrics['nano_last_error'], 'ValueError')
        self.assertEqual(self.metrics['nano_last_error_detail'], 'Nano failed to decode frame')
        self.assertEqual(self.metrics['opencv_fallback_calls'], 1)
        self.fallback.detectMarkers.assert_called_once_with(self.gray)

    def test_try_load_local_nano_and_mac_aruco_depth_auto_select(self):
        loaded = _try_load_local_nano()
        self.assertIsNotNone(loaded)

        with patch('backend.Nano', side_effect=OSError('missing')):
            self.assertIsNone(_try_load_local_nano())

        def fake_parent_init(node_self):
            node_self._metrics_lock = threading.Lock()
            node_self.metrics = {}
            node_self.detector = None

        with patch.object(mac_aruco_depth.ArucoDepth, '__init__', fake_parent_init), \
             patch('mac_aruco_depth.Thread') as thread_cls, \
             patch('mac_aruco_depth.DIRECTORY', Path('/nonexistent_woo_aruco_frames')):
            node = MacArucoDepth()
            self.assertEqual(node.metrics['detector'], 'local_aruco_nano')
            self.assertIsNotNone(node.detector.local_nano)
            thread_cls.return_value.start.assert_called_once()
            with patch.object(mac_aruco_depth.ArucoDepth, 'destroy_node', return_value=True), \
                 patch.object(node, 'save_metrics'):
                node.destroy_node()

        with patch.object(mac_aruco_depth.ArucoDepth, '__init__', fake_parent_init), \
             patch('mac_aruco_depth.Thread'), \
             patch('mac_aruco_depth.DIRECTORY', Path('/tmp')):
            node = MacArucoDepth()
            self.assertEqual(node.metrics['detector'], 'mac_aruco_nano')
            self.assertIsNone(node.detector.local_nano)

    def test_queued_pair_preserves_callback_arrival_time_across_worker_delay(self):
        from builtin_interfaces.msg import Time as RosTime
        import cv2
        import rclpy.duration
        import rclpy.time
        from tf2_ros import TransformException
        from osp_tb4.core import aruco_components

        node = MacArucoDepth.__new__(MacArucoDepth)
        node._metrics_lock = threading.Lock()
        node.metrics = dict(tf_failed=0, tf_fallback_ok=0, candidates=0, observations=0,
                            provisional=0, pairs_processed=0, pair_errors=0, superseded_pairs=0)
        node.condition = threading.Condition()
        node.pending_pair = None
        node.closing = False
        node.k = np.array([[250.0, 0.0, 160.0], [0.0, 250.0, 100.0], [0.0, 0.0, 1.0]])
        node.rgb_compressed = False
        node.restore = None
        node.weak_cue_pub = None
        node.corner_pair_pub = None
        node.output_dir = Path('/tmp')
        node.seen = set()
        node.rejected = set()
        node.phone_gate = False
        node.phone_history = {}
        node.best_depth = {}
        node.last_sample = {}
        node.get_logger = Mock()
        node.pub = Mock()
        node.debug = Mock()
        dictionary, params, _ = aruco_components()
        node.dictionary, node.params = dictionary, params
        gray = np.full((200, 320), 244, dtype=np.uint8)
        make = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        gray[60:130, 120:190] = make(dictionary, 113, 70)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        depth_arr = np.full((200, 320), 1000, dtype=np.uint16)
        node.bridge = Mock()
        node.bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding=None: (
            bgr if desired_encoding == 'bgr8' else depth_arr
        )
        node.bridge.cv2_to_imgmsg.return_value = NS(header=None)
        node.detector = MacNano(node, None, local_nano=NS(markers=lambda p, w, h: [[113, [120., 60., 190., 60., 190., 130., 120., 130.]]]))
        node._clock_ns = int(1_800_000_000.62 * 1_000_000_000)
        node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=node._clock_ns))

        def lookup(target, source, stamp, timeout=None):
            if stamp.nanoseconds != 0:
                raise TransformException('late TF')
            return NS(
                header=NS(stamp=RosTime(sec=1_800_000_000, nanosec=560_000_000)),
                transform=NS(
                    translation=NS(x=0.0, y=0.0, z=0.0),
                    rotation=NS(x=-0.5, y=0.5, z=-0.5, w=0.5),
                ),
            )

        node.tf = NS(lookup_transform=Mock(side_effect=lookup))
        hdr = NS(stamp=RosTime(sec=1_800_000_000, nanosec=500_000_000), frame_id='oakd_rgb_camera_optical_frame')
        rgb_msg = NS(header=hdr, height=200, width=320)
        dep_msg = NS(header=hdr, height=200, width=320, encoding='16UC1')

        # Capture pair at +0.12s (<= 0.15s), then advance clock past +0.20s before worker executes.
        node.process_pair((hdr, rgb_msg), dep_msg)
        node._clock_ns = int(1_800_000_000.70 * 1_000_000_000)
        worker = threading.Thread(target=node._run_detector)
        worker.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and node.metrics['pairs_processed'] < 1:
            time.sleep(0.01)
        with node.condition:
            node.closing = True
            node.condition.notify()
        worker.join(timeout=2.0)

        self.assertEqual(node.metrics['pairs_processed'], 1)
        self.assertEqual(node.metrics['tf_fallback_ok'], 1)
        self.assertEqual(node.metrics['tf_failed'], 0)
        self.assertEqual(node.metrics['observations'], 1)


if __name__ == '__main__':
    unittest.main()
