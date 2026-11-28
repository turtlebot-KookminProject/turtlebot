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


if __name__ == '__main__':
    unittest.main()
