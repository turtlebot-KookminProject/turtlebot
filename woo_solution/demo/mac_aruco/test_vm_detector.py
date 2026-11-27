import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from mac_aruco_depth import MacNano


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
