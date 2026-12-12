"""Unit tests for the drop-in, flag-gated Eagle-Eye 2x horizon-strip Nano module."""
import os
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

from eagle_eye_nano import (
    DEFAULT_MAX_AUX_EDGE_PX,
    augment_eagle_eye,
    horizon_tiles,
    quad_min_edge_px,
)


class EagleEyeCoreTests(unittest.TestCase):
    def test_horizon_tiles_cover_full_720p_band_with_overlap(self):
        (k0, c0), (k1, c1) = horizon_tiles((720, 1280))
        self.assertEqual(k0, (0, 209, 640, 511))
        self.assertEqual(k1, (640, 209, 1280, 511))
        self.assertEqual(c0[2] - k0[2], 24)
        self.assertEqual(k1[0] - c1[0], 24)
        self.assertGreater(c0[2], c1[0])

    def test_coordinate_roundtrip_and_seam_dedup(self):
        gray = np.full((720, 1280), 200, dtype=np.uint8)
        calls = []

        def fake_nano(pixels, w, h):
            calls.append((w, h))
            # Tile crops are left [0..664] (up w=1328), right [616..1280] (up w=1328).
            if len(calls) == 1:
                # Marker right near the vertical seam at native x=635, y=350, 10x10 px.
                # In left tile (cx0=0, cy0=209): local x=635..645, y=141..151 -> 2x: 1270.5..1290.5, 282.5..302.5.
                return [[42, [1270.5, 282.5, 1290.5, 282.5, 1290.5, 302.5, 1270.5, 302.5]]]
            # Same marker seen in right tile (cx0=616, cy0=209): local x=19..29 -> 2x: 38.5..58.5.
            # Center x_native = 640.0 -> falls in right keep zone [640..1280), but test exact ownership:
            return [[42, [38.5, 282.5, 58.5, 282.5, 58.5, 302.5, 38.5, 302.5]]]

        merged, info = augment_eagle_eye(fake_nano, gray, [], frame_idx=0)
        self.assertTrue(info['ran'])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(merged), 1)
        mid, pts = merged[0]
        self.assertEqual(mid, 42)
        q = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        self.assertAlmostEqual(float(q[0, 0]), 635.0, delta=0.5)
        self.assertAlmostEqual(float(q[0, 1]), 350.0, delta=0.5)
        self.assertAlmostEqual(quad_min_edge_px(q), 10.0, delta=0.2)

    def test_pass1_precedence_and_antialias_suppression(self):
        gray = np.full((720, 1280), 200, dtype=np.uint8)
        raw_1x = [[42, [200.0, 350.0, 214.0, 350.0, 214.0, 364.0, 200.0, 364.0]]]
        calls = [0]

        def fake_nano(pixels, w, h):
            calls[0] += 1
            if calls[0] != 1:
                return []
            # Pass 2 (left tile) returns BOTH duplicate ID 42 and a spurious alias ID 99 at the exact same location!
            return [
                [42, [400.5, 282.5, 428.5, 282.5, 428.5, 310.5, 400.5, 310.5]],
                [99, [401.5, 283.5, 429.5, 283.5, 429.5, 311.5, 401.5, 311.5]],
            ]

        merged, info = augment_eagle_eye(fake_nano, gray, raw_1x)
        self.assertEqual(merged, raw_1x)
        self.assertEqual(info['aux_raw'], 0)

    def test_strict_provisional_only_edge_cap(self):
        # Default cap MUST stay strictly below MIN_CONFIRM_EDGE_PX (21.0) so Pass-2-only
        # detections can never enter quality_points or close_range_fusion!
        self.assertLess(DEFAULT_MAX_AUX_EDGE_PX, 21.0)
        gray = np.full((720, 1280), 200, dtype=np.uint8)
        calls = [0]

        def fake_nano(pixels, w, h):
            calls[0] += 1
            if calls[0] != 1:
                return []
            # Left tile: one 10px far marker (keep!) and one 25px close/mid marker (drop!)
            return [
                [13, [200.5, 200.5, 220.5, 200.5, 220.5, 220.5, 200.5, 220.5]],  # 10 px native
                [77, [500.5, 200.5, 550.5, 200.5, 550.5, 250.5, 500.5, 250.5]],  # 25 px native
            ]

        merged, info = augment_eagle_eye(fake_nano, gray, [])
        self.assertEqual([m[0] for m in merged], [13])
        self.assertEqual(info['aux_raw'], 1)

    def test_budget_guard_skips_pass2_when_pass1_slow(self):
        gray = np.full((720, 1280), 200, dtype=np.uint8)
        nano = Mock(return_value=[])
        merged, info = augment_eagle_eye(nano, gray, [], pass1_ms=35.0, budget_ms=30.0)
        self.assertEqual(merged, [])
        self.assertFalse(info['ran'])
        self.assertTrue(info['skipped_budget'])
        nano.assert_not_called()

    def test_crowded_tile_and_bounds_guard(self):
        gray = np.full((720, 1280), 200, dtype=np.uint8)
        calls = [0]

        def fake_nano(pixels, w, h):
            calls[0] += 1
            if calls[0] == 1:
                # 7 markers > max_aux_per_tile=6 -> whole left tile dropped
                return [[i, [100.0 + 30 * i, 100.0, 120.0 + 30 * i, 100.0,
                             120.0 + 30 * i, 120.0, 100.0 + 30 * i, 120.0]] for i in range(7)]
            # Right tile: marker near right image edge clipped cleanly inside [0, 1280)
            return [[55, [1310.0, 200.0, 1329.0, 200.0, 1329.0, 219.0, 1310.0, 219.0]]]

        merged, info = augment_eagle_eye(fake_nano, gray, [], max_aux_per_tile=6)
        self.assertEqual([m[0] for m in merged], [55])
        q = np.asarray(merged[0][1], dtype=np.float32).reshape(4, 2)
        self.assertTrue(np.all(q >= 0.0))
        self.assertTrue(np.all(q[:, 0] < 1280.0))
        self.assertTrue(np.all(q[:, 1] < 720.0))


class MacNanoEagleEyeIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            import mac_aruco_depth  # noqa: F401
        except Exception as exc:
            self.skipTest(f'ROS runtime unavailable locally: {exc}')

    def test_default_flag_off_is_single_pass_only(self):
        from mac_aruco_depth import MacNano

        metrics = dict(nano_requests_ok=0, nano_roundtrip_ms_max=0., nano_request_errors=0, opencv_fallback_calls=0)
        node = NS(metrics=metrics, _metrics_lock=threading.Lock())
        local_nano = Mock(return_value=[])
        det = MacNano(node, Mock(), local_nano=NS(markers=local_nano), eagle_eye=False)
        gray = np.full((720, 1280), 180, dtype=np.uint8)
        det.begin(NS(stamp=NS(sec=1, nanosec=0), frame_id='cam'))
        det.detectMarkers(gray)
        self.assertEqual(local_nano.call_count, 1)
        self.assertEqual(metrics.get('eagle_eye_calls', 0), 0)

    def test_flag_on_runs_attempt1_only_and_zero_errors(self):
        from mac_aruco_depth import MacNano

        metrics = dict(nano_requests_ok=0, nano_roundtrip_ms_max=0., nano_request_errors=0, opencv_fallback_calls=0)
        node = NS(metrics=metrics, _metrics_lock=threading.Lock())
        calls = []

        def fake_markers(pixels, w, h):
            calls.append((w, h))
            if len(calls) == 2:
                # Left horizon tile detects a 10px marker
                return [[42, [200.5, 200.5, 220.5, 200.5, 220.5, 220.5, 200.5, 220.5]]]
            return []

        det = MacNano(node, Mock(), local_nano=NS(markers=fake_markers), eagle_eye=True)
        gray = np.full((720, 1280), 180, dtype=np.uint8)
        det.begin(NS(stamp=NS(sec=1, nanosec=0), frame_id='cam'))
        corners, ids, _ = det.detectMarkers(gray)
        self.assertEqual(ids.tolist(), [[42]])
        self.assertEqual(len(calls), 3)  # 1x full + 2 horizon tiles
        self.assertEqual(metrics['nano_request_errors'], 0)
        self.assertEqual(metrics['eagle_eye_calls'], 1)
        self.assertEqual(metrics['eagle_eye_aux_raw'], 1)

        # Second attempt on same frame (motion_published_retry) MUST NOT re-run Eagle-Eye!
        calls.clear()
        det.detectMarkers(gray)
        self.assertEqual(len(calls), 1)
        self.assertEqual(metrics['eagle_eye_calls'], 1)

    def test_env_flag_parsing(self):
        from mac_aruco_depth import _eagle_eye_flag_from_env

        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(_eagle_eye_flag_from_env())
        with patch.dict(os.environ, {'TB4_EAGLE_EYE_NANO': '1'}, clear=True):
            self.assertTrue(_eagle_eye_flag_from_env())
        with patch.dict(os.environ, {'TB4_EAGLE_EYE_NANO': '0', 'TB4_AUTOPILOT_PARAMS': '{"eagle_eye": true}'}, clear=True):
            self.assertFalse(_eagle_eye_flag_from_env())
        with patch.dict(os.environ, {'TB4_AUTOPILOT_PARAMS': '{"eagle_eye": true}'}, clear=True):
            self.assertTrue(_eagle_eye_flag_from_env())


class RealLibNanoEagleEyeTests(unittest.TestCase):
    def setUp(self):
        try:
            from backend import Nano
            self.nano = Nano()
        except Exception as exc:
            self.skipTest(f'libnano.so unavailable on this host: {exc}')

    def test_unlocks_9px_and_10px_markers_in_horizon_band_zero_decoy_fp(self):
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        make = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        for edge in (9, 10):
            img = np.full((720, 1280), 235, dtype=np.uint8)
            tag = make(d, 42, edge)
            x0, y0 = 636, 355  # Straddling the horizontal seam!
            img[y0:y0 + edge, x0:x0 + edge] = tag
            raw_1x = self.nano.markers(img.tobytes(), 1280, 720)
            self.assertEqual(raw_1x, [], f'Expected native 1x miss at {edge}px')
            merged, info = augment_eagle_eye(self.nano.markers, img, raw_1x)
            self.assertEqual([m[0] for m in merged], [42], f'Eagle-Eye failed at {edge}px')
            self.assertEqual(info['aux_raw'], 1)
            q = np.asarray(merged[0][1], dtype=np.float32).reshape(4, 2)
            self.assertLess(quad_min_edge_px(q), 21.0)


if __name__ == '__main__':
    unittest.main()
