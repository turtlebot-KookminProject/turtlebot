import unittest
import cv2
import numpy as np
from backend import Nano


def _draw_marker(family, mid, size):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(family, mid, size)
    return cv2.aruco.drawMarker(family, mid, size)


def _detect_reference(family, image):
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(family).detectMarkers(image)
    return cv2.aruco.detectMarkers(image, family)


class DictionaryTests(unittest.TestCase):
    def test_original_family_and_oriented_corners(self):
        detector = Nano()
        family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        for mid in (0, 5, 7, 42, 1023):
            marker = _draw_marker(family, mid, 140)
            for rotation in range(4):
                image = np.ascontiguousarray(np.rot90(np.pad(marker, 40, constant_values=255), rotation))
                corners, ids, _ = _detect_reference(family, image)
                self.assertEqual(ids.flatten().tolist(), [mid])
                [(actual, xy)] = detector.markers(image.tobytes(), 220, 220)
                self.assertEqual(actual, mid)
                np.testing.assert_allclose(np.array(xy).reshape(4, 2), corners[0][0], atol=1.5)

    def test_near_border_marker_corners_clipped_inside_image_bounds(self):
        detector = Nano()
        family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        marker = _draw_marker(family, 42, 100)
        detected = False
        for pad in (1, 2, 4, 6):
            for ksize in (3, 5, 7):
                padded = np.pad(marker, pad, constant_values=255)
                blurred = cv2.GaussianBlur(padded, (ksize, ksize), 0.8)
                h, w = blurred.shape
                hits = detector.markers(blurred.tobytes(), w, h)
                if not hits:
                    continue
                detected = True
                for mid, xy in hits:
                    self.assertEqual(mid, 42)
                    pts = np.array(xy, dtype=float).reshape(4, 2)
                    self.assertTrue(np.all(pts >= 0.0))
                    self.assertTrue(np.all(pts[:, 0] < w))
                    self.assertTrue(np.all(pts[:, 1] < h))
        self.assertTrue(detected)
