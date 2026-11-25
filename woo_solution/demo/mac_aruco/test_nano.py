import unittest
import cv2
import numpy as np
from backend import Nano


class DictionaryTests(unittest.TestCase):
    def test_original_family_and_oriented_corners(self):
        detector = Nano()
        family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        reference = cv2.aruco.ArucoDetector(family)
        for mid in (0, 5, 7, 42, 1023):
            marker = cv2.aruco.generateImageMarker(family, mid, 140)
            for rotation in range(4):
                image = np.ascontiguousarray(np.rot90(np.pad(marker,40,constant_values=255),rotation))
                corners, ids, _ = reference.detectMarkers(image)
                self.assertEqual(ids.flatten().tolist(), [mid])
                [(actual, xy)] = detector.markers(image.tobytes(), 220, 220)
                self.assertEqual(actual, mid)
                np.testing.assert_allclose(np.array(xy).reshape(4,2), corners[0][0], atol=1.5)
