"""No-actuation bearing and callback isolation tests using the project's ROS import stubs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from osp_tb4.core import aruco_components
from osp_tb4.weak_visual_cue import best_patch, optical_ray

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'demo'))
import test_rgb_transport as transport


def image(x=120):
    dictionary, _, _ = aruco_components()
    make = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
    frame = np.full((200, 320), 244, dtype=np.uint8)
    frame[60:130, x:x+70] = make(dictionary, 113, 70)
    return frame


def detect(gray):
    dictionary, params, detector = aruco_components()
    return detector.detectMarkers(gray) if detector else cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


class WeakVisualCue(unittest.TestCase):
    def test_border_cue_without_native_id(self):
        gray = image(x=0)
        quads, ids, rejected = detect(gray)
        self.assertNotIn(113, [] if ids is None else ids.flatten())
        candidate = best_patch(gray, quads, rejected)
        self.assertIsNotNone(candidate)
        ray = optical_ray(candidate[1], np.array([[250,0,160],[0,250,100],[0,0,1]]))
        self.assertLess(ray[0], -.4)
        self.assertGreater(ray[2], 0.)
        self.assertAlmostEqual(np.linalg.norm(ray), 1.)

    def test_plain_rim_and_stripes(self):
        for striped in (False, True):
            gray = np.full((200, 320), 230, np.uint8)
            gray[60:130, 120:190] = 20
            if striped:
                gray[70:120, 130:180:10] = 230
            corners, _, rejected = detect(gray)
            self.assertIsNone(best_patch(gray, corners, rejected))

    def test_native_patch_suppression(self):
        gray = image()
        quads, ids, rejected = detect(gray)
        np.testing.assert_array_equal(ids.ravel(), [113])
        self.assertIsNotNone(best_patch(gray, quads, rejected))
        self.assertIsNone(best_patch(gray, quads, rejected, quads))

    def test_regular_checkerboard_inside_dark_rim(self):
        gray = np.full((200, 320), 230, np.uint8)
        gray[60:130, 120:190] = 20
        checker = (np.indices((5, 5)).sum(axis=0) % 2 * 210 + 20).astype(np.uint8)
        gray[70:120, 130:180] = cv2.resize(checker, (50, 50), interpolation=cv2.INTER_NEAREST)
        corners, _, rejected = detect(gray)
        self.assertIsNone(best_patch(gray, corners, rejected))

    def test_stamped_ray_only_and_normal_output_identity(self):
        fixture = transport.DetectorTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        vector = lambda: SimpleNamespace(vector=SimpleNamespace())
        rgb_header = transport.header()
        native = {}
        with patch.dict(sys.modules, {'geometry_msgs.msg': SimpleNamespace(Vector3Stamped=vector)}):
            for enabled in (False, True):
                for x, valid in ((0, False), (120, False), (120, True)):
                    fixture.params['weak_visual_cue'] = enabled
                    node = fixture.detector()
                    node.get_logger = Mock()
                    node.info(SimpleNamespace(k=[250., 0., 160., 0., 250., 100., 0., 0., 1.]))
                    node.tf.lookup_transform.return_value.transform = SimpleNamespace(
                        translation=SimpleNamespace(x=0., y=0., z=0.),
                        rotation=SimpleNamespace(x=-.5, y=.5, z=-.5, w=.5))
                    gray = image(x=x)
                    depth = SimpleNamespace(header=rgb_header, height=200, width=320, encoding='16UC1')
                    node.bridge.imgmsg_to_cv2.return_value = np.full(gray.shape, 1000 if valid else 0, np.uint16)
                    node.process_pair((rgb_header, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)), depth)
                    state = (node.metrics['observations'], node.metrics['candidates'], node.seen.copy(), node.pub.publish.call_count)
                    if not enabled:
                        native[x, valid] = state
                        self.assertIsNone(node.weak_cue_pub)
                    else:
                        self.assertEqual(state, native[x, valid])
                        self.assertEqual(state[0], int(valid))
                        if valid:
                            node.weak_cue_pub.publish.assert_not_called()
                        else:
                            msg = node.weak_cue_pub.publish.call_args.args[0]
                            self.assertIs(msg.header, rgb_header)
                            self.assertAlmostEqual(msg.vector.x/msg.vector.z, (x+34.5-160)/250, places=2)
                            self.assertGreater(msg.vector.z, 0.)
                            self.assertFalse(hasattr(msg, 'id'))
                            self.assertEqual(state[3], int(x == 120))
                            node._publish_weak_cue(rgb_header, gray, (), ())
                            self.assertEqual(node.weak_cue_pub.publish.call_count, 1)


if __name__ == '__main__':
    unittest.main()
