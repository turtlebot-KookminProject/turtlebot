import math
import unittest
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

from exposure_timing import ExposureTiming, RelativeTiming, OFFSETS_MS, exact_pose


IDENTITY = (np.zeros(3), Rotation.identity())


def camera(t):
    # Vary linear and angular velocity, including reversals.
    return (np.array([.6*math.sin(.9*t), .2*math.cos(1.4*t), .24]),
            Rotation.from_euler("z", .65*math.sin(1.6*t)))


def learn(delay, cadence, pose=camera):
    fit = RelativeTiming()
    target = np.array([2.1, .4, .2])
    for t in np.arange(1., 65., cadence):
        pos, rot = pose(t+delay)
        optical = rot.inv().apply(target-pos)
        candidates = []
        for ms in OFFSETS_MS:
            pos, rot = pose(t+ms/1000.)
            candidates.append(pos+rot.apply(optical))
        fit.observe(8, t, candidates)
    return fit


def source():
    return dict(exposure=dict(frame="camera", rgb_ns=4_000_000_000,
                              depth_ns=4_000_000_000, camera_tf_ns=4_000_000_000,
                              camera_tf_exact=True, arrival_s=4.01, odom_camera=[[0,0,0],[0,0,0,1]],
                              xyz=[.2, .1, 1.], normal=[1.,0,0]),
                minimum_edge_px=30., quiet_sides=4)


class ExposureTimingTests(unittest.TestCase):
    def test_estimates_distinct_delays_at_different_cadences(self):
        self.assertEqual(learn(-.06, .3).lock_ms, -60)
        self.assertEqual(learn(-.14, .57).lock_ms, -140)

    def test_no_lock_on_positive_zero_or_boundary_delay(self):
        for delay in (.08, 0., -.2):
            with self.subTest(delay=delay):
                self.assertIsNone(learn(delay, .5).lock_ms)

    def test_unidentifiable_motion(self):
        for speed in (0., .25):
            def constant(t):
                return np.array([speed*t,0.,0.]), Rotation.identity()
            fit = learn(-.08, .4, constant)
            self.assertIsNone(fit.lock_ms)
            self.assertIsNone(fit.last_batch)

    def test_one_batch_cannot_lock_and_contradiction_unlocks(self):
        fit = RelativeTiming()
        for i in range(15):
            # Five disjoint pairs per batch, with an exact minimum at the selected delay.
            target = -80 if i < 10 else 60
            first = np.zeros((len(OFFSETS_MS),3))
            second = first.copy()
            second[:,0] = (np.array(OFFSETS_MS)-target)/1000.
            fit.observe(1, i, first)
            fit.observe(1, i+.4, second)
            if i == 4:
                self.assertIsNone(fit.lock_ms)
            if i == 9:
                self.assertEqual(fit.lock_ms,-80)
        self.assertIsNone(fit.lock_ms)

    def decide(self, mode="correct", change=None, resolve=None, now=4.04, map_exact=True):
        timing = ExposureTiming(mode)
        timing.frame = "camera"
        timing.fit.lock_ms = -80
        meta = source()
        if change:
            change(meta)
        map_pose = (np.array([3.,-2.,0.]), Rotation.from_euler("z", math.pi/2))
        def lookup(parent, child, stamp):
            self.assertEqual(stamp, 3_920_000_000)
            if resolve:
                return resolve(parent, map_pose)
            if parent == "map":
                return map_pose
            return np.array([.03,0.,0.]), Rotation.from_euler("z", .1)
        return timing.observation(7, 4_000_000_000, round(now*1e9), meta,
                                  [.2,.1,1.], map_pose, map_exact, lookup)

    def test_corrected_point_and_normal_receive_map_transform_once(self):
        result, row = self.decide()
        self.assertEqual(row["reason"], "applied")
        angle = Rotation.from_euler("z", .1)
        map_r = Rotation.from_euler("z", math.pi/2)
        np.testing.assert_allclose(result[0], [3,-2,0]+map_r.apply([.03,0,0]+angle.apply([.2,.1,1.])))
        np.testing.assert_allclose(result[1], map_r.apply(angle.apply([1,0,0])))
        shadow, observed = self.decide("observe")
        self.assertIsNone(shadow)
        np.testing.assert_allclose(observed["proposed_map_xyz"], result[0])

    def test_inexact_mismatched_and_stale_sources_use_baseline(self):
        for key, value in (("camera_tf_exact", False), ("camera_tf_ns", 3_990_000_000),
                           ("depth_ns", 3_990_000_000), ("rgb_ns", 4_010_000_000),
                           ("arrival_s", None), ("arrival_s", 4.2), ("arrival_s", 3.8)):
            with self.subTest(key=key):
                result, row = self.decide(change=lambda m:m["exposure"].update({key:value}))
                self.assertIsNone(result)
                self.assertEqual(row["reason"], "stale_or_unverified_tf")
        for kwargs in (dict(now=4.6), dict(now=3.99), dict(map_exact=False)):
            self.assertIsNone(self.decide(**kwargs)[0])
        self.assertIsNone(self.decide(change=lambda m:m.update(quiet_sides=1))[0])

    def test_unavailable_or_discontinuous_pose_uses_baseline(self):
        def missing(*args):
            raise LookupError
        self.assertEqual(self.decide(resolve=missing)[1]["reason"], "effective_tf_unavailable")
        def jumped(parent, map_pose):
            return (map_pose[0]+[.1,0,0], map_pose[1]) if parent=="map" else IDENTITY
        self.assertEqual(self.decide(resolve=jumped)[1]["reason"], "transform_discontinuity")
        def rotated(parent, map_pose):
            if parent == "odom":
                return IDENTITY
            point = np.array([.2,.1,1.])
            r = map_pose[1]*Rotation.from_euler("z", .12)
            return map_pose[0]+map_pose[1].apply(point)-r.apply(point), r
        self.assertEqual(self.decide(resolve=rotated)[1]["reason"], "transform_discontinuity")

    def test_exact_pose_rejects_wrong_frame_stamp_and_nonunit_quaternion(self):
        msg=NS(header=NS(stamp=NS(sec=2,nanosec=0),frame_id="odom"),child_frame_id="cam",
               transform=NS(translation=NS(x=0,y=0,z=0),rotation=NS(x=0,y=0,z=0,w=1)))
        exact_pose(msg,"odom","cam",2_000_000_000)
        for parent,child,t in [("map","cam",2_000_000_000),("odom","other",2_000_000_000),
                               ("odom","cam",1_999_999_999)]:
            with self.assertRaises(ValueError):
                exact_pose(msg,parent,child,t)
        msg.transform.rotation.w=.5
        with self.assertRaises(ValueError):
            exact_pose(msg,"odom","cam",2_000_000_000)
