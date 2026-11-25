"""A marker track must not lock out the marker it stands for.

SIL W3d M720 rw_E_v2_s25: marker 103 was first seen from 8 m during a turn (5 views in 0.67 s, just over
0.6 m off). The parent's 0.6 m gate then dropped every later view, 549 sharp frames with the robot as close
as 0.53 m, and the marker was never confirmed. Same pattern in W3m rw_E_v1/v2/v3_s25.
"""
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from demo_autopilot import DemoAutopilot, RESEED_VIEWS, TRACK_GATE_M, reseed_views

FAR = np.array([6.91, 5.30, 0.50])    # where the track was started (views from 8 m)
NEAR = np.array([6.36, 5.85, 0.50])   # where the later views put the marker: 0.78 m away, outside the gate


def track(points=(FAR,) * 5, confirmed=False):
    return dict(points=deque(points, maxlen=60), stamps=deque(range(len(points)), maxlen=60),
                quality_points=deque(points, maxlen=60), quality_stamps=deque(range(len(points)), maxlen=60),
                normals=deque([np.array([1.0, 0.0, 0.0])], maxlen=30), sizes=deque([0.25], maxlen=30),
                confirmed=confirmed, closest=8.7, quality_closest=8.7, attempt_count=3)


class ReseedViewsTest(unittest.TestCase):
    def feed(self, points, views, alt=None, start=100.0, step=0.17):
        alt = deque(maxlen=RESEED_VIEWS) if alt is None else alt
        return [reseed_views(points, alt, v, start + i * step) for i, v in enumerate(views)], alt

    def test_consistent_dropped_views_restart_after_five(self):
        out, alt = self.feed([FAR] * 5, [NEAR + [0.01 * i, 0, 0] for i in range(5)])
        self.assertEqual(out, [False, False, False, False, True])
        self.assertEqual(len(alt), RESEED_VIEWS)

    def test_view_inside_the_gate_is_never_a_restart_and_clears_the_buffer(self):
        inside = FAR + [TRACK_GATE_M - 0.05, 0, 0]
        out, alt = self.feed([FAR] * 5, [NEAR] * 4 + [inside] + [NEAR] * 4)
        self.assertEqual(out, [False] * 9)       # four dropped, one accepted, four dropped: never five in a row
        self.assertEqual(len(alt), 4)

    def test_scattered_dropped_views_do_not_restart(self):
        views = [NEAR + [0, 0.5 * (i % 2), 0] for i in range(8)]      # two places 0.5 m apart, both outside the gate
        self.assertEqual(self.feed([FAR] * 5, views)[0], [False] * 8)

    def test_old_dropped_views_do_not_count(self):
        out, _ = self.feed([FAR] * 5, [NEAR] * 5, step=3.0)            # five views spread over 12 s
        self.assertEqual(out, [False] * 5)

    def test_repeated_stamp_is_ignored(self):
        alt = deque(maxlen=RESEED_VIEWS)
        self.assertFalse(reseed_views([FAR] * 5, alt, NEAR, 100.0))
        self.assertFalse(reseed_views([FAR] * 5, alt, NEAR, 100.0))
        self.assertEqual(len(alt), 1)

    def test_empty_track_takes_the_view_as_is(self):
        alt = deque(maxlen=RESEED_VIEWS)
        self.assertFalse(reseed_views([], alt, NEAR, 100.0))
        self.assertEqual(len(alt), 0)


class ReseedTrackTest(unittest.TestCase):
    def node(self, tr, enabled=True):
        events = []
        n = SimpleNamespace(tracks={103: tr}, track_reseed=enabled, track_alt={}, track_reseeds=0,
                            robot=lambda: np.array([6.0, 5.0]),
                            event=lambda name, **fields: events.append((name, fields)))
        return n, events

    def feed(self, n, count=5, mid=103):
        return [DemoAutopilot._reseed_track(n, mid, NEAR + [0.01 * i, 0, 0], 100.0 + 0.17 * i) for i in range(count)]

    def test_track_moves_to_the_recent_views_and_confirmation_starts_over(self):
        tr = track()
        n, events = self.node(tr)
        self.assertEqual(self.feed(n), [False, False, False, False, True])
        self.assertEqual(len(tr["points"]), 5)
        self.assertLess(np.linalg.norm(np.median(np.asarray(tr["points"]), axis=0) - NEAR), 0.05)
        self.assertEqual(list(tr["stamps"]), sorted(tr["stamps"]))
        self.assertAlmostEqual(tr["stamps"][-1], 100.0 + 0.17 * 4)
        for key in ("quality_points", "quality_stamps", "normals", "sizes"):
            self.assertEqual(len(tr[key]), 0)
        self.assertFalse(tr["confirmed"])
        self.assertEqual(tr["attempt_count"], 3)                 # kept: the bearing cycle goes on
        self.assertLess(tr["closest"], 1.0)                      # robot stands 0.9 m from the recent views
        self.assertEqual(tr["quality_closest"], float("inf"))
        self.assertEqual((n.track_reseeds, [e[0] for e in events]), (1, ["track_reseeded"]))
        self.assertEqual(events[0][1]["id"], 103)
        self.assertAlmostEqual(events[0][1]["moved_m"], 0.78, delta=0.05)
        # The parent's gate now accepts the next view of the marker.
        self.assertLess(np.linalg.norm(NEAR - np.median(np.asarray(tr["points"]), axis=0)), TRACK_GATE_M)

    def test_confirmed_track_is_never_restarted(self):
        tr = track(confirmed=True)
        n, events = self.node(tr)
        self.assertEqual(self.feed(n, 8), [False] * 8)
        self.assertLess(np.linalg.norm(np.median(np.asarray(tr["points"]), axis=0) - FAR), 1e-9)
        self.assertEqual(events, [])

    def test_switched_off_and_unknown_id_do_nothing(self):
        tr = track()
        n, events = self.node(tr, enabled=False)
        self.assertEqual(self.feed(n, 8), [False] * 8)
        n, events = self.node(tr)
        self.assertEqual(self.feed(n, 8, mid=7), [False] * 8)
        self.assertEqual((len(tr["points"]), len(tr["quality_points"]), events), (5, 5, []))


if __name__ == "__main__":
    unittest.main()
