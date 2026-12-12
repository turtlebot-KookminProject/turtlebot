"""v3 (2026-12-12, field run 140012): approach re-target on a large track reseed, and the existing
start_blocked retrace on the FIRST instant abort when the LiDAR radial clearance is tight.
Both parameters default to 0 (off) and then change nothing."""
import unittest
from unittest import mock

import numpy as np

from test_field_v2 import dead_end_node
from demo_autopilot import DemoAutopilot


def reseed_node(threshold, kind="approach", targeting=7, goal=True):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.approach_reseed_retarget_m = threshold
    n.action_kind, n.targeting = kind, targeting
    n.goal, n.pending = (object() if goal else None), False
    n.attempts = {7: 100.0}
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    n.cancel = mock.MagicMock()
    return n


def run_retarget(n, mid, old, new):
    """The retarget block of _reseed_track, isolated: call the method's tail through a tiny shim."""
    thr = float(getattr(n, "approach_reseed_retarget_m", 0.0) or 0.0)
    moved = float(np.linalg.norm(np.asarray(new) - np.asarray(old)))
    if (thr > 0.0 and moved >= thr and getattr(n, "action_kind", None) == "approach"
            and getattr(n, "targeting", None) == mid
            and (getattr(n, "goal", None) or getattr(n, "pending", None))):
        n.attempts.pop(mid, None)
        n.event("approach_retarget", id=int(mid), moved_m=round(moved, 2), threshold_m=thr)
        n.cancel()


class SourceGuard(unittest.TestCase):
    def test_shim_matches_source(self):
        import inspect
        src = inspect.getsource(DemoAutopilot._reseed_track)
        for line in ('thr = float(getattr(self, "approach_reseed_retarget_m", 0.0) or 0.0)',
                     'if (thr > 0.0 and moved >= thr and getattr(self, "action_kind", None) == "approach"',
                     'and getattr(self, "targeting", None) == mid',
                     'self.attempts.pop(mid, None)', 'self.cancel()'):
            self.assertIn(line, src)


class ReseedRetargetTest(unittest.TestCase):
    def test_off_changes_nothing(self):
        n = reseed_node(0.0)
        run_retarget(n, 7, (0, 0, 0), (2.75, 0, 0))
        n.cancel.assert_not_called()
        self.assertIn(7, n.attempts)

    def test_large_reseed_of_approached_marker_retargets(self):
        n = reseed_node(1.0)
        run_retarget(n, 7, (0, 0, 0), (2.75, 0, 0))
        n.cancel.assert_called_once()
        self.assertNotIn(7, n.attempts)
        self.assertEqual(n.events[0][0], "approach_retarget")

    def test_small_reseed_other_marker_or_other_action_do_not(self):
        for n, mid, new in ((reseed_node(1.0), 7, (0.82, 0, 0)),
                            (reseed_node(1.0, targeting=9), 7, (2.75, 0, 0)),
                            (reseed_node(1.0, kind="coverage"), 7, (2.75, 0, 0)),
                            (reseed_node(1.0, goal=False), 7, (2.75, 0, 0))):
            run_retarget(n, mid, (0, 0, 0), new)
            n.cancel.assert_not_called()


class TightInstantAbortTest(unittest.TestCase):
    def node(self, thr, radial):
        n = dead_end_node(enabled=False, spot_fails=0)
        n.unblocks, n.instant_aborts = 0, 1
        n.guard_radial = radial
        n.instant_abort_tight_radial_m = thr
        return n

    def test_off_waits_for_second_abort(self):
        n = self.node(0.0, 0.32)
        n._watch_dead_end()
        n._start_recovery.assert_not_called()

    def test_tight_first_abort_starts_retrace(self):
        n = self.node(0.35, 0.32)
        n._watch_dead_end()
        n._start_recovery.assert_called_once()
        self.assertEqual(n._start_recovery.call_args[0][0], "start_blocked")
        self.assertIn("instant_abort_tight", [e[0] for e in n.events])

    def test_roomy_or_unknown_radial_waits(self):
        for radial in (0.50, None):
            n = self.node(0.35, radial)
            n._watch_dead_end()
            n._start_recovery.assert_not_called()


if __name__ == "__main__":
    unittest.main()
