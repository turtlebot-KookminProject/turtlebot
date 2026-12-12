"""v3 (2026-12-12, field run 140012): approach re-target on a large track reseed, and the existing
start_blocked retrace on the FIRST instant abort when the LiDAR radial clearance is tight.
Both parameters default to 0 (off) and then change nothing."""
import unittest
from unittest import mock

from test_field_v2 import dead_end_node
from demo_autopilot import DemoAutopilot


def reseed_node(threshold, kind="approach", inspection=7, targeting=None, goal=True):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.approach_reseed_retarget_m = threshold
    n.action_kind, n._inspection_id, n.targeting = kind, inspection, targeting
    n.goal, n.pending = (object() if goal else None), False
    n.attempts = {7: 100.0}
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    n.cancel = mock.MagicMock()
    return n


class ReseedRetargetTest(unittest.TestCase):
    def test_reseed_track_calls_the_method(self):
        import inspect
        self.assertIn("self._maybe_retarget_approach(mid, float(np.linalg.norm(new - old)))",
                      inspect.getsource(DemoAutopilot._reseed_track))

    def test_off_changes_nothing(self):
        n = reseed_node(0.0)
        self.assertFalse(n._maybe_retarget_approach(7, 2.75))
        n.cancel.assert_not_called()
        self.assertIn(7, n.attempts)

    def test_field_arm_state_targeting_none_still_retargets_once(self):
        n = reseed_node(1.0, targeting=None)       # marker_reacquire off: only _inspection_id is set
        self.assertTrue(n._maybe_retarget_approach(7, 2.75))
        n.cancel.assert_called_once()
        self.assertNotIn(7, n.attempts)
        self.assertEqual(n.events[0][0], "approach_retarget")
        n.attempts[7] = 200.0
        self.assertFalse(n._maybe_retarget_approach(7, 3.0))   # once per ID: no cancel loop
        n.cancel.assert_called_once()
        self.assertIn(7, n.attempts)

    def test_small_reseed_other_marker_or_other_action_do_not(self):
        for n, moved in ((reseed_node(1.0), 0.82),
                         (reseed_node(1.0, inspection=9), 2.75),
                         (reseed_node(1.0, kind="coverage"), 2.75),
                         (reseed_node(1.0, goal=False), 2.75),
                         (reseed_node(1.0, inspection=None, targeting=None), 2.75)):
            self.assertFalse(n._maybe_retarget_approach(7, moved))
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
