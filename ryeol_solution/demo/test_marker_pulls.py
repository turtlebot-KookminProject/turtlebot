import unittest

from marker_pulls import PullLedger


class PullLedgerTest(unittest.TestCase):
    def test_instant_aborts_do_not_use_up_pulls(self):
        # 20261120_190613: two instant aborts from a blocked spot used up ID 15's pulls.
        p = PullLedger()
        for _ in range(2):
            p.dispatched(15, (4.8, 8.04))
            self.assertEqual(p.finished(6, instant=True), "refunded")
        self.assertTrue(p.can_pull(15))
        self.assertFalse(p.excluded(15, (4.8, 8.04)))   # the goal was not at fault

    def test_refunds_are_limited(self):
        p = PullLedger(max_pulls=1, max_refunds=2)
        for _ in range(2):
            p.dispatched(15, (0, 0))
            self.assertEqual(p.finished(6, instant=True), "refunded")
        p.dispatched(15, (0, 0))
        self.assertEqual(p.finished(6, instant=True), "goal_failed")
        self.assertFalse(p.can_pull(15))

    def test_aborted_goal_is_not_sent_again(self):
        p = PullLedger()
        p.dispatched(15, (4.8, 8.04))
        self.assertEqual(p.finished(6, instant=False), "goal_failed")
        self.assertTrue(p.excluded(15, (4.9, 8.0)))
        self.assertFalse(p.excluded(15, (4.8, 7.3)))
        self.assertFalse(p.excluded(5, (4.8, 8.04)))
        self.assertTrue(p.can_pull(15))
        p.dispatched(15, (4.8, 7.3))
        p.finished(4, instant=False)
        self.assertFalse(p.can_pull(15))

    def test_cancel_and_unrelated_results(self):
        p = PullLedger()
        self.assertIsNone(p.finished(6, instant=False))  # no pull in flight
        p.dispatched(5, (1, 1))
        self.assertIsNone(p.finished(5, instant=False))  # cancelled: nothing remembered
        self.assertFalse(p.excluded(5, (1, 1)))
        self.assertIsNone(p.finished(6, instant=False))  # only the dispatched goal's result counts


if __name__ == "__main__":
    unittest.main()
