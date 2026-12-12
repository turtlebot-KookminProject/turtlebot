"""Unit tests for v11a.8 T1: post-confirmation approach creep cancellation (`cancel_approach_on_confirm`)."""

from collections import deque
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

try:
    from autopilot_package.autopilot import Autopilot
    from demo_autopilot import DemoAutopilot
    from blocked_zones import BlockedZones
    HAS_ROS_AUTOPILOT = True
except ImportError:
    HAS_ROS_AUTOPILOT = False


def _make_track(pos_xyz=(1.62, 0.0, 0.2), dist=1.62, r1_obs=4, close_obs=0, still_obs=0, confirmed=False):
    pts = deque([np.asarray(pos_xyz, dtype=float) for _ in range(max(5, r1_obs))], maxlen=60)
    rngs = deque([float(dist) for _ in range(max(5, r1_obs))], maxlen=60)
    stamps = deque([10.0 + 0.25 * i for i in range(max(5, r1_obs))], maxlen=60)
    reproj = deque([0.3 for _ in range(max(5, r1_obs))], maxlen=60)
    cpts = deque([np.asarray(pos_xyz, dtype=float) for _ in range(close_obs)], maxlen=60)
    crng = deque([float(min(dist, 1.35)) for _ in range(close_obs)], maxlen=60)
    scpts = deque([np.asarray(pos_xyz, dtype=float) for _ in range(still_obs)], maxlen=60)
    scrng = deque([float(dist) for _ in range(still_obs)], maxlen=60)
    return dict(
        points=deque(pts, maxlen=60),
        quality_points=pts,
        quality_ranges=rngs,
        quality_stamps=stamps,
        quality_reproj=reproj,
        clean_quality_points=deque(pts, maxlen=60),
        clean_quality_ranges=deque(rngs, maxlen=60),
        clean_quality_reproj=deque(reproj, maxlen=60),
        close_points=cpts,
        close_ranges=crng,
        close_reproj=deque([0.3] * close_obs, maxlen=60),
        still_close_points=scpts,
        still_close_ranges=scrng,
        still_close_reproj=deque([0.3] * still_obs, maxlen=60),
        stamps=deque(stamps, maxlen=60),
        normals=deque([np.array([-1.0, 0.0, 0.0])], maxlen=20),
        sizes=deque([0.12], maxlen=20),
        closest=float(dist),
        quality_closest=float(dist),
        confirmed=bool(confirmed),
        confirmed_at=(10.0 if confirmed else None),
        attempt_count=1,
        hypothesis_gen=0,
    )


def _make_demo_stub(**attrs):
    node = DemoAutopilot.__new__(DemoAutopilot)
    node.finished = False
    node.started = 0.0
    node.limit = 600.0
    node.target_count = 3
    node.tracks = {}
    node.marker_reacquire = False
    node.capture_ranges = {}
    node.irls_marker_fusion = True
    node.close_range_fusion_m = 1.4
    node.close_range_min_samples = 5
    node.close_fusion_max_w = 0.3
    node.still_close_hold_s = 1.2
    node.final_close_refine_s = 7.0
    node.final_close_refine_dist_m = 1.25
    node.final_close_refine_min_samples = 10
    node.confirm_max_range_m = 1.65
    node.confirm_close_gate = True
    node.confirm_close_min_obs = 4
    node.confirm_close_range_m = 1.9
    node.confirm_final_still_hold_s = 0.5
    node.cancel_approach_on_confirm = True
    node.cancel_approach_max_dist_m = 1.70
    node.cancel_approach_still_hold_s = 0.5
    node.cancel_approach_final_refine_dist_m = 1.65
    node._approach_confirm_cancelled_handle = None
    node._approach_confirm_cancelled_pending = False
    node._approach_confirm_cancelled_id = None
    node.track_odom_reanchor = False
    node.drive_by_skip_confirm_scan = True
    node._robot_odom_w = 0.0
    node._robot_still_for_fusion = True
    node._final_refine_until = None
    node._final_still_since = None
    node._final_still_hold_until = None
    node._final_still_hold_cap = None
    node._last_confirmed_id = None
    node.pending_structures = []
    node.action_kind = "approach"
    node.scan_is_full = False
    node.action_start = 5.0
    node.action_timeout = 35.0
    node.need_scan = False
    node.force_scan = False
    node.observe_until = 0.0
    node.scan_dwell = 0.5
    node.scan_policy = "sector"
    node.goal = object()
    node.pending = False
    node.cancel_requested = False
    node.prog_cancelled = False
    node.targeting = None
    node._inspection_id = 128
    node._inspection_wait = None
    node._inspection_done_at = 0.0
    node._inspection_still_since = None
    node._approach_hypothesis = None
    node.last_clock = 0.0
    node.clock_wall = 1e18
    node.last_status = 0.0
    node.map_msg = None
    node.events = []
    node._now_val = 10.0
    node.now = lambda: node._now_val
    node.event = lambda name, **kw: node.events.append((name, kw))
    node.cancel_calls = 0

    def _cancel():
        node.cancel_calls += 1
        node.cancel_requested = True

    node.cancel = _cancel
    node.vel_pubs = []
    node.velocity = SimpleNamespace(publish=lambda msg: node.vel_pubs.append(msg))
    node.status_pub = SimpleNamespace(publish=lambda msg: None)
    node.markers = SimpleNamespace(publish=lambda msg: None)
    node.stop = SimpleNamespace(publish=lambda msg: None)
    node.navigation_readiness = SimpleNamespace(states={}, ready=True, enabled=False)
    node.visibility = SimpleNamespace(seen=set(), cell_size=0.15)
    node.adaptive = True
    node.timings = {}
    node.observed = []
    node.robot = lambda: np.array([0.0, 0.0, 0.0], dtype=float)
    node._pose = lambda: (0.0, 0.0, 0.0)
    node.tf_point = lambda pt: np.asarray(pt, dtype=float)
    node.report = lambda: None
    node.finished_reason = None

    def _finish(reason):
        node.finished = True
        node.finished_reason = reason

    node.finish = _finish

    # DemoAutopilot.result() collaborators
    node.visits = SimpleNamespace(remember_view=lambda pose, now: None)
    node.arrival_component = None
    node.step_left = 0.0
    node.follow_path_handoff = None
    node.perimeter = SimpleNamespace(active=False)
    node.perimeter_goal = None
    node.perimeter_scan = False
    node.rec = None
    node.goal_xy = (1.0, 0.0)
    node.goal_start_xy = (0.0, 0.0)
    node.instant_aborts = 0
    node.fast_escape = False
    node.blocked = BlockedZones()
    node.trail = SimpleNamespace(points=[])
    node.stuck = SimpleNamespace(failed=lambda: None)
    node.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
    node.transit = None
    node.weak_holder = None
    node.surface_route = None
    node.furniture_goal = None
    node.face_goal = False
    node.sweep_queue = deque()
    node.strike_limit = 0
    node.guard_radial = None
    node._guard_at = -math.inf
    node._temp_goal_blocks = []
    node._add_temp_goal_block = lambda xy, now: node._temp_goal_blocks.append((xy, now))
    node._publish_blocked = lambda: None
    node._robot_offline = lambda: False
    node._is_stale_result_future = lambda fut: False
    node._pop_frontier_streak_req = lambda *a, **k: False
    node._pop_gv_nav_req = lambda *a, **k: False
    node._pop_nflb_result = lambda *a, **k: None
    node._pop_compact_lookback_result = lambda *a, **k: None
    node._maybe_finish_gv_scan = lambda: None
    node._publish_plan = lambda: None
    node.plan = {}
    for k, v in attrs.items():
        setattr(node, k, v)
    return node


def _result_future(status):
    return SimpleNamespace(result=lambda: SimpleNamespace(status=status, result=SimpleNamespace(error_code=0)))


@unittest.skipUnless(HAS_ROS_AUTOPILOT, "ROS2/Autopilot runtime required")
class TestCancelPostConfirmCreep(unittest.TestCase):
    def test_t1_default_off_preserves_legacy_behavior(self):
        """When cancel_approach_on_confirm is False (default), _confirm_track never cancels approach."""
        node = _make_demo_stub(cancel_approach_on_confirm=False)
        tr = _make_track(pos_xyz=(1.60, 0.0, 0.2), dist=1.60, r1_obs=4)
        node.tracks[128] = tr
        node._confirm_track(128, tr, 5, fallback_reason=None)
        self.assertTrue(tr["confirmed"])
        self.assertEqual(node.cancel_calls, 0)
        self.assertIsNone(node._approach_confirm_cancelled_handle)
        self.assertEqual(len(node.vel_pubs), 0)

    def test_t1_happy_path_m1_m2_cancels_approach_clean_track_hold_and_05s_still_hold(self):
        """Happy path (M1/M2): cancels <=1.70 m approach, 0 BlockedZones, restores force_scan, <=0.5 s still-hold."""
        handle = object()
        node = _make_demo_stub(
            goal=handle,
            _inspection_id=128,
            _robot_still_for_fusion=False,  # decelerating right after cancel
        )
        tr = _make_track(pos_xyz=(1.62, 0.0, 0.2), dist=1.62, r1_obs=4, close_obs=0, still_obs=0)
        node.tracks[128] = tr

        node._confirm_track(128, tr, 5, fallback_reason=None)
        self.assertTrue(tr["confirmed"])
        self.assertEqual(node.cancel_calls, 1)
        self.assertIs(node._approach_confirm_cancelled_handle, handle)
        self.assertEqual(node._approach_confirm_cancelled_id, 128)
        self.assertEqual(len(node.vel_pubs), 1)
        self.assertTrue(any(ev == "approach_confirm_cancelled" and kw["id"] == 128 for ev, kw in node.events))

        # Mirror DemoAutopilot.observations() clearing force_scan for drive_by_skip_confirm_scan=True
        node.need_scan = False
        node.force_scan = False

        # Nav2 returns CANCELED (status=5)
        node._now_val = 10.10
        node.result(_result_future(5))

        # Zero BlockedZones, zero close_approach_failed, zero instant aborts, track_hold active
        self.assertEqual(len(node.blocked.zones), 0)
        self.assertEqual(len(node._temp_goal_blocks), 0)
        self.assertFalse(tr.get("close_approach_failed", False))
        self.assertEqual(node.instant_aborts, 0)
        self.assertIsNone(node._approach_confirm_cancelled_handle)
        self.assertIsNotNone(node._inspection_wait)

        # While still decelerating at 10.20, keeps braking and waiting (capped at 10.10 + 1.0 = 11.10)
        node._now_val = 10.20
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertGreaterEqual(len(node.vel_pubs), 2)

        # Robot comes to a stop at 10.25 -> starts 0.5 s stillness clock (deadline 10.75)
        node._robot_still_for_fusion = True
        node._now_val = 10.25
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertAlmostEqual(node.observe_until, 10.75, places=3)

        # At 10.74 still holding; at 10.76 (0.51 s after stopping) releases cleanly and restores force_scan=False
        node._now_val = 10.74
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)

        node._now_val = 10.76
        node._release_confirmed_inspection()
        self.assertIsNone(node._inspection_wait)
        self.assertFalse(node.force_scan)
        self.assertFalse(node.need_scan)
        self.assertAlmostEqual(node.observe_until, 10.76, places=3)
        self.assertTrue(any(ev == "inspection_complete" and kw["id"] == 128 for ev, kw in node.events))

    def test_t1_early_release_on_4_still_close_points_and_status4_race(self):
        """Releases immediately when >=4 still_close_points arrive, and handles status==4 race after cancel."""
        handle = object()
        node = _make_demo_stub(goal=handle, _inspection_id=128, _robot_still_for_fusion=True)
        tr = _make_track(pos_xyz=(1.55, 0.0, 0.2), dist=1.55, r1_obs=4, still_obs=4)
        node.tracks[128] = tr
        node._confirm_track(128, tr, 5, fallback_reason=None)
        node.need_scan = False
        node.force_scan = False
        # Even if Nav2 returns SUCCEEDED (status=4) after cancel_requested=True, track_hold must still fire!
        node._now_val = 10.05
        node.result(_result_future(4))
        self.assertIsNone(node._inspection_wait)
        self.assertFalse(node.force_scan)
        self.assertFalse(node.need_scan)
        self.assertAlmostEqual(node.observe_until, 10.05, places=3)
        self.assertTrue(any(ev == "inspection_complete" and kw["id"] == 128 for ev, kw in node.events))

    def test_t1_guard_blocks_far_fallback_and_insufficient_r1(self):
        """Guard must NOT cancel when dist > 1.70 m, fallback_reason is set, or R1 close obs < 4."""
        # 1) Far distance (1.78 m > 1.70 m)
        node_far = _make_demo_stub(_inspection_id=128)
        tr_far = _make_track(pos_xyz=(1.78, 0.0, 0.2), dist=1.78, r1_obs=4)
        node_far.tracks[128] = tr_far
        node_far._confirm_track(128, tr_far, 5, fallback_reason=None)
        self.assertEqual(node_far.cancel_calls, 0)

        # 2) Fallback confirm (timeout) even at 1.60 m
        node_fb = _make_demo_stub(_inspection_id=128)
        tr_fb = _make_track(pos_xyz=(1.60, 0.0, 0.2), dist=1.60, r1_obs=4)
        node_fb.tracks[128] = tr_fb
        node_fb._confirm_track(128, tr_fb, 5, fallback_reason="timeout")
        self.assertEqual(node_fb.cancel_calls, 0)

        # 3) Insufficient R1 close observations (< 4)
        node_r1 = _make_demo_stub(_inspection_id=128, confirm_close_gate=True, confirm_close_min_obs=4)
        tr_r1 = _make_track(pos_xyz=(1.60, 0.0, 0.2), dist=1.60, r1_obs=2)
        tr_r1["quality_ranges"] = deque([2.5, 2.5, 2.5, 1.60, 1.60], maxlen=60)
        node_r1.tracks[128] = tr_r1
        node_r1._confirm_track(128, tr_r1, 5, fallback_reason=None)
        self.assertEqual(node_r1.cancel_calls, 0)

    def test_t1_wrong_marker_guard_does_not_cancel_other_approach(self):
        """Active approach targeting #128 must NOT be cancelled when #204 confirms incidentally at 1.60 m."""
        node = _make_demo_stub(_inspection_id=128, targeting=None)
        tr128 = _make_track(pos_xyz=(2.50, 0.0, 0.2), dist=2.50, r1_obs=1)
        tr204 = _make_track(pos_xyz=(1.60, 0.0, 0.2), dist=1.60, r1_obs=4)
        node.tracks[128] = tr128
        node.tracks[204] = tr204
        node._confirm_track(204, tr204, 5, fallback_reason=None)
        self.assertTrue(tr204["confirmed"])
        self.assertEqual(node.cancel_calls, 0)
        self.assertIsNone(node._approach_confirm_cancelled_handle)

    def test_t1_marker3_skips_125m_creep_and_hands_straight_to_05s_final_still_hold(self):
        """Marker #3 confirmed at 1.63 m during approach skips 1.25 m / 1.4 m creep and finishes after 0.5 s still-hold."""
        handle = object()
        node = _make_demo_stub(
            goal=handle,
            action_kind="approach",
            _inspection_id=300,
            final_close_refine_s=7.0,
            final_close_refine_dist_m=1.25,
            final_close_refine_min_samples=10,
            still_close_hold_s=1.2,
            cancel_approach_on_confirm=True,
            cancel_approach_final_refine_dist_m=1.65,
            cancel_approach_still_hold_s=0.5,
            confirm_close_gate=True,
            confirm_final_still_hold_s=0.5,
            _robot_still_for_fusion=False,
        )
        node.tracks[101] = _make_track(pos_xyz=(5.0, 0.0, 0.2), dist=1.50, r1_obs=4, confirmed=True)
        node.tracks[202] = _make_track(pos_xyz=(0.0, 5.0, 0.2), dist=1.50, r1_obs=4, confirmed=True)
        # 3rd marker at 1.63 m: 0 close_points (<= 1.4 m) and 0 still_close_points, 4 R1 obs (<= 1.9 m)
        tr3 = _make_track(pos_xyz=(1.63, 0.0, 0.2), dist=1.63, r1_obs=4, close_obs=0, still_obs=0, confirmed=False)
        node.tracks[300] = tr3

        node._confirm_track(300, tr3, 5, fallback_reason=None)
        self.assertEqual(node.cancel_calls, 1)

        # Simulate Nav2 cancel completing so goal becomes None
        node.goal = None
        node.pending = False

        # Tick at t=10.10 while still moving: skips final_close_refine (no _final_refine_until set!), enters R1 final hold
        node._now_val = 10.10
        Autopilot.tick(node)
        self.assertIsNone(node._final_refine_until)
        self.assertFalse(node.finished)
        self.assertIsNotNone(node._final_still_hold_cap)
        self.assertIsNone(node._final_still_since)

        # Robot stops at t=10.20 -> starts 0.5 s continuous stillness clock
        node._robot_still_for_fusion = True
        node._now_val = 10.20
        Autopilot.tick(node)
        self.assertFalse(node.finished)
        self.assertAlmostEqual(node._final_still_since, 10.20, places=3)

        # At t=10.69 (0.49 s still) still holding; at t=10.71 (0.51 s still) finishes mission!
        node._now_val = 10.69
        Autopilot.tick(node)
        self.assertFalse(node.finished)

        node._now_val = 10.71
        Autopilot.tick(node)
        self.assertTrue(node.finished)
        self.assertEqual(node.finished_reason, "all_targets_found")

    def test_t1_confirm_cancelled_skips_follow_path_handoff(self):
        """Finding #1 regression: confirm-cancelled approach must NOT trigger follow_path_handoff or _send_recovery."""
        handle = object()
        handoff_starts = [0]
        rec_sends = [0]

        def _start():
            handoff_starts[0] += 1
            handoff.pending = True

        handoff = SimpleNamespace(active=True, pending=False, start=_start)
        node = _make_demo_stub(
            goal=handle,
            _inspection_id=128,
            follow_path_handoff=handoff,
            _send_recovery=lambda *a, **k: rec_sends.__setitem__(0, rec_sends[0] + 1),
            _robot_still_for_fusion=True,
        )
        tr = _make_track(pos_xyz=(1.55, 0.0, 0.2), dist=1.55, r1_obs=4, still_obs=4)
        node.tracks[128] = tr
        node._confirm_track(128, tr, 5, fallback_reason=None)
        node.need_scan = False
        node.force_scan = False

        node._now_val = 10.10
        node.result(_result_future(5))

        self.assertEqual(handoff_starts[0], 0, "follow_path_handoff.start() must not run on confirm_cancelled")
        self.assertEqual(rec_sends[0], 0, "_send_recovery() must not run on confirm_cancelled")
        self.assertFalse(handoff.pending)
        self.assertFalse(node.force_scan)
        self.assertTrue(any(ev == "inspection_complete" and kw["id"] == 128 for ev, kw in node.events))

    def test_t1_stale_non_approach_result_does_not_wipe_pending_confirm_cancel(self):
        """Finding #2 regression: stale non-approach result() while goal is None must NOT wipe pending confirm cancel."""
        node = _make_demo_stub(
            goal=None,
            pending=True,
            action_kind="approach",
            _inspection_id=128,
            _robot_still_for_fusion=True,
        )
        tr = _make_track(pos_xyz=(1.55, 0.0, 0.2), dist=1.55, r1_obs=4, still_obs=4)
        node.tracks[128] = tr
        node._confirm_track(128, tr, 5, fallback_reason=None)
        self.assertTrue(node._approach_confirm_cancelled_pending)
        self.assertEqual(node._approach_confirm_cancelled_id, 128)
        node.need_scan = False
        node.force_scan = False

        # Stale previous 'explore' result arrives while approach is still pending (goal is None)
        node.action_kind = "explore"
        node._now_val = 10.05
        node.result(_result_future(5))

        # Pending confirm-cancel state MUST survive the stale explore result!
        self.assertTrue(node._approach_confirm_cancelled_pending)
        self.assertEqual(node._approach_confirm_cancelled_id, 128)

        # Also verify req_future / goal_seq binding: mismatched seq does NOT match or clear pending state!
        req_fut = object()
        other_fut = object()
        node._approach_confirm_cancelled_req = req_fut
        node._approach_confirm_cancelled_seq = 7
        node._goal_seq = 6
        node.action_kind = "approach"
        node.result(_result_future(5))
        self.assertTrue(node._approach_confirm_cancelled_pending)
        self.assertIs(node._approach_confirm_cancelled_req, req_fut)

        # Mismatched accepted() future must NOT claim handle or clear pending state
        wrong_handle = SimpleNamespace(accepted=True, get_result_async=lambda: SimpleNamespace(add_done_callback=lambda cb: None), cancel_goal_async=lambda: None)
        node.goal = None
        Autopilot.accepted(node, SimpleNamespace(result=lambda: wrong_handle))
        self.assertTrue(node._approach_confirm_cancelled_pending)
        self.assertIsNone(node._approach_confirm_cancelled_handle)

        # Matching accepted() future promotes handle and clears pending flag cleanly
        match_handle = SimpleNamespace(accepted=True, get_result_async=lambda: SimpleNamespace(add_done_callback=lambda cb: None), cancel_goal_async=lambda: None)
        node.goal = None
        req_bound = SimpleNamespace(result=lambda: match_handle)
        node._approach_confirm_cancelled_req = req_bound
        Autopilot.accepted(node, req_bound)
        self.assertFalse(node._approach_confirm_cancelled_pending)
        self.assertIs(node._approach_confirm_cancelled_handle, match_handle)

        # Now the matching approach result arrives -> confirm_cancelled matches by handle cleanly!
        node._goal_seq = 7
        node.action_kind = "approach"
        node.goal = match_handle
        node._inspection_id = 128
        node.cancel_requested = True
        node.need_scan = False
        node.force_scan = False
        node._now_val = 10.10
        node.result(_result_future(5))

        self.assertFalse(node._approach_confirm_cancelled_pending)
        self.assertIsNone(node._approach_confirm_cancelled_handle)
        self.assertIsNone(node._approach_confirm_cancelled_id)
        self.assertEqual(len(node.blocked.zones), 0)
        self.assertFalse(node.force_scan)
        self.assertTrue(any(ev == "inspection_complete" and kw["id"] == 128 for ev, kw in node.events))

    def test_t1_still_hold_keeps_immutable_absolute_cap_across_still_moving_still_sequence(self):
        """Verifier v11a.8.1 directed regression: still(10.25) -> moving(10.40) -> still(10.60) holds full 0.5 s until 11.10."""
        handle = object()
        node = _make_demo_stub(
            goal=handle,
            _inspection_id=128,
            _robot_still_for_fusion=False,
        )
        tr = _make_track(pos_xyz=(1.60, 0.0, 0.2), dist=1.60, r1_obs=4, close_obs=0, still_obs=0)
        node.tracks[128] = tr

        node._confirm_track(128, tr, 5, fallback_reason=None)
        node.need_scan = False
        node.force_scan = False

        # Nav2 returns CANCELED at done_at = 10.10 -> base hold deadline = 12.10, hard abs_cap = 11.10
        node._now_val = 10.10
        node.result(_result_future(5))
        self.assertIsNotNone(node._inspection_wait)
        self.assertAlmostEqual(node.observe_until, 11.10, places=3)

        # 10.25: robot stops -> tentative eligible release 10.75 (must NOT overwrite immutable abs_cap 11.10!)
        node._robot_still_for_fusion = True
        node._now_val = 10.25
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertAlmostEqual(node.observe_until, 10.75, places=3)

        # 10.40: robot moves again -> resets continuous-still clock and restores hold up to immutable abs_cap 11.10
        node._robot_still_for_fusion = False
        node._now_val = 10.40
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertIsNone(node._inspection_still_since)
        self.assertAlmostEqual(node.observe_until, 11.10, places=3)

        # 10.60: robot stops again -> new continuous-still eligible = 10.60 + 0.50 = 11.10
        node._robot_still_for_fusion = True
        node._now_val = 10.60
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertAlmostEqual(node._inspection_still_since, 10.60, places=3)
        self.assertAlmostEqual(node.observe_until, 11.10, places=3)

        # 10.76 (only 0.16 s continuous stillness, 0 still_close_points): MUST NOT release prematurely!
        node._now_val = 10.76
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)
        self.assertAlmostEqual(node.observe_until, 11.10, places=3)

        # 11.09: still waiting for the full 0.50 s continuous stillness
        node._now_val = 11.09
        node._release_confirmed_inspection()
        self.assertIsNotNone(node._inspection_wait)

        # 11.10: full 0.50 s continuous stillness (and abs_cap 11.10) reached -> releases cleanly!
        node._now_val = 11.10
        node._release_confirmed_inspection()
        self.assertIsNone(node._inspection_wait)
        self.assertFalse(node.force_scan)
        self.assertFalse(node.need_scan)
        self.assertAlmostEqual(node.observe_until, 11.10, places=3)
        self.assertTrue(any(ev == "inspection_complete" and kw["id"] == 128 for ev, kw in node.events))

        # Second check: still restarts at 10.80 -> eligible 11.30 clamped to min(11.30, abs_cap 11.10) = 11.10
        handle2 = object()
        node2 = _make_demo_stub(goal=handle2, _inspection_id=204, _robot_still_for_fusion=True)
        tr2 = _make_track(pos_xyz=(1.58, 0.0, 0.2), dist=1.58, r1_obs=4, close_obs=0, still_obs=0)
        node2.tracks[204] = tr2
        node2._confirm_track(204, tr2, 5, fallback_reason=None)
        node2.need_scan = False
        node2.force_scan = False
        node2._now_val = 10.10
        node2.result(_result_future(5))
        self.assertAlmostEqual(node2.observe_until, 10.60, places=3)
        node2._robot_still_for_fusion = False
        node2._now_val = 10.30
        node2._release_confirmed_inspection()
        self.assertAlmostEqual(node2.observe_until, 11.10, places=3)
        node2._robot_still_for_fusion = True
        node2._now_val = 10.80
        node2._release_confirmed_inspection()
        self.assertAlmostEqual(node2.observe_until, 11.10, places=3)
        node2._now_val = 11.09
        node2._release_confirmed_inspection()
        self.assertIsNotNone(node2._inspection_wait)
        node2._now_val = 11.10
        node2._release_confirmed_inspection()
        self.assertIsNone(node2._inspection_wait)


if __name__ == "__main__":
    unittest.main()
