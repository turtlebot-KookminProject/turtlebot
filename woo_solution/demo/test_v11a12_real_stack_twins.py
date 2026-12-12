"""Unit and live ROS 2 regression tests for v11a.12 real-stack audit twins:
  (i) Approach retry-cap bypass (`approach_retry_cap_enabled`, default OFF in code, ON in arm):
      - Closes the `t['attempt_count'] < max_attempts or t['stamps'][-1] > self.attempts[mid]`
        unbounded bypass when reachable `status == 4` approaches log fresh frames without confirming.
      - Calls `_mark_close_approach_failed()` when a capped `status == 4` approach finishes unconfirmed
        or when no >= 30 deg viewpoint exists.
      - After `max_attempts`, strictly requires a >= 30 deg different viewpoint (PullLedger semantics)
        or retires the hypothesis until genuinely new evidence / hypothesis change arrives, with a
        hard per-hypothesis ceiling.
  (ii) Pinched-start idle_escape retrace lag (`pinched_start_retrace_enabled`, default OFF, ON in arm):
      - When `nflb_sweep.next_pose` (or planning) returns no goal from a pinched start (EDT < 0.27 m)
        before any Nav2 goal has been sent (`instant_aborts == 0`), triggers breadcrumb retrace
        immediately instead of waiting ~60 s for `idle_escape n == 2`.
      - Non-pinched starts (EDT >= 0.27 m), short trails (< 0.3 m), active goals, and cooldowns
        preserve normal behavior.
"""

from collections import deque
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy import ndimage

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
ARMS_JSON = DEMO_DIR.parents[2] / "arms_hc_combo.json"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from osp_tb4.core import approach_goal, world_to_cell

try:
    import rclpy
    import yaml
    from autopilot_package.autopilot import APPROACH_RETRY_BEARINGS, Autopilot
    import demo_autopilot as da

    HAS_ROS = True
except Exception:
    HAS_ROS = False


def _make_grid(w_m=10.0, h_m=10.0, res=0.05):
    cols = int(round(w_m / res))
    rows = int(round(h_m / res))
    g = np.zeros((rows, cols), dtype=np.int8)
    g[:2, :] = 100
    g[-2:, :] = 100
    g[:, :2] = 100
    g[:, -2:] = 100

    def paint(x0, y0, x1, y1, val=100):
        c0 = max(0, int(math.floor(x0 / res)))
        c1 = min(cols, int(math.ceil(x1 / res)))
        r0 = max(0, int(math.floor(y0 / res)))
        r1 = min(rows, int(math.ceil(y1 / res)))
        if r0 < r1 and c0 < c1:
            g[r0:r1, c0:c1] = np.int8(val)

    return g, res, (0.0, 0.0, 0.0), paint


def _view_angle_deg(p1, p2, target):
    ax, ay = float(p1[0]) - float(target[0]), float(p1[1]) - float(target[1])
    bx, by = float(p2[0]) - float(target[0]), float(p2[1]) - float(target[1])
    return math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


class TestV11a12PureLogic(unittest.TestCase):
    def test_arms_json_enables_both_v11a12_flags(self):
        """candidates/arms_hc_combo.json turns BOTH v11a.12 flags ON."""
        data = json.loads(ARMS_JSON.read_text(encoding="utf-8"))
        ov = data[0]["overrides"]
        self.assertTrue(ov.get("approach_retry_cap_enabled", False))
        self.assertTrue(ov.get("pinched_start_retrace_enabled", False))

    def test_approach_goal_strict_view_angle_30deg_and_default_off_parity(self):
        """strict_view_angle_rad=30 deg rejects narrow same-side alcoves and selects >=30 deg poses
        in open rooms; default strict_view_angle_rad=0.0 stays 100% unchanged."""
        # (A) Narrow single-side corridor alcove facing west (-x) from target at (7.0, 5.0):
        # walls north (y=5.45) and south (y=4.55) keep reachable corridor within ~[-10, +10] deg.
        g_alc, res, origin, paint = _make_grid(10.0, 10.0)
        paint(7.0, 4.4, 7.4, 5.6, 100)   # marker host wall at x=7.0
        paint(4.5, 5.45, 7.4, 6.2, 100)  # north corridor wall
        paint(4.5, 3.8, 7.4, 4.55, 100)  # south corridor wall
        robot = np.array([3.0, 5.0])
        target = np.array([7.0, 5.0])
        normal = np.array([-1.0, 0.0])

        p0 = approach_goal(
            g_alc, res, origin, robot, target, standoff=1.1,
            require_visibility=True, surface_normal=normal,
        )
        self.assertIsNotNone(p0)

        # Default (strict_view_angle_rad=0.0) still returns a pose even with avoid_points=[p0]
        p_soft = approach_goal(
            g_alc, res, origin, robot, target, standoff=1.1,
            require_visibility=True, surface_normal=normal,
            avoid_points=[p0],
        )
        self.assertIsNotNone(p_soft)

        # Strict >= 30 deg angle filter MUST return None in the narrow single-side alcove!
        p_strict_none = approach_goal(
            g_alc, res, origin, robot, target, standoff=1.1,
            require_visibility=True, surface_normal=normal,
            avoid_points=[p0],
            strict_view_angle_rad=math.radians(30.0),
            view_angle_points=[p0],
        )
        self.assertIsNone(p_strict_none, "Narrow alcove with no >=30 deg pose must return None")

        # (B) Open room: wall at x=7.0, plenty of free space at +/-35..50 deg around target!
        g_open, res, origin, paint_o = _make_grid(10.0, 10.0)
        paint_o(7.0, 4.7, 7.4, 5.3, 100)
        p_open0 = approach_goal(
            g_open, res, origin, robot, target, standoff=1.1,
            require_visibility=True, surface_normal=normal,
        )
        self.assertIsNotNone(p_open0)
        p_open1 = approach_goal(
            g_open, res, origin, robot, target, standoff=1.1,
            require_visibility=True, surface_normal=normal,
            avoid_points=[p_open0],
            strict_view_angle_rad=math.radians(30.0),
            view_angle_points=[p_open0],
        )
        self.assertIsNotNone(p_open1, "Open room must find a >=30 deg alternative viewpoint")
        ang = _view_angle_deg(p_open0, p_open1, target)
        self.assertGreaterEqual(ang, 29.9, f"Expected >=30 deg separation, got {ang:.1f} deg")


@unittest.skipUnless(HAS_ROS, "ROS2 runtime required")
class TestV11a12RealStackTwinsROS(unittest.TestCase):
    def _make_stub_autopilot(self, *, retry_cap=False, cycle=True, close_gate=True):
        n = object.__new__(Autopilot)
        clock = [100.0]
        n.__dict__.update(
            started=0.0, limit=600.0, finished=False, requested=True,
            map_msg=object(), map_version=1,
            last_clock=-1.0, clock_wall=time.monotonic(),
            camera_k=None, visibility=SimpleNamespace(goals=lambda *a: []),
            approach_standoff_max_m=1.3, confirm_max_range_m=1.9, approach_confirm_margin_m=0.14,
            goal=None, pending=False, cancel_requested=False,
            action_kind='approach', action_start=0.0, action_timeout=45.0,
            last_status=1000.0, observe_until=0.0,
            need_scan=False, force_scan=False,
            marker_reacquire=False, adaptive=True,
            tracks={}, attempts={}, target_count=3,
            visited=[], observed=[], pending_structures=deque(), local_views=deque(),
            inspected_structures=[],
            approach_cache={}, _approach_cache_version=-1, _target_framing_min={},
            approach_bearing_cycle=cycle,
            approach_confirm_range_cap=False,
            approach_retry_cap_enabled=retry_cap,
            approach_retry_min_angle_deg=30.0,
            approach_goal_clearance=0.0,
            frontier_goal_clearance=0.0,
            goal_clearance_quantization_pad=False,
            confirm_close_gate=close_gate,
            confirm_close_min_obs=4,
            confirm_close_range_m=1.65,
            confirm_close_fallback_s=30.0,
            r1_hypothesis_jump_m=0.50,
            final_close_refine_s=0.0,
            close_range_fusion_m=0.0,
            cancel_approach_on_confirm=False,
            targeting=None, _inspection_id=None,
            _approach_hypothesis=None, _approach_goal_xy=None,
            _structure_action=None,
        )
        n.now = lambda: clock[0]
        n.robot = lambda: np.array([3.0, 5.0])
        n.tf_point = lambda pt, *a, **kw: np.asarray(pt, dtype=float)
        n.measured = lambda label, fn: fn()
        n.events_log = []
        n.event = lambda name, **kw: n.events_log.append((name, kw))
        n.report = Mock()
        n.cancel = Mock()
        n.finish = Mock()
        n.nav_calls = []

        def _fake_nav(xy, yaw, kind, **kw):
            n.nav_calls.append((np.asarray(xy, float).copy(), float(yaw), str(kind)))
            if kind == 'approach':
                ap_mid = n.targeting if n.targeting is not None else n._inspection_id
                ap_tr = n.tracks.get(ap_mid) if ap_mid is not None else None
                if ap_tr is not None:
                    n._sync_r1_hypothesis(ap_tr)
                    anc = n._hypothesis_position(ap_tr)
                    n._approach_hypothesis = (ap_mid, int(ap_tr.get('hypothesis_gen', 0)), anc)
                    n._approach_goal_xy = (
                        ap_mid, int(ap_tr.get('approach_hyp_gen', 0)), np.asarray(xy, float)[:2].copy()
                    )
            n.action_kind = kind
            n.goal = object()

        n.navigate = _fake_nav
        return n, clock

    @staticmethod
    def _make_track(target_xyz=(7.0, 5.0, 0.25), normal=(-1.0, 0.0, 0.0), stamp=95.0, quality=False):
        tr = dict(
            points=deque([np.array(target_xyz, float)], maxlen=60),
            stamps=deque([float(stamp)], maxlen=60),
            quality_points=deque([np.array(target_xyz, float)] * (5 if quality else 0), maxlen=60),
            quality_stamps=deque([float(stamp)] * (5 if quality else 0), maxlen=60),
            quality_ranges=deque([3.5] * (5 if quality else 0), maxlen=60),
            point_ranges=deque([3.5], maxlen=60),
            point_reproj=deque([0.5], maxlen=60),
            quality_reproj=deque([0.5] * (5 if quality else 0), maxlen=60),
            normals=deque([np.array(normal, float)], maxlen=30),
            sizes=deque([0.12], maxlen=30),
            confirmed=False, closest=3.5, quality_closest=(3.5 if quality else float('inf')),
            attempt_count=0,
        )
        return tr

    def test_fix1_approach_retry_cap_closes_status4_bypass_and_retires_in_alcove(self):
        """Fix (i): In a single-side alcove where status==4 approaches log fresh frames without
        confirming, flag OFF bypasses max_attempts=5 forever, while flag ON:
          - marks close_approach_failed on capped status==4,
          - refuses same-side retries past max_attempts=5,
          - stays retired on same-viewpoint fresh frames,
          - un-retires on genuinely new >=30 deg / closer / quality / hypothesis-jump evidence."""
        g_alc, res, origin, paint = _make_grid(10.0, 10.0)
        paint(7.0, 4.4, 7.4, 5.6, 100)
        paint(4.5, 5.45, 7.4, 6.2, 100)
        paint(4.5, 3.8, 7.4, 4.55, 100)

        # (1) Flag OFF reproduces the exact retry-cap bypass past max_attempts = 5!
        n_off, clk_off = self._make_stub_autopilot(retry_cap=False, cycle=True, close_gate=True)
        n_off.grid_info = lambda: (g_alc, res, origin)
        tr_off = self._make_track(stamp=95.0, quality=True)
        n_off.tracks[89] = tr_off
        for i in range(7):
            clk_off[0] = 100.0 + i * 30.0
            tr_off['stamps'].append(clk_off[0] - 1.0)  # fresh frame every cycle!
            with patch('autopilot_package.autopilot.frontier_goals', return_value=[]), \
                 patch('autopilot_package.autopilot.coverage_goals', return_value=[]):
                n_off.tick()
            # Simulate reachable status == 4 approach finishing without confirming
            n_off.result(SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
            n_off.need_scan = False
            n_off.observe_until = 0.0
        self.assertEqual(tr_off['attempt_count'], 7, "Legacy OFF bypasses max_attempts=5 forever")
        self.assertFalse(bool(tr_off.get('close_approach_failed', False)), "Legacy status==4 never marked failed")

        # (2) Flag ON caps at 5 in the narrow alcove, calls _mark_close_approach_failed on capped status==4,
        #     retires when no >=30 deg viewpoint exists, and ignores same-viewpoint fresh frames!
        n_on, clk_on = self._make_stub_autopilot(retry_cap=True, cycle=True, close_gate=True)
        n_on.grid_info = lambda: (g_alc, res, origin)
        tr_on = self._make_track(stamp=95.0, quality=False)
        n_on.tracks[89] = tr_on
        # Run 5 normal attempts (all reachable status == 4 logging fresh unconfirmed frames at same pose)
        for i in range(5):
            clk_on[0] = 100.0 + i * 30.0
            tr_on['stamps'].append(clk_on[0] - 1.0)
            tr_on['last_obs_robot_xy'] = np.array([5.9, 5.0])  # same 0-deg alcove direction
            with patch('autopilot_package.autopilot.frontier_goals', return_value=[]), \
                 patch('autopilot_package.autopilot.coverage_goals', return_value=[]):
                n_on.tick()
            self.assertEqual(tr_on['attempt_count'], i + 1)
            n_on.result(SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
            n_on.need_scan = False
            n_on.observe_until = 0.0
        # Capped status==4 (attempt 5) MUST mark close_approach_failed!
        self.assertTrue(bool(tr_on.get('close_approach_failed', False)),
                        "Capped status==4 approach must call _mark_close_approach_failed()")

        # Attempts 6, 7, 8 with fresh same-viewpoint frames: MUST RETIRE & dispatch 0 more approaches!
        for i in range(5, 8):
            clk_on[0] = 100.0 + i * 30.0
            tr_on['stamps'].append(clk_on[0] - 1.0)
            tr_on['last_obs_robot_xy'] = np.array([5.85, 5.02])  # < 30 deg from prior alcove views!
            with patch('autopilot_package.autopilot.frontier_goals', return_value=[]), \
                 patch('autopilot_package.autopilot.coverage_goals', return_value=[]):
                n_on.tick()
            n_on.need_scan = False
            n_on.observe_until = 0.0
        self.assertEqual(tr_on['attempt_count'], 5, "Single-side alcove must retire at 5 approaches!")
        self.assertEqual(tr_on.get('approach_retired_gen'), tr_on.get('approach_hyp_gen', 0))
        self.assertTrue(any(ev == 'approach_retired' for ev, _ in n_on.events_log))

        # Now open the room walls (simulating new map exploration exposing a >=30 deg side corridor)
        # AND deliver genuinely new evidence from a >=30 deg robot pose -> MUST un-retire & pick >=30 deg!
        g_open, _, _, paint_o = _make_grid(10.0, 10.0)
        paint_o(7.0, 4.7, 7.4, 5.3, 100)
        n_on.grid_info = lambda: (g_open, res, origin)
        n_on.map_version += 1
        clk_on[0] = 400.0
        tr_on['stamps'].append(399.0)
        tr_on['last_obs_robot_xy'] = np.array([5.8, 6.2])  # ~45 deg north of 0-deg alcove!
        prev_views_before = [p.copy() for p in tr_on['hyp_approach_views']]
        with patch('autopilot_package.autopilot.frontier_goals', return_value=[]), \
             patch('autopilot_package.autopilot.coverage_goals', return_value=[]):
            n_on.tick()
        self.assertEqual(tr_on['attempt_count'], 6, "Genuinely new >=30 deg evidence must un-retire!")
        new_goal_xy = n_on.nav_calls[-1][0]
        for pv in prev_views_before:
            self.assertGreaterEqual(
                _view_angle_deg(pv, new_goal_xy, (7.0, 5.0)), 29.9,
                "Post-cap approach MUST be >=30 deg from every prior approach pose!",
            )

        # Complete attempt 6 and push past hard_cap = 7 -> MUST hard-retire and NEVER exceed 7!
        n_on.result(SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
        n_on.need_scan = False
        n_on.observe_until = 0.0
        for step in range(4):
            clk_on[0] = 430.0 + step * 30.0
            tr_on['stamps'].append(clk_on[0] - 1.0)
            tr_on['last_obs_robot_xy'] = np.array([5.8, 3.8])  # south side
            with patch('autopilot_package.autopilot.frontier_goals', return_value=[]), \
                 patch('autopilot_package.autopilot.coverage_goals', return_value=[]):
                n_on.tick()
            if n_on.goal is not None:
                n_on.result(SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
            n_on.need_scan = False
            n_on.observe_until = 0.0
        self.assertLessEqual(tr_on['attempt_count'], 7, "Total approaches per hypothesis must respect hard cap")

        # Hypothesis jump (>0.50 m) / reseed MUST reset per-hypothesis cap so the new hypothesis can approach!
        tr_on['points'].clear()
        tr_on['points'].append(np.array([7.0, 3.0, 0.25]))  # 2.0 m jump -> new hypothesis!
        n_on._sync_r1_hypothesis(tr_on)
        self.assertEqual(Autopilot._hyp_approach_attempts(tr_on), 0)
        self.assertIsNone(tr_on.get('approach_retired_gen'))

    def test_fix1_r1_close_gate_falls_back_after_capped_status4(self):
        """With confirm_close_gate=True, a marker with parent_confirm_ready_at that reaches max_attempts
        via status==4 (never getting close enough) sets close_approach_failed and falls back cleanly."""
        g_alc, res, origin, paint = _make_grid(10.0, 10.0)
        paint(7.0, 4.4, 7.4, 5.6, 100)
        paint(4.5, 5.45, 7.4, 6.2, 100)
        paint(4.5, 3.8, 7.4, 4.55, 100)
        n, clk = self._make_stub_autopilot(retry_cap=True, cycle=True, close_gate=True)
        n.grid_info = lambda: (g_alc, res, origin)
        tr = self._make_track(stamp=95.0, quality=True)
        tr['attempt_count'] = 5
        tr['parent_confirm_ready_at'] = 95.0
        tr['parent_confirm_obs'] = 5
        tr['parent_confirm_gen'] = 0
        tr['r1_hypothesis_anchor'] = np.array([7.0, 5.0, 0.25])
        n.tracks[42] = tr
        n._approach_hypothesis = (42, 0, np.array([7.0, 5.0, 0.25]))
        n._approach_goal_xy = (42, 0, np.array([5.9, 5.0]))
        n.action_kind = 'approach'
        n.result(SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
        self.assertTrue(bool(tr.get('close_approach_failed', False)))

    def test_fix2_pinched_start_immediate_breadcrumb_retrace_and_guardrails(self):
        """Fix (ii): When next_pose returns None from a pinched start (EDT < 0.27 m) with
        instant_aborts==0 and trail>=0.3 m:
          - Flag OFF waits until idle_escape n==2 (~60 s).
          - Flag ON triggers breadcrumb retrace IMMEDIATELY on Tick 1 (0 s lag) AND at _watch_idle n==1.
          - Non-pinched starts (EDT >= 0.27 m), short trails (<0.3 m), active goals, and cooldown
            do NOT false-trigger."""
        # Build a grid where robot at (5.0, 5.0) is 0.20 m from an occupied cell (EDT = 0.20 < 0.27 m)
        g_pinch, res, origin, paint_p = _make_grid(10.0, 10.0)
        paint_p(5.20, 4.5, 5.45, 5.5, 100)  # obstacle 0.20 m east of (5.0, 5.0)!
        # Verify exact match between _start_obstacle_edt_m and full scipy distance_transform_edt
        edt_full = ndimage.distance_transform_edt(g_pinch < 65) * res
        rr, cc = world_to_cell((5.0, 5.0), res, origin)
        fast_edt = da.DemoAutopilot._start_obstacle_edt_m(g_pinch, res, origin, (5.0, 5.0))
        self.assertAlmostEqual(fast_edt, float(edt_full[rr, cc]), places=5)
        self.assertLess(fast_edt, 0.27)

        # Open grid (EDT >> 0.27 m at (5.0, 5.0))
        g_open, _, _, _ = _make_grid(10.0, 10.0)
        open_edt = da.DemoAutopilot._start_obstacle_edt_m(g_open, res, origin, (5.0, 5.0))
        self.assertGreater(open_edt, 0.27)

        def _make_demo_stub(*, pinched_flag, grid_to_use, trail_len=4.0, has_goal=False):
            n = object.__new__(da.DemoAutopilot)
            clock = [250.0]
            pose = (5.0, 5.0, 0.0)
            n.__dict__.update(
                started=0.0, limit=600.0, finished=False, hang_after=0, robot_offline_since=None,
                goal=(object() if has_goal else None), pending=False, rec=None, cancel_requested=False,
                idle_sec=30.0, idle_max=4, idle_escapes=0, last_nav=250.0,
                _last_pinched_retrace_t=-1e9, _nflb_last_empty_pinch=False, _nflb_last_empty_edt_m=None,
                pinched_start_retrace_enabled=pinched_flag, pinched_start_edt_m=0.27,
                _idle_pairs=deque(maxlen=3), _idle_zero_scan_at=None, _idle_plan_empty=False,
                odom_v=0.0, odom_w=0.0, odom_wall=time.monotonic(), _guard_at=time.monotonic(),
                retrace_enabled=True, recoveries=0, max_recoveries=4, instant_aborts=0,
                step_timer=None, observe_until=0.0, furniture_dwell=None, perimeter_dwell=None,
                perimeter_guard_hold=False, _glance=None, perimeter=None, sweep_queue=[],
                local_views=deque(), pending_structures=deque(), batch=None, weak_holder=None,
                transit=None, tiers=None, abeam_glance=False, mac_view_goal=None,
                tracks={}, target_count=3, last_clock=-1.0, last_status=1000.0,
                marker_reacquire=False, visited=[], observed=[], adaptive=True,
                need_scan=False, force_scan=False, arrival_budget=3.0, scan_dwell=1.0,
                face_coverage=False, goal_prefilter='none', raised=None, map_version=1,
                nflb_enabled=True,
            )
            n.now = lambda: clock[0]
            n._pose = lambda: pose
            n.robot = lambda: np.asarray(pose[:2])
            n.grid_info = lambda: (grid_to_use, res, origin)
            n.measured = lambda label, fn: fn()
            n._robot_offline = n._nav_unavailable = lambda: False
            n._watch_dead_end = lambda: False
            n._check_goal_request = n._start_perimeter = n._release_confirmed_inspection = lambda: None
            n._update_speed_limit = lambda now: None
            n._sync_visit_confirmed = lambda: None
            n._check_nflb_goal_raised_preempt = n._check_frontier_cleared_preempt = lambda: False
            n._maybe_finish_gv_scan = lambda: None
            n.trail = SimpleNamespace(length=lambda: float(trail_len))
            n.blocked = SimpleNamespace(filter=lambda out: out, zones=[])
            n._publish_blocked = Mock()
            n.events_log = []
            n.event = lambda name, **kw: n.events_log.append((name, kw))
            n._start_recovery = Mock()
            return n, clock, pose

        # Simulate super().tick() returning empty plan (next_pose -> None, no Nav2 goal sent, instant_aborts == 0)
        def _empty_super_tick(node):
            node._nflb_last_empty_pinch = (
                bool(getattr(node, 'pinched_start_retrace_enabled', False))
                and (da.DemoAutopilot._pinched_start_edt_m(node, node._pose()) or 9.0) < 0.27
            )
            node._nflb_last_empty_edt_m = da.DemoAutopilot._pinched_start_edt_m(node, node._pose())
            node._idle_plan_empty = True

        # (A) Flag OFF on pinched start: NO immediate retrace (waits 60 s for idle_escape n==2!)
        n_off, clk_off, pose = _make_demo_stub(pinched_flag=False, grid_to_use=g_pinch)
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_off)):
            n_off.tick()
        n_off._start_recovery.assert_not_called()
        # At n==1 (30 s): relax_zones only, still no retrace
        n_off._watch_idle(pose, 280.0)
        self.assertEqual(n_off.idle_escapes, 1)
        n_off._start_recovery.assert_not_called()
        # Only at n==2 (60 s) does legacy retrace fire
        n_off._watch_idle(pose, 310.0)
        n_off._start_recovery.assert_called_once_with("idle", pose, 310.0)

        # (B) Flag ON on pinched start (EDT=0.20 < 0.27 m, instant_aborts==0, 0 s elapsed):
        #     Triggers breadcrumb retrace IMMEDIATELY on Tick 1!
        n_on, clk_on, pose = _make_demo_stub(pinched_flag=True, grid_to_use=g_pinch)
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_on)):
            n_on.tick()
        n_on._start_recovery.assert_called_once_with("idle", pose, 250.0)
        self.assertEqual(n_on.idle_escapes, 1)
        self.assertTrue(any(
            ev == "idle_escape" and kw.get("step") == "retrace" and kw.get("trigger") == "pinched_start"
            for ev, kw in n_on.events_log
        ))

        # (C) Cooldown guard: a second tick 1 s later does NOT spam recovery!
        clk_on[0] = 251.0
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_on)):
            n_on.tick()
        self.assertEqual(n_on._start_recovery.call_count, 1)

        # (D) Direct _watch_idle at n==1 while pinched triggers retrace immediately instead of relax_zones!
        n_wi, _, pose = _make_demo_stub(pinched_flag=True, grid_to_use=g_pinch)
        n_wi._watch_idle(pose, 280.0)
        self.assertEqual(n_wi.idle_escapes, 1)
        n_wi._start_recovery.assert_called_once_with("idle", pose, 280.0)

        # (E) Non-pinched start (EDT >= 0.27 m): Flag ON does NOT trigger immediate retrace!
        n_open, _, pose = _make_demo_stub(pinched_flag=True, grid_to_use=g_open)
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_open)):
            n_open.tick()
        n_open._start_recovery.assert_not_called()
        # And at _watch_idle n==1 on open spot: runs relax_zones (NOT retrace!)
        n_open._watch_idle(pose, 280.0)
        self.assertEqual(n_open.idle_escapes, 1)
        n_open._start_recovery.assert_not_called()

        # (F) Short trail (< 0.3 m, e.g. spawn) or active Nav2 goal: does NOT trigger!
        n_short, _, _ = _make_demo_stub(pinched_flag=True, grid_to_use=g_pinch, trail_len=0.10)
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_short)):
            n_short.tick()
        n_short._start_recovery.assert_not_called()

        n_busy, _, _ = _make_demo_stub(pinched_flag=True, grid_to_use=g_pinch, has_goal=True)
        with patch.object(Autopilot, 'tick', side_effect=lambda: _empty_super_tick(n_busy)):
            n_busy.tick()
        n_busy._start_recovery.assert_not_called()

    def test_ros2_node_v11a12_defaults_overrides_validation_and_telemetry(self):
        """Live ROS 2 DemoAutopilot loads BOTH v11a.12 flags default OFF, arm overrides ON,
        logs to run_args.json, and validates parameter bounds."""
        def _boot(params_dict):
            if rclpy.ok():
                rclpy.shutdown()
            td = tempfile.TemporaryDirectory()
            p = dict(output_dir=td.name, autostart=False)
            p.update(params_dict)
            ap_yaml = Path(td.name) / "v11a12_params.yaml"
            ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
            rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
            return td, da.DemoAutopilot()

        # 1) Defaults OFF in code
        td1 = n1 = None
        try:
            td1, n1 = _boot({})
            self.assertFalse(n1.approach_retry_cap_enabled)
            self.assertAlmostEqual(n1.approach_retry_min_angle_deg, 30.0, places=3)
            self.assertFalse(n1.pinched_start_retrace_enabled)
            self.assertAlmostEqual(n1.pinched_start_edt_m, 0.27, places=3)
        finally:
            if n1 is not None:
                n1.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td1 is not None:
                td1.cleanup()

        # 2) Arm overrides ON + logged in run_args.json
        arm_ov = json.loads(ARMS_JSON.read_text(encoding="utf-8"))[0]["overrides"]
        td2 = n2 = None
        try:
            td2, n2 = _boot({
                "structure_pair_retire": True,
                "approach_retry_cap_enabled": arm_ov["approach_retry_cap_enabled"],
                "pinched_start_retrace_enabled": arm_ov["pinched_start_retrace_enabled"],
            })
            self.assertTrue(n2.approach_retry_cap_enabled)
            self.assertTrue(n2.pinched_start_retrace_enabled)
            args_path = Path(td2.name) / "run_args.json"
            self.assertTrue(args_path.is_file())
            logged = json.loads(args_path.read_text(encoding="utf-8"))
            self.assertTrue(logged["approach_retry_cap_enabled"])
            self.assertAlmostEqual(float(logged["approach_retry_min_angle_deg"]), 30.0, places=3)
            self.assertTrue(logged["pinched_start_retrace_enabled"])
            self.assertAlmostEqual(float(logged["pinched_start_edt_m"]), 0.27, places=3)
        finally:
            if n2 is not None:
                n2.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td2 is not None:
                td2.cleanup()

        # 3) Parameter validation rejects invalid values
        for bad_params in (
            {"approach_retry_min_angle_deg": -5.0},
            {"approach_retry_min_angle_deg": 180.0},
            {"pinched_start_edt_m": 0.0},
            {"pinched_start_edt_m": -0.1},
        ):
            with tempfile.TemporaryDirectory() as td_bad:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                    p = dict(output_dir=td_bad, autostart=False, **bad_params)
                    ap_yaml = Path(td_bad) / "bad.yaml"
                    ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
                    rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
                    with self.assertRaises(ValueError):
                        bad_n = da.DemoAutopilot()
                        bad_n.destroy_node()
                finally:
                    if rclpy.ok():
                        rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
