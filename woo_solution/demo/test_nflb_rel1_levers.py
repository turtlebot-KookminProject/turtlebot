"""hc/oracle-diag-hard3 2nd-round levers (each default OFF, OFF == 4452097).

L2 `near_stop_merge_enabled` (demo `nflb_near_stop_merge_enabled`):
  * At an NFLB arrival, the next undone stop <= 1.0 m away (not a verify stop) is merged into this arrival scan
    only if <= 2 headings from HERE make every unseen target patch seen under the observe_camera model; the
    headings are appended, the stop is never popped (skipped only when observe really marks it done). The
    expected-seen mask starts from ALL queued arrival headings: nothing is added when they already complete the
    next stop, and every added heading is needed.

L1 `replan_continuity_enabled` (demo `nflb_replan_continuity_enabled`):
  * pose_failed / pose_unreachable / new_map_growth_90s keep the remaining tour ORDER (insert-only: survivors keep
    their relative order and PREFIX / TAIL flags): only failed, invalid or unreachable stops are dropped. EVERY
    still-unseen ORIGINAL patch of a dropped stop (exact cells + face bin, never a rounded key) is a target of a
    stop of the repaired tour (survivor target, new cheapest-inserted stop, or the nearest existing stop that
    observes it) whose ACTUAL arrival scan (planned yaw + arrival_scan_headings) makes it seen cell by cell under
    the observe_camera model (quad_readable_mask + height LOS); the new growth patches are cheapest-inserted.
    No full re-solve (replan_count unchanged, repair_count + 1).
  * Full re-solve fallback (state restored first, so the fallback is exactly the OFF path): PREFIX over the
    budget, head in TAIL while budget-aware, > REPLAN_CONTINUITY_MAX_DROPS drops (the failed head popped by
    mark_pose_failed counts), nothing left, a required patch without heading set cover, one dropped patch no stop
    really observes, or a pending queue saved by an earlier L1 revision.
  * L1PatchRegression: Astra's 12 generated maps x 8 injected failures (afe6339 l1_multiroom): ON never leaves a
    patch unseen that OFF sees, and every required patch has a stop.
  * The trial only uses the planner's clearance + the caller's pure candidate_ok_fn (never the live goal /
    post-select filters): a cancelled repair leaves the same events / filter state as OFF.
  * Live inputs only: grid, robot pose, goal filter, seen bins, mission clock. No world / seed / GT.

L3 `turn_aware_leg_cost_enabled` (demo `nflb_turn_aware_leg_cost_enabled`, `nflb_turn_cost_s_per_rad` = 1.6 s/rad):
  * plan_tour's min-latency order objective adds K * (depart turn + arrive turn) per leg (turn_leg_extras: stop
    yaws, straight-line bearings, robot / kept-head / previous-stop yaw at the anchor). Asymmetric cost, scored
    exactly (reversed 2-opt segments re-walked); budget feasibility and estimates stay distance-only.
  * Honours the Item C work budget (lod) as well as the wall deadline; OFF call kwargs are unchanged.
"""
import copy
import math
import pickle
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for _p in (DEMO_DIR, WS_SRC_DIR / "osp_tb4"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nflb_sweep as ns  # noqa: E402
from nflb_sweep import NflbSweepPlanner  # noqa: E402
from test_v11a13_f1r import ORIGIN, RES, ROBOT, _call, _planner, _pose, _room, _walled_room  # noqa: E402


def _xy(p):
    return (round(p.xy[0], 3), round(p.xy[1], 3))


def _reject_near(*pts, r=0.3):
    def f(xy):
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        ok = np.ones(len(xy), dtype=bool)
        for x, y in pts:
            ok &= np.hypot(xy[:, 0] - x, xy[:, 1] - y) > r
        return ok
    return f


def _tour4():
    return [_pose(2.0, 3.0), _pose(4.0, 3.0), _pose(6.0, 3.0), _pose(8.0, 3.0)]


def _chain(xs=(2.0, 4.0, 6.0, 8.0)):
    """Stops at y = 2; stop i also targets the patches of every earlier stop, so a dropped stop's (synthetic, not
    in the live map universe) patches stay assigned to a later survivor."""
    base = [_pose(x, 3.0) for x in xs]
    out, acc = [], ()
    for q in base:
        acc = acc + tuple(q.target_patches)
        out.append(replace(q, target_patches=acc, patch_count=len(acc)))
    return out


def _pure(gf):
    return lambda pose: bool(np.asarray(gf(np.array([[pose.xy[0], pose.xy[1]]])), dtype=bool)[0])


class L1Defaults(unittest.TestCase):
    def test_default_off_and_constants(self):
        p = NflbSweepPlanner()
        self.assertFalse(p.replan_continuity_enabled)
        self.assertEqual((p.repair_count, p.last_repair, p._repair_dropped), (0, None, []))
        self.assertIsNone(p.last_repair_fallback)
        self.assertEqual(ns.REPLAN_CONTINUITY_REASONS, ("pose_failed", "pose_unreachable", "new_map_growth_90s"))
        self.assertEqual(ns.REPLAN_CONTINUITY_MAX_DROPS, 3)

    def test_off_mark_pose_failed_keeps_no_repair_state(self):
        p = _planner()
        p.tour = _tour4()
        p.mark_pose_failed((2.0, 2.0))
        self.assertEqual(p._repair_dropped, [])
        self.assertTrue(p._force_replan)


def _all_observed(self, stop, next_xy, patches, *_a, **_k):
    return [True] * len(patches)


def _stub_checks():
    """Both L1 observation checks stubbed to "observed" (per-stop cells and the in-order tour run)."""
    return mock.patch.multiple(NflbSweepPlanner, _l1_arrival_completes=_all_observed,
                               _l1_tour_sees=lambda self, patches, *_a, **_k: True)


class L1Repair(unittest.TestCase):
    """Structural contract (order, drops, cap, budget, filter isolation). The synthetic patches have no boundary
    cells, so the observation checks (per-stop cells, in-order tour run) are stubbed to "observed" (`check=True`
    runs the real checks, which then reject them); the real checks are covered by L1RealTour / L1PatchRegression /
    L1ObserveBatch."""

    def _run(self, flag, *, rem_s=500.0, gf=None, failed=None, tour=None, pure=True, post=None, check=False):
        p = _planner(replan_continuity_enabled=flag, heading_set_cover_enabled=True)
        p.tour = list(tour if tour is not None else _chain())
        if failed is not None:
            p.mark_pose_failed(failed)
        g = _room()
        kw = dict(goal_filter_fn=gf, post_select_filter_fn=post)
        if gf is not None and pure:
            kw["candidate_ok_fn"] = _pure(gf)
        if check:
            pose = _call(p, g, rem_s, **kw)
        else:
            with _stub_checks():
                pose = _call(p, g, rem_s, **kw)
        return p, pose

    def test_pose_unreachable_keeps_order(self):
        gf = _reject_near((2.0, 2.0))
        off, _ = self._run(False, gf=gf)
        self.assertEqual((off.replan_count, off.repair_count), (1, 0))
        on, pose = self._run(True, gf=gf)
        self.assertEqual((on.replan_count, on.repair_count), (0, 1))
        self.assertEqual([_xy(q) for q in on.tour], [(4.0, 2.0), (6.0, 2.0), (8.0, 2.0)])
        self.assertEqual(_xy(pose), (4.0, 2.0))
        self.assertEqual(on.last_repair["reason"], "pose_unreachable")
        self.assertEqual(on.last_repair["dropped_stops"], 1)
        self.assertEqual(on.last_replan_reason, "repair_pose_unreachable")
        self.assertLessEqual(on.last_head_cost_s, on.last_tour_est_s + 1e-9)
        self.assertLessEqual(on.last_tour_est_s, 500.0 - 10.0 + 1e-6)

    def test_pose_failed_drops_only_the_failed_head(self):
        off, _ = self._run(False, failed=(2.0, 2.0))
        self.assertEqual((off.replan_count, off.repair_count), (1, 0))
        on, pose = self._run(True, failed=(2.0, 2.0))
        self.assertEqual((on.replan_count, on.repair_count), (0, 1))
        self.assertEqual([_xy(q) for q in on.tour], [(4.0, 2.0), (6.0, 2.0), (8.0, 2.0)])
        self.assertEqual(_xy(pose), (4.0, 2.0))
        self.assertEqual((on.last_repair["reason"], on.last_repair["dropped_stops"]), ("pose_failed", 1))
        self.assertFalse(on._force_replan)
        self.assertEqual(on._repair_dropped, [])
        self.assertIsNone(on.last_repair_fallback)

    def test_invalid_stops_deeper_in_the_tour_are_dropped_too(self):
        on, pose = self._run(True, gf=_reject_near((2.0, 2.0), (6.0, 2.0)))
        self.assertEqual([_xy(q) for q in on.tour], [(4.0, 2.0), (8.0, 2.0)])
        self.assertEqual(on.last_repair["dropped_stops"], 2)
        self.assertEqual(_xy(pose), (4.0, 2.0))

    def test_budget_overrun_falls_back_to_full_resolve(self):
        # PREFIX (4, 6, 8) from (1, 2): 3 x 10 s + 3.5 s/m x 7 m = 54.5 s > 50 - 10 s.
        on, _ = self._run(True, rem_s=50.0, gf=_reject_near((2.0, 2.0)))
        self.assertEqual((on.replan_count, on.repair_count), (1, 0))
        self.assertEqual(on.last_replan_reason, "pose_unreachable")

    def test_too_many_drops_or_nothing_left_falls_back(self):
        four = _reject_near((2.0, 2.0), (4.0, 2.0), (6.0, 2.0), (8.0, 2.0))
        on, _ = self._run(True, gf=four)
        self.assertEqual((on.replan_count, on.repair_count, on.last_repair_fallback), (1, 0, "too_many_drops"))
        three = _reject_near((4.0, 2.0), (6.0, 2.0), (8.0, 2.0))
        on2, _ = self._run(True, failed=(2.0, 2.0), gf=three)               # failed head + 3 invalid: empty
        self.assertEqual((on2.replan_count, on2.repair_count), (1, 0))

    def test_failed_head_counts_toward_the_cap(self):
        """Astra (1d8bf54, nflb_sweep.py:5411): 5 stops, failed head + 3 invalid = 4 drops => full re-solve
        (before: repaired with dropped_stops=4). Failed head + 2 invalid = 3 drops is still repaired."""
        five = (2.0, 4.0, 6.0, 8.0, 10.0)
        on, _ = self._run(True, failed=(2.0, 2.0), gf=_reject_near((4.0, 2.0), (6.0, 2.0), (8.0, 2.0)),
                          tour=_chain(five))
        self.assertEqual((on.replan_count, on.repair_count, on.last_repair_fallback), (1, 0, "too_many_drops"))
        off, _ = self._run(False, failed=(2.0, 2.0), gf=_reject_near((4.0, 2.0), (6.0, 2.0), (8.0, 2.0)),
                           tour=_chain(five))
        self.assertEqual([_xy(q) for q in on.tour], [_xy(q) for q in off.tour])
        ok, pose = self._run(True, failed=(2.0, 2.0), gf=_reject_near((4.0, 2.0), (6.0, 2.0)), tour=_chain(five))
        self.assertEqual((ok.replan_count, ok.repair_count), (0, 1))
        self.assertEqual(ok.last_repair["dropped_stops"], 3)
        self.assertEqual([_xy(q) for q in ok.tour], [(8.0, 2.0), (10.0, 2.0)])
        self.assertEqual(_xy(pose), (8.0, 2.0))
        two_failed = _planner(replan_continuity_enabled=True)                # two heads failed before next_pose
        two_failed.tour = _chain(five)
        two_failed.mark_pose_failed((2.0, 2.0))
        two_failed.mark_pose_failed((4.0, 2.0))
        self.assertEqual([_xy(q) for q in two_failed._repair_dropped], [(2.0, 2.0), (4.0, 2.0)])
        _call(two_failed, _room(), 500.0, goal_filter_fn=_reject_near((6.0, 2.0), (8.0, 2.0)),
              candidate_ok_fn=_pure(_reject_near((6.0, 2.0), (8.0, 2.0))))
        self.assertEqual((two_failed.replan_count, two_failed.last_repair_fallback), (1, "too_many_drops"))

    def test_unobservable_dropped_patch_falls_back(self):
        """Astra (afe6339, nflb_sweep.py:5584): a dropped stop's unseen patch whose cells no stop's actual arrival
        scan marks seen (here: synthetic cells that are no boundary face) => full re-solve == OFF, whether a
        survivor already targets it (chain) or not."""
        gf = _reject_near((2.0, 2.0))
        for tour in (_tour4(), _chain()):
            on, p_on = self._run(True, gf=gf, tour=tour, check=True)
            self.assertEqual((on.replan_count, on.repair_count), (1, 0))
            self.assertIn(on.last_repair_fallback, ("dropped_patch_unobserved", "dropped_patch_unassigned"))
            off, p_off = self._run(False, gf=gf, tour=tour, check=True)
            self.assertEqual([_xy(q) for q in on.tour], [_xy(q) for q in off.tour])
            self.assertEqual(_xy(p_on), _xy(p_off))

    def test_required_patch_without_heading_set_cover_falls_back(self):
        p = _planner(replan_continuity_enabled=True)
        self.assertFalse(p.heading_set_cover_enabled)
        p.tour = _chain()
        gf = _reject_near((2.0, 2.0))
        _call(p, _room(), 500.0, goal_filter_fn=gf, candidate_ok_fn=_pure(gf))
        self.assertEqual((p.replan_count, p.repair_count, p.last_repair_fallback),
                         (1, 0, "verify_needs_heading_set_cover"))

    def test_live_filters_without_pure_predicate_never_repair(self):
        on, _ = self._run(True, gf=_reject_near((2.0, 2.0)), pure=False)
        self.assertEqual((on.replan_count, on.repair_count, on.last_repair_fallback),
                         (1, 0, "filter_without_candidate_ok_fn"))

    def test_cancelled_trial_calls_no_live_filter(self):
        """Astra (nflb_sweep.py:5407): a cancelled repair leaves exactly the OFF live-filter calls (events)."""
        logs = {}
        for flag in (False, True):
            calls = []

            def post(poses, calls=calls):
                calls.append(tuple(_xy(q) for q in poses))
                return list(poses)

            p, _ = self._run(flag, gf=_reject_near((2.0, 2.0)), tour=_tour4(), post=post, check=True)
            self.assertEqual(p.replan_count, 1)
            logs[flag] = calls
        self.assertEqual(logs[True], logs[False])

    def test_tiers_hop_events_match_off_when_the_repair_is_cancelled(self):
        """Astra's probe: real Tiers.safe_hops as the post-select filter, a raised cell at (3, 2) next to the
        robot's chords. OFF 4 tier1_hop_filter events vs 8 when ON before the fix; now identical, with or without
        the pure Tiers.hop_clear predicate."""
        try:
            from tiered_seen import Tiers
        except Exception:  # pragma: no cover
            self.skipTest("tiered_seen not importable")
        out = {}
        for flag, with_pure in ((False, False), (True, False), (True, True)):
            tier = Tiers.__new__(Tiers)
            tier.tier, tier.all_tiers, tier.clearance, tier._blocked = 1, False, 0.23, False
            tier.max_z, tier._cell_version, tier.starve_s, tier.probe = 0.0, None, 0.0, None
            events = []
            layer = SimpleNamespace(version=8, cell=0.05, world_cells=lambda: np.array([[3.0, 2.0]], float))
            node = SimpleNamespace(raised=layer, event=lambda name, **vals: events.append((name, vals)))
            p = _planner(replan_continuity_enabled=flag, heading_set_cover_enabled=True)
            p.tour = [_pose(x, 3.0) for x in (2.0, 4.0, 6.0, 8.0, 10.0)]
            p.mark_pose_failed((2.0, 2.0))
            kw = dict(post_select_filter_fn=lambda q: tier.safe_hops(node, ROBOT, q, key=lambda s_: s_.xy))
            if with_pure:
                kw["candidate_ok_fn"] = lambda pose: bool(tier.hop_clear(node, ROBOT, pose.xy))
            q = _call(p, _room(), 500.0, **kw)
            out[(flag, with_pure)] = (events, tier._blocked, None if q is None else _xy(q), p.replan_count)
        self.assertTrue(out[(False, False)][0])
        self.assertEqual(out[(True, False)], out[(False, False)])
        self.assertEqual(out[(True, True)], out[(False, False)])

    def test_tail_head_falls_back_when_budget_aware(self):
        tour = [replace(q, is_tail=True) for q in _tour4()]
        on, _ = self._run(True, gf=_reject_near((2.0, 2.0)), tour=tour)
        self.assertEqual((on.replan_count, on.repair_count), (1, 0))

    def test_fallback_is_exactly_the_off_path(self):
        """When the repair gives up, the planner state is restored and the OFF full re-solve runs."""
        for kw in (dict(rem_s=50.0, gf=_reject_near((2.0, 2.0))),
                   dict(gf=_reject_near((2.0, 2.0), (4.0, 2.0), (6.0, 2.0), (8.0, 2.0)))):
            off, p_off = self._run(False, **kw)
            on, p_on = self._run(True, **kw)
            self.assertEqual([_xy(q) for q in off.tour], [_xy(q) for q in on.tour])
            self.assertEqual(None if p_off is None else _xy(p_off), None if p_on is None else _xy(p_on))
            self.assertEqual((off.replan_count, off.insert_count, off.last_replan_reason),
                             (on.replan_count, on.insert_count, on.last_replan_reason))

    def test_unbudgeted_planner_repairs_too(self):
        p = NflbSweepPlanner(replan_continuity_enabled=True, heading_set_cover_enabled=True)
        p.tour = _chain()
        g = _room()
        p.plan_free_cells = int(np.count_nonzero((g >= 0) & (g < 25)))
        p.plan_occ_cells = int(np.count_nonzero(g >= 65))
        gf = _reject_near((2.0, 2.0))
        with _stub_checks():
            pose = p.next_pose(g, RES, ORIGIN, ROBOT, goal_filter_fn=gf, candidate_ok_fn=_pure(gf), map_key="u")
        self.assertEqual((p.replan_count, p.repair_count), (0, 1))
        self.assertEqual(_xy(pose), (4.0, 2.0))


class L1RealTour(unittest.TestCase):
    """A real plan_tour on the walled room (Astra's 30-patch probe, nflb_sweep.py:5457): the failed head's unseen
    patches are ALL reassigned without reordering, and the stops' arrival scans really observe every one."""
    BASE = dict(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, tier2_in_tail_enabled=True,
                latency_order_enabled=True)

    def _planned(self, flag, **extra):
        g = _walled_room()
        p = NflbSweepPlanner(replan_continuity_enabled=flag, **self.BASE, **extra)
        p.plan_tour(g, RES, ORIGIN, (1.0, 1.0), now_s=100.0, remaining_time_s=500.0, map_key="w")
        return p, g

    @staticmethod
    def _visit_all(p, g):
        """Astra's stop model: every stop arrives at its commanded yaw, then runs its arrival scan headings."""
        stops = list(p.tour)
        for i, stop in enumerate(stops):
            for h in [stop.yaw] + p.arrival_scan_headings(
                    stop, stop.xy, stop.yaw, math.radians(28.0), grid=g, resolution=RES, origin=ORIGIN, map_key="w",
                    next_xy=stops[i + 1].xy if i + 1 < len(stops) else None):
                p.observe_camera(ns._camera_xy_for_yaw(stop.xy, h), h, g, RES, ORIGIN, robot_xy=stop.xy, map_key="w",
                                 force=True, w_speed_rad_s=0.0)
            p.mark_pose_completed(stop)

    def test_failed_head_repair_preserves_order_and_reassigns_every_patch(self):
        p, g = self._planned(True, heading_set_cover_enabled=True)
        self.assertGreaterEqual(len(p.tour), 3)
        before = [_xy(q) for q in p.tour]
        orig = list(p.tour)
        head = p.tour[0]
        # dropped = the failed head + stops inside plan_tour's 0.45 m failed-pose exclusion
        gone = [head] + [q for q in orig[1:] if math.hypot(q.xy[0] - head.xy[0], q.xy[1] - head.xy[1]) < 0.45]
        dropped = {p._patch_cells_sig(tp): tp for q in gone for tp in q.target_patches if not p.is_patch_seen(tp)}
        self.assertGreaterEqual(len(dropped), 10)
        p.mark_pose_failed(head.xy)
        pose = p.next_pose(g, RES, ORIGIN, (1.0, 1.0), now_s=130.0, remaining_time_s=470.0, map_key="w")
        self.assertEqual((p.replan_count, p.repair_count), (1, 1), p.last_repair_fallback)
        after = [_xy(q) for q in p.tour]
        self.assertEqual([xy for xy in after if xy in before], [_xy(q) for q in orig if q not in gone])   # order
        self.assertEqual(after[0], before[1])                                  # next stop = old 2nd stop
        self.assertEqual(_xy(pose), before[1])
        for q in p.tour:
            self.assertGreaterEqual(math.hypot(q.xy[0] - head.xy[0], q.xy[1] - head.xy[1]), 0.45 - 1e-9)
        survivors = {(_xy(q), q.is_tail) for q in orig if q not in gone}
        self.assertTrue(survivors <= {(_xy(q), q.is_tail) for q in p.tour})    # PREFIX / TAIL flags kept
        assigned = {p._patch_cells_sig(tp) for q in p.tour for tp in q.target_patches}
        self.assertEqual(set(dropped) - assigned, set())                        # 100 % reassigned, exact cells
        self.assertEqual((p.last_repair["dropped_stops"], p.last_repair["dropped_patches"]), (len(gone), len(dropped)))
        self.assertGreater(p.last_repair["reassigned_patches"], 0)
        self.assertGreater(p.last_repair["verified_stops"], 0)
        self._visit_all(p, g)
        self.assertEqual(sorted(k for k, tp in dropped.items() if not p.is_patch_seen(tp)), [])   # all observed

    def test_legacy_arc_scan_falls_back_instead_of_reassigning(self):
        """Without the exact heading set cover the arrival scan of a stop is not predictable here => full re-solve."""
        runs = {}
        for flag in (False, True):
            p, g = self._planned(flag)
            p.mark_pose_failed(p.tour[0].xy)
            q = p.next_pose(g, RES, ORIGIN, (1.0, 1.0), now_s=130.0, remaining_time_s=470.0, map_key="w")
            runs[flag] = (p, q)
        on, off = runs[True][0], runs[False][0]
        self.assertEqual((on.repair_count, on.last_repair_fallback), (0, "verify_needs_heading_set_cover"))
        self.assertEqual([_xy(q) for q in on.tour], [_xy(q) for q in off.tour])
        self.assertEqual(_xy(runs[True][1]), _xy(runs[False][1]))


class L1GrowthOrder(unittest.TestCase):
    """Astra (1d8bf54, l1_generated_frozen): a growth repair moved an old stop from 3rd to 5th (PREFIX -> TAIL
    demotion while inserting). Insert-only now: every old stop keeps its relative order and PREFIX / TAIL flag."""

    @staticmethod
    def _grids():
        g1 = _room(13.0, 9.0)
        g1[int(4 / RES):int(4.4 / RES), int(2 / RES):int(2.8 / RES)] = 100
        for x in (7.5, 9.0, 10.5, 11.5):
            for y in (2.0, 4.0, 6.0):
                g1[int(y / RES):int((y + 0.5) / RES), int(x / RES):int((x + 0.6) / RES)] = 100
        g0 = g1.copy()
        g0[:, 140:] = -1
        return g0, g1

    def test_growth_repair_never_reorders_or_demotes(self):
        import json
        from test_v11a13_f1r import ARMS_JSON
        import inspect
        arm = next(a["overrides"] for a in json.loads(ARMS_JSON.read_text()) if a["arm"] == "cand_hc_combo_v113_l1")
        kw = {k: arm["nflb_" + k] for k in inspect.signature(NflbSweepPlanner).parameters if "nflb_" + k in arm}
        self.assertTrue(kw["replan_continuity_enabled"])
        g0, g1 = self._grids()
        repaired = 0
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            base = NflbSweepPlanner(**kw)
            base.plan_tour(g0, RES, ORIGIN, ROBOT, now_s=50.0, remaining_time_s=550.0, map_key="g0")
            for rem in (162, 170, 200, 260, 330):
                p = copy.deepcopy(base)
                for i in range(2):
                    old = [(_xy(q), q.is_tail) for q in p.tour]
                    p.next_pose(g1, RES, ORIGIN, ROBOT, now_s=600.0 - rem + i * 0.001, remaining_time_s=float(rem),
                                map_key="g1")
                if p.repair_count != 1 or p.last_repair["reason"] != "new_map_growth_90s":
                    continue
                repaired += 1
                new = [(_xy(q), q.is_tail) for q in p.tour]
                old_xy = [xy for xy, _ in old]
                self.assertEqual([xy for xy, _ in new if xy in old_xy], [xy for xy in old_xy if xy in [n for n, _ in new]],
                                 rem)
                new_xy = [xy for xy, _ in new]
                kept_old = [st for st in old if st[0] in new_xy]
                self.assertEqual(len(old) - len(kept_old), p.last_repair["dropped_stops"], rem)
                self.assertTrue(set(kept_old) <= set(new), rem)                # survivors keep PREFIX/TAIL flag
        self.assertGreater(repaired, 0)


class L1Growth(unittest.TestCase):
    def test_growth_inserts_new_patches_instead_of_resolving(self):
        g_small = _room(12.0, 4.0)
        g_small[:, 120:] = -1                                                   # right half still unknown
        g_small[:, 120] = 100
        g_big = _room(12.0, 4.0)
        g_big[40:42, 150:200] = 100                                             # new interior obstacle
        res_by_flag = {}
        for flag in (False, True):
            p = NflbSweepPlanner(replan_continuity_enabled=flag, tour_commit_enabled=True, replan_stable_checks=1,
                                 min_new_patches_replan=1, full_replan_min_s=0.0, full_replan_growth_frac=0.0,
                                 growth_replan_min_rem_s=0.0, budget_aware=True, stop_fixed_s=10.0,
                                 travel_s_per_m=3.5)
            p.plan_tour(g_small, RES, ORIGIN, (1.0, 2.0), now_s=50.0, remaining_time_s=550.0, map_key="g0")
            self.assertTrue(p.tour)
            before = [_xy(q) for q in p.tour]
            pose = p.next_pose(g_big, RES, ORIGIN, (1.0, 2.0), now_s=150.0, remaining_time_s=450.0, map_key="g1")
            res_by_flag[flag] = (p, before, pose)
        off = res_by_flag[False][0]
        self.assertEqual((off.replan_count, off.repair_count, off.last_replan_reason), (2, 0, "new_map_growth_90s"))
        on, before, pose = res_by_flag[True]
        self.assertEqual((on.replan_count, on.repair_count), (1, 1))
        self.assertEqual(on.last_repair["reason"], "new_map_growth_90s")
        self.assertGreater(on.last_repair["growth_patches"], 0)
        after = [_xy(q) for q in on.tour]
        self.assertEqual([xy for xy in after if xy in before], [xy for xy in before if xy in after])
        self.assertEqual(on.last_full_plan_t, 150.0)


def _arm_kwargs(arm_name):
    import inspect
    import json
    from test_v11a13_f1r import ARMS_JSON
    arm = next(a["overrides"] for a in json.loads(ARMS_JSON.read_text()) if a["arm"] == arm_name)
    return {k: arm["nflb_" + k] for k in inspect.signature(NflbSweepPlanner).parameters if "nflb_" + k in arm}


def _gen_room(seed):
    """Astra's generated map (afe6339 l1_independent.make_room): 12 x 8 m, 10 random axis-aligned boxes."""
    rng = np.random.default_rng(seed)
    g = _room(12.0, 8.0)
    for _ in range(10):
        x, y = rng.integers([30, 16], [208, 128])
        w, h = rng.integers([3, 3], [29, 29])
        g[y:y + h, x:x + w] = 100
    return g


def _visit(p, g, key, stop, nxt):
    """Astra's stop model: arrive at the commanded yaw, then run the stop's arrival scan headings."""
    for h in [stop.yaw] + list(p.arrival_scan_headings(stop, stop.xy, stop.yaw, math.radians(28.0), grid=g,
                                                       resolution=RES, origin=ORIGIN, map_key=key,
                                                       next_xy=(nxt.xy if nxt is not None else None))):
        p.observe_camera(ns._camera_xy_for_yaw(stop.xy, h), h, g, RES, ORIGIN, robot_xy=stop.xy, map_key=key,
                         force=True, w_speed_rad_s=0.0)


class L1PatchRegression(unittest.TestCase):
    """Astra (afe6339, nflb_sweep.py:5519 / 5584; l1_multiroom.jsonl): 12 generated maps, a failure injected at
    the head after 0..7 completed stops (96 trials, v113_l1 planner, frozen CPU clock). For every trial that L1
    repairs, OFF and ON both visit every stop of their post-failure tour (Astra's stop model) and the required
    patches (still-unseen targets of the dropped stops) are compared one by one. Before the fix: 35 accepted
    repairs lost a patch OFF saw (key merges, centroid-only checks); now none, and every required patch has a
    stop of the repaired tour."""
    KEY = "room"

    def _trials(self, seed, kw):
        g = _gen_room(seed)
        p = NflbSweepPlanner(**kw)
        robot = (1.0, 1.0)
        p.plan_tour(g, RES, ORIGIN, robot, now_s=100.0, remaining_time_s=500.0, map_key=self.KEY)
        out = []
        for prog in range(min(8, len(p.tour) - 1)):
            head = p.tour[0]
            old = [q for q in p.tour if math.dist(head.xy, q.xy) < 0.45]
            req = {p._patch_cells_sig(tp): tp for q in old for tp in q.target_patches if not p.is_patch_seen(tp)}
            res = {}
            for flag in (True, False):
                pp = copy.deepcopy(p)
                pp.replan_continuity_enabled = flag
                pp.mark_pose_failed(head.xy)
                pp.next_pose(g, RES, ORIGIN, robot, now_s=130.0 + prog * 15, remaining_time_s=470.0 - prog * 15,
                             map_key=self.KEY)
                if flag and pp.repair_count == 0:
                    res = dict(fallback=pp.last_repair_fallback)
                    break
                stops = list(pp.tour)
                held = {pp._patch_cells_sig(tp) for q in stops for tp in q.target_patches}
                for j, q in enumerate(stops):
                    _visit(pp, g, self.KEY, q, stops[j + 1] if j + 1 < len(stops) else None)
                    pp.mark_pose_completed(q)
                res[flag] = dict(unseen={s_ for s_, tp in req.items() if not pp.is_patch_seen(tp)},
                                 unheld=set(req) - held)
            row = dict(seed=seed, prog=prog, req=len(req))
            row.update(res)
            out.append(row)
            _visit(p, g, self.KEY, head, p.tour[1] if len(p.tour) > 1 else None)
            p.mark_pose_completed(head)
            robot = head.xy
            if len(p.tour) < 2:
                break
        return out

    def test_12_generated_maps_never_lose_a_patch_off_sees(self):
        kw = _arm_kwargs("cand_hc_combo_v113_l1")
        self.assertTrue(kw["replan_continuity_enabled"] and kw["heading_set_cover_enabled"])
        rows = []
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            for seed in range(12):
                rows.extend(self._trials(seed, kw))
        acc = [r for r in rows if "fallback" not in r]
        lost = [(r["seed"], r["prog"], sorted(r[True]["unseen"] - r[False]["unseen"])) for r in acc
                if r[True]["unseen"] - r[False]["unseen"]]
        unheld = [(r["seed"], r["prog"], sorted(r[True]["unheld"])) for r in acc if r[True]["unheld"]]
        print(f"[L1-PATCH-REGRESSION] trials={len(rows)} repaired={len(acc)} "
              f"fallbacks={len(rows) - len(acc)} lost={len(lost)} unheld={len(unheld)}", flush=True)
        self.assertEqual(len(rows), 96)
        self.assertGreaterEqual(len(acc), 80)                   # the check is not vacuous: most trials repair
        self.assertEqual(lost, [])
        self.assertEqual(unheld, [])

    def test_astra_witnesses(self):
        """l1_witness.json: (seed 0, 1 done) and (seed 1, 0 done) dropped two patches sharing one rounded
        `_patch_key` (different cells): ON held one of them only. (seed 6, 6 done) handed a patch to a stop whose
        arrival scan saw 0/4 of its cells. Now both colliding patches are held and seen; the third falls back."""
        kw = _arm_kwargs("cand_hc_combo_v113_l1")
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            by_case = {(r["seed"], r["prog"]): r for seed in (0, 1, 6) for r in self._trials(seed, kw)}
        for case in ((0, 1), (1, 0)):
            r = by_case[case]
            self.assertNotIn("fallback", r, case)
            self.assertEqual((r[True]["unseen"], r[True]["unheld"]), (set(), set()), case)
        g = _gen_room(0)
        p = NflbSweepPlanner(**kw)
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            p.plan_tour(g, RES, ORIGIN, (1.0, 1.0), now_s=100.0, remaining_time_s=500.0, map_key=self.KEY)
            _visit(p, g, self.KEY, p.tour[0], p.tour[1])
            p.mark_pose_completed(p.tour[0])
        head = p.tour[0]
        req = [tp for q in p.tour if math.dist(head.xy, q.xy) < 0.45 for tp in q.target_patches
               if not p.is_patch_seen(tp)]
        keys = [p._patch_key(tp) for tp in req]
        self.assertGreater(len(keys), len(set(keys)))           # the witness really has a rounded-key collision
        self.assertEqual(len({p._patch_cells_sig(tp) for tp in req}), len(req))
        r6 = by_case[(6, 6)]
        self.assertIn(r6.get("fallback"), ("dropped_patch_unassigned", "dropped_patch_unobserved"))

    def test_held_out_maps_22_and_34_never_lose_a_patch_off_sees(self):
        """Astra (f026398, l1-extra1/2.jsonl): maps 22 and 34 of 40 more generated maps lost one patch OFF saw at
        their first failure (the cell check sampled 3 target rays, observe_camera sampled the full 20-ray batch).
        Same harness, all 8 failure points of both maps: no patch lost, none unheld."""
        kw = _arm_kwargs("cand_hc_combo_v113_l1")
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            rows = [r for seed in (22, 34) for r in self._trials(seed, kw)]
        acc = [r for r in rows if "fallback" not in r]
        lost = [(r["seed"], r["prog"], sorted(r[True]["unseen"] - r[False]["unseen"])) for r in acc
                if r[True]["unseen"] - r[False]["unseen"]]
        print(f"[L1-PATCH-REGRESSION-22-34] trials={len(rows)} repaired={len(acc)} lost={len(lost)}", flush=True)
        self.assertEqual(len(rows), 16)
        self.assertEqual(lost, [])
        self.assertEqual([r for r in acc if r[True]["unheld"]], [])


def _cam_opts():
    k = np.array([[ns.DEFAULT_FX, 0.0, ns.DEFAULT_CX], [0.0, ns.DEFAULT_FY, ns.DEFAULT_CY], [0.0, 0.0, 1.0]])
    return dict(camera_k=k, width_px=1280, height_px=720)


def _faces(p, g, robot_xy, key):
    """The observe-time boundary faces exactly as observe_camera extracts them (same call, same cache)."""
    b = p._extract_boundary_faces(g, RES, ORIGIN, robot_xy=robot_xy, map_key=key)
    keys = [(int(kx), int(ky), int(fb)) for kx, ky, fb in zip(b["rep_kx"].tolist(), b["rep_ky"].tolist(),
                                                              b["rep_fbin"].tolist())]
    return dict(rep_xy=b["rep_xy"], rep_norm=b["rep_norm"], rep_key=keys, rep_at={k: i for i, k in enumerate(keys)})


class L1ObserveBatch(unittest.TestCase):
    """Astra (f026398, nflb_sweep.py:340 / 3417 / 4545 / 5713; l1-los.json): `_batch_los_clear` samples a whole
    batch with the step count of its longest ray, so the L1 check that sent only a stop's target rays could call a
    cell visible that observe_camera, sampling the full boundary batch of the view, finds blocked."""
    KEY = "room"
    HALF_FOV = math.atan(ns.DEFAULT_CX / ns.DEFAULT_FX) - math.radians(4.0)

    def _planned(self, seed, arm="cand_hc_combo_v113_clean_l1"):
        g = _gen_room(seed)
        p = NflbSweepPlanner(**_arm_kwargs(arm))
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            p.plan_tour(g, RES, ORIGIN, (1.0, 1.0), now_s=100.0, remaining_time_s=500.0, half_fov_rad=self.HALF_FOV,
                        map_key=self.KEY, **_cam_opts())
        return g, p

    def _headings(self, p, g, stop, nxt):
        return [stop.yaw] + list(p.arrival_scan_headings(
            stop, stop.xy, stop.yaw, self.HALF_FOV, grid=g, resolution=RES, origin=ORIGIN, map_key=self.KEY,
            next_xy=(nxt.xy if nxt is not None else None), **_cam_opts()))

    def test_view_batch_is_observe_cameras_los_batch(self):
        """On every view of the tours of three maps (state carried stop to stop), the rows `_l1_view_batch` builds
        are exactly the rows observe_camera hands to `_batch_los_clear` on a still frame (same order), and a
        superset of a moving frame's (no clean-view rows)."""
        real = ns._batch_los_clear
        n_views = 0
        for seed in (22, 34, 3):
            g, p = self._planned(seed)
            stops = list(p.tour)[:8]
            for j, stop in enumerate(stops):
                hs = self._headings(p, g, stop, stops[j + 1] if j + 1 < len(stops) else None)
                for h in hs:
                    cam = ns._camera_xy_for_yaw(stop.xy, h)
                    faces = _faces(p, g, stop.xy, self.KEY)
                    _readable, batch = p._l1_view_batch(cam, h, faces, **_cam_opts())
                    for w_s in (0.0, None):
                        pp = copy.deepcopy(p)
                        calls = []

                        def spy(*a, **k):
                            calls.append(np.asarray(a[4], dtype=np.float64).copy())
                            return real(*a, **k)

                        with mock.patch.object(ns, "_batch_los_clear", spy):
                            pp.observe_camera(cam, h, g, RES, ORIGIN, robot_xy=stop.xy, map_key=self.KEY, force=True,
                                              w_speed_rad_s=w_s, **_cam_opts())
                        rows = calls[0] if calls else np.empty((0, 2))
                        want = np.asarray(faces["rep_xy"], dtype=np.float64)[batch] if batch else np.empty((0, 2))
                        if w_s == 0.0:
                            np.testing.assert_array_equal(rows, want, err_msg=str((seed, j, h)))
                        else:
                            self.assertTrue({tuple(r) for r in rows.tolist()} <= {tuple(r) for r in want.tolist()})
                    n_views += 1
                    p.observe_camera(cam, h, g, RES, ORIGIN, robot_xy=stop.xy, map_key=self.KEY, force=True,
                                     w_speed_rad_s=0.0, **_cam_opts())
                p.mark_pose_completed(stop)
        self.assertGreater(n_views, 40)

    def test_certified_cells_are_seen_in_any_later_batch(self):
        """Soundness: a cell `_l1_view_certain` certifies for a view on the current state is marked seen by
        observe_camera on that view after ANY earlier observations (here: the tour's earlier stops, visited first,
        still and moving frames)."""
        n_cert = 0
        for seed in (22, 34):
            g, p = self._planned(seed)
            stops = list(p.tour)[:8]
            for j in range(1, len(stops)):
                stop = stops[j]
                faces = _faces(p, g, stop.xy, self.KEY)
                tgt = sorted({faces["rep_at"][(kx, ky, int(tp.face_bin))] for tp in stop.target_patches
                              for kx, ky in tp.cell_keys if (kx, ky, int(tp.face_bin)) in faces["rep_at"]})
                hs = self._headings(p, g, stop, stops[j + 1] if j + 1 < len(stops) else None)
                for w_s in (0.0, None):
                    pp = copy.deepcopy(p)
                    for k, q in enumerate(stops[:j]):
                        for h in self._headings(pp, g, q, stops[k + 1]):
                            pp.observe_camera(ns._camera_xy_for_yaw(q.xy, h), h, g, RES, ORIGIN, robot_xy=q.xy,
                                              map_key=self.KEY, force=True, w_speed_rad_s=w_s, **_cam_opts())
                    for h in hs:
                        cert = p._l1_view_certain(stop.xy, h, faces, tgt, g, RES, ORIGIN, **_cam_opts())
                        before = set(pp.seen_face_bins)
                        pp.observe_camera(ns._camera_xy_for_yaw(stop.xy, h), h, g, RES, ORIGIN, robot_xy=stop.xy,
                                          map_key=self.KEY, force=True, w_speed_rad_s=w_s, **_cam_opts())
                        for i in cert:
                            k_c = faces["rep_key"][i]
                            self.assertTrue(k_c in pp.seen_face_bins, (seed, j, h, w_s, k_c, k_c in before))
                        n_cert += len(cert)
        self.assertGreater(n_cert, 50)

    def test_tour_run_is_the_in_order_visit_and_leaves_no_trace(self):
        """`_l1_tour_sees` (the final L1 check) runs the tour exactly as the in-order visit does (map 22's first
        failure lost a patch because its holder's scan headings, chosen on the state its arrival sees, differ from
        the headings planned on the current state): the patches that visit sees are reported seen, the ones it
        misses are not, and the planner's observation state and caches come back untouched (same objects)."""
        for seed in (22, 34):
            g, p = self._planned(seed)
            stops = list(p.tour)
            pats = [tp for q in stops for tp in q.target_patches if not p.is_patch_seen(tp)]
            pv = copy.deepcopy(p)
            for j, q in enumerate(stops):
                for h in self._headings(pv, g, q, stops[j + 1] if j + 1 < len(stops) else None):
                    pv.observe_camera(ns._camera_xy_for_yaw(q.xy, h), h, g, RES, ORIGIN, robot_xy=(1.0, 1.0),
                                      map_key=self.KEY, force=True, w_speed_rad_s=0.0, **_cam_opts())
            seen = [tp for tp in pats if pv.is_patch_seen(tp)]
            missed = [tp for tp in pats if not pv.is_patch_seen(tp)]
            before = {f: getattr(p, f) for f in NflbSweepPlanner._L1_SIM_STATE}
            copies = (set(p.seen_face_bins), set(p.clean_seen_face_bins), dict(p._boundary_cache_slots))
            kw = dict(robot_xy=(1.0, 1.0), half_fov_rad=self.HALF_FOV, map_key=self.KEY, **_cam_opts())
            self.assertTrue(p._l1_tour_sees(seen, g, RES, ORIGIN, **kw), seed)
            for tp in missed[:4]:
                self.assertFalse(p._l1_tour_sees([tp], g, RES, ORIGIN, **kw), (seed, tp.xy))
            for f, v in before.items():
                self.assertIs(getattr(p, f), v, (seed, f))
            self.assertEqual((p.seen_face_bins, p.clean_seen_face_bins, p._boundary_cache_slots), copies, seed)
            self.assertGreater(len(seen), 10)

    def test_astra_map34_three_ray_witness(self):
        """l1-los.json: map 34, failed head (0.675, 4.575), patch (16, 14..16) face 4 handed to the stop at
        (0.675, 0.975), heading 0.63355 rad. The 3 target rays (64 samples) call (16, 15, 4) visible; observe_camera
        (20 rays, 87 samples) blocks it at grid row 40 col 41. The certified set matches observe_camera, and the
        repaired tour (or the full re-solve) makes the patch seen at its stop."""
        g, p = self._planned(34)
        q0 = p.tour[0]
        tp = next(t for t in q0.target_patches if (16, 14) in t.cell_keys and int(t.face_bin) == 4)
        owner, h = (0.675, 0.9750000000000001), 0.6335468584592573
        faces = _faces(p, g, owner, self.KEY)
        idx = [faces["rep_at"][(kx, ky, 4)] for kx, ky in tp.cell_keys]
        pts = np.asarray(faces["rep_xy"], dtype=np.float64)[idx]
        nrm = np.asarray(faces["rep_norm"], dtype=np.float64)[idx]
        subset = p._observe_model_mask(owner, h, pts, nrm, g, RES, ORIGIN, **_cam_opts())
        self.assertEqual(subset.tolist(), [False, True, True])         # the old 3-ray check: 2 of 3 cells
        pp = copy.deepcopy(p)
        pp.observe_camera(ns._camera_xy_for_yaw(owner, h), h, g, RES, ORIGIN, robot_xy=owner, map_key=self.KEY,
                          force=True, w_speed_rad_s=0.0, **_cam_opts())
        real = [pp.is_cell_seen(kx, ky, 4) for kx, ky in tp.cell_keys]
        self.assertEqual(real, [False, False, True])                   # observe_camera: 1 of 3
        cert = p._l1_view_certain(owner, h, faces, idx, g, RES, ORIGIN, **_cam_opts())
        self.assertEqual([i in cert for i in idx], [False, False, True])
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 100.0)):
            p.mark_pose_failed(q0.xy)
            p.next_pose(g, RES, ORIGIN, (1.0, 1.0), now_s=130.0, remaining_time_s=470.0, half_fov_rad=self.HALF_FOV,
                        map_key=self.KEY, **_cam_opts())
        sig = p._patch_cells_sig(tp)
        holders = [j for j, q in enumerate(p.tour) if any(p._patch_cells_sig(t) == sig for t in q.target_patches)]
        self.assertTrue(holders)
        seen_by = []
        for j in holders:
            pv = copy.deepcopy(p)
            nxt = p.tour[j + 1] if j + 1 < len(p.tour) else None
            for h_v in self._headings(pv, g, p.tour[j], nxt):
                pv.observe_camera(ns._camera_xy_for_yaw(p.tour[j].xy, h_v), h_v, g, RES, ORIGIN, robot_xy=p.tour[j].xy,
                                  map_key=self.KEY, force=True, w_speed_rad_s=0.0, **_cam_opts())
            seen_by.append(pv.is_patch_seen(tp))
        print(f"[L1-MAP34-WITNESS] repairs={p.repair_count} fallback={p.last_repair_fallback} holders={holders} "
              f"seen_by_holder={seen_by}", flush=True)
        if p.repair_count:
            self.assertTrue(any(seen_by))                              # L1 accepted: its holder really sees it


class L1LegacyQueueRestore(unittest.TestCase):
    """Astra (afe6339, nflb_sweep.py:5473): 1d8bf54 / ce23dfc queued the failed head's PATCHES (NflbPatch) in
    `_repair_dropped`. A planner saved right after such a failure resumes here without AttributeError: the failed
    poses and the L1 flag are kept, and exactly that call runs the full re-solve (== the same state, L1 off)."""

    def test_pending_patch_queue_runs_the_full_resolve_once(self):
        g = _walled_room()
        kw = dict(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, tier2_in_tail_enabled=True,
                  latency_order_enabled=True, heading_set_cover_enabled=True, replan_continuity_enabled=True)
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 0.0)):
            p = NflbSweepPlanner(**kw)
            p.plan_tour(g, RES, ORIGIN, (1.0, 1.0), now_s=100.0, remaining_time_s=500.0, map_key="w")
            head = p.tour[0]
            p.mark_pose_failed(head.xy)
            p._repair_dropped = list(head.target_patches)              # what 1d8bf54 / ce23dfc queued
            blob = pickle.dumps(p)
            out = {}
            for l1 in (True, False):
                q_pl = pickle.loads(blob)
                self.assertTrue(all(isinstance(x, ns.NflbPatch) for x in q_pl._repair_dropped))
                q_pl.replan_continuity_enabled = l1
                q = q_pl.next_pose(g, RES, ORIGIN, (1.0, 1.0), now_s=130.0, remaining_time_s=470.0, map_key="w")
                out[l1] = (q_pl, _tour_sig([q]), _tour_sig(q_pl.tour))
        on, off = out[True], out[False]
        self.assertEqual(on[1:], off[1:])
        self.assertEqual((on[0].replan_count, on[0].repair_count), (off[0].replan_count, 0))
        self.assertEqual(on[0].last_repair_fallback, "legacy_repair_queue")
        self.assertTrue(on[0].replan_continuity_enabled)
        self.assertIn(tuple(head.xy), [tuple(f) for f in on[0].failed_poses])
        self.assertEqual(on[0]._repair_dropped, [])
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 0.0)):
            on[0].mark_pose_failed(on[0].tour[0].xy)                      # the next failure uses the new queue
        self.assertTrue(all(isinstance(x, ns.NflbPose) for x in on[0]._repair_dropped))


def _box_room(pillar=False):
    """8 x 6 m room, 1 x 1 m box at x 3.5..4.5 / y 2.5..3.5 (west face: 2 patches, y 2.78 / 3.23); optional
    0.3 x 0.4 m pillar at x 2.6..2.9 / y 2.8..3.2 that hides the whole west face from A = (2.0, 3.0)."""
    g = _room(8.0, 6.0)
    g[50:70, 70:90] = 100
    if pillar:
        g[56:64, 52:58] = 100
    return g


def _face_patches(p, g, robot):
    """Universe patches on the box's west face (x ~ 3.5, normal ~ -x), sorted by y."""
    uni = p.extract_unseen_patches(g, RES, ORIGIN, robot_xy=robot, map_key=("box", id(g)))
    face = [tp for tp in uni if abs(tp.xy[0] - 3.5) < 0.2 and tp.normal[0] < -0.9 and 2.5 <= tp.xy[1] <= 3.5]
    return sorted(face, key=lambda tp: tp.xy[1])


def _west_wall_patches(p, g, robot):
    uni = p.extract_unseen_patches(g, RES, ORIGIN, robot_xy=robot, map_key=("box", id(g)))
    return [tp for tp in uni if tp.xy[0] < 0.3 and tp.normal[0] > 0.9 and 2.5 <= tp.xy[1] <= 3.5]


def _stop(xy, patches, *, yaw=0.0, verify=False):
    return ns.NflbPose(xy=tuple(map(float, xy)), yaw=float(yaw), tier=1, target_patches=tuple(patches),
                       patch_count=len(patches), weighted_yield=float(len(patches)), is_verify=verify)


class L2NearStopMerge(unittest.TestCase):
    A = (2.0, 3.0)

    def _setup(self, *, flag=True, pillar=False, b_xy=(2.0, 3.3), **kw):
        g = _box_room(pillar)
        p = NflbSweepPlanner(near_stop_merge_enabled=flag, heading_set_cover_enabled=True,
                             obs_vfov_envelope_enabled=True, obs_marker_z_min_m=0.025, **kw)
        face = _face_patches(p, g, self.A)
        self.assertTrue(face)
        cur = _stop(self.A, [], yaw=-math.pi / 2)
        return g, p, face, cur

    def _call(self, p, g, cur, robot_yaw=-math.pi / 2):
        return p.near_stop_merge_headings(cur, self.A, robot_yaw, math.radians(28.0), grid=g, resolution=RES,
                                          origin=ORIGIN, map_key=("box", id(g)))

    def test_defaults(self):
        self.assertFalse(NflbSweepPlanner().near_stop_merge_enabled)
        self.assertEqual((ns.NEAR_STOP_MERGE_MAX_M, ns.NEAR_STOP_MERGE_MAX_HEADINGS), (1.0, 2))

    def test_readable_next_stop_is_merged_and_really_done(self):
        g, p, face, cur = self._setup()
        self.assertEqual(len(face), 2)
        nxt = _stop((2.0, 3.3), face)
        p.tour = [nxt, _stop((6.0, 1.0), face[:1])]
        hs = self._call(p, g, cur)
        self.assertTrue(1 <= len(hs) <= 2, hs)
        self.assertLess(min(abs(ns.wrap_angle(h)) for h in hs), math.radians(30.0))     # faces the box (+x)
        self.assertEqual(p.last_near_stop_merge["patches"], 2)
        self.assertAlmostEqual(p.last_near_stop_merge["dist_m"], 0.3, places=3)
        self.assertFalse(p._is_pose_done(nxt))
        for h in hs:                                          # the observe model agrees with the gate
            p.observe_camera(ns._camera_xy_for_yaw(self.A, h), h, g, RES, ORIGIN, map_key=("box", id(g)), force=True)
        self.assertTrue(p._is_pose_done(nxt))

    def test_occluded_patch_blocks_the_merge(self):
        g, p, face, cur = self._setup(pillar=True)
        mid = max(face, key=lambda tp: tp.xy[1])                     # y 3.23: visible from B, hidden from A
        p.tour = [_stop((2.0, 3.6), [mid])]
        self.assertEqual(self._call(p, g, cur), [])
        self.assertIsNone(p.last_near_stop_merge)
        p.observe_camera(ns._camera_xy_for_yaw(self.A, 0.0), 0.0, g, RES, ORIGIN, map_key=("box", id(g)), force=True)
        self.assertFalse(p._is_pose_done(p.tour[0]))           # from here it really stays unseen

    def test_all_patches_must_pass(self):
        g, p, face, cur = self._setup(pillar=True)
        mid = max(face, key=lambda tp: tp.xy[1])
        clear = _west_wall_patches(p, g, self.A)                       # room's west wall, 2 m behind A
        self.assertTrue(clear)
        p.tour = [_stop((2.0, 3.6), clear[:1])]
        self.assertTrue(self._call(p, g, cur))
        p.tour = [_stop((2.0, 3.6), clear[:1] + [mid])]
        self.assertEqual(self._call(p, g, cur), [])

    def test_guards(self):
        g, p, face, cur = self._setup()
        p.tour = [_stop((2.0, 4.05), face[1:2])]               # 1.05 m away
        self.assertEqual(self._call(p, g, cur), [])
        p.tour = [_stop((2.0, 3.95), face[1:2])]               # 0.95 m away: merged
        self.assertTrue(self._call(p, g, cur))
        p.tour = [_stop((2.0, 3.3), face[1:2], verify=True)]   # verify stops keep their clean-view visit
        self.assertEqual(self._call(p, g, cur), [])
        p.tour = []
        self.assertEqual(self._call(p, g, cur), [])
        g2, off, face2, cur2 = self._setup(flag=False)
        off.tour = [_stop((2.0, 3.3), face2)]
        self.assertEqual(self._call(off, g2, cur2), [])
        self.assertEqual(off.near_stop_merge_headings(cur2, self.A, 0.0, 0.5), [])  # no grid -> nothing

    def test_existing_arrival_headings_seed_the_mask(self):
        """Astra (1d8bf54, nflb_sweep.py:6745): stops 0.30 m apart. When the queued arrival heading (about +-0.17
        rad) already completes the next stop's patch, L2 adds NO heading (before: +-0.15 rad, a duplicate turn).
        When it does not, the added heading is still needed and really completes the stop."""
        g, p, face, _cur = self._setup()
        ctx = dict(grid=g, resolution=RES, origin=ORIGIN, map_key=("box", id(g)))
        dup_cases = merged = 0
        for cur_i, nxt_i in ((0, 1), (1, 0)):
            for yaw in (-math.pi / 2, -2.0, 1.6, 0.0, 3.0):
                pp = copy.deepcopy(p)
                a = _stop(self.A, [face[cur_i]], yaw=yaw)
                b = _stop((2.0, 3.3), [face[nxt_i]])
                pp.tour = [b]
                ar = pp.arrival_scan_headings(a, self.A, yaw, math.radians(28.0), **ctx)
                y0 = ar[-1] if ar else yaw
                unseeded = copy.deepcopy(pp).near_stop_merge_headings(a, self.A, y0, math.radians(28.0), **ctx)
                hs = pp.near_stop_merge_headings(a, self.A, y0, math.radians(28.0), existing_headings=ar, **ctx)
                obs = copy.deepcopy(pp)
                for h in ar:
                    obs.observe_camera(ns._camera_xy_for_yaw(self.A, h), h, g, RES, ORIGIN, map_key=ctx["map_key"],
                                       force=True)
                case = (cur_i, nxt_i, yaw, ar, unseeded, hs)
                if obs._is_pose_done(b):
                    self.assertEqual(hs, [], case)
                    self.assertIsNone(pp.last_near_stop_merge, case)
                    dup_cases += bool(unseeded)                  # the unseeded mask added a duplicate heading
                    continue
                self.assertTrue(1 <= len(hs) <= ns.NEAR_STOP_MERGE_MAX_HEADINGS, case)
                for h in hs:
                    obs.observe_camera(ns._camera_xy_for_yaw(self.A, h), h, g, RES, ORIGIN, map_key=ctx["map_key"],
                                       force=True)
                self.assertTrue(obs._is_pose_done(b), case)
                merged += 1
        self.assertGreaterEqual(dup_cases, 3)                    # Astra's three duplicate dwell cases
        self.assertGreater(merged, 0)

    def test_redundant_heading_is_dropped(self):
        """A heading that adds no needed observation on top of the queued arrival headings is never returned."""
        g, p, face, cur = self._setup()
        ctx = dict(grid=g, resolution=RES, origin=ORIGIN, map_key=("box", id(g)))
        nxt = _stop((2.0, 3.3), face)
        p.tour = [nxt]
        full = p.near_stop_merge_headings(cur, self.A, -math.pi / 2, math.radians(28.0), **ctx)
        self.assertTrue(full)
        for keep in full:                                        # one queued heading already does part of it
            q = copy.deepcopy(p)
            hs = q.near_stop_merge_headings(cur, self.A, keep, math.radians(28.0), existing_headings=[keep], **ctx)
            self.assertNotIn(keep, hs)
            self.assertLessEqual(len(hs), len(full) - 1)
        self.assertEqual(p.near_stop_merge_headings(cur, self.A, full[-1], math.radians(28.0),
                                                    existing_headings=full, **ctx), [])

    def test_current_stop_is_skipped_and_done_stops_ignored(self):
        g, p, face, cur = self._setup()
        done = _stop((2.0, 3.2), face[:1])
        for h in (0.0,):
            p.observe_camera(ns._camera_xy_for_yaw(self.A, h), h, g, RES, ORIGIN, map_key=("box", id(g)), force=True)
        self.assertTrue(p._is_pose_done(done))
        rest = [tp for tp in face if not p.is_patch_seen(tp)]
        p.tour = [cur, done, _stop((5.0, 1.0), face[:1])]       # next undone stop is 3+ m away
        self.assertEqual(self._call(p, g, cur), [])
        self.assertEqual(rest, [])


def _tour_sig(tour):
    return [(tuple(round(float(v), 6) for v in q.xy), round(float(q.yaw), 6), int(q.tier), bool(q.is_tail),
             len(q.target_patches)) for q in tour]


class OldStateRestore(unittest.TestCase):
    """Astra (1d8bf54, nflb_sweep.py:3938 / 5501 / 5505): a planner saved by 4452097 (the T4 Item C capture) has
    none of the Item C / L1 / L2 / L3 attributes. Unpickling restores their OFF defaults, and plan_tour AND
    next_pose then match a current OFF planner exactly (no AttributeError)."""
    KW = dict(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, latency_order_enabled=True,
              latency_first_orienteering=True, tier2_in_tail_enabled=True, tour_commit_enabled=True)

    def test_defaults_are_the_init_off_values(self):
        fresh = vars(NflbSweepPlanner())
        defaults = NflbSweepPlanner._post_4452097_state_defaults()
        self.assertEqual(set(defaults) - set(fresh), set())
        for k, v in defaults.items():
            self.assertEqual(fresh[k], v, k)
        a, b = NflbSweepPlanner._post_4452097_state_defaults(), NflbSweepPlanner._post_4452097_state_defaults()
        self.assertIsNot(a["_repair_dropped"], b["_repair_dropped"])            # fresh mutables
        on = NflbSweepPlanner(replan_continuity_enabled=True, turn_aware_leg_cost_enabled=True)
        back = pickle.loads(pickle.dumps(on))                                    # saved values always win
        self.assertTrue(back.replan_continuity_enabled and back.turn_aware_leg_cost_enabled)

    def _old_capture(self):
        p = NflbSweepPlanner(**self.KW)
        for k in NflbSweepPlanner._post_4452097_state_defaults():
            delattr(p, k)                                                        # what 4452097 pickled
        self.assertFalse(hasattr(p, "turn_aware_leg_cost_enabled"))
        return pickle.dumps(p)

    def test_old_capture_plan_tour_and_next_pose_match_off(self):
        g = _walled_room()
        mk = ("old-capture", 1)
        with mock.patch.object(ns, "time", SimpleNamespace(perf_counter=lambda: 0.0)):
            for lod in (False, True):
                old = pickle.loads(self._old_capture())
                ref = NflbSweepPlanner(**self.KW)
                for pl in ((old, ref) if lod else ()):
                    pl.latency_order_deterministic_enabled = True
                for k in ("replan_continuity_enabled", "near_stop_merge_enabled", "turn_aware_leg_cost_enabled"):
                    self.assertIs(getattr(old, k), False, k)
                t_old = old.plan_tour(g, RES, ORIGIN, ROBOT, now_s=100.0, remaining_time_s=400.0, map_key=mk)
                t_ref = ref.plan_tour(g, RES, ORIGIN, ROBOT, now_s=100.0, remaining_time_s=400.0, map_key=mk)
                self.assertTrue(t_ref)
                self.assertEqual(_tour_sig(t_old), _tour_sig(t_ref), lod)
                for pl in (old, ref):
                    pl.mark_pose_failed(pl.tour[0].xy)                           # L1 sites 4961 / 5501 / 5505
                q_old = old.next_pose(g, RES, ORIGIN, ROBOT, now_s=130.0, remaining_time_s=370.0, map_key=mk)
                q_ref = ref.next_pose(g, RES, ORIGIN, ROBOT, now_s=130.0, remaining_time_s=370.0, map_key=mk)
                self.assertEqual(_tour_sig([q_old]), _tour_sig([q_ref]), lod)
                self.assertEqual(_tour_sig(old.tour), _tour_sig(ref.tour), lod)
                self.assertEqual((old.replan_count, old.repair_count), (ref.replan_count, 0))
                self.assertEqual(old.near_stop_merge_headings(q_old, ROBOT, 0.0, 0.5, grid=g, resolution=RES,
                                                              origin=ORIGIN, map_key=mk), [])


def _demo_module():
    try:
        sys.path.insert(0, str(WS_SRC_DIR / "autopilot_package"))
        import demo_autopilot as da
        return da
    except Exception:  # pragma: no cover - ROS-less host
        return None


class L2DemoHook(unittest.TestCase):
    """_compute_nflb_arrival_headings: L2 headings are appended after the arrival headings, only when ON."""

    NEXT = _stop((1.45, 1.54), [])

    def _fake(self, flag, arrival, merge, *, fast=False):
        from collections import deque
        from types import SimpleNamespace
        from unittest.mock import Mock
        da = _demo_module()
        mgr = Mock()
        mgr.arrival_scan_headings.return_value = list(arrival)
        mgr.near_stop_merge_headings.return_value = list(merge)
        mgr.last_near_stop_merge = dict(next_x=1.45, next_y=1.54, dist_m=0.3, patches=1, headings=len(merge))
        mgr.tour = [self.NEXT]
        mgr._is_pose_done = lambda q: False                  # L2 only merges an undone stop
        n = SimpleNamespace(
            _nflb=mgr, map_msg=object(), _pose=lambda: (1.75, 1.54, -1.37),
            grid_info=lambda: (np.zeros((4, 4), dtype=np.int8), 0.05, (0.0, 0.0, 0.0)), raised=None,
            nflb_heading_set_cover_enabled=True, map_version=7, scan_w=0.53, max_w=0.53, camera_k=None,
            camera_width_px=1280, camera_height_px=720, scan_half_fov=lambda: math.radians(28.0),
            sweep_queue=deque(), events=[], nflb_yaw_departure_opt_enabled=False,
            nflb_near_stop_merge_enabled=flag, _nflb_sweep_active=False, nflb_fast_scan_turn_enabled=fast,
            _nflb_l2_merged_stop=da.DemoAutopilot._nflb_l2_merged_stop if da is not None else None,
        )
        n.event = lambda name, **kw: n.events.append((name, kw))
        return n, mgr

    def test_hook(self):
        da = _demo_module()
        if da is None:
            self.skipTest("rclpy / demo_autopilot not importable")
        goal = _stop((1.75, 1.54), [])
        for flag, arrival, merge, want in ((False, [0.5], [1.2], [0.5]), (True, [0.5], [1.2], [0.5, 1.2]),
                                           (True, [], [1.2], [1.2]), (True, [0.5], [], [0.5])):
            n, mgr = self._fake(flag, arrival, merge)
            out = da.DemoAutopilot._compute_nflb_arrival_headings(n, goal)
            self.assertEqual(out, want, (flag, arrival, merge))
            self.assertEqual([h for _, h in n.sweep_queue], want)
            if not flag:
                mgr.near_stop_merge_headings.assert_not_called()
                self.assertEqual(n.events, [])
                continue
            args, kw = mgr.near_stop_merge_headings.call_args
            self.assertEqual(args[2], arrival[-1] if arrival else -1.37)      # starts from the last arrival yaw
            self.assertEqual(kw["existing_headings"], tuple(arrival))         # seeds the expected-seen mask
            ev = [kw for name, kw in n.events if name == "nflb_near_stop_merge"]
            self.assertEqual(len(ev), 1 if merge else 0)
            if merge:
                self.assertEqual((ev[0]["arrival_headings"], ev[0]["headings"]), (len(arrival), len(merge)))
                l2 = n._nflb_l2_merge                                          # the exact appended queue entries
                self.assertIs(l2["stop"], self.NEXT)
                self.assertEqual(len(l2["legs"]), len(merge))
                self.assertTrue(all(a is b for a, b in zip(l2["legs"], list(n.sweep_queue)[len(arrival):])))
            else:
                self.assertIsNone(n._nflb_l2_merge)

    def test_merge_headings_skipped_when_the_next_stop_is_already_done(self):
        """Astra (afe6339, demo_autopilot.py:8732): the first arrival frames completed the merged stop before its
        +-0.05 rad heading (0.50 s dwell) or 2.35 rad turn back ran. Re-checked on the live seen state just before
        each merge heading; arrival headings and every other queue are never touched."""
        da = _demo_module()
        if da is None:
            self.skipTest("rclpy / demo_autopilot not importable")
        chk = da.DemoAutopilot._nflb_l2_merge_already_done
        goal = _stop((1.75, 1.54), [])
        for arrival, merge in (([], [0.05]), ([-2.65], [-0.3]), ([0.5], [1.2, 1.6])):
            for done in (False, True):
                n, mgr = self._fake(True, arrival, merge)
                da.DemoAutopilot._compute_nflb_arrival_headings(n, goal)
                mgr._is_pose_done = lambda q, d=done: d             # the arrival frames completed it (or not)
                for _ in arrival:                                   # arrival headings still queued: never skipped
                    self.assertFalse(chk(n))
                    n.sweep_queue.popleft()
                self.assertEqual(chk(n), done, (arrival, merge, done))
                skipped = [kw for name, kw in n.events if name == "nflb_near_stop_merge_skipped"]
                self.assertEqual(len(skipped), int(done))
                if done:
                    self.assertEqual(skipped[0]["headings"], len(merge))
                    self.assertIsNone(n._nflb_l2_merge)
                    continue
                n.sweep_queue.popleft()                             # first merge heading runs
                mgr._is_pose_done = lambda q: True                  # ... and completes the stop
                self.assertEqual(chk(n), len(merge) > 1)            # the second one is dropped
        n, mgr = self._fake(True, [0.5], [1.2])
        da.DemoAutopilot._compute_nflb_arrival_headings(n, goal)
        mgr._is_pose_done = lambda q: True
        n.sweep_queue.popleft()
        n.sweep_queue[0] = ("scan", 1.2)                            # a rebuilt queue (equal value, other entry)
        self.assertFalse(chk(n))
        self.assertIsNone(n._nflb_l2_merge)
        for flag, fast in ((False, False), (True, True)):           # L2 off / fast-turn path: untouched
            n, mgr = self._fake(flag, [], [0.05], fast=fast)
            da.DemoAutopilot._compute_nflb_arrival_headings(n, goal)
            mgr._is_pose_done = lambda q: True
            self.assertFalse(chk(n))
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        self.assertIn('elif callable(getattr(self, "_nflb_l2_merge_already_done", None)) and '
                      'self._nflb_l2_merge_already_done():\n                self.sweep_queue.clear()', src)


# ------------------------------------------------------------------------------------------------ L3
K_TURN = ns.TURN_COST_S_PER_RAD_DEFAULT


def _l3_eval(order, sd, pd, w, sx, px, fixed=10.0, spm=3.5):
    """(turn-aware weighted latency, distance-only estimate) by a plain walk."""
    t = fixed + spm * sd[order[0]] + sx[order[0]]
    t_d = fixed + spm * sd[order[0]]
    lat = w[order[0]] * t
    for a, b in zip(order, order[1:]):
        t += fixed + spm * pd[a, b] + px[a][b]
        t_d += fixed + spm * pd[a, b]
        lat += w[b] * t
    return lat, t_d


def _l3_instance(rng, m, *, budgeted=False, asym=False):
    pts = [(rng.uniform(0, 14), rng.uniform(0, 9)) for _ in range(m)]
    yaws = [rng.uniform(-math.pi, math.pi) for _ in range(m)]
    rob = (rng.uniform(0, 14), rng.uniform(0, 9))
    sd = np.array([math.hypot(p[0] - rob[0], p[1] - rob[1]) * rng.uniform(1.0, 1.4) for p in pts])
    pd = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i != j:
                pd[i, j] = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) * rng.uniform(1.0, 1.3)
    if not asym:
        pd = 0.5 * (pd + pd.T)
    w = np.array([rng.choice([0.25, 1.0, 2.5, 4.0]) * rng.randint(1, 6) for _ in range(m)])
    sx, px = ns.turn_leg_extras(pts, yaws, rob, rng.uniform(-math.pi, math.pi), K_TURN)
    seed = list(range(m))
    rng.shuffle(seed)
    bud = None
    if budgeted:
        bud = _l3_eval(seed, sd, pd, w, sx, px)[1] * rng.uniform(1.0, 1.3)
    return seed, sd, pd, w, np.asarray(sx), np.asarray(px), bud


def _neighbours(order):
    """Every 2-opt reversal and Or-opt 1/2/3 relocation (both block directions) the search scans."""
    m = len(order)
    for i in range(m - 1):
        for j in range(i + 1, m):
            yield order[:i] + order[i:j + 1][::-1] + order[j + 1:]
    for sl in (1, 2, 3):
        if sl >= m:
            continue
        for i in range(m - sl + 1):
            blk = order[i:i + sl]
            rem = order[:i] + order[i + sl:]
            for v in ((blk,) if sl == 1 else (blk, blk[::-1])):
                for pos in range(len(rem) + 1):
                    if pos == i and v is blk:
                        continue
                    yield rem[:pos] + v + rem[pos:]


class L3TurnExtras(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(K_TURN, 1.6)
        p = NflbSweepPlanner()
        self.assertFalse(p.turn_aware_leg_cost_enabled)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                NflbSweepPlanner(turn_aware_leg_cost_enabled=True, turn_cost_s_per_rad=bad)
            NflbSweepPlanner(turn_cost_s_per_rad=bad)              # OFF: a dormant config never blocks start
        self.assertEqual(NflbSweepPlanner(turn_aware_leg_cost_enabled=True, turn_cost_s_per_rad="2.5").turn_cost_s_per_rad, 2.5)

    def test_depart_plus_arrive_turn_and_asymmetry(self):
        pi = math.pi
        sx, px = ns.turn_leg_extras([(2.0, 0.0), (-2.0, 0.0), (2.0, 0.0)], [0.0, pi, pi / 2], (0.0, 0.0), 0.0, 2.0)
        self.assertAlmostEqual(sx[0], 0.0)                         # facing it, arrive facing on
        self.assertAlmostEqual(sx[1], 2.0 * pi)                    # depart U-turn, arrive aligned
        self.assertAlmostEqual(sx[2], 2.0 * pi / 2)                # arrive quarter turn
        self.assertAlmostEqual(px[0][1], 2.0 * pi)                 # (2,0) yaw 0 -> (-2,0) yaw pi: depart U-turn
        self.assertAlmostEqual(px[1][0], 2.0 * pi)                 # yaw pi -> bearing 0: depart U-turn
        self.assertAlmostEqual(px[0][2], 2.0 * pi / 2)             # coincident stops: in-place yaw change only
        self.assertAlmostEqual(px[2][0], 2.0 * pi / 2)
        self.assertEqual([px[u][u] for u in range(3)], [0.0, 0.0, 0.0])
        sx2, px2 = ns.turn_leg_extras([(1.0, 1.0), (3.0, 1.0)], [pi / 2, 0.0], (0.0, 0.0), None, 1.0)
        self.assertAlmostEqual(sx2[0], pi / 4)                     # unknown anchor yaw: arrive turn only
        self.assertNotAlmostEqual(px2[0][1], px2[1][0])            # asymmetric
        sx3, px3 = ns.turn_leg_extras([(1.0, 1.0), (3.0, 1.0)], [float("nan"), 0.0], (0.0, 0.0), float("inf"), 1.0)
        self.assertEqual((sx3[0], px3[0][1], px3[1][0]), (0.0, 0.0, 0.0))
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in sx3 + [x for r in px3 for x in r]))


class L3Optimizer(unittest.TestCase):
    def test_turns_pick_the_aligned_order(self):
        sd, pd, w = np.array([2.0, 2.0]), np.array([[0.0, 4.0], [4.0, 0.0]]), np.array([1.0, 1.0])
        sx, px = ns.turn_leg_extras([(2.0, 0.0), (-2.0, 0.0)], [0.0, math.pi], (0.0, 0.0), 0.0, K_TURN)
        off = ns.optimize_min_latency_order([1, 0], sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, max_wall_ms=1e6)
        self.assertEqual(off[0], [1, 0])                           # distance ties: OFF keeps the seed
        on = ns.optimize_min_latency_order([1, 0], sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5,
                                           max_wall_ms=1e6, start_extra_s=sx, pair_extra_s=px)
        self.assertEqual(on[0], [0, 1])                            # robot faces stop 0: no U-turn first
        self.assertAlmostEqual(on[1], off[1])                      # estimate stays distance-only
        with self.assertRaises(ValueError):
            ns.optimize_min_latency_order([1, 0], sd, pd, w, start_extra_s=sx)

    def test_zero_turns_equal_the_item_c_search(self):
        rng = random.Random(20261210)
        for k in range(40):
            m = rng.choice([4, 6, 9, 12, 17, 24])
            seed, sd, pd, w, _sx, _px, bud = _l3_instance(rng, m, budgeted=(k % 3 == 0), asym=(k % 2 == 1))
            zs, zp = np.zeros(m), np.zeros((m, m))
            for wb in (50, 3000, 400000):
                st_c, st_l3 = {}, {}
                ref = ns._optimize_min_latency_order_work_budget(
                    seed, sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud, max_iters=16,
                    heartbeat=None, work_budget=wb, safety_wall_ms=None, stats=st_c)
                got = ns.optimize_min_latency_order(
                    seed, sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud, work_budget=wb,
                    stats=st_l3, start_extra_s=zs, pair_extra_s=zp)
                self.assertEqual(got[0], ref[0], (k, wb))
                self.assertAlmostEqual(got[1], ref[1], places=6)
                self.assertEqual(st_l3["units"], st_c["units"], (k, wb))
                self.assertTrue(st_l3["turn_aware"])

    def test_exact_local_optimum_for_asymmetric_turn_cost(self):
        """Converged result: no 2-opt / Or-opt neighbour (scored by a plain walk) improves the turn-aware latency
        within the distance-only budget -> every candidate was scored exactly (a mis-scored improving move would
        be missed or rejected by the final walk and the search would stop early)."""
        rng = random.Random(777)
        checked = 0
        for k in range(60):
            m = rng.choice([3, 4, 5, 6, 7, 8])
            seed, sd, pd, w, sx, px, bud = _l3_instance(rng, m, budgeted=(k % 2 == 0), asym=(k % 3 == 0))
            st = {}
            order, est = ns.optimize_min_latency_order(
                seed, sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud, work_budget=10 ** 9,
                stats=st, start_extra_s=sx, pair_extra_s=px)
            self.assertEqual(sorted(order), sorted(seed))
            lat, est_d = _l3_eval(order, sd, pd, w, sx, px)
            self.assertAlmostEqual(est, est_d, places=6)          # returned estimate is distance-only
            seed_lat, seed_est = _l3_eval(seed, sd, pd, w, sx, px)
            self.assertLessEqual(lat, seed_lat + 1e-6)
            lim = (bud + 1e-6) if bud is not None else float("inf")
            if seed_est <= lim:
                self.assertLessEqual(est, lim)                     # budget is checked on distance totals
            else:
                lim = seed_est + 1e-6
            if st["iters"] >= 16 or st["budget_hit"]:
                continue
            checked += 1
            for nb in _neighbours(order):
                n_lat, n_est = _l3_eval(nb, sd, pd, w, sx, px)
                self.assertFalse(n_est <= lim and n_lat + 1e-6 < lat, (k, order, nb, n_lat, lat))
        self.assertGreater(checked, 50)

    def test_wall_and_work_budget_paths_agree_when_unbounded(self):
        rng = random.Random(4242)
        for k in range(15):
            seed, sd, pd, w, sx, px, bud = _l3_instance(rng, rng.choice([5, 8, 12]), budgeted=(k % 2 == 0))
            a = ns.optimize_min_latency_order(seed, sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud,
                                              max_wall_ms=1e7, start_extra_s=sx, pair_extra_s=px)
            b = ns.optimize_min_latency_order(seed, sd, pd, w, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud,
                                              work_budget=10 ** 9, start_extra_s=sx, pair_extra_s=px)
            self.assertEqual(a, b)

    def test_work_budget_is_deterministic_and_bounded(self):
        rng = random.Random(99)
        seed, sd, pd, w, sx, px, _ = _l3_instance(rng, 24)
        runs = []
        for _ in range(3):
            st = {}
            runs.append((ns.optimize_min_latency_order(seed, sd, pd, w, work_budget=2000, stats=st,
                                                       start_extra_s=sx, pair_extra_s=px), st["units"]))
            self.assertTrue(st["budget_hit"])
            self.assertLess(st["units"], 2000 + 2 * 24)
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0], runs[2])


class _Spy:
    def __init__(self):
        self.calls = []
        self.real = ns.optimize_min_latency_order

    def __call__(self, *a, **kw):
        self.calls.append(kw)
        return self.real(*a, **kw)


def _l3_planner(**kw):
    return _planner(latency_order_enabled=True, latency_first_orienteering=True, **kw)


class L3Planner(unittest.TestCase):
    """plan_tour: OFF calls are unchanged (no turn kwargs); ON every call site gets (k,) / (k, k) extras."""

    def _plan(self, robot_yaw=None, **kw):
        g = _walled_room()
        p = _l3_planner(**kw)
        spy = _Spy()
        ns.optimize_min_latency_order = spy
        try:
            _call(p, g, 400.0, **({} if robot_yaw is None else {"robot_yaw": robot_yaw}))
        finally:
            ns.optimize_min_latency_order = spy.real
        return p, spy.calls

    def test_off_call_kwargs_unchanged(self):
        p, calls = self._plan()
        self.assertTrue(calls)
        for kw in calls:
            self.assertEqual(set(kw) - {"stop_fixed_s", "travel_s_per_m", "budget_s", "heartbeat"}, {"max_wall_ms"})
        p2, calls2 = self._plan(robot_yaw=1.0)                     # robot_yaw is ignored while OFF
        self.assertEqual([q.xy for q in p.tour], [q.xy for q in p2.tour])
        self.assertEqual(calls, calls2)

    def test_on_passes_extras_and_robot_yaw(self):
        p, calls = self._plan(robot_yaw=0.0, turn_aware_leg_cost_enabled=True)
        self.assertTrue(calls)
        for kw in calls:
            sx, px = np.asarray(kw["start_extra_s"]), np.asarray(kw["pair_extra_s"])
            self.assertEqual(px.shape, (len(sx), len(sx)))
            self.assertTrue(np.all(np.isfinite(px)) and np.all(px >= 0.0))
        _p2, calls2 = self._plan(robot_yaw=math.pi, turn_aware_leg_cost_enabled=True)
        self.assertFalse(np.allclose(calls[0]["start_extra_s"], calls2[0]["start_extra_s"]))
        np.testing.assert_allclose(calls[0]["pair_extra_s"], calls2[0]["pair_extra_s"])

    def test_lod_coexistence_and_determinism(self):
        tours = []
        for _ in range(2):
            p, calls = self._plan(robot_yaw=0.5, turn_aware_leg_cost_enabled=True,
                                  latency_order_deterministic_enabled=True)
            self.assertTrue(calls)
            for kw in calls:
                self.assertIn("work_budget", kw)
                self.assertIn("start_extra_s", kw)
            self.assertTrue(p.last_latency_order_stats)
            for st in p.last_latency_order_stats:
                self.assertTrue(st["turn_aware"])
                self.assertFalse(st["safety_hit"])
            tours.append([(q.xy, q.yaw, q.is_tail) for q in p.tour])
        self.assertEqual(tours[0], tours[1])
        _p_lod, calls_lod = self._plan(latency_order_deterministic_enabled=True)
        for kw in calls_lod:
            self.assertNotIn("start_extra_s", kw)

    def test_budget_and_prefix_contract_hold(self):
        from test_v11a13_f1r import _assert_prefix_contract
        for rem in (120.0, 250.0, 400.0):
            g = _walled_room()
            p = _l3_planner(turn_aware_leg_cost_enabled=True)
            _call(p, g, rem, robot_yaw=0.3)
            if p.tour:
                _assert_prefix_contract(self, p, rem)


class L3DemoNode(unittest.TestCase):
    def test_demo_node_rejects_bad_turn_cost(self):
        try:
            import rclpy
            import tempfile
            sys.path.insert(0, str(WS_SRC_DIR / "autopilot_package"))
            import demo_autopilot as da
        except Exception:  # pragma: no cover - ROS-less host
            self.skipTest("rclpy / demo_autopilot not importable")
        for on, cost, want in (("true", "0.0", ValueError), ("true", "-1.0", ValueError), ("false", "0.0", None),
                               ("true", "1.6", None)):
            with tempfile.TemporaryDirectory() as out:
                rclpy.init(args=["--ros-args", "-p", f"output_dir:={out}", "-p", "autostart:=false",
                                 "-p", f"nflb_turn_aware_leg_cost_enabled:={on}",
                                 "-p", f"nflb_turn_cost_s_per_rad:={cost}"])
                try:
                    if want is None:
                        node = da.DemoAutopilot()
                        self.assertEqual(node.nflb_turn_aware_leg_cost_enabled, on == "true")
                        node.destroy_node()
                    else:
                        with self.assertRaises(want, msg=(on, cost)):
                            da.DemoAutopilot()
                finally:
                    rclpy.shutdown()


class DemoWiring(unittest.TestCase):
    """Each lever: always-declared default-OFF param, both planner construction sites, run_args record."""

    LEVERS = (("replan_continuity_enabled", "False"), ("near_stop_merge_enabled", "False"),
              ("turn_aware_leg_cost_enabled", "False"))

    def test_wiring(self):
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        for name, default in self.LEVERS:
            self.assertIn(f"self.declare_parameter('nflb_{name}', {default})", src)
            self.assertIn(f"{name}=self.nflb_{name},", src)                       # node-init planner kwargs
            self.assertIn(f"nflb_{name}=self.nflb_{name},", src)                  # run_args record
            self.assertIn(f'{name}=bool(getattr(self, "nflb_{name}", False)),', src)  # lazy planner
        self.assertIn('"nflb_tour_repair",', src)
        self.assertIn('self.event("nflb_tour_repair_fallback", reason=str(mgr.last_repair_fallback),', src)
        # L1 repair trial: the pure predicate is passed when L1 is ON even with the last call OFF
        self.assertIn('or bool(getattr(mgr, "replan_continuity_enabled", False))) else None', src)
        self.assertIn('self.event("nflb_near_stop_merge", arrival_headings=int(n_arr),', src)
        self.assertIn("self.declare_parameter('nflb_turn_cost_s_per_rad', 1.6)", src)
        self.assertIn("turn_cost_s_per_rad=self.nflb_turn_cost_s_per_rad,", src)
        self.assertIn("nflb_turn_cost_s_per_rad=self.nflb_turn_cost_s_per_rad,", src)
        self.assertIn('turn_cost_s_per_rad=float(getattr(self, "nflb_turn_cost_s_per_rad", 1.6)),', src)
        self.assertIn('turn_kw["robot_yaw"] = ryaw_l3', src)

    def test_hard3_schema_lists_every_lever(self):
        from test_v11a13_f1r import HARD3_PARAMS
        for name, default in self.LEVERS:
            self.assertIs(HARD3_PARAMS[f"nflb_{name}"], {"False": False, "True": True}[default])


if __name__ == "__main__":
    unittest.main()
