"""Unit tests for v11a.13 F1r (built on eb1535b / combo-v11a.12.7): the NFLB endgame "last call", behind the
default-OFF flag `nflb_last_call_enabled`. Port contract (w10.md §20):

  * F1r only. No aging, F2 or sequence-rule code. Trigger: remaining <= 120 s or PREFIX <= 1. Rule: the single
    next stop with the best Σw(unseen T1) / ETA, where ETA is the planner's own current-graph cost from the
    robot. Ties go to tour order. Switch = move that stop to the head and re-chain the PREFIX.
  * Fix 1: Σw sums the unseen T1 patches actually assigned to the stop, keyed by a distinct patch identity
    (face bin + exact observation cells), so two different patches never merge.
  * Fix 2: candidates are ranked with a side-effect-free predicate (planner clearance + the caller's pure
    `candidate_ok_fn`). The live goal/post filters are never called for ranking. `nflb_last_call` records are
    queued in the planning callback and written by the existing 1 Hz timer (or `finish`).
  * Fix 3: the thresholds are validated only when F1r is enabled. Schema exception: the 3 `nflb_last_call_*`
    ROS parameters are always declared and recorded in run_args.json, and nothing else differs from eb1535b
    (env-gated `NFLB_V113_REF_SOL` check).
  * Fix 4: the selection cap is min(R - margin, eff_bud).
  * Post-review fix 5 (w10.md §22): the audit flush runs from a wrapper on the existing 1 Hz timer, never from a
    direct `_publish_virtual` call; `finish` writes audit records only after the base stop / zero / cancel, and a
    failed write is dropped and counted (with its `decided_t`), never raised.
  * Post-review fix 6 (w10.md §22): a caller with `goal_filter_fn` / `post_select_filter_fn` but no
    `candidate_ok_fn` keeps the Stage 3 head (`keep_unverified`).
  * Flags OFF: identical `next_pose` sequences to eb1535b on the 2x2 replay states (env-gated, as in 12.9).
"""

import errno
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for _p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from nflb_sweep import NflbPatch, NflbPose, NflbSweepPlanner  # noqa: E402
from tiered_seen import Tiers  # noqa: E402

try:
    import rclpy
    import demo_autopilot as da
    HAS_DA = True
except Exception:  # pragma: no cover - ROS-less host
    rclpy = None
    da = None
    HAS_DA = False

ARMS_JSON = DEMO_DIR.parents[2] / "arms_hc_combo.json"
RES = 0.05
ORIGIN = (0.0, 0.0, 0.0)
ROBOT = (1.0, 2.0)
V113_EXTRA = {"nflb_last_call_enabled": True}
F1R_KEYS = tuple(V113_EXTRA)
F1R_PARAMS = {"nflb_last_call_enabled": False, "nflb_last_call_remaining_s": 120.0, "nflb_last_call_margin_s": 15.0}
# Far-alias suppression (test_far_alias_suppression.py) adds 7 more always-declared, default-OFF keys on
# top of 4452097; the schema check against eb1535b enumerates them exactly.
FAR_ALIAS_PARAMS = {"far_alias_suppress_enabled": False, "far_alias_min_range_m": 4.5, "far_alias_radius_m": 1.0,
                    "far_alias_release_range_m": 4.0, "far_alias_release_radius_m": 1.25,
                    "far_alias_release_quality_obs": 1, "far_alias_max_suppress_s": 45.0}
# Item C (test_itemc_latency_det.py) adds 3 more always-declared, default-OFF keys to the same schema exception.
ITEMC_PARAMS = {"nflb_latency_order_deterministic_enabled": False, "nflb_latency_order_units_per_ms": 16000.0,
                "nflb_latency_order_safety_wall_ms": 250.0}
# Every always-declared, default-OFF key hc/oracle-diag-hard3 adds on top of 4452097 (single source of truth for the
# OFF schema checks in test_far_alias_suppression / test_itemc_latency_det / test_nflb_rel1_levers).
# 2nd-round levers (test_nflb_rel1_levers.py): one always-declared, default-OFF flag each.
REL1_PARAMS = {
    "nflb_replan_continuity_enabled": False, "nflb_near_stop_merge_enabled": False,
    "nflb_turn_aware_leg_cost_enabled": False, "nflb_turn_cost_s_per_rad": 1.6,
}
HARD3_PARAMS = {**FAR_ALIAS_PARAMS, **ITEMC_PARAMS, **REL1_PARAMS}
ON = dict(last_call_enabled=True)


def _room(width_m=12.0, height_m=4.0):
    w, h = int(round(width_m / RES)), int(round(height_m / RES))
    g = np.zeros((h, w), dtype=np.int8)
    g[0, :] = g[-1, :] = 100
    g[:, 0] = g[:, -1] = 100
    return g


def _walled_room():
    """12 x 5 m room with a wall at x = 5 m from y = 0 to 3.3 m: (1, 1) -> (9, 1) must detour via the top gap."""
    g = _room(12.0, 5.0)
    g[: int(round(3.3 / RES)), 100:102] = 100
    return g


def _pose(x, w, *, y=2.0, kind="shadow", tail=False, n=1):
    pats = tuple(
        NflbPatch(
            xy=(x + 0.3 * i, y + 1.0), normal=(0.0, -1.0), face_bin=6, tier=1,
            cell_keys=((int(round((x + 0.3 * i) / 0.15)), int(round((y + 1.0) / 0.15))),),
            cell_count=1, kind=kind, weight=float(w) / n,
        )
        for i in range(n)
    )
    return NflbPose(xy=(float(x), float(y)), yaw=math.pi / 2, tier=1, target_patches=pats,
                    patch_count=n, weighted_yield=float(w), is_tail=tail)


def _t2(p):
    """Same pose with every target patch moved to Tier 2 (no unseen T1 weight)."""
    return replace(p, target_patches=tuple(replace(tp, tier=2) for tp in p.target_patches))


def _planner(**kw):
    kw.setdefault("budget_reserve_s", 10.0)
    return NflbSweepPlanner(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, **kw)


def _call(p, grid, rem_s, robot=ROBOT, **kw):
    free = int(np.count_nonzero((grid >= 0) & (grid < 25)))
    occ = int(np.count_nonzero(grid >= 65))
    p.plan_free_cells, p.plan_occ_cells = free, occ
    return p.next_pose(grid, RES, ORIGIN, robot, remaining_time_s=float(rem_s), now_s=600.0 - float(rem_s),
                       map_key=("syn", round(rem_s, 3)), **kw)


def _assert_prefix_contract(tc, p, rem_s, reserve_s=10.0):
    """contract_probes INV3/INV4 shape: contiguous non-tail PREFIX, head cost <= logged prefix cost <= budget."""
    tails = [q.is_tail for q in p.tour]
    tc.assertEqual(tails, sorted(tails), "PREFIX must be contiguous")
    tc.assertEqual(p.last_prefix_len, tails.count(False))
    tc.assertEqual(p.last_tail_len, tails.count(True))
    tc.assertLessEqual(p.last_head_cost_s, p.last_tour_est_s + 1e-9)
    tc.assertLessEqual(p.last_tour_est_s, rem_s - reserve_s + 1e-6)


class DefaultsAndArm(unittest.TestCase):
    def test_planner_defaults_off(self):
        p = NflbSweepPlanner()
        self.assertFalse(p.last_call_enabled)
        self.assertEqual((p.last_call_remaining_s, p.last_call_margin_s), (120.0, 15.0))
        self.assertEqual(p.last_f1_events, [])

    def test_only_f1r_is_ported(self):
        params = inspect.signature(NflbSweepPlanner.__init__).parameters
        lc = sorted(k for k in params if k.startswith("last_call"))
        self.assertEqual(lc, ["last_call_enabled", "last_call_margin_s", "last_call_remaining_s"])
        for k in params:
            self.assertFalse(k.startswith(("aging", "f2_")), k)
        src = (DEMO_DIR / "nflb_sweep.py").read_text(encoding="utf-8")
        for absent in ("LAST_CALL_TOP_K", "_aging_track", "nflb_aging_promote", "nflb_f2_pull", "last_call_ratio"):
            self.assertNotIn(absent, src)

    def test_arm_v113_is_combo_plus_f1r(self):
        arms = {e["arm"]: e for e in json.loads(ARMS_JSON.read_text(encoding="utf-8"))}
        # + the oracle-diag-hard3 child arms (B, C, L1, L2, L3, rel1, rel1_lod, clean, clean_l1;
        # test_oracle_diag_hard3_arms.py)
        self.assertEqual(set(arms), {"cand_hc_combo", "cand_hc_combo_v113", "cand_hc_combo_v113_fa",
                                     "cand_hc_combo_v113_lod", "cand_hc_combo_v113_l1", "cand_hc_combo_v113_l2",
                                     "cand_hc_combo_v113_l3", "cand_hc_combo_v113_rel1",
                                     "cand_hc_combo_v113_rel1_lod", "cand_hc_combo_v113_clean",
                                     "cand_hc_combo_v113_clean_l1"})
        base, new = arms["cand_hc_combo"], arms["cand_hc_combo_v113"]
        for k in F1R_KEYS:
            self.assertNotIn(k, base["overrides"])
            self.assertIs(new["overrides"][k], V113_EXTRA[k])
        self.assertEqual(set(base), set(new))
        for k in base:
            if k == "arm":
                continue
            if k == "overrides":
                self.assertEqual({kk: vv for kk, vv in new[k].items() if kk not in F1R_KEYS}, base[k])
            else:
                self.assertEqual(new[k], base[k], k)

    def test_demo_autopilot_wiring(self):
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        for name, default in (("last_call_enabled", "False"), ("last_call_remaining_s", "120.0"),
                              ("last_call_margin_s", "15.0")):
            self.assertIn(f"declare_parameter('nflb_{name}', {default})", src)
            self.assertIn(f"{name}=self.nflb_{name},", src)              # node-init planner kwargs
            self.assertIn(f"nflb_{name}=self.nflb_{name},", src)         # run_args record
            self.assertIn(f'{name}=', src.split(f'getattr(self, "nflb_{name}"')[0][-120:])  # lazy planner
        self.assertRegex(src, r"candidate_ok_fn=f1r_ok,\n(                \*\*turn_kw,\n)?            \),\n        \)\n"
                              r"        self\._queue_nflb_f1_events\(mgr, now_t\)\n")   # L3 may add **turn_kw
        queue_src = src.split("    def _queue_nflb_f1_events")[1].split("\n    def ")[0]
        self.assertNotIn("self.event(", queue_src)
        self.assertNotIn("open(", queue_src)
        self.assertIn("self.create_timer(1.0, self._virtual_timer_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))",
                      src)
        self.assertNotIn("self.create_timer(1.0, self._publish_virtual", src)
        self.assertRegex(src, r"def _virtual_timer_tick\(self\):\n(?:        .*\n)+?        self\._publish_virtual\(\)\n"
                              r"        self\._flush_nflb_f1_events\(\)\n")
        pv_src = src.split("    def _publish_virtual(self):")[1].split("\n    def ")[0]
        self.assertNotIn("_flush_nflb_f1_events", pv_src)
        fin_src = src.split("    def finish(self, reason):")[1].split("\n    def ")[0]
        self.assertNotIn("_flush_nflb_f1_events", fin_src)
        self.assertRegex(fin_src, r"        try:\n            super\(\)\.finish\(reason\)\n        finally:\n"
                                  r"(?:            #.*\n)*            self\._finish_nflb_f1_audit\(\)\n")
        self.assertEqual(src.count("self._flush_nflb_f1_events()"), 2)    # timer wrapper + finish epilogue


class LastCallRatio(unittest.TestCase):
    def test_off_keeps_tour_order(self):
        p = _planner()
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        self.assertEqual(_call(p, _room(), 60.0).xy, (2.0, 2.0))
        self.assertEqual(p.last_f1_events, [])

    def test_switch_to_best_ratio(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        sel = _call(p, _room(), 60.0)
        self.assertEqual(sel.xy, (9.0, 2.0))
        self.assertIs(p.tour[0], sel)
        self.assertEqual([q.xy for q in p.tour], [(9.0, 2.0), (2.0, 2.0)])
        self.assertEqual([q.is_tail for q in p.tour], [False, True])   # old head demoted, not deleted
        self.assertFalse(p.last_best_effort)
        ev = p.last_f1_events
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["event"], ev[0]["rule"], ev[0]["action"], ev[0]["trigger"], ev[0]["rank"]),
                         ("nflb_last_call", "ratio", "switch", "remaining", 1))
        self.assertEqual((ev[0]["w_t1"], ev[0]["prev_w_t1"], ev[0]["cap_s"]), (16.0, 2.5, 45.0))
        self.assertGreater(ev[0]["score"], ev[0]["prev_score"])
        self.assertAlmostEqual(ev[0]["score"], 16.0 / ev[0]["eta_s"], places=2)
        self.assertAlmostEqual(ev[0]["eta_s"], p.last_head_cost_s, places=1)
        _assert_prefix_contract(self, p, 60.0)
        json.dumps(ev)

    def test_margin_filter(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        self.assertEqual(_call(p, _room(), 50.0).xy, (2.0, 2.0))     # far ETA ~38 s > 50 - 15 s
        ev = p.last_f1_events[0]
        self.assertEqual((ev["action"], ev["feasible"], ev["rank"]), ("keep", 1, 0))

    def test_no_feasible_keeps_selection_and_logs(self):
        p = _planner(**ON)
        p.tour = [_pose(9.0, 16.0)]
        self.assertEqual(_call(p, _room(), 51.0).xy, (9.0, 2.0))     # ETA ~38 s fits 41 s, not 36 s
        self.assertEqual(p.last_f1_events[0]["action"], "no_feasible")

    def test_ties_go_to_tour_order(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 4.0), _pose(2.0, 4.0, kind="compact")]
        self.assertEqual(_call(p, _room(), 60.0).xy, (2.0, 2.0))
        self.assertEqual(p.last_f1_events[0]["action"], "keep")
        p2 = _planner(**ON)
        p2.tour = [_t2(_pose(2.0, 4.0)), _pose(4.0, 4.0), _pose(4.0, 4.0, kind="compact")]
        self.assertIs(_call(p2, _room(), 60.0), p2.tour[0])
        self.assertEqual((p2.last_f1_events[0]["action"], p2.last_f1_events[0]["rank"]), ("switch", 1))

    def test_eta_is_planner_geodesic_cost_not_euclid(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5, y=1.0), _pose(9.0, 16.0, y=1.0)]
        sel = _call(p, _walled_room(), 80.0, robot=(1.0, 1.0))
        self.assertEqual(sel.xy, (9.0, 1.0))
        ev = p.last_f1_events[0]
        self.assertGreater(ev["eta_s"], 10.0 + 3.5 * 8.0 + 3.0)      # the wall forces a >= 9 m geodesic
        self.assertAlmostEqual(ev["eta_s"], p.last_head_cost_s, places=1)

    def test_prefix_trigger_with_large_remaining(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0, tail=True)]
        self.assertEqual(_call(p, _room(), 300.0).xy, (9.0, 2.0))
        ev = p.last_f1_events[0]
        self.assertEqual((ev["trigger"], ev["action"], ev["prefix_len"]), ("prefix", "switch", 1))

    def test_not_triggered_when_remaining_large_and_prefix_long(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        self.assertEqual(_call(p, _room(), 300.0).xy, (2.0, 2.0))
        self.assertEqual(p.last_f1_events, [])

    def test_trigger_edges(self):
        for rem, prefix_tail, expect in ((120.0, False, "remaining"), (120.01, False, None),
                                         (200.0, True, "prefix")):
            p = _planner(**ON)
            p.tour = [_pose(2.0, 2.5), _pose(3.0, 2.5, tail=prefix_tail)]
            _call(p, _room(), rem)
            got = p.last_f1_events[0]["trigger"] if p.last_f1_events else None
            self.assertEqual(got, expect, rem)

    def test_seen_patches_do_not_count(self):
        p = _planner(**ON)
        heavy = _pose(9.0, 16.0)
        for tp in heavy.target_patches:
            for kx, ky in tp.cell_keys:
                p.seen_face_bins.add((kx, ky, tp.face_bin))
        p.tour = [_pose(2.0, 2.5), heavy]
        self.assertEqual(_call(p, _room(), 60.0).xy, (2.0, 2.0))
        self.assertEqual(p.last_f1_events[0]["action"], "keep")

    def test_repeat_calls_do_not_churn(self):
        p = _planner(**ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        got = []
        for _ in range(4):
            sel = _call(p, _room(), 60.0)
            got.append((sel.xy, p.last_f1_events[0]["action"]))
        self.assertEqual(got, [((9.0, 2.0), "switch")] + [((9.0, 2.0), "keep")] * 3)


class Fix1PatchIdentity(unittest.TestCase):
    """Astra HIGH: two different compact patches whose rounded centres and face bins agree must both count."""

    @staticmethod
    def _two_patch_pose(x=4.0):
        a = NflbPatch(xy=(4.325, 3.025), normal=(0.0, -1.0), face_bin=6, tier=1,
                      cell_keys=((27, 20), (28, 20), (29, 20)), cell_count=3, kind="compact", weight=2.5)
        b = NflbPatch(xy=(4.6, 3.025), normal=(0.0, -1.0), face_bin=6, tier=1,
                      cell_keys=((30, 20), (31, 20)), cell_count=2, kind="compact", weight=2.5)
        return a, b, NflbPose(xy=(x, 2.0), yaw=math.pi / 2, tier=1, target_patches=(a, b), patch_count=2,
                              weighted_yield=5.0)

    def test_two_distinct_patches_select_the_alternative(self):
        p = _planner(**ON)
        a, b, alt = self._two_patch_pose()
        self.assertEqual(p._patch_key(a), p._patch_key(b))      # they collide under the rounded patch key
        p.tour = [_pose(2.0, 2.5), alt]
        sel = _call(p, _room(), 60.0)
        ev = p.last_f1_events[0]
        self.assertEqual((sel.xy, ev["action"], ev["w_t1"]), ((4.0, 2.0), "switch", 5.0))
        self.assertAlmostEqual(ev["score"], 5.0 / ev["eta_s"], places=3)
        self.assertGreater(ev["score"], ev["prev_score"])
        self.assertLess(2.5 / ev["eta_s"], ev["prev_score"])    # with the collapsed weight it would keep the head

    def test_same_patch_listed_twice_counts_once(self):
        p = _planner(**ON)
        a, _, _ = self._two_patch_pose()
        dup = NflbPose(xy=(4.0, 2.0), yaw=math.pi / 2, tier=1, target_patches=(a, a), patch_count=2,
                       weighted_yield=5.0)
        p.tour = [_pose(2.0, 2.5), dup]
        self.assertEqual(_call(p, _room(), 60.0).xy, (2.0, 2.0))
        self.assertEqual(p.last_f1_events[0]["action"], "keep")


class _Layer:
    """Minimal raised layer for the real `Tiers` chord filter: confirmed raised cells at `cells_xy`."""

    def __init__(self, cells_xy, cell=0.1):
        self.cell, self.version = cell, 1
        self._xy = np.asarray(cells_xy, float)

    def world_cells(self):
        return self._xy


class _Node:
    def __init__(self, layer):
        self.raised = layer
        self.events = []

    def event(self, name, **kw):
        self.events.append((name, kw))

    def now(self):
        return 540.0


def _tiers(clearance=0.30):
    t = object.__new__(Tiers)
    t.tier, t.all_tiers, t.clearance, t.max_z = 1, False, clearance, 0.0
    t.probe, t.starve_s, t.soft, t.probe_limit = None, 0.0, False, 2
    t._blocked, t.blocked_since, t.checked_goal, t.next_probe = False, None, None, -math.inf
    t._cell_version, t._centres = None, None
    return t


class Fix2SideEffectFreeRanking(unittest.TestCase):
    """Astra MEDIUM: ranking must not call the live filters for rejected candidates (no `_blocked`, no
    `tier1_hop_filter`, no logs). A raised cell at (5.5, 2) blocks the chord robot -> far pose only."""

    def _run(self, on):
        node, tiers = _Node(_Layer([[5.5, 2.0]])), _tiers()
        calls = {"post": 0, "goal": 0}

        def post(poses):
            calls["post"] += 1
            return tiers.safe_hops(node, ROBOT, poses, key=lambda q: q.xy)

        def goal(pts):
            calls["goal"] += 1
            return np.ones(len(np.atleast_2d(pts)), dtype=bool)

        p = _planner(**(ON if on else {}))
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        sel = _call(p, _room(), 60.0, goal_filter_fn=goal, post_select_filter_fn=post,
                    candidate_ok_fn=lambda q: tiers.hop_clear(node, ROBOT, q.xy))
        return sel, p, node, tiers, calls

    def test_rejected_candidate_leaves_filter_state_and_io_unchanged(self):
        sel0, _, node0, tiers0, calls0 = self._run(False)
        sel1, p1, node1, tiers1, calls1 = self._run(True)
        self.assertEqual(sel1.xy, sel0.xy)
        self.assertEqual(sel1.xy, (2.0, 2.0))
        ev = p1.last_f1_events[0]
        self.assertEqual((ev["action"], ev["feasible"]), ("keep", 1))   # the far pose was ranked out silently
        self.assertEqual(calls1, calls0)
        self.assertEqual(node1.events, node0.events)
        self.assertNotIn("tier1_hop_filter", [e[0] for e in node1.events])
        self.assertEqual((tiers1._blocked, tiers1.blocked_since, tiers1.checked_goal, tiers1.next_probe),
                         (tiers0._blocked, tiers0.blocked_since, tiers0.checked_goal, tiers0.next_probe))
        self.assertFalse(tiers1._blocked)

    def test_hop_clear_matches_safe_hops_chord_without_side_effects(self):
        node, tiers = _Node(_Layer([[5.5, 2.0]])), _tiers()
        self.assertTrue(tiers.hop_clear(node, ROBOT, (2.0, 2.0)))
        self.assertFalse(tiers.hop_clear(node, ROBOT, (9.0, 2.0)))
        self.assertEqual((node.events, tiers._blocked), ([], False))
        kept = tiers.safe_hops(node, ROBOT, [(2.0, 2.0), (9.0, 2.0)])
        self.assertEqual(kept, [(2.0, 2.0)])
        tiers.tier = 2
        self.assertTrue(tiers.hop_clear(node, ROBOT, (9.0, 2.0)))       # filter off outside Tier 1


class Fix4BudgetCap(unittest.TestCase):
    """Astra MEDIUM: the selection cap is min(R - margin, eff_bud), so a switched head always fits eff_bud."""

    def test_r60_margin15_reserve30(self):
        p = _planner(budget_reserve_s=30.0, **ON)
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        sel = _call(p, _room(), 60.0)                                 # far ETA ~38 s: <= 45 s but > 30 s
        self.assertEqual(sel.xy, (2.0, 2.0))
        ev = p.last_f1_events[0]
        self.assertEqual((ev["action"], ev["feasible"], ev["cap_s"]), ("keep", 1, 30.0))
        self.assertLessEqual(p.last_head_cost_s, 30.0 + 1e-6)

    def test_switched_head_always_fits_eff_bud(self):
        for rem in (50.0, 60.0, 80.0, 100.0):
            for reserve in (5.0, 10.0, 20.0, 30.0, 40.0):
                p = _planner(budget_reserve_s=reserve, **ON)
                p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
                _call(p, _room(), rem)
                ev = p.last_f1_events[0] if p.last_f1_events else {}
                if ev.get("action") == "switch":
                    with self.subTest(rem=rem, reserve=reserve):
                        self.assertLessEqual(ev["eta_s"], rem - reserve + 0.05)
                        self.assertFalse(p.last_best_effort)
                        _assert_prefix_contract(self, p, rem, reserve_s=reserve)


class Fix3PlannerConfig(unittest.TestCase):
    def test_validation_only_when_enabled(self):
        for bad in (-1.0, float("nan"), float("inf")):
            NflbSweepPlanner(last_call_margin_s=bad, last_call_remaining_s=bad)     # dormant: no error
            with self.assertRaises(ValueError):
                NflbSweepPlanner(last_call_enabled=True, last_call_margin_s=bad)
            with self.assertRaises(ValueError):
                NflbSweepPlanner(last_call_enabled=True, last_call_remaining_s=bad)


@unittest.skipUnless(HAS_DA, "demo_autopilot needs rclpy")
class Fix3NodeConfig(unittest.TestCase):
    def _make(self, *params):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args = ["--ros-args", "-p", f"output_dir:={tmp.name}", "-p", "autostart:=false"]
        for kv in params:
            args += ["-p", kv]
        rclpy.init(args=args)
        return da.DemoAutopilot()

    def test_off_ignores_invalid_thresholds(self):
        try:
            n = self._make("nflb_last_call_margin_s:=-1.0", "nflb_last_call_remaining_s:=-5.0")
            self.assertFalse(n.nflb_last_call_enabled)
            n.destroy_node()
        finally:
            rclpy.shutdown()

    def test_on_rejects_invalid_threshold(self):
        try:
            with self.assertRaisesRegex(ValueError, "nflb_last_call_margin_s"):
                self._make("nflb_last_call_enabled:=true", "nflb_last_call_margin_s:=-1.0")
        finally:
            rclpy.shutdown()


@unittest.skipUnless(HAS_DA, "demo_autopilot needs rclpy")
class Fix2AuditOutsidePlanningCallback(unittest.TestCase):
    """`_nflb_pick_pose` (the planning callback) queues `nflb_last_call` without any event / file I/O; the
    existing 1 Hz timer (`_virtual_timer_tick`) writes it through the normal event path."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rclpy.init(args=["--ros-args", "-p", f"output_dir:={self.tmp.name}", "-p", "autostart:=false",
                         "-p", "nflb_enabled:=true", "-p", "nflb_budget_aware:=true",
                         "-p", "nflb_last_call_enabled:=true", "-p", "nflb_stop_fixed_s:=10.0",
                         "-p", "nflb_travel_s_per_m:=3.5"])
        self.addCleanup(rclpy.shutdown)
        self.n = da.DemoAutopilot()
        self.addCleanup(self.n.destroy_node)

    def _events_file(self):
        f = Path(self.tmp.name) / "events.jsonl"
        return f.read_text(encoding="utf-8").splitlines() if f.is_file() else []

    def test_pick_queues_and_timer_flushes(self):
        n = self.n
        mgr = n._nflb_ensure()
        self.assertTrue(mgr.last_call_enabled)
        mgr.budget_aware, mgr.stop_fixed_s, mgr.travel_s_per_m, mgr.budget_reserve_s = True, 10.0, 3.5, 10.0
        mgr.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        grid = _room()
        mgr.plan_free_cells = int(np.count_nonzero((grid >= 0) & (grid < 25)))
        mgr.plan_occ_cells = int(np.count_nonzero(grid >= 65))
        n.started, n.limit = 0.0, 600.0
        n.now = lambda: 540.0
        n.tiers = None
        before_file, before_mem = self._events_file(), list(n.events)
        real_event = n.event
        n.event = Mock(side_effect=AssertionError("event() called inside the planning callback"))
        pose = n._nflb_pick_pose(grid, RES, ORIGIN, np.asarray(ROBOT))
        n.event = real_event
        self.assertIsNotNone(pose)
        self.assertEqual((self._events_file(), list(n.events)), (before_file, before_mem))
        pend = list(n._nflb_f1_pending)
        self.assertEqual([r["event"] for r in pend], ["nflb_last_call"])
        self.assertEqual(pend[0]["decided_t"], 540.0)
        n._virtual_timer_tick()
        self.assertEqual(len(n._nflb_f1_pending), 0)
        new = [json.loads(line) for line in self._events_file()[len(before_file):]]
        self.assertEqual([e["event"] for e in new], ["nflb_last_call"])
        self.assertEqual((new[0]["action"], new[0]["decided_t"]), (pend[0]["action"], 540.0))

    def test_candidate_predicate_is_side_effect_free(self):
        n = self.n
        n.raised_skipped_views = 7
        node_layer = _Node(_Layer([[5.5, 2.0]]))
        tiers = _tiers()
        n.tiers = tiers
        n.raised = node_layer.raised
        n.event = Mock(side_effect=AssertionError("event() called by the ranking predicate"))
        seen = []

        def goal(pts):
            seen.append(np.asarray(pts).tolist())
            n.raised_skipped_views += 1                                  # what `_off_raised` would do
            return np.ones(len(np.atleast_2d(pts)), dtype=bool)

        ok = n._nflb_f1r_candidate_ok(goal, ROBOT)
        self.assertTrue(ok(_pose(2.0, 2.5)))
        self.assertFalse(ok(_pose(9.0, 16.0)))                          # hop chord blocked, silently
        self.assertEqual(n.raised_skipped_views, 7)
        self.assertEqual((tiers._blocked, tiers.blocked_since), (False, None))
        self.assertEqual(len(seen), 2)
        n._zone_waiting = lambda: True
        n._zone_wait_logged = False
        self.assertFalse(ok(_pose(2.0, 2.5)))                            # would log zone_waiting_for_lock
        self.assertEqual(len(seen), 2)


class Fix6FilterWithoutPredicate(unittest.TestCase):
    """Astra MEDIUM (post-review 2): with a restricting `goal_filter_fn` / `post_select_filter_fn` and no pure
    `candidate_ok_fn`, an F1r alternative cannot be checked against the caller's filter, so the Stage 3 head is
    kept. Astra's case: only x < 5 is allowed; fb98c9d switched to the forbidden (9, 2)."""

    @staticmethod
    def _x_lt_5(pts):
        return np.atleast_2d(np.asarray(pts, float))[:, 0] < 5.0

    def _run(self, **kw):
        p = _planner(**kw.pop("planner", {}))
        p.tour = [_pose(2.0, 2.5), _pose(9.0, 16.0)]
        return p, _call(p, _room(), 60.0, **kw)

    def test_goal_filter_without_predicate_keeps_head(self):
        p_off, sel_off = self._run(goal_filter_fn=self._x_lt_5)
        self.assertEqual(sel_off.xy, (2.0, 2.0))
        p, sel = self._run(planner=ON, goal_filter_fn=self._x_lt_5)
        self.assertEqual(sel.xy, (2.0, 2.0))
        self.assertEqual(len(p.last_f1_events), 1)
        ev = p.last_f1_events[0]
        self.assertEqual((ev["action"], ev["reason"], ev["feasible"], ev["trigger"]),
                         ("keep_unverified", "filter_without_candidate_ok_fn", None, "remaining"))
        self.assertEqual((ev["prev_x"], ev["prev_y"]), (2.0, 2.0))
        self.assertNotIn("x", ev)
        _assert_prefix_contract(self, p, 60.0)

    def test_post_filter_without_predicate_keeps_head(self):
        p, sel = self._run(planner=ON, post_select_filter_fn=lambda poses: all(q.xy[0] < 5.0 for q in poses))
        self.assertEqual((sel.xy, p.last_f1_events[0]["action"]), ((2.0, 2.0), "keep_unverified"))

    def test_with_predicate_ranks_normally_and_never_picks_forbidden(self):
        p, sel = self._run(planner=ON, goal_filter_fn=self._x_lt_5,
                           candidate_ok_fn=lambda q: bool(self._x_lt_5([q.xy])[0]))
        ev = p.last_f1_events[0]
        self.assertEqual((sel.xy, ev["action"], ev["reason"], ev["feasible"]), ((2.0, 2.0), "keep", "last_call", 1))

    def test_no_filter_still_switches(self):
        p, sel = self._run(planner=ON)                                   # the replay path: no filters at all
        self.assertEqual((sel.xy, p.last_f1_events[0]["action"]), ((9.0, 2.0), "switch"))


@unittest.skipUnless(HAS_DA, "demo_autopilot needs rclpy")
class Fix5AuditNeverBlocksShutdown(unittest.TestCase):
    """Astra HIGH (post-review 2): an audit write error must never skip the stop. `finish` runs the base stop /
    zero / cancel before any audit write; failed writes are dropped and counted with their `decided_t`; direct
    `_publish_virtual` calls (contact / obstacle cleanup) do no audit I/O."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rclpy.init(args=["--ros-args", "-p", f"output_dir:={self.tmp.name}", "-p", "autostart:=false",
                         "-p", "nflb_enabled:=true", "-p", "nflb_last_call_enabled:=true"])
        self.addCleanup(rclpy.shutdown)
        self.n = da.DemoAutopilot()
        self.addCleanup(self.n.destroy_node)
        self.calls = []
        real_cancel = self.n.cancel

        def cancel(*a, **k):
            self.calls.append("cancel")
            return real_cancel(*a, **k)

        self.n.cancel = cancel

    def _events_file(self):
        f = Path(self.tmp.name) / "events.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    def _queue_two(self):
        mgr = SimpleNamespace(last_call_enabled=True, last_f1_events=[])
        for t, action in ((500.0, "keep"), (510.0, "switch")):
            mgr.last_f1_events = [{"event": "nflb_last_call", "reason": "last_call", "action": action}]
            self.n._queue_nflb_f1_events(mgr, t)
        self.assertEqual([r["decided_t"] for r in self.n._nflb_f1_pending], [500.0, 510.0])

    def _wrap_event(self, fail=()):
        real_event = self.n.event

        def event(name, **kw):
            self.calls.append(name)
            if name in fail:
                raise OSError(errno.EIO, "Input/output error (injected)")
            return real_event(name, **kw)

        self.n.event = event

    def test_finish_fifo_writes_after_stop(self):
        self._queue_two()
        self._wrap_event()
        self.n.finish("test")
        self.assertEqual(self.calls.count("cancel"), 1)
        self.assertTrue(self.n.finished)
        self.assertLess(self.calls.index("cancel"), self.calls.index("nflb_last_call"))
        self.assertLess(self.calls.index("finished"), self.calls.index("nflb_last_call"))
        ev = self._events_file()
        audit = [e for e in ev if e["event"] == "nflb_last_call"]
        self.assertEqual([(e["decided_t"], e["action"]) for e in audit], [(500.0, "keep"), (510.0, "switch")])
        summ = [e for e in ev if e["event"] == "nflb_last_call_audit"]
        self.assertEqual([(s["written"], s["dropped"], s["dropped_decided_t"]) for s in summ], [(2, 0, [])])
        self.assertEqual(len(self.n._nflb_f1_pending), 0)

    def test_finish_eio_still_stops_and_counts_drops(self):
        self._queue_two()
        self._wrap_event(fail=("nflb_last_call",))
        self.n.finish("test")                                            # must not raise
        self.assertEqual(self.calls.count("cancel"), 1)
        self.assertTrue(self.n.finished)
        self.assertEqual(len(self.n._nflb_f1_pending), 0)
        self.assertEqual(self.n._nflb_f1_dropped_t, [500.0, 510.0])
        ev = self._events_file()
        self.assertEqual([e for e in ev if e["event"] == "nflb_last_call"], [])
        summ = [e for e in ev if e["event"] == "nflb_last_call_audit"]
        self.assertEqual([(s["written"], s["dropped"], s["dropped_decided_t"]) for s in summ],
                         [(0, 2, [500.0, 510.0])])

    def test_finish_survives_failed_summary_too(self):
        self._queue_two()
        self._wrap_event(fail=("nflb_last_call", "nflb_last_call_audit"))
        self.n.finish("test")
        self.assertEqual((self.calls.count("cancel"), self.n.finished), (1, True))
        self.assertEqual(self.n._nflb_f1_dropped_t, [500.0, 510.0])

    def test_timer_tick_eio_counts_and_never_raises(self):
        self._queue_two()
        self._wrap_event(fail=("nflb_last_call",))
        self.n._virtual_timer_tick()                                     # must not raise out of the timer
        self.assertEqual(len(self.n._nflb_f1_pending), 0)
        self.assertEqual(self.n._nflb_f1_dropped_t, [500.0, 510.0])
        self.assertEqual(self.calls.count("cancel"), 0)

    def test_direct_publish_virtual_does_no_audit_io(self):
        self._queue_two()
        self.n.event = Mock(side_effect=AssertionError("audit I/O from a direct _publish_virtual call"))
        before = self._events_file()
        for virtual in (False, True):
            self.n.virtual = virtual
            self.n._publish_virtual()
        self.assertEqual(len(self.n._nflb_f1_pending), 2)
        self.assertEqual(self._events_file(), before)
        self.n.event.assert_not_called()

    def test_existing_timer_runs_the_wrapper(self):
        cbs = [getattr(t, "callback", None) for t in self.n.timers]
        self.assertEqual(sum(1 for cb in cbs if getattr(cb, "__name__", "") == "_virtual_timer_tick"), 1)
        self.assertEqual(sum(1 for cb in cbs if getattr(cb, "__name__", "") == "_publish_virtual"), 0)
        self.assertEqual(len(cbs), 5)                                    # same timer count as eb1535b / fb98c9d


_REF_SOL = os.environ.get("NFLB_V113_REF_SOL", "")
_SCHEMA_PROBE = r"""
import json, os, sys
from pathlib import Path
sol, out = Path(sys.argv[1]), Path(sys.argv[2])
for sub in ("demo", "ws_src/osp_tb4", "ws_src/autopilot_package"):
    sys.path.insert(0, str(sol / sub))
os.chdir(sol / "demo")
(out / "run_args.json").write_text("{}\n")
import rclpy
rclpy.init(args=["--ros-args", "-p", f"output_dir:={out}", "-p", "autostart:=false"])
from demo_autopilot import DemoAutopilot
n = DemoAutopilot()
rec = {"params": {k: p.value for k, p in n._parameters.items()}, "timers": len(list(n.timers)),
       "started": n.started, "run_args": json.loads((out / "run_args.json").read_text())}
print("SCHEMA " + json.dumps(rec, sort_keys=True, default=str).replace(str(out), "<OUT>"))
n.destroy_node()
rclpy.shutdown()
"""


@unittest.skipUnless(HAS_DA and _REF_SOL, "set NFLB_V113_REF_SOL to an eb1535b woo_solution dir (Noble)")
class Fix3SchemaException(unittest.TestCase):
    """OFF vs eb1535b: the only differences in declared ROS parameters and run_args.json are the 3
    `nflb_last_call_*` keys at their defaults; timers and the unstarted mission state are identical."""

    @staticmethod
    def _probe(sol):
        with tempfile.TemporaryDirectory() as out:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            env["PYTHONPATH"] = os.pathsep.join(
                [str(Path(sol) / s) for s in ("demo", "ws_src/osp_tb4", "ws_src/autopilot_package")]
                + [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                   if p and "woo_solution" not in p])
            r = subprocess.run([sys.executable, "-B", "-c", _SCHEMA_PROBE, str(sol), out],
                               capture_output=True, text=True, env=env, timeout=300)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("SCHEMA ")]
            assert r.returncode == 0 and line, (r.returncode, r.stderr[-2000:])
            return json.loads(line[-1][len("SCHEMA "):])

    def test_off_schema_differs_only_by_f1r_keys(self):
        ref, new = self._probe(_REF_SOL), self._probe(DEMO_DIR.parent)
        extra_p = {k: v for k, v in new["params"].items() if k not in ref["params"]}
        self.assertEqual(extra_p, {**F1R_PARAMS, **HARD3_PARAMS})
        self.assertEqual({k: v for k, v in new["params"].items() if k in ref["params"]}, ref["params"])
        extra_a = {k: v for k, v in new["run_args"].items() if k not in ref["run_args"]}
        self.assertEqual(extra_a, {**F1R_PARAMS, **HARD3_PARAMS})
        self.assertEqual({k: v for k, v in new["run_args"].items() if k in ref["run_args"]}, ref["run_args"])
        self.assertEqual((new["timers"], new["started"]), (ref["timers"], ref["started"]))
        print(f"[F1R-SCHEMA] params ref={len(ref['params'])} new={len(new['params'])} "
              f"run_args ref={len(ref['run_args'])} new={len(new['run_args'])} timers={new['timers']} "
              f"extra={sorted(extra_p)}", flush=True)


_REF = os.environ.get("NFLB_F1_REF_NFLB", "")
_RUNS = [r for r in os.environ.get("NFLB_F1_EQ_RUNS", "").split(os.pathsep) if r]
_ROOT = os.environ.get("NFLB_REPLAY_ROOT", "")


@unittest.skipUnless(_REF and _RUNS and _ROOT, "set NFLB_F1_REF_NFLB / NFLB_F1_EQ_RUNS / NFLB_REPLAY_ROOT")
class FlagsOffReplayEquivalence(unittest.TestCase):
    """eb1535b planner vs this planner with the `cand_hc_combo` arm (F1r OFF): identical `next_pose` sequence
    (pose, tier, prefix/tail flag and the whole remaining tour after every call) and identical replay results."""

    @staticmethod
    def _recorder(spec, log):
        cls = spec["module"].NflbSweepPlanner
        orig = cls.next_pose

        def wrapped(self, *a, **kw):
            pose = orig(self, *a, **kw)
            log.append(None if pose is None else (
                tuple(round(float(v), 9) for v in pose.xy), round(float(pose.yaw), 9), int(pose.tier),
                bool(pose.is_tail),
                tuple((tuple(round(float(v), 9) for v in q.xy), bool(q.is_tail)) for q in self.tour),
            ))
            return pose

        cls.next_pose = wrapped

    @staticmethod
    def _strip(res):
        """Drop the planner label and host wall-clock timings (also inside dataclass reprs); keep everything else."""
        if isinstance(res, dict):
            return {k: FlagsOffReplayEquivalence._strip(v) for k, v in res.items()
                    if k not in ("planner", "plan_wall_ms", "wall_ms") and not k.endswith("_wall_ms")}
        if isinstance(res, (list, tuple)):
            return [FlagsOffReplayEquivalence._strip(v) for v in res]
        if not isinstance(res, (str, int, float, bool, type(None))):
            res = str(res)
        if isinstance(res, str):
            return re.sub(r"(\w*wall_ms)=[-+0-9.eE]+", r"\1=<wall>", res)
        return res

    def test_next_pose_sequences_identical(self):
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from hillclimb.analysis.nflb_replay import closed_loop as cl
        ref = cl.load_stateful_nflb_spec(_REF, arms_json=ARMS_JSON, arm_name="cand_hc_combo")
        new = cl.load_stateful_nflb_spec(DEMO_DIR / "nflb_sweep.py", arms_json=ARMS_JSON, arm_name="cand_hc_combo")
        self.assertFalse(any(k in new["arm_overrides"] for k in F1R_KEYS))
        log_ref, log_new = [], []
        self._recorder(ref, log_ref)
        self._recorder(new, log_new)
        for run in _RUNS:
            with self.subTest(run=Path(run).name):
                n0r, n0n = len(log_ref), len(log_new)
                res_ref = cl.replay_real_sequence(run, ref)
                res_new = cl.replay_real_sequence(run, new)
                seq_ref, seq_new = log_ref[n0r:], log_new[n0n:]
                print(f"[F1R-OFF-EQ] {Path(run).name}: next_pose calls ref={len(seq_ref)} new={len(seq_new)} "
                      f"identical={seq_ref == seq_new}", flush=True)
                self.assertGreater(len(seq_ref), 0)
                self.assertEqual(seq_ref, seq_new)
                self.assertEqual(json.dumps(self._strip(res_ref), sort_keys=True, default=str),
                                 json.dumps(self._strip(res_new), sort_keys=True, default=str))


if __name__ == "__main__":
    unittest.main()
