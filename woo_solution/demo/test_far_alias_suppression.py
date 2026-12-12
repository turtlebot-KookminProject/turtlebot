"""Far-alias suppression (`far_alias_suppress_enabled`, default OFF; W10 §25.8, item B).

Contract:
  * OFF (absent or False): `_is_confirmed_alias` and every caller decide exactly as 4452097. The new pass is
    never evaluated (no events, no state). Checked against the 4452097 `autopilot.py` itself when
    FAR_ALIAS_REF_SOL points at a 4452097 woo_solution dir, and structurally otherwise.
  * ON: an unconfirmed track with 0 quality observations, seen only from > far_alias_min_range_m (4.5 m), whose
    estimate is within far_alias_radius_m (1.0 m) of a confirmed marker (same "confirmed was seen better" test
    as pass 1), is an alias. Tracks not near a confirmed marker are never touched (no range gate).
  * Hysteresis: latched until >= 1 quality observation, a sighting from <= 4.0 m, the estimate drifting
    > 1.25 m from the latched confirmed marker, or the planner going idle. Every release is permanent.
  * Astra fixes (FarAliasAstraFixes): only a finite measured `closest` latches/holds (+inf TF failure, missing
    range); bounded by far_alias_max_suppress_s on the shared Fix G clock (45 s recheck kept, 0.75 m real
    neighbours); no re-latch to another confirmed marker (ping-pong); reseeded tracks never latch; a ROS clock
    stepping backward (reset, or partly: 110 -> 150 -> 120, 150 <-> 120, a second reset) never latches and
    releases at once and for good ('clock_backward'), for B and for Fix G with B on.
  * Schema exception (F1r convention): 7 params always declared + recorded in run_args.json.
"""
from collections import deque
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for _p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

try:
    import rclpy
    import autopilot_package.autopilot as ap_mod
    from autopilot_package.autopilot import Autopilot
    HAS_AP = True
except Exception:  # pragma: no cover - ROS-less host
    rclpy = ap_mod = Autopilot = None
    HAS_AP = False

try:
    import demo_autopilot as da
    HAS_DA = HAS_AP
except Exception:  # pragma: no cover - ROS-less host
    da = None
    HAS_DA = False

FAR_ALIAS_PARAMS = {
    "far_alias_suppress_enabled": False,
    "far_alias_min_range_m": 4.5,
    "far_alias_radius_m": 1.0,
    "far_alias_release_range_m": 4.0,
    "far_alias_release_radius_m": 1.25,
    "far_alias_release_quality_obs": 1,
    "far_alias_max_suppress_s": 45.0,
}
_REF_SOL = os.environ.get("FAR_ALIAS_REF_SOL", "")


def _track(xy, *, confirmed=False, closest=1.0, obs=5, q_obs=5, stamps=(100.0, 101.0), attempt_count=0):
    pt = np.array([xy[0], xy[1], 0.15], dtype=float)
    return dict(
        points=deque([pt.copy() for _ in range(obs)], maxlen=60),
        stamps=deque(list(stamps), maxlen=60),
        quality_points=deque([pt.copy() for _ in range(q_obs)], maxlen=60),
        quality_stamps=deque(list(stamps)[:q_obs] if q_obs <= len(stamps) else [stamps[-1]] * q_obs, maxlen=60),
        quality_ranges=deque([closest] * q_obs, maxlen=60),
        point_ranges=deque([closest] * obs, maxlen=60),
        normals=deque([np.array([1.0, 0.0, 0.0])], maxlen=30),
        sizes=deque([0.19], maxlen=30),
        confirmed=confirmed,
        closest=float(closest),
        quality_closest=float(closest),
        attempt_count=attempt_count,
    )


def _set_pos(tr, xy):
    pt = np.array([xy[0], xy[1], 0.15], dtype=float)
    for key in ("points", "quality_points"):
        n = len(tr[key])
        tr[key].clear()
        tr[key].extend(pt.copy() for _ in range(n))


def _node(**flags):
    """SimpleNamespace double: `_check_confirmed_alias` falls back to `Autopilot._is_confirmed_alias`."""
    n = SimpleNamespace(tracks={}, events=[], attempts={}, approach_bearing_cycle=False,
                        approach_retry_cap_enabled=False, irls_marker_fusion=False)
    n.event = lambda name, **kw: n.events.append((name, kw))
    n.now = lambda: 110.0
    n.tf_point = lambda p, source="odom", target="map": np.asarray(p, dtype=float)
    n.point_estimate = lambda tr: Autopilot.point_estimate(n, tr)
    n._near_quality_indices = Autopilot._near_quality_indices          # staticmethod
    for k, v in flags.items():
        setattr(n, k, v)
    return n


ON = dict(far_alias_suppress_enabled=True, far_alias_min_range_m=4.5, far_alias_radius_m=1.0,
          far_alias_release_range_m=4.0, far_alias_release_radius_m=1.25, far_alias_release_quality_obs=1,
          far_alias_max_suppress_s=45.0)
CONF_888 = (2.538, 1.447)     # mscreen40_17 #888 (map frame), confirmed, 60 quality obs, closest 0.82 m


def _alias(n, mid):
    return ap_mod._check_confirmed_alias(n, mid)


@unittest.skipUnless(HAS_AP, "autopilot needs rclpy/tf2_ros (Noble)")
class FarAliasOn(unittest.TestCase):
    def _with_confirmed(self, **extra):
        n = _node(**{**ON, **extra})
        n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
        return n

    def test_892_replica_suppressed_once_and_blocks_inspection(self):
        n = self._with_confirmed()
        # #892: two far decodes (8.20 / 7.50 m), quality 0, estimate drifted to 0.40 m from #888.
        n.tracks[892] = _track((CONF_888[0] + 0.40, CONF_888[1]), closest=7.50, obs=2, q_obs=0,
                               stamps=(317.0, 318.0))
        self.assertTrue(_alias(n, 892))
        self.assertTrue(_alias(n, 892))
        self.assertEqual(Autopilot._approach_candidate_state(n, 892, n.tracks[892], 345.0), (False, False))
        ev = [kw for name, kw in n.events if name == "far_alias_suppressed"]
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["id"], ev[0]["confirmed_id"]), (892, 888))
        self.assertAlmostEqual(ev[0]["dist_m"], 0.40, delta=1e-3)
        self.assertFalse(any(name == "alias_suppressed" for name, _ in n.events))

    def test_w10_fp_band_041_to_054_suppressed(self):
        for i, d in enumerate((0.41, 0.45, 0.50, 0.54, 0.99)):
            n = self._with_confirmed()
            n.tracks[900 + i] = _track((CONF_888[0], CONF_888[1] + d), closest=6.0, obs=3, q_obs=0)
            self.assertTrue(_alias(n, 900 + i), d)

    def test_true_far_target_beyond_radius_untouched(self):
        for d in (1.01, 1.5, 3.21, 8.0):
            n = self._with_confirmed()
            n.tracks[42] = _track((CONF_888[0] + d, CONF_888[1]), closest=8.0, obs=1, q_obs=0)
            self.assertFalse(_alias(n, 42), d)
            self.assertEqual(n.events, [])
            self.assertEqual(Autopilot._approach_candidate_state(n, 42, n.tracks[42], 345.0), (True, False))

    def test_not_a_range_gate(self):
        n = _node(**ON)                                  # no confirmed marker at all
        n.tracks[42] = _track((5.0, 5.0), closest=9.0, obs=1, q_obs=0)
        self.assertFalse(_alias(n, 42))
        n.tracks[7] = _track((9.0, 9.0), confirmed=True, closest=0.9, obs=60, q_obs=60)   # far from 42
        self.assertFalse(_alias(n, 42))
        self.assertEqual(n.events, [])

    def test_near_or_quality_tracks_untouched(self):
        n = self._with_confirmed()
        n.tracks[1] = _track((CONF_888[0] + 0.45, CONF_888[1]), closest=4.5, obs=4, q_obs=0)    # not > 4.5
        n.tracks[2] = _track((CONF_888[0] + 0.45, CONF_888[1]), closest=3.0, obs=4, q_obs=0)
        n.tracks[3] = _track((CONF_888[0] + 0.45, CONF_888[1]), closest=7.0, obs=4, q_obs=1)    # 1 quality obs
        for mid in (1, 2, 3):
            self.assertFalse(_alias(n, mid), mid)
        self.assertEqual(n.events, [])

    def test_confirmed_must_have_been_seen_better(self):
        n = _node(**ON)
        n.tracks[5] = _track((1.0, 1.0), confirmed=True, closest=6.0, obs=5, q_obs=5)   # weak confirmed track
        n.tracks[6] = _track((1.5, 1.0), closest=6.2, obs=2, q_obs=0)                   # 6.2 <= 6.0 + 0.30
        self.assertFalse(_alias(n, 6))
        n.tracks[6]["closest"] = 6.31
        self.assertTrue(_alias(n, 6))

    def test_pass1_keeps_precedence(self):
        n = self._with_confirmed()
        n.tracks[9] = _track((CONF_888[0] + 0.2, CONF_888[1]), closest=7.0, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 9))
        self.assertEqual([name for name, _ in n.events], ["alias_suppressed"])

    def test_hysteresis_range(self):
        n = self._with_confirmed()
        n.tracks[11] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=7.5, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 11))
        n.tracks[11]["closest"] = 4.2                       # inside the 4.0..4.5 band: stays latched
        self.assertTrue(_alias(n, 11))
        n.tracks[11]["closest"] = 4.0                       # <= release range: released, never re-latched
        self.assertFalse(_alias(n, 11))
        self.assertFalse(_alias(n, 11))
        rel = [kw for name, kw in n.events if name == "far_alias_released"]
        self.assertEqual([r["reason"] for r in rel], ["range"])
        fresh = self._with_confirmed()                      # an unlatched track at 4.2 m is never suppressed
        fresh.tracks[12] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=4.2, obs=2, q_obs=0)
        self.assertFalse(_alias(fresh, 12))

    def test_hysteresis_radius_release_is_permanent(self):
        n = self._with_confirmed()
        tr = n.tracks[13] = _track((CONF_888[0] + 0.9, CONF_888[1]), closest=6.0, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 13))
        _set_pos(tr, (CONF_888[0] + 1.2, CONF_888[1]))     # 1.0 < 1.2 <= 1.25: stays latched
        self.assertTrue(_alias(n, 13))
        _set_pos(tr, (CONF_888[0] + 1.3, CONF_888[1]))     # > 1.25: released
        self.assertFalse(_alias(n, 13))
        _set_pos(tr, (CONF_888[0] + 1.1, CONF_888[1]))     # back in the band: stays released
        self.assertFalse(_alias(n, 13))
        _set_pos(tr, (CONF_888[0] + 0.9, CONF_888[1]))     # <= 1.0 again: NOT re-latched (one-shot, Astra B #2)
        self.assertFalse(_alias(n, 13))
        names = [(name, kw.get("reason")) for name, kw in n.events]
        self.assertEqual(names, [("far_alias_suppressed", None), ("far_alias_released", "radius")])

    def test_hysteresis_quality_release(self):
        n = self._with_confirmed()
        tr = n.tracks[14] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=6.0, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 14))
        tr["quality_points"].append(np.array([CONF_888[0] + 0.5, CONF_888[1], 0.15]))
        self.assertFalse(_alias(n, 14))
        self.assertEqual([kw["reason"] for name, kw in n.events if name == "far_alias_released"], ["quality"])

    def test_idle_release_is_permanent(self):
        n = self._with_confirmed()
        n.tracks[15] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=6.0, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 15))
        n._ghost_defer_no_other_work = True
        self.assertFalse(_alias(n, 15))
        n._ghost_defer_no_other_work = False
        self.assertFalse(_alias(n, 15))
        self.assertEqual([kw["reason"] for name, kw in n.events if name == "far_alias_released"],
                         ["no_other_work"])
        idle = self._with_confirmed(_idle_plan_empty=True)  # never latches while the planner is idle
        idle.tracks[16] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=6.0, obs=2, q_obs=0)
        self.assertFalse(_alias(idle, 16))

    def test_takes_precedence_over_ghost_guard(self):
        ghost = dict(ghost_track_confirm_guard=True, ghost_track_min_obs=2, ghost_track_min_range_m=3.5,
                     ghost_track_confirmed_radius_m=1.0, ghost_track_defer_max_s=45.0)
        for flag, want in ((False, "ghost_track_deferred"), (True, "far_alias_suppressed")):
            n = _node(**ghost, **({**ON, "far_alias_suppress_enabled": flag}))
            n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
            n.tracks[17] = _track((CONF_888[0] + 0.5, CONF_888[1]), closest=6.0, obs=1, q_obs=0)
            self.assertTrue(_alias(n, 17))
            self.assertEqual([name for name, _ in n.events], [want])

    def test_tick_inspects_true_far_target_not_far_alias(self):
        from test_alias_suppression import _make_autopilot
        n = _make_autopilot()
        for k, v in ON.items():
            setattr(n, k, v)
        n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
        n.tracks[892] = _track((CONF_888[0] + 0.40, CONF_888[1]), closest=7.5, obs=2, q_obs=0, stamps=(108.0, 109.5))
        n.tracks[42] = _track((3.0, 6.0), closest=7.0, obs=2, q_obs=0, stamps=(108.0, 109.0))
        n.approach = Mock(return_value=np.array([2.0, 6.0]))
        n.tick()
        self.assertEqual([kw["id"] for name, kw in n.events if name == "inspection"], [42])
        self.assertEqual([kw["id"] for name, kw in n.events if name == "far_alias_suppressed"], [892])


GHOST = dict(ghost_track_confirm_guard=True, ghost_track_min_obs=2, ghost_track_min_range_m=3.5,
             ghost_track_confirmed_radius_m=1.0, ghost_track_defer_max_s=45.0)


class _Clock:
    def __init__(self, t=110.0):
        self.t = float(t)

    def __call__(self):
        return self.t


@unittest.skipUnless(HAS_AP, "autopilot needs rclpy/tf2_ros (Noble)")
class FarAliasAstraFixes(unittest.TestCase):
    """Astra REJECT findings on 254bc86 (B #1 unmeasured range, B #2 lost 45 s recheck / ping-pong / reinit)."""

    def _node(self, *, ghost=False, flag=True, **extra):
        n = _node(**{**(GHOST if ghost else {}), **ON, "far_alias_suppress_enabled": flag, **extra})
        n.clock = _Clock()
        n.now = n.clock
        n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
        return n

    def _reasons(self, n):
        return [kw["reason"] for name, kw in n.events if name == "far_alias_released"]

    # -- B #1: only a finite measured range counts -------------------------------------------------------------
    def test_inf_tf_failure_and_missing_range_never_suppressed(self):
        for closest in (float("inf"), float("nan"), None):
            n = self._node()
            tr = n.tracks[30] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=1, q_obs=0)
            if closest is None:
                tr.pop("closest")
            else:
                tr["closest"] = closest
            self.assertFalse(_alias(n, 30), closest)
            self.assertEqual(n.events, [], closest)
            self.assertEqual(getattr(n, "_far_alias_latched", {}), {}, closest)
            self.assertNotIn(30, getattr(n, "_ghost_defer_since", {}), closest)

    def test_latched_track_losing_its_range_is_released_for_good(self):
        n = self._node()
        tr = n.tracks[31] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=2, q_obs=0)
        self.assertTrue(_alias(n, 31))
        tr["closest"] = float("inf")                                   # TF failure on reseed / re-init
        self.assertFalse(_alias(n, 31))
        tr["closest"] = 6.0                                            # measured again, far: stays released
        self.assertFalse(_alias(n, 31))
        self.assertEqual(self._reasons(n), ["unmeasured"])
        rel = [kw for name, kw in n.events if name == "far_alias_released"][0]
        self.assertIsNone(rel["closest_m"])                            # never +inf in events.jsonl
        json.dumps([kw for _, kw in n.events], allow_nan=False)

    # -- B #2: bounded suppression on the shared Fix G clock ---------------------------------------------------
    def test_real_neighbour_075m_is_rechecked_like_off(self):
        """0.75 m real marker, one far sighting, no new observations: ON releases at the same 45 s as OFF."""
        for ghost in (False, True):
            out = {}
            for flag in (False, True):
                n = self._node(ghost=ghost, flag=flag)
                n.tracks[32] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=1, q_obs=0)
                seq = []
                for t in (110.0, 130.0, 154.9, 155.0, 170.0, 400.0):
                    n.clock.t = t
                    seq.append(_alias(n, 32))
                out[flag] = seq
            if ghost:
                self.assertEqual(out[True], out[False])
                self.assertEqual(out[True], [True, True, True, False, False, False])
            else:
                self.assertEqual(out[False], [False] * 6)              # no guard at all when OFF
                self.assertEqual(out[True], [True, True, True, False, False, False])

    def test_clock_backward_075m_never_stretches_the_bound(self):
        """Astra (1d8bf54, autopilot.py:129): 0.75 m real neighbour, closest 6 m. Normal ROS clock: B releases
        at exactly 45 s. Clock reset after the latch (120 -> 0): B releases AT the reset ('clock_backward') and,
        from then on, never suppresses a sighting that B OFF accepts. The shared Fix G start (single sighting)
        is re-anchored as expired, so Fix G does not defer the track again while the clock catches up."""
        monotone = (110.0, 154.9, 155.0, 160.0)
        reset = (110.0, 120.0, 0.0, 44.9, 45.0, 120.0, 154.9, 155.0)
        for obs, ghost in ((3, False), (3, True), (1, True)):
            runs = {}
            for flag in (False, True):
                for name, ts in (("monotone", monotone), ("reset", reset)):
                    n = self._node(ghost=ghost, flag=flag)
                    n.tracks[42] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=obs, q_obs=0)
                    seq = []
                    for t in ts:
                        n.clock.t = t
                        seq.append(_alias(n, 42))
                    runs[(flag, name)] = (seq, n)
            ctx = dict(obs=obs, ghost=ghost)
            self.assertEqual(runs[(True, "monotone")][0], [True, True, False, False], ctx)   # exactly 45 s
            rel = [kw for name, kw in runs[(True, "monotone")][1].events if name == "far_alias_released"]
            self.assertEqual([(kw["reason"], kw["held_s"]) for kw in rel], [("timeout", 45.0)], ctx)
            seq_on, n_on = runs[(True, "reset")]
            self.assertEqual(seq_on, [True, True] + [False] * 6, ctx)                        # released at the reset
            self.assertEqual(self._reasons(n_on), ["clock_backward"], ctx)
            self.assertIn(42, n_on._far_alias_released, ctx)
            seq_off = runs[(False, "reset")][0]
            for i, (on, off) in enumerate(zip(seq_on, seq_off)):
                if i >= 2:
                    self.assertLessEqual(on, off, (ctx, i))                                  # never stricter than OFF
            if ghost and obs == 1:
                g_rel = [kw for name, kw in n_on.events if name == "ghost_track_released"]
                self.assertEqual([kw["reason"] for kw in g_rel], ["clock_backward"], ctx)
                self.assertEqual(n_on._ghost_defer_since[42], 0.0 - 45.0, ctx)              # expired, re-anchored
            json.dumps([kw for _, kw in n_on.events], allow_nan=False)

    # Astra (afe6339, autopilot.py:131): partial / repeated steps back of the ROS clock (scenarios of bl2-clock.py).
    CLOCK_SCENARIOS = {
        "monotone": (110.0, 120.0, 154.999, 155.0, 156.0),
        "reset": (110.0, 120.0, 0.0, 44.999, 45.0, 100.0, 120.0, 155.0),
        "partial_backward": (110.0, 150.0, 120.0, 125.0, 140.0, 154.999, 155.0),
        "exact_start": (110.0, 150.0, 110.0, 115.0, 154.999, 155.0),
        "repeated_partial": (110.0,) + (150.0, 120.0) * 6 + (125.0, 140.0, 155.0),
        "second_reset": (110.0, 120.0, 100.0, 101.0, 90.0, 99.0, 100.0, 120.0),
        "reset_after_timeout": (110.0, 155.0, 120.0, 154.999, 155.0),
    }

    def _clock_run(self, ts, *, flag, ghost, obs):
        n = self._node(ghost=ghost, flag=flag)
        n.tracks[44] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=obs, q_obs=0)
        seq = []
        for t in ts:
            n.clock.t = t
            seq.append(bool(_alias(n, 44)))
        return seq, n

    def test_partial_and_repeated_clock_steps_back_never_extend_the_hold(self):
        """0.75 m real neighbour (closest 6 m): with B on, the track is held only while the ROS clock has run
        forward < 45 s since the hold began and never stepped back; the first step back below the previous
        evaluated time (110 -> 150 -> 120, 150 <-> 120, a second reset, a step back after the timeout) releases it
        for good ('clock_backward'), for B (3 sightings) and for Fix G (1 sighting) alike."""
        for name, ts in self.CLOCK_SCENARIOS.items():
            for obs, ghost in ((3, False), (3, True), (1, True)):
                ctx = dict(scenario=name, obs=obs, ghost=ghost)
                seq, n = self._clock_run(ts, flag=True, ghost=ghost, obs=obs)
                fwd = 0.0
                stepped_back = False
                released_at = None
                for i, (t, held) in enumerate(zip(ts, seq)):
                    if i:
                        fwd += max(0.0, t - ts[i - 1])
                        stepped_back = stepped_back or t < ts[i - 1]
                    if held:
                        self.assertIsNone(released_at, (ctx, i))       # a release is never undone
                        self.assertLess(fwd, 45.0, (ctx, i))           # forward ROS time since the hold began
                        self.assertFalse(stepped_back, (ctx, i))       # never held across a step back
                    elif released_at is None and i:
                        released_at = i
                self.assertTrue(seq[0], ctx)
                json.dumps([kw for _, kw in n.events], allow_nan=False)
                if name in ("partial_backward", "exact_start", "repeated_partial", "second_reset"):
                    back_i = next(i for i in range(1, len(ts)) if ts[i] < ts[i - 1])
                    self.assertEqual(seq[back_i:], [False] * (len(ts) - back_i), ctx)
                if obs == 3:
                    reasons = self._reasons(n)
                    want = ["timeout"] if name in ("monotone", "reset_after_timeout") else ["clock_backward"]
                    self.assertEqual(reasons, want, ctx)
                if ghost and obs == 1:
                    g_rel = [kw["reason"] for nm, kw in n.events if nm == "ghost_track_released"]
                    want_g = ["timeout"] if name in ("monotone", "reset_after_timeout") else ["clock_backward"]
                    self.assertEqual(g_rel, want_g, ctx)

    def test_partial_step_back_values_match_astra_witness(self):
        """bl2-clock.json witnesses: 110 -> 150 -> 120 -> 155 was held until 155 (75 s forward); 150 <-> 120 held
        forever; Fix G re-deferred 1 sighting at 90 after releasing it at 100. Now all release at the first step
        back and stay released."""
        seq, _n = self._clock_run((110.0, 150.0, 120.0, 155.0), flag=True, ghost=False, obs=3)
        self.assertEqual(seq, [True, True, False, False])
        seq, _n = self._clock_run((110.0,) + (150.0, 120.0) * 6, flag=True, ghost=True, obs=3)
        self.assertEqual(seq, [True, True] + [False] * 11)
        seq, n = self._clock_run((110.0, 120.0, 100.0, 101.0, 90.0, 99.0), flag=True, ghost=True, obs=1)
        self.assertEqual(seq, [True, True, False, False, False, False])
        self.assertLessEqual(n._ghost_defer_since[44], 99.0 - 45.0)    # expired in the current epoch

    def test_b_off_clock_steps_match_flag_absent(self):
        """B OFF: Fix G (and everything else) is untouched by the clock-epoch tracking: same decisions, events and
        state as with the flag absent, and no epoch state is created."""
        for name, ts in self.CLOCK_SCENARIOS.items():
            for obs, ghost in ((3, False), (3, True), (1, True)):
                seq_off, n_off = self._clock_run(ts, flag=False, ghost=ghost, obs=obs)
                n_abs = _node(**(GHOST if ghost else {}))
                n_abs.clock = _Clock()
                n_abs.now = n_abs.clock
                n_abs.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
                n_abs.tracks[44] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=obs, q_obs=0)
                seq_abs = []
                for t in ts:
                    n_abs.clock.t = t
                    seq_abs.append(bool(_alias(n_abs, 44)))
                ctx = dict(scenario=name, obs=obs, ghost=ghost)
                self.assertEqual(seq_off, seq_abs, ctx)
                self.assertEqual(n_off.events, n_abs.events, ctx)
                self.assertEqual(getattr(n_off, "_ghost_defer_since", None), getattr(n_abs, "_ghost_defer_since", None), ctx)
                for attr in ("_far_alias_clock_epoch", "_far_alias_clock_last", "_far_alias_since_epoch"):
                    self.assertFalse(hasattr(n_off, attr), (ctx, attr))

    @unittest.skipUnless(_REF_SOL, "set FAR_ALIAS_REF_SOL to a 4452097 woo_solution dir")
    def test_b_off_clock_steps_match_4452097(self):
        ref = _load_ref_autopilot()
        for name, ts in self.CLOCK_SCENARIOS.items():
            for obs, ghost in ((3, False), (3, True), (1, True), (1, False)):
                seq_off, n_off = self._clock_run(ts, flag=False, ghost=ghost, obs=obs)
                n_ref = _node(**(GHOST if ghost else {}))
                n_ref.clock = _Clock()
                n_ref.now = n_ref.clock
                n_ref.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
                n_ref.tracks[44] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=obs, q_obs=0)
                seq_ref = []
                for t in ts:
                    n_ref.clock.t = t
                    seq_ref.append(bool(ref._check_confirmed_alias(n_ref, 44)))
                ctx = dict(scenario=name, obs=obs, ghost=ghost)
                self.assertEqual(seq_off, seq_ref, ctx)
                self.assertEqual(n_off.events, n_ref.events, ctx)

    # Astra (f026398, autopilot.py:58 / 1641; b-l2/clock.json strict_priority_reset, fixed_tracks_strict_priority):
    # the step back is seen ONLY by an evaluation that the 0.35 m pass 1 returns from early.
    PASS1_TS = (110.0, 150.0) + (120.0, 150.0) * 6 + (155.0,)
    PASS1_TICKS = tuple(range(2, len(PASS1_TS) - 1, 2))               # the 120 s evaluations

    def _pass1_run(self, mode, *, flag, obs, closest, ref=None):
        """mode 'moving': the held track itself is estimated 0.34 m from the confirmed marker at the 120 s ticks;
        'fixed': a second track 0.34 m away is the only one evaluated at those ticks."""
        if flag is None:
            n = _node(**GHOST)
            n.clock = _Clock()
            n.now = n.clock
            n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
        else:
            n = self._node(ghost=True, flag=flag)
        far, near = (CONF_888[0] + 0.75, CONF_888[1]), (CONF_888[0] + 0.34, CONF_888[1])
        n.tracks[44] = _track(far, closest=closest, obs=obs, q_obs=0)
        n.tracks[45] = _track(near, closest=6.0, obs=3, q_obs=0)
        fn = ref._check_confirmed_alias if ref is not None else ap_mod._check_confirmed_alias
        rows = []
        for i, t in enumerate(self.PASS1_TS):
            n.clock.t = t
            mid = 44
            if i in self.PASS1_TICKS:
                if mode == "moving":
                    _set_pos(n.tracks[44], near)
                else:
                    mid = 45
            elif mode == "moving":
                _set_pos(n.tracks[44], far)
            rows.append((t, mid, i in self.PASS1_TICKS, bool(fn(n, mid))))
        return rows, n

    def test_step_back_seen_only_by_the_035m_pass_still_releases(self):
        """110 -> 150, then 120 <-> 150 six times, 155. Before: pass 1 returned before the clock was sampled, so the
        0.75 m hold saw 150 s forever and ran to 155 (225 s of forward ROS time). Now every B-on evaluation samples
        the clock first: the first 0.75 m evaluation after a 120 s tick releases the hold for good, for B
        (3 sightings, 6 m) and Fix G (1 sighting, 4 m). The 0.35 m pass 1 itself is unchanged."""
        for mode in ("moving", "fixed"):
            for label, obs, closest, event in (("B", 3, 6.0, "far_alias_released"),
                                               ("FixG", 1, 4.0, "ghost_track_released")):
                ctx = dict(mode=mode, arm=label)
                rows, n = self._pass1_run(mode, flag=True, obs=obs, closest=closest)
                far_rows = [r for r in rows if not r[2]]
                self.assertEqual([r[3] for r in far_rows], [True, True] + [False] * (len(far_rows) - 2), ctx)
                self.assertTrue(all(r[3] for r in rows if r[2]), ctx)         # pass 1 suppression as before
                rel = [kw for nm, kw in n.events if nm == event and kw["id"] == 44]
                self.assertEqual([kw["reason"] for kw in rel], ["clock_backward"], ctx)
                self.assertGreaterEqual(n._far_alias_clock_epoch, 6, ctx)     # every 120 s tick counted
                json.dumps([kw for _, kw in n.events], allow_nan=False)

    def test_step_back_seen_only_by_the_035m_pass_b_off_unchanged(self):
        """B OFF: the entry sampling is not evaluated; same decisions and events as the flag absent (and as 4452097
        when FAR_ALIAS_REF_SOL is set), no epoch state."""
        ref = _load_ref_autopilot() if _REF_SOL else None
        for mode in ("moving", "fixed"):
            for obs, closest in ((3, 6.0), (1, 4.0)):
                ctx = dict(mode=mode, obs=obs)
                off, n_off = self._pass1_run(mode, flag=False, obs=obs, closest=closest)
                absent, n_abs = self._pass1_run(mode, flag=None, obs=obs, closest=closest)
                self.assertEqual((off, n_off.events), (absent, n_abs.events), ctx)
                for attr in ("_far_alias_clock_epoch", "_far_alias_clock_last", "_far_alias_since_epoch"):
                    self.assertFalse(hasattr(n_off, attr), (ctx, attr))
                if ref is not None:
                    old, n_old = self._pass1_run(mode, flag=None, obs=obs, closest=closest, ref=ref)
                    self.assertEqual((off, n_off.events), (old, n_old.events), ctx)

    def test_clock_backward_before_latch_never_latches(self):
        """A Fix G start seeded at t=110 and a clock reset to 0 before B ever latched: B never latches."""
        n = self._node(ghost=True)
        n._ghost_defer_since = {43: 110.0}
        n.clock.t = 0.0
        n.tracks[43] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertFalse(_alias(n, 43))
        self.assertFalse(any(name == "far_alias_suppressed" for name, _ in n.events))
        self.assertEqual(getattr(n, "_far_alias_latched", {}), {})
        self.assertEqual(n._ghost_defer_since[43], 110.0)

    def test_ttl_shares_an_earlier_fix_g_clock_and_is_capped_by_it(self):
        n = self._node(ghost=True)
        n._ghost_defer_since = {33: 100.0}                              # Fix G started deferring at t=100
        n.tracks[33] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertTrue(_alias(n, 33))
        self.assertEqual(n._ghost_defer_since[33], 100.0)               # never restarted by B
        n.clock.t = 145.0
        self.assertFalse(_alias(n, 33))
        self.assertEqual(self._reasons(n), ["timeout"])
        n2 = self._node(ghost=True, far_alias_max_suppress_s=120.0, ghost_track_defer_max_s=20.0)
        n2.tracks[34] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertTrue(_alias(n2, 34))
        n2.clock.t = 130.0
        self.assertFalse(_alias(n2, 34))                                # capped by ghost_track_defer_max_s
        n3 = self._node(ghost=True)
        n3._ghost_defer_since = {35: 50.0}                              # shared clock already ran out
        n3.tracks[35] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertFalse(_alias(n3, 35))
        self.assertFalse(any(name == "far_alias_suppressed" for name, _ in n3.events))

    def test_ghost_released_track_is_never_latched(self):
        n = self._node(ghost=True)
        n._released_ghost_tracks = {36}
        n.tracks[36] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertFalse(_alias(n, 36))
        self.assertEqual(n.events, [])

    def test_no_clock_never_suppresses(self):
        for clock in (lambda: float("nan"), lambda: "x", None):
            n = self._node()
            if clock is None:
                del n.now
            else:
                n.now = clock
            n.tracks[37] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
            self.assertFalse(_alias(n, 37))
            self.assertEqual(n.events, [])

    def test_multi_confirmed_ping_pong_blocked(self):
        n = self._node()
        conf_b = (CONF_888[0] + 2.2, CONF_888[1])
        n.tracks[889] = _track(conf_b, confirmed=True, closest=0.9, obs=60, q_obs=60)
        tr = n.tracks[38] = _track((CONF_888[0] + 0.9, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertTrue(_alias(n, 38))
        self.assertEqual(n._far_alias_latched, {38: 888})
        for x in (1.3, 1.35, 1.1, 0.9, 1.3):                            # drifts between the two confirmed markers
            _set_pos(tr, (CONF_888[0] + x, CONF_888[1]))
            self.assertFalse(_alias(n, 38), x)
        self.assertEqual([(name, kw.get("confirmed_id"), kw.get("reason")) for name, kw in n.events],
                         [("far_alias_suppressed", 888, None), ("far_alias_released", 888, "radius")])
        self.assertEqual(n._far_alias_latched, {})

    def test_idle_release_matches_fix_g_off(self):
        """Idle releases B for good; afterwards the track is decided exactly as with B OFF (Fix G only)."""
        steps = ((110.0, False), (120.0, True), (125.0, False), (160.0, False))
        out = {}
        for flag in (False, True):
            n = self._node(ghost=True, flag=flag)
            n.tracks[39] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=1, q_obs=0)
            seq = []
            for t, idle in steps:
                n.clock.t, n._idle_plan_empty = t, idle
                seq.append(_alias(n, 39))
            out[flag] = seq
            if flag:
                self.assertEqual(self._reasons(n), ["no_other_work"])
                self.assertIn(39, n._far_alias_released)
        self.assertEqual(out[True], out[False])
        self.assertEqual(out[True], [True, False, True, False])

    def test_track_reinit_releases_and_never_relatches(self):
        n = self._node()
        tr = n.tracks[40] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=0)
        self.assertTrue(_alias(n, 40))
        Autopilot._reset_r1_fallback_state(n, tr, clear_close_obs=True, new_anchor=None)   # reseed: gen 0 -> 1
        self.assertFalse(_alias(n, 40))
        self.assertEqual(self._reasons(n), ["reinit"])
        self.assertFalse(_alias(n, 40))
        # a quality-observed track that is reseeded (quality cleared, TF failure: closest=+inf) stays eligible
        # for inspection: never latched, neither at +inf nor once measured far again.
        tr2 = n.tracks[41] = _track((CONF_888[0] + 0.75, CONF_888[1]), closest=6.0, obs=3, q_obs=1)
        self.assertFalse(_alias(n, 41))
        tr2["quality_points"].clear()
        tr2["closest"] = float("inf")
        Autopilot._reset_r1_fallback_state(n, tr2, clear_close_obs=True, new_anchor=None)
        self.assertFalse(_alias(n, 41))
        tr2["closest"] = 6.5
        self.assertFalse(_alias(n, 41))
        self.assertFalse(any(name == "far_alias_suppressed" and kw["id"] == 41 for name, kw in n.events))


def _load_ref_autopilot():
    path = Path(_REF_SOL) / "ws_src" / "autopilot_package" / "autopilot_package" / "autopilot.py"
    spec = importlib.util.spec_from_file_location("ref4452097_autopilot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _random_world(rng):
    """Random tracks around a few confirmed markers, biased into the 0.2..1.5 m / 3..9 m band."""
    tracks = {}
    centres = [(rng.uniform(0, 12), rng.uniform(0, 8)) for _ in range(rng.randint(0, 3))]
    for i, c in enumerate(centres):
        tracks[100 + i] = _track(c, confirmed=True, closest=rng.uniform(0.5, 2.5),
                                 obs=rng.randint(3, 60), q_obs=rng.choice((3, 10, 20, 60)))
    for j in range(rng.randint(1, 5)):
        base = rng.choice(centres) if centres and rng.random() < 0.8 else (rng.uniform(0, 12), rng.uniform(0, 8))
        ang, d = rng.uniform(0, 2 * math.pi), rng.choice((0.1, 0.3, 0.36, 0.45, 0.6, 0.95, 1.1, 1.3, 2.5))
        q = rng.choice((0, 0, 0, 1, 5))
        tracks[200 + j] = _track((base[0] + d * math.cos(ang), base[1] + d * math.sin(ang)),
                                 closest=rng.choice((1.0, 2.2, 3.9, 4.2, 4.5, 4.6, 6.0, 8.2)),
                                 obs=rng.randint(1, 8), q_obs=q, stamps=(rng.uniform(80, 109.9),))
    return tracks


def _decisions(node_factory, alias_fn, cand_fn, tracks, seq):
    n = node_factory()
    n.tracks = {k: dict(v) for k, v in tracks.items()}
    out = []
    for mid in seq:
        out.append((mid, bool(alias_fn(n, mid)), cand_fn(n, mid, n.tracks[mid], 110.0)))
    return out, [(name, sorted(kw.items())) for name, kw in n.events]


@unittest.skipUnless(HAS_AP, "autopilot needs rclpy/tf2_ros (Noble)")
class FarAliasOffEquivalence(unittest.TestCase):
    GHOST = dict(ghost_track_confirm_guard=True, ghost_track_min_obs=2, ghost_track_min_range_m=3.5,
                 ghost_track_confirmed_radius_m=1.0, ghost_track_defer_max_s=45.0)

    def _battery(self, ref_alias, ref_cand, new_flags):
        rng = random.Random(20261210)
        n_cases = 0
        for _ in range(400):
            tracks = _random_world(rng)
            seq = sorted(tracks) * 2
            for ghost in (False, True):
                g = self.GHOST if ghost else {}
                got = _decisions(lambda: _node(**g, **new_flags), ap_mod._check_confirmed_alias,
                                 lambda n, m, t, now: Autopilot._approach_candidate_state(n, m, t, now), tracks, seq)
                ref = _decisions(lambda: _node(**g), ref_alias, ref_cand, tracks, seq)
                self.assertEqual(got, ref)
                n_cases += len(seq)
        return n_cases

    def test_off_never_evaluates_the_pass(self):
        with patch.object(ap_mod, "_far_alias_pass", side_effect=AssertionError("evaluated while OFF")):
            for flags in ({}, {"far_alias_suppress_enabled": False}, {**ON, "far_alias_suppress_enabled": False}):
                n = _node(**flags)
                n.tracks[888] = _track(CONF_888, confirmed=True, closest=0.82, obs=60, q_obs=60)
                n.tracks[892] = _track((CONF_888[0] + 0.40, CONF_888[1]), closest=7.5, obs=2, q_obs=0)
                self.assertFalse(_alias(n, 892))
                self.assertEqual(n.events, [])
                self.assertFalse(hasattr(n, "_far_alias_latched"))

    def test_off_matches_flag_absent(self):
        """Within this tree: flag absent == flag False (incl. all far_alias_* params set) on 400 random worlds."""
        def absent_alias(n, mid):
            return ap_mod._check_confirmed_alias(n, mid)
        cases = self._battery(absent_alias,
                              lambda n, m, t, now: Autopilot._approach_candidate_state(n, m, t, now),
                              {**ON, "far_alias_suppress_enabled": False})
        self.assertGreater(cases, 2000)

    @unittest.skipUnless(_REF_SOL, "set FAR_ALIAS_REF_SOL to a 4452097 woo_solution dir")
    def test_off_matches_4452097_autopilot(self):
        ref = _load_ref_autopilot()
        self.assertFalse(hasattr(ref, "_far_alias_pass"))
        cases = self._battery(ref._check_confirmed_alias,
                              lambda n, m, t, now: ref.Autopilot._approach_candidate_state(n, m, t, now),
                              {**ON, "far_alias_suppress_enabled": False})
        print(f"[FAR-ALIAS-OFF-EQ] decisions compared vs 4452097: {cases}", flush=True)


@unittest.skipUnless(HAS_DA, "demo_autopilot needs rclpy")
class FarAliasNodeConfig(unittest.TestCase):
    def _make(self, *params):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args = ["--ros-args", "-p", f"output_dir:={tmp.name}", "-p", "autostart:=false"]
        for kv in params:
            args += ["-p", kv]
        rclpy.init(args=args)
        return da.DemoAutopilot()

    def test_defaults_off(self):
        try:
            n = self._make()
            self.assertEqual({k: getattr(n, k) for k in FAR_ALIAS_PARAMS}, FAR_ALIAS_PARAMS)
            n.destroy_node()
        finally:
            rclpy.shutdown()

    def test_off_ignores_invalid_values(self):
        try:
            n = self._make("far_alias_radius_m:=-1.0", "far_alias_release_range_m:=9.0",
                           "far_alias_max_suppress_s:=-1.0")
            self.assertFalse(n.far_alias_suppress_enabled)
            n.destroy_node()
        finally:
            rclpy.shutdown()

    def test_on_rejects_invalid_values(self):
        for bad in ("far_alias_radius_m:=0.30", "far_alias_release_range_m:=5.0",
                    "far_alias_release_radius_m:=0.9", "far_alias_release_quality_obs:=0",
                    "far_alias_max_suppress_s:=0.0", "far_alias_max_suppress_s:=-1.0",
                    "far_alias_max_suppress_s:=.inf", "far_alias_max_suppress_s:=.nan"):
            try:
                with self.assertRaises(ValueError, msg=bad):
                    self._make("far_alias_suppress_enabled:=true", bad)
            finally:
                rclpy.shutdown()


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


@unittest.skipUnless(HAS_DA and _REF_SOL, "set FAR_ALIAS_REF_SOL to a 4452097 woo_solution dir (Noble)")
class FarAliasSchemaException(unittest.TestCase):
    """OFF vs 4452097: declared params and run_args.json differ only by the hard3 keys (7 far_alias_*, 3 item C
    nflb_latency_order_*, ...; test_v11a13_f1r.HARD3_PARAMS), all at their defaults."""

    @staticmethod
    def _probe(sol):
        with tempfile.TemporaryDirectory() as out:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            env["PYTHONPATH"] = os.pathsep.join(
                [str(Path(sol) / s) for s in ("demo", "ws_src/osp_tb4", "ws_src/autopilot_package")]
                + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and "woo_solution" not in p])
            r = subprocess.run([sys.executable, "-B", "-c", _SCHEMA_PROBE, str(sol), out],
                               capture_output=True, text=True, env=env, timeout=300)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("SCHEMA ")]
            assert r.returncode == 0 and line, (r.returncode, r.stderr[-2000:])
            return json.loads(line[-1][len("SCHEMA "):])

    def test_off_schema_differs_only_by_far_alias_keys(self):
        ref, new = self._probe(_REF_SOL), self._probe(DEMO_DIR.parent)
        from test_v11a13_f1r import HARD3_PARAMS  # item B + item C (+ later hard3) keys on the same branch
        self.assertEqual({k: HARD3_PARAMS[k] for k in FAR_ALIAS_PARAMS}, FAR_ALIAS_PARAMS)
        expected = HARD3_PARAMS
        self.assertEqual({k: v for k, v in new["params"].items() if k not in ref["params"]}, expected)
        self.assertEqual({k: v for k, v in new["params"].items() if k in ref["params"]}, ref["params"])
        self.assertEqual(set(ref["params"]) - set(new["params"]), set())
        self.assertEqual({k: v for k, v in new["run_args"].items() if k not in ref["run_args"]}, expected)
        self.assertEqual({k: v for k, v in new["run_args"].items() if k in ref["run_args"]}, ref["run_args"])
        self.assertEqual((new["timers"], new["started"]), (ref["timers"], ref["started"]))
        print(f"[FAR-ALIAS-SCHEMA] params ref={len(ref['params'])} new={len(new['params'])} "
              f"run_args ref={len(ref['run_args'])} new={len(new['run_args'])} timers={new['timers']}", flush=True)


if __name__ == "__main__":
    unittest.main()
