"""Item C: deterministic work budget for the NFLB min-latency order (flag `latency_order_deterministic_enabled`).

4452097 stops `optimize_min_latency_order` on host wall-clock deadlines (8 ms PREFIX, 12.5 ms x2 LFO seeds,
25 ms unbudgeted/verify order), so the PREFIX/TAIL split and the first NFLB stop depend on host CPU speed and
load. The flag (default OFF) replaces the deadline by a deterministic count of evaluated moves.

  * OFF: every call site passes exactly `max_wall_ms=<nominal>` as before and the wall-clock body of
    `optimize_min_latency_order` is byte-identical to 4452097 (source hash below); no new event fields.
  * ON: same moves / acceptance / iteration cap / stop points, only the stop test differs; output is
    independent of the host clock (fake slow / fast / frozen clocks give identical orders).
  * ON quality: objective <= the wall-clock result of the same call (the wall path is a truncation of the
    same search trajectory); with a huge budget it equals the frozen-clock (converged) result.
  * Safety ceiling: bounded wall time, reported via stats["safety_hit"].
"""
import hashlib
import inspect
import math
import os
import random
import sys
import time
import unittest
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for _p in (DEMO_DIR, WS_SRC_DIR / "osp_tb4"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nflb_sweep as ns  # noqa: E402
from nflb_sweep import NflbSweepPlanner, optimize_min_latency_order  # noqa: E402

# sha256 of the 4452097 `optimize_min_latency_order` source (inspect.getsource) - the OFF path must not move.
REF_4452097_FN_SHA256 = "8e0a6a2a6a244b359e12e43ad4ae11e4eb810b333321b35009e461d74afbd3ac"
# Lines added by Item C to that function (signature params, docstring paragraph, dispatch block).
ITEMC_ADDED_BLOCK_START = "    `work_budget is None` (default) runs exactly that wall-clock path."
ITEMC_ADDED_PARAMS = (
    "    work_budget: Optional[int] = None,\n",
    "    safety_wall_ms: Optional[float] = None,\n",
    "    stats: Optional[dict] = None,\n",
)
# Lines added by L3 (turn-aware leg cost): two signature params and the dispatch block ahead of Item C's.
L3_ADDED_PARAMS = (
    "    start_extra_s: Optional[Sequence[float] | np.ndarray] = None,\n",
    "    pair_extra_s: Optional[np.ndarray] = None,\n",
)
L3_DISPATCH = (
    "    if start_extra_s is not None or pair_extra_s is not None:\n"
    "        if start_extra_s is None or pair_extra_s is None:\n"
    "            raise ValueError(\"start_extra_s and pair_extra_s must be given together\")\n"
    "        return _optimize_min_latency_order_turn_aware(\n"
    "            seed_order, start_dists, pair_dists, weights,\n"
    "            stop_fixed_s=stop_fixed_s, travel_s_per_m=travel_s_per_m, budget_s=budget_s,\n"
    "            max_iters=max_iters, max_wall_ms=max_wall_ms, heartbeat=heartbeat,\n"
    "            work_budget=work_budget, safety_wall_ms=safety_wall_ms, stats=stats,\n"
    "            start_extra_s=start_extra_s, pair_extra_s=pair_extra_s,\n"
    "        )\n"
)


class FakeClock:
    """`time` stand-in for nflb_sweep: perf_counter advances by `step` seconds per call (0 = frozen)."""

    def __init__(self, step):
        self.step = float(step)
        self.t = 1000.0
        self.calls = 0

    def perf_counter(self):
        self.calls += 1
        self.t += self.step
        return self.t

    def __getattr__(self, name):
        return getattr(time, name)


class _ClockPatch:
    def __init__(self, clock):
        self.clock = clock

    def __enter__(self):
        self.saved = ns.time
        ns.time = self.clock
        return self.clock

    def __exit__(self, *exc):
        ns.time = self.saved
        return False


def _instance(rng, m, n=None, budgeted=False):
    n = n or m
    pts = [(rng.uniform(0, 14), rng.uniform(0, 9)) for _ in range(n)]
    rob = (rng.uniform(0, 14), rng.uniform(0, 9))
    sd = np.array([math.hypot(p[0] - rob[0], p[1] - rob[1]) * rng.uniform(1.0, 1.4) for p in pts])
    pd = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                pd[i, j] = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) * rng.uniform(1.0, 1.3)
    pd = 0.5 * (pd + pd.T)
    w = np.array([rng.choice([0.25, 1.0, 2.5, 4.0]) * rng.randint(1, 6) for _ in range(n)])
    seed = list(range(n))[:m]
    rng.shuffle(seed)
    bud = None
    if budgeted:
        t = 10.0 + 3.5 * sd[seed[0]] + sum(10.0 + 3.5 * pd[a, b] for a, b in zip(seed, seed[1:]))
        bud = t * rng.uniform(1.0, 1.3)
    return seed, sd, pd, w, bud


def _lat(order, sd, pd, w, fixed=10.0, spm=3.5):
    t = fixed + spm * sd[order[0]]
    lat = w[order[0]] * t
    for a, b in zip(order, order[1:]):
        t += fixed + spm * pd[a, b]
        lat += w[b] * t
    return lat


def _battery(count=60, seed=20261210):
    rng = random.Random(seed)
    out = []
    for k in range(count):
        m = rng.choice([6, 9, 12, 14, 17, 21, 24, 28, 32])
        out.append(_instance(rng, m, n=m + rng.choice([0, 0, 3]), budgeted=(k % 3 == 0)))
    return out


class OffEquivalence(unittest.TestCase):
    def test_wall_clock_body_is_4452097(self):
        src = inspect.getsource(ns.optimize_min_latency_order)
        for line in ITEMC_ADDED_PARAMS + L3_ADDED_PARAMS:
            self.assertEqual(src.count(line), 1, line)
            src = src.replace(line, "", 1)
        head, rest = src.split(ITEMC_ADDED_BLOCK_START, 1)
        doc_tail, body = rest.split('    """\n', 1)
        self.assertIn("_optimize_min_latency_order_work_budget", doc_tail)
        self.assertIn("_optimize_min_latency_order_turn_aware", doc_tail)
        self.assertTrue(body.startswith(L3_DISPATCH), body[:400])
        body = body[len(L3_DISPATCH):]
        dispatch, body = body.split("    m = len(seed_order)\n", 1)
        self.assertTrue(dispatch.startswith("    if work_budget is not None:\n"), dispatch)
        self.assertEqual(dispatch.count("\n"), 7, dispatch)
        ref_like = head.rstrip("\n") + "\n" + '    """\n' + "    m = len(seed_order)\n" + body
        self.assertEqual(hashlib.sha256(ref_like.encode()).hexdigest(), REF_4452097_FN_SHA256)

    def test_planner_defaults_off_and_call_kwargs_unchanged(self):
        p = NflbSweepPlanner()
        self.assertFalse(p.latency_order_deterministic_enabled)
        self.assertEqual(p.last_latency_order_stats, [])
        for ms in (8.0, 12.5, 25.0):
            self.assertEqual(p._latency_order_kw(ms, "x"), {"max_wall_ms": ms})
        self.assertEqual(p.last_latency_order_stats, [])

    def test_off_ignores_invalid_values(self):
        p = NflbSweepPlanner(latency_order_units_per_ms=float("nan"), latency_order_safety_wall_ms=-1.0)
        self.assertEqual(p._latency_order_kw(8.0, "prefix"), {"max_wall_ms": 8.0})

    def test_on_rejects_invalid_values(self):
        for bad in (0.0, -5.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                NflbSweepPlanner(latency_order_deterministic_enabled=True, latency_order_units_per_ms=bad)
            with self.assertRaises(ValueError):
                NflbSweepPlanner(latency_order_deterministic_enabled=True, latency_order_safety_wall_ms=bad)

    def test_off_still_honours_wall_deadline(self):
        seed, sd, pd, w, _ = _instance(random.Random(7), 28)
        with _ClockPatch(FakeClock(1e-3)) as clk:   # 1 ms per perf_counter call
            optimize_min_latency_order(seed, sd, pd, w, max_wall_ms=8.0)
        self.assertLessEqual(clk.calls, 12)
        with _ClockPatch(FakeClock(0.0)) as clk0:
            optimize_min_latency_order(seed, sd, pd, w, max_wall_ms=8.0)
        self.assertGreater(clk0.calls, clk.calls)

    def test_call_sites_route_through_helper(self):
        src = (DEMO_DIR / "nflb_sweep.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("**self._latency_order_kw("), 4)
        for site in ('"prefix"', '"lfo_tsp"', '"lfo_greedy"', '"unbudgeted"'):
            self.assertIn(site + "),", src)
        self.assertNotIn("max_wall_ms=12.5,", src)
        self.assertIn('self._latency_order_kw(8.0 if self.latency_first_orienteering else 25.0, "prefix")', src)


class Determinism(unittest.TestCase):
    def test_det_ignores_host_clock(self):
        for seed, sd, pd, w, bud in _battery(40):
            outs = []
            for step in (0.0, 1e-6, 1e-3, 0.05):
                with _ClockPatch(FakeClock(step)):
                    st = {}
                    outs.append((optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=20000,
                                                            safety_wall_ms=1e12, stats=st), st["units"]))
            self.assertTrue(all(o == outs[0] for o in outs), outs)

    def test_det_repeatable_on_real_clock(self):
        for seed, sd, pd, w, bud in _battery(20, seed=5):
            a = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=60000, safety_wall_ms=5000.0)
            b = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=60000, safety_wall_ms=5000.0)
            self.assertEqual(a, b)

    def test_huge_budget_equals_frozen_wall_path(self):
        """Algorithm identity: unlimited work budget == wall-clock path with a frozen clock (max_iters only)."""
        for seed, sd, pd, w, bud in _battery(60, seed=11):
            with _ClockPatch(FakeClock(0.0)):
                ref = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, max_wall_ms=25.0)
                st = {}
                det = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=10**12,
                                                 safety_wall_ms=None, stats=st)
            self.assertEqual(det, ref)
            self.assertTrue(st["converged"])
            self.assertFalse(st["budget_hit"] or st["safety_hit"])

    def test_zero_budget_returns_seed_like_expired_deadline(self):
        seed, sd, pd, w, _ = _instance(random.Random(3), 15)
        with _ClockPatch(FakeClock(1.0)):
            ref = optimize_min_latency_order(seed, sd, pd, w, max_wall_ms=0.5)
        st = {}
        det = optimize_min_latency_order(seed, sd, pd, w, work_budget=0, safety_wall_ms=1000.0, stats=st)
        self.assertEqual(det, ref)
        self.assertEqual(det[0], [int(u) for u in seed])
        self.assertTrue(st["budget_hit"])

    def test_budget_monotone_objective(self):
        for seed, sd, pd, w, bud in _battery(25, seed=13):
            prev = None
            for b in (0, 500, 2000, 8000, 32000, 10**9):
                order, _ = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=b, safety_wall_ms=None)
                lat = _lat(order, sd, pd, w)
                if prev is not None:
                    self.assertLessEqual(lat, prev + 1e-6)
                prev = lat

    def test_budget_feasibility_preserved(self):
        for seed, sd, pd, w, bud in _battery(30, seed=17):
            if bud is None:
                continue
            _, est = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=10**9, safety_wall_ms=None)
            self.assertLessEqual(est, bud + 1e-6)


class Quality(unittest.TestCase):
    def test_default_budget_not_worse_than_wall_clock(self):
        """Default units/ms: objective <= the 4452097 wall-clock result on this host, at every nominal deadline."""
        upm = ns.LATENCY_ORDER_UNITS_PER_MS_DEFAULT
        for seed, sd, pd, w, bud in _battery(60, seed=19):
            for ms in (8.0, 12.5, 25.0):
                off, _ = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, max_wall_ms=ms)
                on, _ = optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=int(round(ms * upm)),
                                                   safety_wall_ms=1e9)
                self.assertLessEqual(_lat(on, sd, pd, w), _lat(off, sd, pd, w) + 1e-6)


class SafetyCeiling(unittest.TestCase):
    def test_fake_clock_safety_fires_and_is_reported(self):
        seed, sd, pd, w, _ = _instance(random.Random(23), 32)
        with _ClockPatch(FakeClock(1e-3)):
            st = {}
            optimize_min_latency_order(seed, sd, pd, w, work_budget=10**9, safety_wall_ms=20.0, stats=st)
        self.assertTrue(st["safety_hit"])
        self.assertFalse(st["converged"])

    def test_real_clock_wall_time_bounded(self):
        rng = random.Random(29)
        worst = 0.0
        for _ in range(6):
            seed, sd, pd, w, _ = _instance(rng, 32)
            st = {}
            t0 = time.perf_counter()
            optimize_min_latency_order(seed, sd, pd, w, work_budget=10**9, safety_wall_ms=30.0, stats=st)
            worst = max(worst, (time.perf_counter() - t0) * 1e3)
        # One check interval (a 2-opt row or an Or-opt block, <= ~1k units) plus setup is the only overshoot.
        self.assertLess(worst, 30.0 + 40.0)

    def test_default_budget_bounded_units(self):
        """With the default budget the worst unit count per call is fixed and host independent."""
        upm = ns.LATENCY_ORDER_UNITS_PER_MS_DEFAULT
        for seed, sd, pd, w, bud in _battery(30, seed=31):
            st = {}
            optimize_min_latency_order(seed, sd, pd, w, budget_s=bud, work_budget=int(12.5 * upm),
                                       safety_wall_ms=None, stats=st)
            m = len(seed)
            overshoot = m * m + 8 * m          # one check interval
            self.assertLessEqual(st["units"], int(12.5 * upm) + overshoot)


def _plan_grid():
    res = 0.05
    g = np.zeros((int(7.0 / res), int(12.0 / res)), dtype=np.int8)
    g[0, :] = g[-1, :] = 100
    g[:, 0] = g[:, -1] = 100
    for (x0, y0, x1, y1) in ((2.0, 2.0, 2.6, 2.6), (5.0, 4.0, 5.8, 4.5), (8.0, 1.5, 8.5, 2.3),
                             (9.5, 4.8, 10.2, 5.4), (3.5, 5.0, 4.0, 5.6), (6.5, 2.2, 7.0, 2.8)):
        g[int(y0 / res):int(y1 / res), int(x0 / res):int(x1 / res)] = 100
    return g, res


class PlannerLevel(unittest.TestCase):
    KW = dict(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, patch_weighting_enabled=True,
              latency_order_enabled=True, latency_first_orienteering=True, tier2_in_tail_enabled=True,
              verify_weak_seen_enabled=True)

    def _plan(self, clock_step, **extra):
        g, res = _plan_grid()
        p = NflbSweepPlanner(**self.KW, **extra)
        with _ClockPatch(FakeClock(clock_step)):
            tour = p.plan_tour(g, res, (0.0, 0.0, 0.0), (1.0, 1.0), remaining_time_s=300.0, now_s=300.0)
        return [(round(q.xy[0], 4), round(q.xy[1], 4), q.is_tail) for q in tour], p

    def test_on_tour_independent_of_clock(self):
        on = dict(latency_order_deterministic_enabled=True)
        t_frozen, p0 = self._plan(0.0, **on)
        t_slow, p1 = self._plan(5e-3, **on)
        self.assertGreater(len(t_frozen), 2)
        self.assertEqual(t_frozen, t_slow)
        self.assertTrue(p0.last_latency_order_stats)
        self.assertTrue({s["site"] for s in p0.last_latency_order_stats} <= {"prefix", "lfo_tsp", "lfo_greedy", "unbudgeted"})
        self.assertFalse(any(s["safety_hit"] for s in p0.last_latency_order_stats))

    def test_on_equals_off_on_frozen_clock_and_off_has_no_stats(self):
        t_off, p_off = self._plan(0.0)
        t_on, _ = self._plan(0.0, latency_order_deterministic_enabled=True)
        self.assertEqual(t_off, t_on)          # frozen OFF = converged; default budget converges here
        self.assertEqual(p_off.last_latency_order_stats, [])


class DerivedBudgetValidation(unittest.TestCase):
    """Astra C MEDIUM (ecb1257): every call-site work budget derived from units_per_ms must be a finite integer in
    [1, 2**53] at init; 1e308 used to pass init and raise OverflowError at the first 8 ms call, 0.001 gave 0."""

    BAD = (1e308, 1e300, 1e16, 2.0 ** 60, 0.001, 0.05, 1e-9)

    def test_helper(self):
        self.assertEqual(ns.LATENCY_ORDER_NOMINAL_MS, (8.0, 12.5, 25.0))
        self.assertEqual(ns.latency_order_work_budgets(16000.0), {8.0: 128000, 12.5: 200000, 25.0: 400000})
        self.assertEqual(ns.latency_order_work_budgets(0.07), {8.0: 1, 12.5: 1, 25.0: 2})
        for bad in self.BAD + (0.0, -1.0, float("inf"), float("nan"), "x", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ns.latency_order_work_budgets(bad)

    def test_planner_rejects_at_init_and_kw_unchanged(self):
        for bad in self.BAD:
            with self.assertRaises(ValueError, msg=repr(bad)):
                NflbSweepPlanner(latency_order_deterministic_enabled=True, latency_order_units_per_ms=bad)
            NflbSweepPlanner(latency_order_units_per_ms=bad)             # OFF: dormant config never blocks start
        p = NflbSweepPlanner(latency_order_deterministic_enabled=True)
        for ms, units in ((8.0, 128000), (12.5, 200000), (25.0, 400000)):
            self.assertEqual(p._latency_order_kw(ms, "x")["work_budget"], units)
            self.assertEqual(units, int(round(ms * 16000.0)))           # same value as ecb1257

    def test_demo_node_rejects_at_init(self):
        try:
            import rclpy
            import tempfile
            sys.path.insert(0, str(WS_SRC_DIR / "autopilot_package"))
            import demo_autopilot as da
        except Exception:  # pragma: no cover - ROS-less host
            self.skipTest("rclpy / demo_autopilot not importable")
        for bad, want in (("1e308", ValueError), ("0.001", ValueError), ("1.0e16", ValueError), ("16000.0", None)):
            with tempfile.TemporaryDirectory() as out:
                rclpy.init(args=["--ros-args", "-p", f"output_dir:={out}", "-p", "autostart:=false",
                                 "-p", "nflb_latency_order_deterministic_enabled:=true",
                                 "-p", f"nflb_latency_order_units_per_ms:={bad}"])
                try:
                    if want is None:
                        da.DemoAutopilot().destroy_node()
                    else:
                        with self.assertRaises(want, msg=bad):
                            da.DemoAutopilot()
                finally:
                    rclpy.shutdown()


class DemoWiring(unittest.TestCase):
    def test_demo_autopilot_wiring(self):
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        for name, default in (("latency_order_deterministic_enabled", "False"),
                              ("latency_order_units_per_ms", "16000.0"),
                              ("latency_order_safety_wall_ms", "250.0")):
            self.assertIn(f"self.declare_parameter('nflb_{name}', {default})", src)
            self.assertIn(f"{name}=self.nflb_{name},", src)          # node-init planner kwargs
            self.assertIn(f"nflb_{name}=self.nflb_{name},", src)     # run_args record
            self.assertIn(f'{name}=', src.split(f'getattr(self, "nflb_{name}"')[0][-140:])  # lazy planner
        self.assertIn("**self._nflb_latency_order_fields(mgr),", src)
        self.assertEqual(ns.LATENCY_ORDER_UNITS_PER_MS_DEFAULT, 16000.0)
        self.assertEqual(ns.LATENCY_ORDER_SAFETY_WALL_MS_DEFAULT, 250.0)

    def test_event_fields_empty_when_off(self):
        sys.path.insert(0, str(WS_SRC_DIR / "autopilot_package"))
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        seg = src.split("    @staticmethod\n    def _nflb_latency_order_fields(mgr):", 1)[1].split("\n    def ", 1)[0]
        ns_exec: dict = {}
        exec("def f(mgr):" + seg, ns_exec)  # noqa: S102 - the exact method body from demo_autopilot.py
        f = ns_exec["f"]
        self.assertEqual(f(NflbSweepPlanner()), {})
        p = NflbSweepPlanner(latency_order_deterministic_enabled=True)
        p.last_latency_order_stats = [dict(units=10, budget_hit=True, safety_hit=False, wall_ms=1.5),
                                      dict(units=5, budget_hit=False, safety_hit=True, wall_ms=2.0)]
        self.assertEqual(f(p), dict(lat_order_calls=2, lat_order_units=15, lat_order_budget_hits=1,
                                    lat_order_safety_hits=1, lat_order_wall_ms=3.5))


ITEMC_PARAMS = {"nflb_latency_order_deterministic_enabled": False, "nflb_latency_order_units_per_ms": 16000.0,
                "nflb_latency_order_safety_wall_ms": 250.0}
_REF_4452097_SOL = os.environ.get("NFLB_ITEMC_REF_SOL", "")


@unittest.skipUnless(_REF_4452097_SOL, "set NFLB_ITEMC_REF_SOL to a 4452097 woo_solution dir (Noble/Jazzy rclpy)")
class SchemaVs4452097(unittest.TestCase):
    """OFF vs 4452097: the only differences in declared ROS parameters and run_args.json are the 3 Item C keys
    and the other hard3 keys (f1r.HARD3_PARAMS) at their defaults; timers and the unstarted mission state are identical (same probe as the F1r Fix 3 test)."""

    def test_off_schema_differs_only_by_itemc_keys(self):
        import test_v11a13_f1r as f1r
        if not f1r.HAS_DA:
            self.skipTest("rclpy / demo_autopilot not importable")
        ref = f1r.Fix3SchemaException._probe(_REF_4452097_SOL)
        new = f1r.Fix3SchemaException._probe(DEMO_DIR.parent)
        for part in ("params", "run_args"):
            extra = {k: v for k, v in new[part].items() if k not in ref[part]}
            self.assertEqual(extra, f1r.HARD3_PARAMS, part)  # item C + item B (+ later hard3) keys
            self.assertEqual({k: v for k, v in new[part].items() if k in ref[part]}, ref[part], part)
            self.assertFalse([k for k in ref[part] if k not in new[part]], part)
        self.assertEqual((new["timers"], new["started"]), (ref["timers"], ref["started"]))
        print(f"[ITEMC-SCHEMA] params ref={len(ref['params'])} new={len(new['params'])} "
              f"run_args ref={len(ref['run_args'])} new={len(new['run_args'])} extra={sorted(ITEMC_PARAMS)}", flush=True)


if __name__ == "__main__":
    unittest.main()
