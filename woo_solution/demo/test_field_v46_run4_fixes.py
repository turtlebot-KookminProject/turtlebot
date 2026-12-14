import ast
import subprocess
from itertools import product
from pathlib import Path
from types import CellType, CodeType, FunctionType
from types import SimpleNamespace as NS

import demo_autopilot as demo
import numpy as np
import pytest
from osp_tb4.core import VisibilityPlanner
from tiered_seen import Tiers
from v45_off import V46Off

HERE = Path(__file__).resolve().parent
BASE = "c422ebc8c3c95a5056dddabd2fd77ff559f324d8"


def test_run4_default_off():
    for file in ("demo_autopilot.py", "tiered_seen.py"):
        tree = ast.parse((HERE / file).read_bytes())
        if file == "demo_autopilot.py":
            declared = [
                c.args[0].value
                for c in ast.walk(tree)
                if isinstance(c, ast.Call)
                and ast.unparse(c.func) == "self.declare_parameter"
                and c.args
                and getattr(c.args[0], "value", "") == "tier1_hop_summary_log"
            ]
            assert sorted(declared) == ["tier1_hop_summary_log"]
        baseline = subprocess.check_output(["git", "show", f"{BASE}:woo_solution/demo/{file}"], cwd=HERE)
        assert ast.dump(V46Off().visit(tree)) == ast.dump(ast.parse(baseline))


def hub(enabled, mode="reject", flex=True, count=760, configure=None):
    # Only the generator and path probe are simulated. Run the actual nested loop and chord tests.
    raw = [(2.0, (2.0 + i // 38 * 0.001, (i % 38 - 19) * 0.02), 1.0, 3) for i in range(count)]
    raw.append((1.0, (-2.0, 0.0), 1.0, 3))
    events, order, beats, calls, history = [], [], [], [], []
    centres = np.vstack(([1.0, 0.0], np.full((511, 2), 20.0)))
    n = NS(
        visibility=VisibilityPlanner(max_range=3.0),
        seen_size_m=0.05,
        size_min=0.15,
        size_agnostic=False,
        face_views=False,
        seen_edge=0.0,
        moving_range=2.0,
        last_depth=17.0,
        started=1.0,
        tier1_hop_summary_log=enabled,
        flex_hop_bounds=flex,
        trail=NS(points=[0] * 5),
        now=lambda: 51.0,
        event=lambda name, **kw: events.append((name, kw)),
        raised_skipped_views=0,
        blocked=NS(blocks=lambda p: False),
        _allowed=lambda p: [True],
        raised=NS(cell=0.1, version=1, world_cells=lambda: centres, near=lambda p, r: False),
        grid_info=lambda: (np.zeros((100, 100)), 0.1, (-4.0, -4.0, 0.0)),
    )
    if configure is not None:
        configure(n)
    n._off_raised = demo.DemoAutopilot._off_raised.__get__(n)
    tiers = Tiers(n, 300, 0.23, starve_s=10)
    tiers.tier = 1
    if mode == "starve":
        tiers.blocked_since = 0.0

    def probe(start, goal):
        calls.append(goal)
        return [start, (0.0, 1.0), (2.0, 1.0), goal] if mode == "probe" else None

    tiers.probe = probe
    safe = tiers.safe_hops

    def trace(node, robot, one, **kw):
        order.append(one[0][1])
        ans = safe(node, robot, one, **kw)
        history.append((tiers._blocked, tiers.blocked_since, tiers.next_probe, tiers.checked_goal, bool(ans)))
        return ans

    tiers.safe_hops = trace
    scope = {
        "self": n,
        "tiers": tiers,
        "robot": (0.0, 0.0),
        "use_hub_cover": True,
        "lcv_kw": {},
        "dist_w": 0.0,
        "gain_tiers": [1],
        "_call_lcv": lambda *a: raw,
        "unvisited_dist": 0.0,
        "temp_blocked": None,
        "hb": lambda: beats.append(len(order)),
        "end_filter": None,
    }
    parent = demo.DemoAutopilot._frontier_views
    (fn,) = [x for x in parent.__code__.co_consts if isinstance(x, CodeType) and x.co_name == "_plan_global"]
    closure = tuple(CellType(scope.get(key)) for key in fn.co_freevars)
    picked = FunctionType(fn, parent.__globals__, closure=closure)()
    result = (
        picked,
        order,
        calls,
        history,
        beats,
        tiers.count,
        [e for e in events if e[0] != "tier1_hop_filter"],
    )
    filtered = [kw for name, kw in events if name == "tier1_hop_filter"]
    tiers.probe = None
    safe(n, (0.0, 0.0), [(2.0, 0.0)])
    assert events[-1][0] == "tier1_hop_filter" and events[-1][1] == {"rejected": 1, "kept": 0}
    return result, filtered


@pytest.mark.parametrize(("mode", "flex"), list(product(("reject", "probe", "starve"), (True, False))))
def test_singleton_summary(mode, flex):
    off, old = hub(False, mode, flex)
    on, new = hub(True, mode, flex)
    assert on == off
    assert len(new) == 1
    assert new[0] == {
        "checked": len(on[1]),
        "rejected": len(old),
        "kept": 1,
        "probed_accepted": int(mode == "probe"),
    }
    if mode == "reject":
        assert len(old) == 760 and len(on[1]) == 761 and len(on[2]) == 1
        assert on[0] == [(1.0, (-2.0, 0.0), 1.0, 3)] and len(on[4]) == 23
    if mode == "starve":
        assert sum(k == "clearance_starve_fallback" for k, _ in on[-1]) == 1


def test_no_rejection_no_summary():
    assert hub(True, count=0)[1] == []
