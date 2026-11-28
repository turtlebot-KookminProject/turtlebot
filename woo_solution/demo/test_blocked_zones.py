#!/usr/bin/env python3
"""Checks for blocked_zones.py, incl. replays of the 2026-11-16 wireless runs (mirror/glass)."""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from blocked_zones import BlockedZones  # noqa: E402

RUN1 = HERE / "wireless/evidence_20261116_run1/events.jsonl"
# Goals outside the floor-plan room in that run (mirror_constraint/stats.py).
OUTSIDE = {4, 5, 6, 7, 13, 14, 15, 16, 17, 18}
results = []


def check(name, cond):
    results.append(cond)
    print(("PASS " if cond else "FAIL ") + name)


f = BlockedZones.is_failure
check("nav2 abort blocks", f("explore", 6, 3.0, 45.0) == "nav2_aborted")
check("own timeout blocks", f("explore", 5, 45.0, 45.0) == "timeout")
check("early cancel (marker inspection) does not block", f("explore", 5, 12.0, 45.0) is None)
check("success does not block", f("explore", 4, 20.0, 45.0) is None)
check("marker approach failure does not block", f("approach", 6, 3.0, 45.0) is None)
check("spin does not block", f("scan", 6, 3.0, 25.0) is None)

z = BlockedZones()
check("explore abort -> 2.5 m", z.add((1.0, 1.0), "nav2_aborted", "explore") == 2.5)
check("inside 2.5 m blocked", z.blocks((2.5, 2.5)))
check("outside 2.5 m kept", not z.blocks((3.0, 3.0)))
check("filter keeps order", z.filter([(10, 10), (1, 2), (0, 9)]) == [(10, 10), (0, 9)] and z.skipped == 1)
check("explore timeout -> 1.0 m", z.add((20.0, 0.0), "timeout", "explore") == 1.0)
check("coverage abort -> 1.0 m", z.add((30.0, 0.0), "nav2_aborted", "coverage") == 1.0)
check("no progress -> 0.8 m", z.add((40.0, 0.0), "nav2_aborted", "explore", progressed=False) == 0.8)
check("clipped 0.3 m short of the driven trail",
      abs(z.add((50.0, 0.0), "nav2_aborted", "explore", trail=[(51.5, 0.0)]) - 1.2) < 1e-9)
check("goal on the trail -> no zone", z.add((60.0, 0.0), "nav2_aborted", "explore", trail=[(60.3, 0.0)]) is None)
check("dead-end spot 0.8 m even on the trail", z.add((70.0, 0.0), "stuck", "stuck", trail=[(70.0, 0.0)]) == 0.8)
check("duplicate stuck near same spot skipped (< 0.50 m)", z.add((70.35, 0.0), "stuck", "stuck") is None and sum(1 for zz in z.zones if zz[2] == "stuck") == 1)
check("bumped radius capped to timeout_radius (1.0 m)", z.add((80.0, 0.0), "bumped", "coverage") == 1.0)

def replay(path):
    ev = [json.loads(line) for line in path.read_text().splitlines()]
    z = BlockedZones()
    skipped_out, skipped_in, wasted = 0, 0, 0.0
    n = 0
    for i, e in enumerate(ev):
        if e["event"] != "navigate":
            continue
        res = next(r for r in ev[i + 1:] if r["event"] == "action_result")
        dur = res["time"] - e["time"]
        if z.blocks((e["x"], e["y"])):
            skipped_out += n in OUTSIDE
            skipped_in += n not in OUTSIDE
        else:
            wasted += dur if n in OUTSIDE else 0.0
            reason = f(e["kind"], res["status"], dur, e["action_timeout_sec"])
            if reason:   # no pose log in run 1: >= 8 s on the goal is taken as 'moved'
                z.add((e["x"], e["y"]), reason, e["kind"], progressed=dur >= 8.0)
        n += 1
    return skipped_out, skipped_in, wasted


if RUN1.exists():
    skipped_out, skipped_in, wasted = replay(RUN1)
    print(f"run1 replay: skipped {skipped_out}/10 mirror goals, {skipped_in} room goals; "
          f"time on mirror goals {wasted:.0f} s (run had 279 s)")
    check("run1 replay mirror time < 150 s (was 279 s)", wasted < 150)
    check("run1 replay skips no room goal", skipped_in == 0)

RUN3 = HERE / "wireless/evidence_20261116_run3/events.jsonl"
# Robot positions sampled every ~15 s from the dashboard during run 3; stationary from 283 s.
RUN3_SAMPLES = [(0, 0), (1.01, -0.16), (2.38, -1.02), (1.95, 0.26), (1.91, 0.61), (1.96, 1.34), (3.02, 1.61),
                (3.02, 3.53), (4.21, 4.63), (6.30, 5.41), (5.78, 4.52), (8.22, 5.61), (8.97, 6.50), (10.49, 6.39),
                (11.32, 4.04), (11.82, 1.51), (12.56, 0.78), (12.62, 0.41)]
if RUN3.exists():
    from retrace import Trail
    trail = Trail(0.15)
    for a, b in zip(RUN3_SAMPLES, RUN3_SAMPLES[1:]):
        n = max(1, int(math.dist(a, b) / 0.1))
        for k in range(n + 1):
            trail.add((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    ev = [json.loads(line) for line in RUN3.read_text().splitlines()]
    t0 = next(e["time"] for e in ev if e["event"] == "started")
    z = BlockedZones()
    old, new = [], []
    for e in ev:
        if e["event"] == "blocked_zone":
            moved = (e["time"] - t0) < 283.0          # stationary in the dead end afterwards
            r = z.add((e["x"], e["y"]), e["reason"], e["kind"], trail=list(trail.points), progressed=moved)
            old.append(e["radius_m"])
            new.append(r)
    area = lambda rs: sum(math.pi * r * r for r in rs if r)  # noqa: E731
    print(f"run3 replay radii old {old} -> new {[None if r is None else round(r, 2) for r in new]}; "
          f"area {area(old):.0f} -> {area(new):.0f} m^2")
    on_trail = [p for p in trail.points if z.blocks(p)]
    check(f"run3 replay: no zone covers the driven trail ({len(on_trail)} trail points blocked)", not on_trail)
    check("run3 replay: blocked area at most a quarter of before", area(new) <= area(old) / 4)

memory = BlockedZones()
memory.contacts.append((1., 0.))
check("reject approach through blind contact, accept clear flank", list(memory.approach_mask([(2,0),(0,2)], (0,0))) == [False,True])
check("allow escape outward", memory.approach_mask([(0,0)], (0.8,0))[0])
memory.fail_region((3,3))
check("one retry", memory.approach_mask([(3,3)], None)[0])
memory.fail_region((3.3,3))
check("cap local only", list(memory.approach_mask([(3,3),(4,3)], None)) == [False,True])
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
