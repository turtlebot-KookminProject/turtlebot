#!/usr/bin/env python3
"""Checks for retrace.py (pure Python, runs anywhere)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrace import StuckMonitor, Trail, reverse_command  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(cond)
    print(("PASS " if cond else "FAIL ") + name + (f" | {info}" if info else ""))


# trail: drove east along y=0 from x=0 to x=3, then turned north to (3, 1)
t = Trail(0.15)
for i in range(0, 301, 5):
    t.add((i / 100, 0.0))
for i in range(5, 101, 5):
    t.add((3.0, i / 100))
check("spacing respected", all(math.dist(a, b) >= 0.149 for a, b in zip(list(t.points), list(t.points)[1:])))
check("trail length ~4 m", abs(t.length() - 4.0) < 0.2, f"{t.length():.2f}")
back = t.back((3.0, 1.0), 0.6)
check("back() starts behind the robot, walks the trail", back and back[0][1] < 1.0 and all(p[0] == 3.0 for p in back))
check("back() length ~0.6 m", 0.55 <= math.dist((3.0, 1.0), back[-1]) <= 0.8, str(back[-1]))
far = t.back((3.0, 1.0), 2.0)
check("back(2 m) goes round the corner", far[-1][1] == 0.0 and far[-1][0] < 3.0, str(far[-1]))

# robot at (3, 1) facing north (+y); target directly behind at (3, 0.5)
v, w = reverse_command((3.0, 1.0, math.pi / 2), (3.0, 0.5))
check("target straight behind -> reverse, no turn", v < -0.05 and abs(w) < 1e-6, f"v={v:.3f} w={w:.3f}")
v, w = reverse_command((3.0, 1.0, math.pi / 2), (3.0, 1.5))
check("target in front -> rotate only", v == 0.0 and abs(w) > 0.1, f"v={v:.3f} w={w:.3f}")
# target behind-left of the rear: rear points -y; target at (3.2, 0.5) is to the rear's left.
# Rear's left (looking along -y) is +x. Robot must rotate so the rear swings toward +x: rear angle -pi/2 -> towards 0,
# i.e. heading pi/2 -> pi, i.e. CCW (w > 0).
v, w = reverse_command((3.0, 1.0, math.pi / 2), (3.2, 0.5))
check("small offset -> reverse with correcting turn (CCW)", v < 0 and w > 0, f"v={v:.3f} w={w:.3f}")
# simulate unicycle reversing along the trail back(): converges within 5 cm of each crumb
x, y, yaw = 3.0, 1.0, math.pi / 2 + 0.2
for target in t.back((x, y), 0.6):
    for _ in range(200):
        if math.dist((x, y), target) < 0.06:
            break
        v, w = reverse_command((x, y, yaw), target)
        dt = 0.1
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
check("closed loop reverse reaches last crumb", math.dist((x, y), target) < 0.06, f"({x:.2f},{y:.2f})")

m = StuckMonitor(0.3, 2, 40.0)
m.update((0, 0), 0.0)
m.failed()
check("one failure is not stuck", m.stuck(1.0) is None)
m.update((0.1, 0.0), 2.0)
m.failed()
check("two failures without 0.3 m progress -> stuck", m.stuck(3.0) == "repeated_failures")
m.update((0.5, 0.0), 4.0)
check("progress clears failures", m.stuck(5.0) is None and m.failures == 0)
check("nav active 39 s w/o progress -> not yet", m.stuck(43.0, nav_active_since=4.0) is None)
check("nav active 41 s w/o progress -> stuck", m.stuck(45.0, nav_active_since=4.0) == "no_progress")
check("new goal resets the no-progress clock", m.stuck(45.0, nav_active_since=30.0) is None)

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
