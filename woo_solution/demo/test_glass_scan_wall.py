#!/usr/bin/env python3
"""Unit tests for glass_scan_wall.clip_ranges (people-wall emulation in the LiDAR scan)."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from glass_scan_wall import clip_ranges  # noqa: E402
except ImportError:  # no ROS on this machine: load only the pure function
    import ast
    src = (Path(__file__).resolve().parent / "glass_scan_wall.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "clip_ranges")
    ns = {"np": np, "math": math}
    exec(compile(ast.Module([fn], []), "clip_ranges", "exec"), ns)  # noqa: S102
    clip_ranges = ns["clip_ranges"]

ok = []
n, amin, inc = 720, -math.pi, 2 * math.pi / 720
beams = amin + inc * np.arange(n)
# Mirror line x = 2 (laser frame), y in [-3, 3], points 5 cm apart; LiDAR sees 8 m through it.
wall = np.c_[np.full(121, 2.0), np.linspace(-3, 3, 121)]
ranges = np.full(n, 8.0)
r, k = clip_ranges(ranges, amin, inc, 0.15, 12.0, wall)
i0 = np.argmin(abs(beams))
ok.append((f"head-on beam clipped to the wall: {r[i0]:.3f} m", abs(r[i0] - 2.0) < 0.01))
j = np.argmin(abs(beams - math.radians(40)))
want = 2.0 / math.cos(beams[j])
ok.append((f"40 deg beam clipped to {r[j]:.3f} m (geometry {want:.3f} m)", abs(r[j] - want) < 0.06))
fan = np.abs(beams) < math.atan2(3.0, 2.0) - 0.02
ok.append((f"no gaps: all {int(fan.sum())} beams towards the wall clipped", bool(np.all(r[fan] < 3.7))))
back = np.abs(beams) > math.radians(100)
ok.append(("beams away from the wall unchanged", bool(np.all(r[back] == 8.0))))
ok.append((f"clipped count {k} = beams changed", k == int(np.sum(r != 8.0))))
# A real obstacle closer than the wall stays.
ranges2 = ranges.copy()
ranges2[i0] = 1.2
r2, _ = clip_ranges(ranges2, amin, inc, 0.15, 12.0, wall)
ok.append(("closer real return kept", r2[i0] == 1.2))
# No-return values become the wall.
ranges3 = ranges.copy()
ranges3[i0], ranges3[i0 + 1], ranges3[i0 + 2] = np.inf, np.nan, 0.0
r3, _ = clip_ranges(ranges3, amin, inc, 0.15, 12.0, wall)
ok.append(("inf / nan / below range_min -> wall distance", bool(np.all(np.abs(r3[i0:i0 + 3] - 2.0) < 0.02))))
# No walls, or walls beyond range_max: unchanged.
r4, k4 = clip_ranges(ranges, amin, inc, 0.15, 12.0, np.zeros((0, 2)))
ok.append(("no walls -> unchanged", k4 == 0 and np.array_equal(r4, ranges)))
r5, k5 = clip_ranges(ranges, amin, inc, 0.15, 1.5, wall)
ok.append(("wall beyond range_max -> unchanged", k5 == 0))
# Close wall (0.5 m): neighbouring points still cover every beam between them.
wall_c = np.c_[np.full(41, 0.5), np.linspace(-1, 1, 41)]
r6, _ = clip_ranges(ranges, amin, inc, 0.15, 12.0, wall_c)
fan6 = np.abs(beams) < math.atan2(1.0, 0.5) - 0.03
ok.append((f"close wall 0.5 m: {int(fan6.sum())} beams, none open", bool(np.all(r6[fan6] < 1.2))))
# Speed: 600 wall points x 1080 beams.
import time  # noqa: E402
nb = 1080
wall_b = np.c_[np.full(600, 3.0), np.linspace(-15, 15, 600)]
t0 = time.perf_counter()
for _ in range(20):
    clip_ranges(np.full(nb, 8.0), -math.pi, 2 * math.pi / nb, 0.15, 12.0, wall_b)
dt = (time.perf_counter() - t0) / 20 * 1000
ok.append((f"600 points x 1080 beams: {dt:.1f} ms per scan (< 40 ms at 7.8 Hz)", dt < 40))

for name, c in ok:
    print(("PASS " if c else "FAIL ") + name)
print(f"{sum(c for _, c in ok)}/{len(ok)} passed")
sys.exit(0 if all(c for _, c in ok) else 1)
