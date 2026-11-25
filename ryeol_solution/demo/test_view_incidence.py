#!/usr/bin/env python3
"""Unit checks for view_incidence.py (no ROS)."""

import math
import sys

import numpy as np

from view_incidence import ViewIncidence

ok = []


def check(name, cond):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name)


RES = 0.05
# 12 m x 6 m room, map origin (-1, -1), long wall along y = 4.0 (x 0..10), short wall x = 0
grid = np.zeros((120, 240), np.int16)
row = int((4.0 + 1) / RES)
grid[row:row + 2, int(1 / RES):int(11 / RES)] = 100
col = int((0.0 + 1) / RES)
grid[int(1 / RES):row + 2, col:col + 2] = 100
grid[int(2.0 / RES):int(2.0 / RES) + 2, int(6.0 / RES):int(6.0 / RES) + 2] = 100      # chair leg blob
origin = (-1.0, -1.0, 0.0)
vi = ViewIncidence(min_edge_px=20, fx=509.276)
vi.update(grid, RES, origin, key=1)

n, known = vi.normals([[5.0, 4.0]])
check(f"long wall normal ~ +-y ({n[0].round(2)})", known[0] and abs(abs(n[0, 1]) - 1) < 0.05)
n, known = vi.normals([[0.0, 2.0]])
check(f"short wall normal ~ +-x ({n[0].round(2)})", known[0] and abs(abs(n[0, 0]) - 1) < 0.05)
_, known = vi.normals([[6.05, 2.05]])
check("chair-leg blob: direction unknown", not known[0])
_, known = vi.normals([[5.0, 1.0]])
check("open floor: unknown", not known[0])

# robot driving parallel to the long wall, 1.5 m away: wall point inside +-32 deg is 2.4 m ahead
viewer = (3.0, 2.5)
ahead = [[3.0 + 2.4, 4.0]]
e = vi.edge_px(ahead, viewer)[0]
check(f"parallel drive 1.5 m off: point 2.4 m ahead is {e:.1f} px -> not seen", e < 20 and not vi.keep(ahead, viewer)[0])
head_on = [[3.0, 4.0]]
check(f"same wall head-on at 1.5 m: {vi.edge_px(head_on, viewer)[0]:.0f} px -> seen", vi.keep(head_on, viewer)[0])
far = [[3.0, 4.0]]
check(f"head-on from 4.9 m: {vi.edge_px(far, (3.0, -0.9))[0]:.1f} px -> not seen", not vi.keep(far, (3.0, -0.9))[0])
p45 = [[4.5, 4.0]]
check(f"45 deg at 2.1 m: {vi.edge_px(p45, viewer)[0]:.0f} px -> seen", vi.keep(p45, viewer)[0])
check("unknown direction keeps v13 rule", vi.keep([[6.05, 2.05]], (0.5, 0.5))[0])

# rotated map origin: same physical wall, grid rotated by 90 deg
vi2 = ViewIncidence(min_edge_px=20, fx=509.276)
a = math.pi / 2
o2 = (11.0, -1.0, a)                      # grid +x = map +y, grid +y = map -x
gridr = np.zeros((240, 120), np.int16)
# long wall at map y = 4 -> grid col = (y - (-1)) / RES = 100, rows = (x - 1)/(-1)... use points
for x in np.arange(0.0, 10.0, RES / 2):
    dx, dy = x - o2[0], 4.0 - o2[1]
    c = int(math.floor((math.cos(a) * dx + math.sin(a) * dy) / RES))
    r = int(math.floor((-math.sin(a) * dx + math.cos(a) * dy) / RES))
    if 0 <= r < gridr.shape[0] and 0 <= c < gridr.shape[1]:
        gridr[r, c] = 100
vi2.update(gridr, RES, o2, key=1)
n, known = vi2.normals([[5.0, 4.0]])
check(f"rotated origin: long wall normal still ~ +-y ({n[0].round(2)})", known[0] and abs(abs(n[0, 1]) - 1) < 0.05)

off = ViewIncidence(min_edge_px=0)
off.update(grid, RES, origin, key=1)
check("min_edge_px 0 = v13 behaviour (keeps everything)", off.keep(ahead, viewer).all())
fresh = ViewIncidence(min_edge_px=20, fx=509.276)
check("no map yet: keeps everything", fresh.keep(ahead, viewer).all())

print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
