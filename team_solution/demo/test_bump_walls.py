#!/usr/bin/env python3
"""Unit tests for bump_walls.BumpWalls (no ROS)."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bump_walls import BumpWalls  # noqa: E402


def main():
    ok = []
    # Mirror along x = 0 (robot side x > 0), solid walls at y = -1 and y = 5 (occupied in the map).
    occupied = lambda p: p[1] <= -1.0 or p[1] >= 5.0  # noqa: E731
    bw = BumpWalls()
    ok.append(("single bump: no wall", bw.add((0.0, 1.0), math.pi, occupied) is None and not bw.walls))
    w = bw.add((0.0, 2.2), math.pi - 0.3, occupied)
    ok.append(("second bump 1.2 m along, heading 17 deg off normal -> wall", w is not None))
    if w is not None:
        ys = sorted([w["p0"][1], w["p1"][1]])
        ok.append((f"extended to the solid walls ({ys[0]:.2f}, {ys[1]:.2f})", abs(ys[0] + 1.0) < 0.06 and abs(ys[1] - 5.0) < 0.06))
        ok.append(("line x ~ 0", abs(w["p0"][0]) < 0.02 and abs(w["p1"][0]) < 0.02))
        b = bw.beyond([(-1.0, 3.0), (1.0, 3.0), (-1.0, 9.0), (-0.1, 3.0)])
        ok.append((f"beyond: behind {b[0]}, robot side {b[1]}, past span {b[2]}, 0.1 m behind {b[3]}",
                   list(b) == [True, False, False, False]))
        ok.append(("points every 5 cm", 115 <= len(bw.points()) <= 125))
    ok.append(("third bump on the known wall: no new wall", bw.add((0.0, 4.0), math.pi, occupied) is None and len(bw.walls) == 1))

    # Trail crossing the extension stops it (the robot drove there, so no wall).
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi)
    trail = [(0.22, 1.0), (0.22, 2.0), (0.25, 3.5), (0.5, 3.5)]   # robot centres at the bumps + a pass 0.25 m off the line
    w = bw.add((0.0, 2.0), math.pi, None, trail)
    ok.append((f"extension stops 0.3 m before a pass along the line (end y {max(w['p0'][1], w['p1'][1]):.2f})",
               w is not None and 3.0 < max(w["p0"][1], w["p1"][1]) < 3.4))
    ok.append(("bump-spot trail points do not stop the extension", w is not None and min(w["p0"][1], w["p1"][1]) < 0.0))
    ok.append(("extension capped at 4 m without map", w is not None and min(w["p0"][1], w["p1"][1]) > -3.06))

    # Bumps from opposite sides, or headings along the line, do not make a wall.
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi)
    ok.append(("opposite sides -> none", bw.add((0.0, 2.0), 0.0) is None))
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi - math.radians(80))
    ok.append(("headings 80 deg off the normal -> none", bw.add((0.0, 2.0), math.pi - math.radians(80)) is None))
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi)
    ok.append(("4 m apart -> none", bw.add((0.0, 5.0), math.pi) is None))
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi)
    ok.append(("0.2 m apart -> none", bw.add((0.0, 1.2), math.pi) is None))

    # Oblique approaches (60 deg off the normal) still pair.
    bw = BumpWalls()
    bw.add((0.0, 1.0), math.pi - math.radians(60))
    ok.append(("60 deg oblique approaches -> wall", bw.add((0.0, 2.0), math.pi + math.radians(60)) is not None))
    # Corner: one bump on each wall of a corner, robot path inside the corner -> no diagonal wall.
    bw = BumpWalls()
    trail = [(1.0, 1.0), (0.6, 0.6), (0.4, 1.5), (1.5, 0.4)]
    bw.add((0.0, 1.5), math.pi - 0.7, None, trail)                       # west wall x = 0
    w = bw.add((1.5, 0.0), -math.pi / 2 + 0.7, None, trail)              # south wall y = 0
    ok.append(("corner bumps with the path inside the corner -> no diagonal wall", w is None))
    # Corner without a trail inside it: once the west wall exists, a 30-60 deg line near it is rejected,
    # a wall at 90 deg (the other wall of the corner) is accepted.
    bw = BumpWalls()
    bw.add((0.0, 2.0), math.pi)
    bw.add((0.0, 3.0), math.pi)                                          # west wall x = 0 (y 2..3, extended)
    n_walls = len(bw.walls)
    d = bw.add((1.6, -0.2), -math.pi / 2 - 0.6, None, [])                # oblique hit on the south wall
    w = bw.add((0.0, 1.0) if False else (0.0, 0.9), math.pi - 0.9, None, [])
    diag = [x for x in bw.walls[n_walls:] if 20 < math.degrees(math.acos(abs(x["u"][0] * 0 + x["u"][1]))) < 70]
    ok.append((f"corner diagonal next to an existing wall rejected ({len(bw.walls)} walls)", not diag))
    bw.add((2.6, -0.2), -math.pi / 2)
    perp = [x for x in bw.walls if abs(x["u"][1]) < 0.2]
    ok.append(("perpendicular wall of the corner still accepted", len(perp) == 1))

    # Solid obstacle between two bumps -> different things, no wall.
    bw = BumpWalls()
    pillar = lambda p: abs(p[1] - 1.5) < 0.2 and abs(p[0]) < 0.3  # noqa: E731
    bw.add((0.0, 1.0), math.pi, pillar)
    ok.append(("mapped pillar between the bumps -> none", bw.add((0.0, 2.0), math.pi, pillar) is None))

    # Diagonal wall, three bumps refit.
    bw = BumpWalls()
    d = np.array([math.cos(0.6), math.sin(0.6)])
    nrm = np.array([-d[1], d[0]])
    yaw = math.atan2(-nrm[1], -nrm[0])
    for k in (0.0, 1.0):
        bw.add(d * k, yaw + 0.2)
    w = bw.walls[-1] if bw.walls else None
    ok.append(("diagonal wall direction", w is not None and abs(abs(float(np.dot(w["u"], d))) - 1) < 1e-3))

    fails = sum(not c for _, c in ok)
    for name, c in ok:
        print(("PASS " if c else "FAIL ") + name)
    print(f"{len(ok) - fails}/{len(ok)} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
