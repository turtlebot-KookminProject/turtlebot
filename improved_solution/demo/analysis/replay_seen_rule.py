#!/usr/bin/env python3
"""Replay a field run's camera 'seen' set under the v13 rule and the readable-view rule.

  python3 analysis/replay_seen_rule.py RUN_DIR [--at X Y] [--edge 24]

From the run's own SLAM map and trail (live map frame) it casts the RGB field of view
(+-32 deg, depth < 3.0 m, like a still frame) from every trail pose, marks the first wall hit
as seen (v13) or only when view_incidence.py would keep it, then asks v13's planner at the
pose nearest --at (world x y, default: the real scan at (10.6, 9.6)) how far it would turn
for its scan and how many unseen wall cells it still sees. Approximate: the trail is sampled
every ~4 s and in-place scans are not replayed, so both rules see the same frames.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DEMO.parents[1] / "outputs/tb4_isaac_exploration/src/osp_tb4"))
from osp_tb4.core import VisibilityPlanner  # noqa: E402
from view_incidence import ViewIncidence  # noqa: E402
import zone_run_world as zw  # noqa: E402

HALF_FOV = math.atan(320 / 509.28)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--at", nargs=2, type=float, default=[10.6, 9.6])
    ap.add_argument("--edge", type=float, default=24.0)
    a = ap.parse_args()
    run = Path(a.run)
    reg = json.loads((run / "prior_room.json").read_text())["transform"]
    R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
    w2l = lambda w: (zw.world_to_studio(w) - t) @ R  # noqa: E731
    l2w = lambda p: zw.studio_to_world(np.atleast_2d(np.asarray(p, float)) @ R.T + t)  # noqa: E731

    meta = dict(l.split(":", 1) for l in (run / "map.yaml").read_text().splitlines() if ":" in l)
    res = float(meta["resolution"])
    ox, oy = [float(v) for v in meta["origin"].strip(" []").split(",")[:2]]
    pgm = cv2.imread(str(run / "map.pgm"), cv2.IMREAD_UNCHANGED)
    grid = np.where(pgm < 50, 100, np.where(pgm > 250, 0, -1)).astype(np.int16)[::-1].copy()   # ROS row 0 = min y
    origin = (ox, oy, 0.0)

    trail = np.asarray(json.loads((run / "trail.json").read_text()), float)[:, :2]
    target = w2l(np.array([a.at]))[0]
    k_at = int(np.argmin(np.hypot(*(trail - target).T)))

    def hits(p, yaw):
        out = []
        for ang in np.linspace(-HALF_FOV, HALF_FOV, 33):
            d = np.array([math.cos(yaw + ang), math.sin(yaw + ang)])
            for s in np.arange(0.2, 3.0 / math.cos(ang), res * 0.8):
                q = p + s * d
                c, r = int((q[0] - ox) / res), int((q[1] - oy) / res)
                if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]) or grid[r, c] < 0:
                    break
                if grid[r, c] >= 65:
                    out.append(q)
                    break
        return np.array(out).reshape(-1, 2)

    vi = ViewIncidence(min_edge_px=a.edge)
    vi.update(grid, res, origin, key=1)
    seen = {"v13": VisibilityPlanner(max_range=3.0), "readable": VisibilityPlanner(max_range=3.0)}
    for i in range(k_at):
        d = trail[i + 1] - trail[i]
        if np.hypot(*d) < 0.03:
            continue
        p, yaw = trail[i], math.atan2(d[1], d[0])
        h = hits(p, yaw)
        if not len(h):
            continue
        seen["v13"].observe_points(np.c_[h, np.full(len(h), 0.4)])
        keep = vi.keep(h, p)
        seen["readable"].observe_points(np.c_[h[keep], np.full(int(keep.sum()), 0.4)])

    p = trail[k_at]
    d = trail[min(k_at + 1, len(trail) - 1)] - trail[max(k_at - 1, 0)]
    yaw = math.atan2(d[1], d[0])
    wall_w = np.c_[np.arange(7.0, 14.0, 0.15), np.full(47, zw.FACE["north"] - 0.05)]
    wall_l = w2l(wall_w)
    print(json.dumps(dict(pose_world=[round(float(v), 2) for v in l2w(p)[0]], heading_world_deg=round(
        math.degrees(math.atan2(*(l2w(p + [math.cos(yaw), math.sin(yaw)])[0] - l2w(p)[0])[::-1])), 1),
        trail_index=k_at)))
    for name, planner in seen.items():
        if name == "readable":
            base = planner.surfaces
            planner.surfaces = lambda g, r_, o, rb, base=base: (lambda an, pt: (an[vi.keep(pt, rb)], pt[vi.keep(pt, rb)])
                                                                if len(pt) else (an, pt))(*base(g, r_, o, rb))
        turn, novel = planner.scan_angle(grid, res, origin, p, yaw)
        unseen_wall = int(planner.novel_mask(wall_l).sum())
        print(json.dumps(dict(rule=name, seen_cells=len(planner.seen), scan_turn_deg=round(math.degrees(turn), 1),
                              novel_surfaces_here=novel, column_wall_x7_14_unseen=f"{unseen_wall}/{len(wall_l)}")))


if __name__ == "__main__":
    main()
