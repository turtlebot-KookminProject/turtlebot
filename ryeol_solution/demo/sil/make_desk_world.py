#!/usr/bin/env python3
"""SIL world with all three markers on the central desks instead of the walls.

  python3 make_desk_world.py --base world_demo.json --mode edge --out world_desk_edge_demo.json
  python3 make_desk_world.py --base world_demo.json --mode top  --out world_desk_top_demo.json
  python3 make_desk_world.py --base world_demo.json --mode top --desk-top 0.79 --allow-over-limit ...

Modes (marker 0.19 m on a 1.5 x size paper, as render.py draws it):
  edge  paper hung from the desk-top front edge, top of the paper at the desk surface
        (centre = desk top - 0.1425 = 0.6475 m on the 0.79 m studio desks)
  top   paper standing on the desk top at the front edge, bottom at the desk surface
        (centre = desk top + 0.1425). On the 0.79 m desks that is 0.93 m, above the
        confirmable limit (marker_height_limit.py, robust <= 0.770 m), so by default the
        three marker desks are lowered to --desk-top 0.62 m (centre 0.7625 m).
Each paper gets a thin backing board for depth (the detector checks a flat vertical
RGB-D square). Boards are above the robot body (> 0.35 m) and the LiDAR plane, like
paper on a desk. The old wall boards are removed.

Where a marker can go: the studio model has 8 chairs per desk (3 on each long side, 1 centred
on each end; backs 0.48-0.91 m). A paper in the middle of any face is behind a chair back,
the gaps between long-side chairs (0.23 m) are narrower than the paper (0.285 m), and the
end chairs close the corridors inside the 3 x 4 desk block. The only spots that are both
visible and reachable are the outward ends of the block next to the end chair (0.31 m
between chair and desk corner). Paper centre 0.3675 m from the end's centre line.
ID 7: centre-row desk, west end (x 2.975, facing the west area). ID 42: north-row desk,
east end (x 14.325). ID 103: south-row desk, east end (x 14.325).
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from marker_height_limit import d_min, limits  # noqa: E402

PLACEMENTS = [  # id, desk, face normal yaw, offset along the face from its centre line (m)
    (7, "table_1_0", math.pi, 0.3675),
    (42, "table_2_3", 0.0, -0.3675),
    (103, "table_0_3", 0.0, 0.3675),
]


def lower_desk(geometry, desk, top):
    """Move desk `desk` (table_i_j) so its top surface is at `top` m."""
    for b in geometry:
        if b["name"] == f"{desk}_top":
            t = b["size"][2]
            b["center"][2] = top - t / 2
        elif b["name"].startswith(f"{desk}_leg"):
            h = top - next(x for x in geometry if x["name"] == f"{desk}_top")["size"][2]
            b["size"][2] = h
            b["center"][2] = h / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(HERE / "world_demo.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["edge", "top"], required=True)
    ap.add_argument("--desk-top", type=float, default=None,
                    help="top mode: height of the three marker desks (default 0.62; studio desks 0.79)")
    ap.add_argument("--allow-over-limit", action="store_true", help="keep a placement above the confirmable limit")
    a = ap.parse_args()
    w = copy.deepcopy(json.loads(Path(a.base).read_text()))
    g = w["geometry"]
    g[:] = [b for b in g if not (b["name"].startswith("target_") and b["name"].endswith("_board"))]
    names = {b["name"]: b for b in g}
    size = w["targets"][0].get("size", 0.19)
    half_paper = 0.75 * size
    c_abs, c_rob = limits(size)
    targets, report = [], []
    for mid, desk, yaw, offset in PLACEMENTS:
        if a.mode == "top":
            lower_desk(g, desk, 0.62 if a.desk_top is None else a.desk_top)
        top = names[f"{desk}_top"]
        surface = top["center"][2] + top["size"][2] / 2
        n = (round(math.cos(yaw), 6), round(math.sin(yaw), 6))
        axis = 0 if abs(n[0]) > 0.5 else 1
        edge = top["center"][axis] + (top["size"][axis] / 2) * (n[0] if axis == 0 else n[1])
        tang = top["center"][1 - axis] + offset
        c = surface - half_paper if a.mode == "edge" else surface + half_paper
        if c > c_rob and not a.allow_over_limit:
            raise SystemExit(f"ID {mid}: centre {c:.3f} m above the robust confirmable limit {c_rob:.3f} m")
        s = n[0] if axis == 0 else n[1]
        # edge: board in front of the desk edge; top: board standing on the desk, front face at the edge
        board_front = edge + (0.022 if a.mode == "edge" else -0.002) * s
        board_c = board_front - 0.01 * s
        bz0, bz1 = (surface - 2 * half_paper - 0.01, surface) if a.mode == "edge" else (surface, surface + 2 * half_paper + 0.01)
        bc = [0.0, 0.0, (bz0 + bz1) / 2]
        bs = [0.0, 0.0, bz1 - bz0]
        bc[axis], bc[1 - axis] = board_c, tang
        bs[axis], bs[1 - axis] = 0.02, 2 * half_paper + 0.015
        g.append(dict(name=f"target_{mid}_board", center=bc, size=bs, color=[0.83, 0.83, 0.8], collision=True))
        pos = [0.0, 0.0, c]
        pos[axis], pos[1 - axis] = board_front + 0.008 * s, tang
        targets.append(dict(id=mid, position=pos, normal_yaw=yaw, size=size, mount=f"desk_{a.mode}", desk=desk))
        report.append(dict(id=mid, desk=desk, mode=a.mode, desk_top_m=round(surface, 3), centre_m=round(c, 4),
                           in_frame_from_m=round(d_min(c, size), 2),
                           confirmable="robust" if c <= c_rob else ("marginal" if c <= c_abs else "no")))
    w["targets"] = targets
    w["description"] += f" | markers on central desks ({a.mode})"
    w["desk_markers"] = dict(mode=a.mode, limit_robust_m=round(c_rob, 3), limit_abs_m=round(c_abs, 3), placements=report)
    Path(a.out).write_text(json.dumps(w, indent=1))
    print(a.out, json.dumps(w["desk_markers"]))


if __name__ == "__main__":
    main()
