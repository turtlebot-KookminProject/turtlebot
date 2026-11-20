#!/usr/bin/env python3
"""How well did a field run's camera face each part of the north (column) wall?

  python3 analysis/zone_run_world.py is the map view; this one is the per-wall profile:
  python3 analysis/wall_view_profile.py RUN_DIR [OUT.png]

For wall points every 0.25 m along the north wall face (columns included, low height),
it takes robot poses from the run (trail points with the travel direction, and the
in-place scans at goals that the robot reached) and keeps a view when the point is
inside the RGB horizontal field of view, within 2.5 m, seen at most 55 deg off the wall
normal, and the SLAM map of the run has a clear line of sight. A completed scan counts
every direction; an aborted scan only the heading it started with.
Prints the best (closest) view per 1 m segment and draws the strip.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zone_run_world as zw  # noqa: E402

HFOV = 2 * math.atan(320 / 509.28)     # RGB 640 px wide, fx 509.28
MAX_RANGE, MAX_INCIDENCE = 2.5, math.radians(55)


def main():
    run = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "wall_view_profile.png"
    reg = json.loads((run / "prior_room.json").read_text())["transform"]
    R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
    l2w = lambda p: zw.studio_to_world(np.atleast_2d(np.asarray(p, float)) @ R.T + t)  # noqa: E731
    w2l = lambda w: (zw.world_to_studio(w) - t) @ R  # noqa: E731

    # wall face (world): north wall or a column in front of it
    xs = np.arange(zw.FACE["west"] + 0.1, zw.FACE["east"] - 0.1, 0.25)
    face_y = np.full(len(xs), zw.FACE["north"])
    on_column = np.zeros(len(xs), bool)
    for g in zw.WORLD["geometry"]:
        if not g["name"].startswith("column"):
            continue
        (cx, cy, _), (sx, sy, _) = g["center"], g["size"]
        m = (np.abs(xs - cx) <= sx / 2) & (cy + sy / 2 >= zw.FACE["north"] - 0.05)
        face_y[m] = np.minimum(face_y[m], cy - sy / 2)
        on_column |= m
    wall_w = np.c_[xs, face_y - 0.03]
    wall_l = w2l(wall_w)
    normal_l = w2l(wall_w + np.array([0, -1.0])) - wall_l      # into the room

    # SLAM map of the run for line of sight
    meta = {}
    for line in (run / "map.yaml").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    res = float(meta["resolution"])
    org = [float(v) for v in meta["origin"].strip("[]").split(",")[:2]]
    occ = cv2.imread(str(run / "map.pgm"), cv2.IMREAD_UNCHANGED)
    hgt = occ.shape[0]

    def clear(a, b):
        n = max(2, int(np.hypot(*(b - a)) / (res / 2)))
        p = a + np.linspace(0, 1, n)[:, None] * (b - a)
        p = p[: int(n * 0.92)]                                  # stop just short of the wall itself
        c = ((p[:, 0] - org[0]) / res).astype(int)
        r = hgt - 1 - ((p[:, 1] - org[1]) / res).astype(int)
        ok = (c >= 0) & (c < occ.shape[1]) & (r >= 0) & (r < hgt)
        return not np.any(occ[r[ok], c[ok]] < 100)

    # poses: trail points heading along travel; scans at reached goals
    trail = np.asarray(json.loads((run / "trail.json").read_text()), float)[:, :2]
    poses = []
    for i in range(len(trail) - 1):
        d = trail[i + 1] - trail[i]
        if np.hypot(*d) > 0.05:
            poses.append((trail[i], math.atan2(d[1], d[0]), False))
    ev = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines() if l.strip()]
    goal, last_heading, scans = None, None, []
    for e in ev:
        if e["event"] == "navigate":
            goal = np.array([e["x"], e["y"]])
        elif e["event"] == "action_result" and e.get("kind") != "scan":
            if e.get("status") == 4 and goal is not None:
                scans.append([goal, None])
        elif e["event"] == "action_result" and e.get("kind") == "scan" and scans:
            scans[-1][1] = e.get("status")
    for p, st in scans:
        k = int(np.argmin(np.hypot(*(trail - p).T)))
        if st == 4:
            poses.append((p, None, True))
        elif k + 1 < len(trail):
            d = trail[min(k + 1, len(trail) - 1)] - trail[max(k - 1, 0)]
            poses.append((p, math.atan2(d[1], d[0]), False))

    best = np.full(len(xs), np.inf)
    for (p, yaw, full) in poses:
        v = wall_l - p
        dist = np.hypot(v[:, 0], v[:, 1])
        inc = np.arccos(np.clip(np.sum(-v * normal_l, 1) / np.maximum(dist, 1e-6), -1, 1))
        ok = (dist <= MAX_RANGE) & (inc <= MAX_INCIDENCE)
        if not full:
            ang = np.abs((np.arctan2(v[:, 1], v[:, 0]) - yaw + math.pi) % (2 * math.pi) - math.pi)
            ok &= ang <= HFOV / 2
        for j in np.nonzero(ok & (dist < best))[0]:
            if clear(p, wall_l[j]):
                best[j] = dist[j]

    seg = {}
    for x, b, col in zip(xs, best, on_column):
        k = int(x)
        s = seg.setdefault(k, [])
        s.append(b)
    rows = [(k, round(float(np.min(v)), 2) if np.isfinite(np.min(v)) else None,
             round(float(np.mean(np.isfinite(v))), 2)) for k, v in sorted(seg.items())]
    print("x_m  best_view_m  share_viewed")
    for k, b, sh in rows:
        print(f"{k:>3}-{k + 1:<3} {str(b):>8} {sh:>8}")
    full_scans = sum(1 for _, st in scans if st == 4)
    print(json.dumps(dict(poses=len(poses), reached_goals=len(scans), full_scans=full_scans,
                          aborted_scans=sum(1 for _, st in scans if st == 6),
                          wall_points=len(xs), viewed=int(np.isfinite(best).sum()),
                          columns_x=[round(float(g["center"][0]), 2) for g in zw.WORLD["geometry"]
                                     if g["name"].startswith("column")])))

    S = 50
    W = int((zw.FACE["east"] - zw.FACE["west"] + 0.4) * S)
    img = np.full((140, W, 3), 255, np.uint8)
    X = lambda x: int((x - zw.FACE["west"] + 0.2) * S)  # noqa: E731
    for x, b, col in zip(xs, best, on_column):
        color = (60, 60, 220) if not np.isfinite(b) else ((60, 190, 60) if b <= 1.6 else (40, 170, 240))
        cv2.rectangle(img, (X(x - 0.125), 30), (X(x + 0.125), 70), color, -1)
        if col:
            cv2.rectangle(img, (X(x - 0.125), 22), (X(x + 0.125), 30), (90, 90, 90), -1)
    for k in range(int(zw.FACE["west"]), int(zw.FACE["east"]) + 1):
        cv2.line(img, (X(k), 72), (X(k), 80), (0, 0, 0), 1)
        cv2.putText(img, str(k), (X(k) - 6, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(out), img)
    print(out)


if __name__ == "__main__":
    main()
