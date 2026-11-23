#!/usr/bin/env python3
"""Plot ground-truth trajectories + collisions of SIL trials on the world plan.

  python3 plot_trials.py OUT.png TRIAL_DIR [TRIAL_DIR ...]
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = [(200, 0, 200), (0, 140, 255), (0, 160, 0), (255, 120, 0), (120, 0, 255), (0, 200, 200)]


def main():
    out, dirs = sys.argv[1], [Path(d) for d in sys.argv[2:]]
    w = json.loads((dirs[0] / "sil/world_used.json").read_text())
    x0, y0, x1, y1 = w["floor"]["bounds"]
    x0, y0, x1, y1 = x0 - 1.5, y0 - 1.5, x1 + 1.5, y1 + 1.5
    sc = 45
    W, H = int((x1 - x0) * sc), int((y1 - y0) * sc)
    img = np.full((H, W, 3), 255, np.uint8)
    P = lambda x, y: (int((x - x0) * sc), int(H - (y - y0) * sc))  # noqa: E731
    mirror = w.get("lidar_mirrors", [])
    transparent = set(w.get("lidar_transparent", []))
    for g in w["geometry"]:
        lo = np.array(g["center"]) - np.array(g["size"]) / 2
        hi = np.array(g["center"]) + np.array(g["size"]) / 2
        if hi[2] < 0.05 or lo[2] > 0.4:
            continue
        col = (150, 150, 150) if g.get("collision", True) else (225, 225, 225)
        if g["name"] in transparent:
            col = (255, 200, 120)
        if g["name"].startswith("locker_") and lo[2] > 0.19:
            col = (170, 210, 255)
        cv2.rectangle(img, P(lo[0], hi[1]), P(hi[0], lo[1]), col, -1)
    for m in mirror:
        if m["axis"] == 0:
            cv2.line(img, P(m["value"], m["span"][0]), P(m["value"], m["span"][1]), (255, 0, 0), 4)
    for t in w["targets"]:
        cv2.circle(img, P(*t["position"][:2]), 7, (0, 0, 0), 2)
        cv2.putText(img, "ID%d" % t["id"], (P(*t["position"][:2])[0] + 8, P(*t["position"][:2])[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for k, d in enumerate(dirs):
        rows = list(csv.DictReader(open(d / "sil/truth.csv")))
        xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])[::5]
        col = COLORS[k % len(COLORS)]
        for a, b in zip(xy, xy[1:]):
            cv2.line(img, P(*a), P(*b), col, 2)
        cv2.drawMarker(img, P(*xy[0]), col, cv2.MARKER_STAR, 22, 2)
        for line in open(d / "sil/collisions.jsonl"):
            c = json.loads(line)
            cv2.circle(img, P(c["x"], c["y"]), 4, (0, 0, 255), -1)
        cv2.putText(img, d.name, (10, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(img, "blue line: mirror  light blue: glass (LiDAR-transparent)  light orange: raised lockers  red dots: collisions",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    cv2.imwrite(out, img)
    print(out)


if __name__ == "__main__":
    main()
