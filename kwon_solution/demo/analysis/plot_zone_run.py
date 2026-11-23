#!/usr/bin/env python3
"""Plot a zone-restricted field run on the 11-06 studio map (development tool).

  python3 analysis/plot_zone_run.py RUN_DIR [OUT.png]

Draws the studio map, the practice zone (prior/studio_zone), the run's trail and goals
moved into the studio frame with the run's locked registration (prior_room.json), and
prints how much of the trail stayed inside the zone and how far along the band it went.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prior_room import load_map  # noqa: E402


def main():
    run = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "zone_run.png"
    pr = json.loads((run / "prior_room.json").read_text())
    reg = pr["transform"]
    R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
    occ, res, origin = load_map(HERE / "prior/studio_final.yaml")
    zone = load_map(HERE / "prior/studio_zone.yaml")[0] > 127
    h, w = occ.shape

    def px(pts_live):
        q = np.asarray(pts_live, float) @ R.T + t
        return np.c_[(q[:, 0] - origin[0]) / res, h - 1 - (q[:, 1] - origin[1]) / res].astype(int)

    trail = np.asarray(json.loads((run / "trail.json").read_text()), float)[:, :2]
    tp = px(trail)
    ok = (tp[:, 0] >= 0) & (tp[:, 0] < w) & (tp[:, 1] >= 0) & (tp[:, 1] < h)
    inside = np.zeros(len(tp), bool)
    inside[ok] = zone[tp[ok, 1], tp[ok, 0]]
    ev = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines() if l.strip()]
    goals = [(e["x"], e["y"], e.get("kind")) for e in ev if e["event"] == "navigate"]
    img = cv2.cvtColor(np.where(occ < 50, 40, np.where(occ > 250, 255, 205)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[zone] = (0.55 * img[zone] + 0.45 * np.array([120, 210, 120])).astype(np.uint8)
    cz, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cz, -1, (0, 130, 0), 2)
    cv2.polylines(img, [tp.reshape(-1, 1, 2)], False, (200, 60, 0), 2)
    for (gx, gy, kind) in goals:
        p = px([[gx, gy]])[0]
        cv2.circle(img, tuple(int(v) for v in p), 4, (0, 0, 220) if kind == "explore" else (0, 160, 230), -1)
    s = px([[0, 0]])[0]
    cv2.drawMarker(img, tuple(int(v) for v in s), (220, 0, 220), cv2.MARKER_STAR, 18, 2)
    ys, xs = np.nonzero(zone)
    crop = img[max(ys.min() - 60, 0):ys.max() + 60, max(xs.min() - 60, 0):xs.max() + 60]
    cv2.imwrite(str(out), crop)
    # extent along the band: project trail on the zone's principal axis
    zp = np.c_[xs, ys].astype(float)
    c = zp.mean(0)
    axis = np.linalg.svd(zp - c, full_matrices=False)[2][0]
    span_zone = (zp - c) @ axis
    span_trail = (tp - c) @ axis
    L = (span_zone.max() - span_zone.min()) * res
    covered = (span_trail.max() - span_trail.min()) * res
    print(json.dumps(dict(trail_points=int(len(tp)), inside_zone=round(float(inside.mean()), 3),
                          band_length_m=round(float(L), 1), trail_extent_along_band_m=round(float(covered), 1),
                          trail_from_end_m=[round(float((span_trail.min() - span_zone.min()) * res), 1),
                                            round(float((span_zone.max() - span_trail.max()) * res), 1)],
                          goals=len(goals), image=str(out))))


if __name__ == "__main__":
    main()
