#!/usr/bin/env python3
"""Why did scans (Nav2 Spin) abort in a run? Reads the `scan_abort_costmap` events and the
scan_abort_NN.npz local costmaps that demo_autopilot.py saves at each abort.

  python3 analysis/scan_aborts.py RUN_DIR [--png out.png]

Per abort: robot pose, clearance to mapped / virtual obstacles in the SLAM map, nearest lethal or
inscribed local-costmap cell (distance, bearing from the heading), cells within 0.35 m. Then a
verdict: 'costmap obstacle at the robot' (something the 1 Hz SLAM map does not show: people,
chair legs, LiDAR noise) vs 'map obstacle close' vs 'nothing within 0.35 m' (time allowance or
controller, not geometry).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    run = Path(a.run)
    ev = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines() if l.strip()]
    t0 = next((e["time"] for e in ev if e["event"] == "started"), ev[0]["time"] if ev else 0)
    aborts = [e for e in ev if e["event"] == "scan_abort_costmap"]
    scans = [e for e in ev if e["event"] == "action_result" and e.get("kind") == "scan"]
    print(f"scan steps: {sum(1 for e in scans if e.get('status') == 4)} ok, "
          f"{sum(1 for e in scans if e.get('status') == 6)} aborted; snapshots {len(aborts)}")
    verdicts = {}
    for e in aborts:
        cm = e.get("costmap_min_m")
        mc = e.get("map_clearance_m")
        if cm is not None and cm < 0.35 and (mc is None or mc > cm + 0.15):
            v = "costmap obstacle at the robot, not in the SLAM map"
        elif mc is not None and mc < 0.35:
            v = "map obstacle close"
        elif cm is None or cm >= 0.35:
            v = "nothing within 0.35 m (time allowance / controller)"
        else:
            v = "costmap obstacle close"
        verdicts[v] = verdicts.get(v, 0) + 1
        print(f"  #{e.get('n'):>2} t {e['time'] - t0:6.1f}s at ({e.get('x')}, {e.get('y')}) yaw {e.get('yaw')} | "
              f"map {mc} m, virtual {e.get('virtual_clearance_m')} m | costmap {cm} m at "
              f"{e.get('costmap_bearing_deg')} deg, cells<0.35 m {e.get('costmap_cells_within_0_35')} -> {v}")
    for v, n in sorted(verdicts.items(), key=lambda kv: -kv[1]):
        print(f"{n:>3} x {v}")
    if a.png and aborts:
        import cv2
        tiles = []
        for e in aborts:
            f = run / str(e.get("file"))
            if not f.exists():
                continue
            d = np.load(f)
            cm = d["costmap"].astype(np.int16)
            img = np.full(cm.shape + (3,), 255, np.uint8)
            img[cm < 0] = (200, 200, 200)
            img[(cm > 0) & (cm < 99)] = np.stack([255 - cm[(cm > 0) & (cm < 99)] * 2] * 3, -1).astype(np.uint8)
            img[cm >= 99] = (0, 0, 220)
            res, ox, oy = float(d["resolution"]), *d["origin"]
            rx, ry, ryaw = d["robot"]
            c, r = int((rx - ox) / res), int((ry - oy) / res)
            img = img[::-1].copy()
            r = img.shape[0] - 1 - r
            cv2.circle(img, (c, r), max(1, int(0.17 / res)), (0, 160, 0), 1)
            cv2.line(img, (c, r), (int(c + 8 * math.cos(ryaw)), int(r - 8 * math.sin(ryaw))), (0, 160, 0), 1)
            tiles.append(cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
        if tiles:
            h = max(t.shape[0] for t in tiles)
            row = np.hstack([np.pad(t, ((0, h - t.shape[0]), (0, 4), (0, 0)), constant_values=255) for t in tiles])
            cv2.imwrite(a.png, row)
            print("wrote", a.png)


if __name__ == "__main__":
    main()
