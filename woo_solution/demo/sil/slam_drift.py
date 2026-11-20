#!/usr/bin/env python3
"""SLAM pose error of a SIL run: map-frame bump points vs ground-truth contact points, plus scan_wall stats.

  python3 slam_drift.py TRIAL_DIR START_X START_Y START_YAW
TRIAL_DIR = BATCH/TAG (has sil/collisions.jsonl and current/ or a timestamped run dir).
The map frame starts at the start pose, so map -> world is the start pose transform.
"""

import json
import math
import sys
from pathlib import Path


def main():
    trial = Path(sys.argv[1])
    sx, sy, syaw = map(float, sys.argv[2:5])
    run = next(p for p in sorted(trial.iterdir()) if p.is_dir() and (p / "events.jsonl").exists())
    c, s = math.cos(syaw), math.sin(syaw)
    ev = [json.loads(line) for line in open(run / "events.jsonl")]
    col = [json.loads(line) for line in open(trial / "sil/collisions.jsonl")]
    t0 = next(e["time"] for e in ev if e["event"] == "started")
    for e in ev:
        if e["event"] != "bump":
            continue
        bx, by = sx + c * e["x"] - s * e["y"], sy + s * e["x"] + c * e["y"]
        near = min(col, key=lambda k: abs(k["t"] - e["time"])) if col else None
        if near is None:
            continue
        hx, hy = near["x"] + 0.22 * math.cos(near["yaw"]), near["y"] + 0.22 * math.sin(near["yaw"])
        print(f"{e['time'] - t0:5.0f}s bump map->world ({bx:5.2f},{by:5.2f})  truth contact ({hx:5.2f},{hy:5.2f}) "
              f"[{near['box']}]  error {math.hypot(bx - hx, by - hy):.2f} m  (dt {near['t'] - e['time']:+.1f}s)")
    sw = run / "scan_wall.json"
    if sw.exists():
        d = json.loads(sw.read_text())
        print("scan_wall", {k: d[k] for k in ("scans", "walled_scans", "tf_exact", "tf_latest", "tf_composed",
                                              "tf_fallback", "tf_failed", "errors") if k in d})


if __name__ == "__main__":
    main()
