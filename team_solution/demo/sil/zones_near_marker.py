#!/usr/bin/env python3
"""Blocked zones / bumps / skipped goals of a SIL run in world coordinates, and their distance to a marker.

  python3 zones_near_marker.py RUN_DIR WORLD_JSON START_X START_Y START_YAW MARKER_ID
"""

import json
import math
import sys
from pathlib import Path


def main():
    run, world = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    sx, sy, syaw = map(float, sys.argv[3:6])
    mid = int(sys.argv[6])
    c, s = math.cos(syaw), math.sin(syaw)

    def w(x, y):
        return sx + c * x - s * y, sy + s * x + c * y

    m = next(t for t in world["targets"] if t["id"] == mid)
    mx, my = m["position"][:2]
    print("marker", mid, (mx, my), "normal_yaw", round(m.get("normal_yaw", 0.0), 2))
    ev = [json.loads(line) for line in open(run / "events.jsonl")]
    t0 = next(e["time"] for e in ev if e["event"] == "started")
    for e in ev:
        if e["event"] in ("blocked_zone", "bump", "goal_skipped", "inspection") and e.get("x") is not None:
            x, y = w(e["x"], e["y"])
            print(round(e["time"] - t0), e["event"], e.get("reason"), e.get("kind"), e.get("radius_m"),
                  (round(x, 2), round(y, 2)), "to marker", round(math.hypot(x - mx, y - my), 2))
    zones = json.loads((run / "blocked_zones.json").read_text())["zones"]
    for z in zones:
        x, y = w(z["x"], z["y"])
        d = math.hypot(x - mx, y - my)
        if d < 4:
            print("zone", z["reason"], round(z["radius_m"], 2), (round(x, 2), round(y, 2)), "to marker", round(d, 2))


if __name__ == "__main__":
    main()
