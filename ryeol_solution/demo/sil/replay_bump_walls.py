#!/usr/bin/env python3
"""Replay a run's bumps through bump_walls.BumpWalls offline (pairing diagnosis).

  python3 replay_bump_walls.py RUN_DIR
Bump hit points come from 'bump' events, robot centres from the 'recovery_start'
logged right after each bump; yaw = direction centre -> hit. The trail is the
run's trail.json (final), so the extension check is approximate.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bump_walls import BumpWalls  # noqa: E402


def main():
    run = Path(sys.argv[1])
    ev = [json.loads(line) for line in open(run / "events.jsonl")]
    trail = json.load(open(run / "trail.json")) if (run / "trail.json").exists() else []
    bw = BumpWalls()
    for i, e in enumerate(ev):
        if e["event"] != "bump" or e.get("wall_half_m", 0.6) < 0.3:
            continue
        rec = next((f for f in ev[i + 1:i + 6] if f["event"] == "recovery_start"), None)
        if rec is None:
            print("bump without recovery_start, skipped", e["x"], e["y"])
            continue
        yaw = math.atan2(e["y"] - rec["y"], e["x"] - rec["x"])
        h = np.array([e["x"], e["y"]])
        cands = []
        for q, qyaw in bw.hits:
            d = float(np.linalg.norm(h - q))
            if d < 1e-6:
                continue
            u = (h - q) / d
            n = np.array([-u[1], u[0]])
            into = [abs(math.cos(a) * n[0] + math.sin(a) * n[1]) for a in (yaw, qyaw)]
            cands.append((round(d, 2), [round(v, 2) for v in into]))
        w = bw.add(h, yaw, None, trail)
        print(f"bump ({e['x']:.2f},{e['y']:.2f}) yaw {math.degrees(yaw):6.1f}  vs previous (dist, |cos| to normal): {cands}"
              f"  -> {'WALL ' + str(np.round(w['p0'], 2)) + '..' + str(np.round(w['p1'], 2)) if w else '-'}")


if __name__ == "__main__":
    main()
