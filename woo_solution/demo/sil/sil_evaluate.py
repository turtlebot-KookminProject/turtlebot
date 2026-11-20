#!/usr/bin/env python3
"""Score one SIL demo run like the course sheet (offline; uses SIL ground truth).

Map frame = start pose (odom reset before SLAM). Targets are transformed from
world coordinates into the start frame and compared with markers.csv.
"""

import csv
import json
import math
import sys
from pathlib import Path


def to_start(p, start):
    x0, y0, a = start
    dx, dy = p[0] - x0, p[1] - y0
    return [math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy]


def main():
    run, sil = Path(sys.argv[1]), Path(sys.argv[2])
    world = json.loads((sil / "world_used.json").read_text())
    meta = json.loads((sil / "sil_meta.json").read_text())
    start = meta["reset_calls"][0]["world_pose"] if meta.get("reset_calls") else meta["start"]
    truth = [list(map(float, r)) for r in csv.reader((sil / "truth.csv").open()) if r and r[0] != "wall_time"]
    mission = json.loads((run / "mission.json").read_text())
    events = [json.loads(line) for line in (run / "events.jsonl").open()] if (run / "events.jsonl").exists() else []
    t_start = next((e["time"] for e in events if e["event"] == "started"), None)
    t_end = next((e["time"] for e in events if e["event"] == "finished"), None)
    found = {}
    if (run / "markers.csv").exists():
        for r in csv.DictReader((run / "markers.csv").open()):
            found[int(r["id"])] = (float(r["x"]), float(r["y"]))
    confirm_t = {e["id"]: e["time"] - t_start for e in events if e["event"] == "target_confirmed" and t_start}
    rows, score = [], 0
    for t in world["targets"]:
        tid = t["id"]
        p = t["position"]
        mission_truth = [r for r in truth if t_start is None or (t_start <= r[0] <= (t_end or 1e18))]
        closest = min((math.hypot(r[1] - p[0], r[2] - p[1]) for r in mission_truth), default=math.inf)
        expect = to_start(p, start)
        est = found.get(tid)
        err = math.hypot(est[0] - expect[0], est[1] - expect[1]) if est else None
        explore = closest <= 2.0
        recog = est is not None
        map_ok = recog and err is not None and err <= 0.5
        score += 10 * explore + 10 * recog + 5 * map_ok
        rows.append(dict(id=tid, size_m=t["size"], closest_approach_m=round(closest, 3), approached_2m=explore,
                         recognised=recog, expected_xy=[round(v, 3) for v in expect],
                         reported_xy=[round(v, 3) for v in est] if est else None,
                         position_error_m=None if err is None else round(err, 3), map_ok_0p5m=map_ok,
                         confirmed_at_s=None if tid not in confirm_t else round(confirm_t[tid], 1)))
    wrong_ids = sorted(set(found) - {t["id"] for t in world["targets"]})
    collisions = sum(1 for _ in (sil / "collisions.jsonl").open()) if (sil / "collisions.jsonl").exists() else None
    path = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(truth, truth[1:]))
    origin = json.loads((run / "origin_check.json").read_text()) if (run / "origin_check.json").exists() else None
    out = dict(run=str(run), reason=mission.get("reason"), elapsed_s=round(mission.get("elapsed_sec", 0), 1),
               all_found=len(rows) == sum(r["recognised"] for r in rows) and not wrong_ids,
               score_without_time=score, of=75, wrong_ids=wrong_ids, collisions=collisions,
               truth_path_m=round(path, 2), origin_check=origin, targets=rows,
               files={f: (run / f).exists() for f in ("map.pgm", "map.yaml", "markers.csv", "map_with_markers.png")})
    print(json.dumps(out, indent=1))
    (run / "sil_score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
