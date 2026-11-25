#!/usr/bin/env python3
"""Per-trial metrics for a SIL batch (run inside the chroot: python3 analyze_batch.py BATCH_DIR).

From ground truth (sil/truth.csv, collisions.jsonl, world_used.json) and the
mission output: markers recognised + when, collisions by object class, stuck
time (>=20 s windows moving < 0.3 m), time inside the room vs outside,
path length, goals by outcome, phantom free space in the final map.
"""

import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np


def stuck_seconds(t, xy, window=20.0, move=0.3):
    total, i = 0.0, 0
    j = 0
    stuck = np.zeros(len(t), bool)
    for i in range(len(t)):
        while j < len(t) and t[j] - t[i] < window:
            j += 1
        if j >= len(t):
            break
        seg = xy[i:j + 1]
        if np.max(np.linalg.norm(seg - seg[0], axis=1)) < move:
            stuck[i:j + 1] = True
    dt = np.diff(t, prepend=t[0])
    return float(dt[stuck].sum())


def trial(d):
    d = Path(d)
    out = {"tag": d.name}
    run = Path(os.path.realpath(d / "current"))
    try:
        score = json.loads((d / "score.json").read_text())
    except Exception:
        score = {}
    out.update(found=sum(1 for t in score.get("targets", []) if t.get("recognised")), of=len(score.get("targets", [])),
               wrong_ids=score.get("wrong_ids"), score=score.get("score_without_time"),
               map_err=[t.get("map_error_m") for t in score.get("targets", []) if t.get("recognised")])
    rows = list(csv.DictReader(open(d / "sil/truth.csv")))
    ev = [json.loads(line) for line in open(run / "events.jsonl") if line.strip()]
    t_start = next((e["time"] for e in ev if e["event"] == "started"), None)
    t_end = next((e["time"] for e in ev if e["event"] == "finished"), None)
    t = np.array([float(r["wall_time"]) for r in rows])
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    m = (t >= (t_start or t[0])) & (t <= (t_end or t[-1]))
    t, xy = t[m], xy[m]
    out["path_m"] = round(float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))), 1) if len(xy) > 1 else 0
    out["stuck_s"] = round(stuck_seconds(t, xy), 0) if len(t) > 10 else None
    conf = [round(e["time"] - t_start, 0) for e in ev if e["event"] == "target_confirmed"]
    out["confirm_times_s"] = conf
    cols = [json.loads(line) for line in open(d / "sil/collisions.jsonl") if line.strip()]
    kinds = {}
    for c in cols:
        k = re.sub(r"[_0-9]+$", "", re.sub(r"__?\d.*$", "", c["box"]))
        kinds[k] = kinds.get(k, 0) + 1
    out["collisions"] = kinds
    nav = {}
    for i, e in enumerate(ev):
        if e["event"] == "navigate":
            res = next((f for f in ev[i + 1:] if f["event"] == "action_result"), None)
            if res:
                key = "%s/%s" % (e["kind"], {4: "ok", 5: "cancel", 6: "abort"}.get(res["status"], res["status"]))
                n, s = nav.get(key, (0, 0.0))
                nav[key] = (n + 1, round(s + res["time"] - e["time"], 0))
    out["nav"] = nav
    evc = {}
    for e in ev:
        evc[e["event"]] = evc.get(e["event"], 0) + 1
    out["events"] = {k: v for k, v in evc.items() if k in ("local_view", "marker_pull", "blocked_zone", "recovery_start",
                                                          "prior_room_locked", "inspection", "scan", "bump",
                                                          "bump_wall", "no_progress_cancel", "idle_escape", "global_view")}
    locks = [round(e["time"] - t_start, 0) for e in ev if e["event"] == "prior_room_locked"]
    if locks:
        out["room_locked_at_s"] = locks[0]
    rec = [e for e in ev if e["event"] == "recovery_end"]
    if rec:
        out["recoveries"] = [(e.get("outcome"), e.get("moved_m")) for e in rec]
    # robot outside the room interior (world bounds of the plan)
    w = json.loads((d / "sil/world_used.json").read_text())
    x0, y0, x1, y1 = w["floor"]["bounds"]
    out["robot_outside_room"] = int(np.sum((xy[:, 0] < 0.2) | (xy[:, 1] < -0.7) | (xy[:, 0] > x1) | (xy[:, 1] > y1)))
    pm = run / "perception_metrics.json"
    if pm.exists():
        p = json.loads(pm.read_text())
        out["perception"] = {k: p.get(k) for k in ("candidates", "observations", "provisional")}
    met = [e for e in ev if e["event"] == "demo_metrics"]
    if met:
        out["skipped_blur"] = met[0].get("depth_frames_skipped_blur")
    return out


def main():
    b = Path(sys.argv[1])
    res = []
    for d in sorted(p for p in b.iterdir() if p.is_dir() and (p / "sil").exists()):
        try:
            res.append(trial(d))
        except (OSError, ValueError, StopIteration) as exc:     # trial that never started (start-up failure)
            res.append(dict(tag=d.name, error=f"{type(exc).__name__}: {exc}"))
    (b / "analysis.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
