#!/usr/bin/env python3
"""Summarise the 2026-11-16 wireless field runs (run1..run5) on one scale.

Reads only the saved evidence (events.jsonl, launch.log, perception_metrics.json,
candidate_rejected_*.json, observation_samples.jsonl, trail.json). Prints a JSON
table and writes analysis/field_runs_summary.json.
"""

import glob
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parent / "wireless"
RUNS = sorted(EV.glob("evidence_20261116_run*"))
LOG_PATTERNS = {
    "rpp_collision_ahead": r"detected collision ahead",
    "controller_patience": r"Controller patience exceeded",
    "failed_progress": r"Failed to make progress",
    "planner_failed": r"failed to plan",
    "tf_too_old": r"Transform data too old|extrapolation",
    "loop_missed": r"Control loop missed",
    "goal_failed": r"\[bt_navigator\]: Goal failed",
    "collision_monitor_stop": r"Robot to stop due to invalid source",
}


def summarise(run):
    ev = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
    started = next((e["time"] for e in ev if e["event"] == "started"), ev[0]["time"])
    end = next((e["time"] for e in ev if e["event"] == "finished"), ev[-1]["time"])
    reason = next((e.get("reason") for e in ev if e["event"] == "finished"), None)
    nav = Counter()
    nav_time = Counter()
    scan_time, scans, full_scans = 0.0, 0, 0
    first_fail = None
    for i, e in enumerate(ev):
        if e["event"] in ("navigate", "scan"):
            res = next((f for f in ev[i + 1:] if f["event"] == "action_result"), None)
            if res is None:
                continue
            dur = res["time"] - e["time"]
            if e["event"] == "scan":
                scans += 1
                full_scans += abs(e.get("angle_rad", 0)) > 6
                scan_time += dur
            else:
                key = (e["kind"], {4: "ok", 5: "cancel", 6: "abort"}.get(res["status"], str(res["status"])))
                nav[key] += 1
                nav_time[key] += dur
                if res["status"] != 4 and first_fail is None:
                    first_fail = round(e["time"] - started, 1)
    log = (run / "launch.log").read_text(errors="replace") if (run / "launch.log").exists() else ""
    logc = {k: len(re.findall(p, log)) for k, p in LOG_PATTERNS.items()}
    pm = json.loads((run / "perception_metrics.json").read_text()) if (run / "perception_metrics.json").exists() else {}
    rejected = []
    for f in sorted(glob.glob(str(run / "candidate_rejected_*.json"))):
        d = json.loads(Path(f).read_text())
        c = d["corners"][0]
        edge = min(math.dist(c[k], c[(k + 1) % 4]) for k in range(4))
        rejected.append(dict(id=d["id"], edge_px=round(edge, 1), reason=d.get("reason")))
    obs = []
    if (run / "observation_samples.jsonl").exists():
        for line in (run / "observation_samples.jsonl").read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                obs.append(dict(id=o["id"], edge_px=round(o["minimum_edge_px"], 1),
                                range_m=round(o["optical_xyz"][2], 2)))
    trail_m = None
    if (run / "trail.json").exists():
        t = json.loads((run / "trail.json").read_text())
        trail_m = round(sum(math.dist(a, b) for a, b in zip(t, t[1:])), 1)
    evc = Counter(e["event"] for e in ev)
    return dict(
        run=run.name.split("_")[-1], reason=reason, elapsed_s=round(end - started, 1),
        nav={f"{k}/{s}": [n, round(nav_time[(k, s)], 0)] for (k, s), n in sorted(nav.items())},
        nav_time_s=round(sum(nav_time.values()), 0), scan_time_s=round(scan_time, 0), scans=scans,
        full_scans=full_scans, first_failure_s=first_fail, trail_m=trail_m,
        events={k: evc[k] for k in ("local_view", "marker_pull", "blocked_zone", "recovery_start",
                                    "inspection", "target_confirmed", "prior_room_locked") if evc[k]},
        log=logc, perception={k: pm.get(k) for k in ("rgb_received", "paired", "candidates", "observations",
                                                     "provisional", "unmatched_dropped")},
        rejected=rejected, observations=obs)


def main():
    rows = [summarise(r) for r in RUNS]
    (HERE / "field_runs_summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
