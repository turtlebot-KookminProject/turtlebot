#!/usr/bin/env python3
"""Which runs hit a time limit: the 600 s mission limit and per-goal action time-outs.

  python3 analysis/time_limits.py RUN_DIR [RUN_DIR ...]   (dirs containing events.jsonl + mission.json)
Per run: mission end reason and elapsed, goals cancelled at their action time-out
(status 5 with elapsed >= timeout - 0.5), seconds spent on them, no-progress
cancels, recoveries cut by the mission limit, and the action time-out values used.
"""

import json
import sys
from pathlib import Path


def run_stats(run):
    run = Path(run)
    ev = [json.loads(line) for line in open(run / "events.jsonl") if line.strip()]
    mission = json.loads((run / "mission.json").read_text()) if (run / "mission.json").exists() else {}
    out = dict(reason=mission.get("reason"), elapsed=round(mission.get("elapsed_sec") or 0),
               limit=mission.get("time_limit_sec"))
    pend, timeouts, timeout_s, kinds, budgets = None, 0, 0.0, {}, set()
    for e in ev:
        if e["event"] == "navigate":
            pend = e
            budgets.add(round(e.get("action_timeout_sec") or 0))
        elif e["event"] == "action_result" and pend is not None and e.get("kind") == pend.get("kind"):
            dt = e["time"] - pend["time"]
            if e["status"] == 5 and dt >= (pend.get("action_timeout_sec") or 1e9) - 0.5:
                timeouts += 1
                timeout_s += dt
                kinds[pend["kind"]] = kinds.get(pend["kind"], 0) + 1
            pend = None
    out.update(goal_timeouts=timeouts, goal_timeout_s=round(timeout_s), timeout_kinds=kinds,
               no_progress=sum(e["event"] == "no_progress_cancel" for e in ev),
               recovery_cut=sum(e["event"] == "recovery_end" and e.get("outcome") == "time_limit" for e in ev),
               action_timeouts=sorted(budgets))
    return out


def main():
    for d in sys.argv[1:]:
        d = Path(d)
        try:
            s = run_stats(d)
        except (OSError, ValueError) as exc:
            print(f"{d}: {exc}")
            continue
        print(json.dumps(dict(run=str(d), **s), ensure_ascii=False))


if __name__ == "__main__":
    main()
