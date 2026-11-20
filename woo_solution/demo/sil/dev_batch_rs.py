#!/usr/bin/env python3
"""Run SIL trials in parallel inside the DEV-server noble chroot (host python3.8 compatible).

  python3 dev_batch.py BATCH_NAME trials.json [--parallel 6] [--domain-base 120]

trials.json: list of {tag, world, start:[x,y,yaw]|null, sil_args, autopilot:{...},
demo_args:[...], prior:true|false, prior_fixed:true|false}. Each trial gets its own ROS domain (LOCALHOST
discovery) and output dir PROJECT/sil_runs/BATCH/TAG. Writes BATCH/summary.json.
Batches running at the same time need different --domain-base values (trial i uses
domain base+i); two batches on the same domains cross-talk and Nav2 fails to start.
"""

import json
import os
import subprocess
import sys
import time

W = "/workspace/mart_team2/tb4_isaac_20261116"
PROJECT = W + "/project"
DEMO = PROJECT + "/ab_rs/demo"
WS = PROJECT + "/outputs/tb4_isaac_exploration"


def launch(batch, i, t, base=120):
    out = "%s/ab_rs/sil_runs/%s" % (PROJECT, batch)
    os.makedirs("%s/%s" % (out, t["tag"]), exist_ok=True)
    env = {
        "TB4_DOMAIN": str(base + i), "TB4_DISCOVERY_RANGE": "LOCALHOST", "TB4_WS": WS,
        "TB4_DEMO_DIR": DEMO, "TB4_SIL_RUNS": out, "TB4_SIL_ARGS": t.get("sil_args", ""),
        "TB4_SIL_START": " ".join(str(v) for v in t["start"]) if t.get("start") else "",
        "TB4_AUTOPILOT_PARAMS": json.dumps(t.get("autopilot", {})),
        "TB4_PRIOR_DIR": DEMO + "/sil/prior_sil" if t.get("prior") else DEMO + "/sil/no_prior",
        "TB4_FORCE_RECOVERY_AT": str(t.get("force_recovery_at", -1)),
        # prior_fixed: lock the dev guard to the known start pose (tests the wall emulation without registration)
        "TB4_PRIOR_FIXED": " ".join(str(v) for v in t["start"]) if t.get("prior_fixed") and t.get("start") else "",
        "HOME": "/root", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1", "TB4_READY_TIMEOUT": "180",     # many trials starting at once: Nav2 activation can exceed 90 s
    }
    cmd = ["/usr/bin/env"] + ["%s=%s" % kv for kv in env.items()] + [
        "bash", DEMO + "/sil/sil_trial.sh", t["tag"], DEMO + "/sil/" + t["world"]] + t.get("demo_args", [])
    log = open("%s/%s/batch_stdout.log" % (out, t["tag"]), "w")
    full = [W + "/run_in_noble.sh"] + cmd
    e = dict(os.environ, ROS_DOMAIN_ID=str(base + i), NOBLE_CWD=DEMO + "/sil")
    return subprocess.Popen(full, stdout=log, stderr=subprocess.STDOUT, env=e, start_new_session=True), out


def summarise(out, tag):
    d = "%s/%s" % (out, tag)
    res = {"tag": tag}
    try:
        res["score"] = json.load(open(d + "/score.json"))
    except Exception as exc:  # noqa: BLE001
        res["score_error"] = str(exc)
    try:
        run = os.path.realpath(d + "/current")
        ev = [json.loads(line) for line in open(run + "/events.jsonl") if line.strip()]
        counts = {}
        for e in ev:
            counts[e["event"]] = counts.get(e["event"], 0) + 1
        res["events"] = counts
        res["run"] = run
    except Exception as exc:  # noqa: BLE001
        res["events_error"] = str(exc)
    return res


def main():
    batch, spec = sys.argv[1], json.load(open(sys.argv[2]))
    par = int(sys.argv[sys.argv.index("--parallel") + 1]) if "--parallel" in sys.argv else 6
    base = int(sys.argv[sys.argv.index("--domain-base") + 1]) if "--domain-base" in sys.argv else 120
    assert base + len(spec) <= 232, "ROS domain ids must stay <= 232"
    pending, running, done = list(enumerate(spec)), [], []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < par:
            i, t = pending.pop(0)
            p, out = launch(batch, i, t, base)
            running.append((p, out, t["tag"]))
            time.sleep(20)          # stagger start-up (DDS discovery, CPU)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                done.append(summarise(item[1], item[2]))
                done[-1]["rc"] = item[0].returncode
                print("%6.0fs done %s rc=%s" % (time.time() - t0, item[2], item[0].returncode), flush=True)
        time.sleep(5)
    out = "%s/ab_rs/sil_runs/%s" % (PROJECT, batch)
    json.dump(done, open(out + "/summary.json", "w"), indent=1)
    print("BATCH_DONE", batch, flush=True)


if __name__ == "__main__":
    main()
