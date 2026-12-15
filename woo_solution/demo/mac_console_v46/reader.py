"""Executed from memory on the Gram. No ROS dependencies, writes or launch commands."""
import datetime
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path.home() / "tb4_demo"
RUNS = ROOT / "runs"
MAX_FILE = 8 << 20
MAX_STILLS = 3
RUN = r"[0-9]{8}_[0-9]{6}"
MID = r"[0-9]{1,5}"


def is_png(blob):
    """Validate a complete non-interlaced camera/map PNG before relaying any bytes."""
    if not isinstance(blob, bytes) or not 57 <= len(blob) <= MAX_FILE or not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    # Bound inflate output independently of the compressed file size. The camera
    # and costmap writers produce grayscale / RGB, optionally with alpha.
    offset = 8
    compressed = bytearray()
    stride = height = color = None
    palette = pixels = ended = False
    view = memoryview(blob)
    for _ in range(8192):
        if offset + 12 > len(blob):
            return False
        length, kind = struct.unpack_from(">I4s", blob, offset)
        data_start = offset + 8
        stop = data_start + length
        if (stop + 4 > len(blob) or not re.fullmatch(b"[a-zA-Z]{2}[A-Z][a-zA-Z]", kind)
                or zlib.crc32(view[offset + 4:stop]) != struct.unpack_from(">I", blob, stop)[0]):
            return False
        if kind == b"IHDR":
            if offset != 8 or length != 13:
                return False
            width, height, depth, color, compression, filtering, interlace = struct.unpack_from(
                ">IIBBBBB", blob, data_start)
            channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
            if (not channels or depth not in (8, 16) or compression or filtering or interlace
                    or not 0 < width <= 8192 or not 0 < height <= 8192):
                return False
            stride = 1 + width * channels * (depth // 8)
            if height * stride > 64 << 20:
                return False
        elif stride is None:
            return False
        elif kind == b"PLTE":
            if palette or pixels or color not in (2, 6) or not 0 < length <= 768 or length % 3:
                return False
            palette = True
        elif kind == b"IDAT":
            if ended:
                return False
            pixels = True
            compressed.extend(view[data_start:stop])
        elif kind == b"IEND":
            if length or stop + 4 != len(blob) or not compressed:
                return False
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(compressed, height * stride + 1)
            except zlib.error:
                return False
            return (decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
                    and len(raw) == height * stride and max(raw[::stride]) <= 4)
        elif kind[0] & 32:  # Ancillary chunks cannot split the IDAT sequence.
            ended = pixels
        else:
            return False
        offset = stop + 4
    return False


def marker(row):
    return isinstance(row, dict) and type(row.get("id")) is int and 0 <= row["id"] < 65536


def promoted(row):
    return row.get("timeout_promoted") is True or row.get("submission_source") == "timeout_fallback_candidate"


def confirmed(row):
    return (marker(row)
            and row.get("confirmed") is True and row.get("timeout_promoted", False) is False
            and row.get("submission_source") != "timeout_fallback_candidate")


def confirm_time(m):
    t = m.get("confirmed_at")
    return t if type(t) in (int, float) and 0 <= t <= 1e15 else math.inf


def evidence_ids(*sources):
    """Conservative display vetoes. An unreadable verdict also blocks a photo."""
    yes, no = set(), set()
    for rows in sources:
        for row in rows if isinstance(rows, list) else ():
            if not marker(row):
                continue
            if row.get("confirmed") is True:
                yes.add(row["id"])
            if not confirmed(row):
                no.add(row["id"])
    return yes, no


def explicit_verdicts(*sources):
    """Only unanimous, well-formed rows for an ID may resolve a prior veto."""
    yes, no, invalid = set(), set(), set()
    for rows in sources:
        for row in rows if isinstance(rows, list) else ():
            if not marker(row):
                continue
            mid, value = row["id"], row.get("confirmed")
            if (type(value) is not bool or type(row.get("timeout_promoted", False)) is not bool
                    or (value and promoted(row))):
                invalid.add(mid)
            elif value:
                yes.add(mid)
            else:
                no.add(mid)
    invalid.update(yes & no)
    return yes - invalid, no - invalid


def normalize(rows, *evidence, keep_observations=False):
    """Detect conflicts across original records before sorting, deduping or slicing."""
    yes, no = evidence_ids(rows, *evidence)
    conflicts = yes & no
    chosen = {}
    for m in sorted((r for r in rows if confirmed(r)), key=confirm_time):
        if m["id"] not in conflicts:
            chosen.setdefault(m["id"], m)
            if len(chosen) == MAX_STILLS:
                break
    for m in rows:
        if not marker(m) or m["id"] in conflicts or m.get("confirmed") is not False:
            continue
        if m.get("timeout_promoted") is True or (keep_observations and not promoted(m)):
            chosen.setdefault(m["id"], m)
    return list(chosen.values())


def run_identity(run):
    # Only an opaque fingerprint leaves the host. Mutable launch attributes
    # (watchers, dashboard ownership, closed) do not change an existing run.
    record = snapshot.read_dict(run / "launch_identity.json")
    uid, pid = record.get("uid"), record.get("pid")
    instance = record.get("token")
    if (record.get("run") != str(run) or type(uid) is not int or uid != os.getuid()
            or type(pid) is not int or pid < 2 or not isinstance(instance, str)
            or not re.fullmatch("[a-f0-9]{32}", instance)):
        return ""
    canonical = json.dumps([run.name, uid, pid, instance], separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def daily(day):
    for run in sorted(RUNS.glob(day + "_*"), reverse=True):
        if (not re.fullmatch(r"[0-9]{8}_[0-9]{6}", run.name)
                or run.is_symlink() or not run.is_dir()):
            continue
        mission = snapshot.read_dict(run / "mission.json")
        state = snapshot.known(mission.get("state"), ("waiting", "running", "finished"))
        if not state:
            continue
        arm = "—"
        try:
            env = snapshot.read_small(run / "tb4_env.txt", 131072).decode(errors="replace")
            for line in env.splitlines():
                if line.startswith("TB4_FIELD_ARM_NAME="):
                    value = line.partition("=")[2].removeprefix("cand_hc_combo_v113_clean_rp40_")
                    if value == "v46_all":
                        params = snapshot.read_dict(run / "autopilot_params.json")
                        flags = [params.get(k) for k in (
                            "arrival_marker_relook_once", "relook_reapproach_once",
                            "nflb_turn_cost_and_skip_guard", "far_bearing_passive_bias",
                            "unexplored_region_unblock_retry_once")]
                        arm = ("V46-P0" if all(f is False for f in flags) else
                               "V46-Full" if all(f is True for f in flags) else "V46")
                    elif value == "v45_all":
                        arm = "C"
                    elif value in ("clean_rp40", "clean_rp40_v2", "field7"):
                        arm = value
        except (OSError, ValueError):
            pass
        rows = mission.get("targets")
        rows = normalize(rows if isinstance(rows, list) else [], snapshot.read_json(run / "markers.json"))
        yield {"run": run.name, "arm": arm, "state": state,
                   "reason": snapshot.known(mission.get("reason"), snapshot.MISSION_REASONS),
                   "elapsed_sec": snapshot.number(mission.get("elapsed_sec")),
                   "confirmed": sum(confirmed(t) for t in rows),
                   "promoted": sum(t.get("timeout_promoted") is True and t.get("confirmed") is False
                                for t in rows)}


def order(run, markers, *evidence):
    # Pose carries first confirmation times. Recover from the complete event log
    # when the pose writer or the bounded tail missed an earlier confirmation.
    valid = [m for m in markers if confirmed(m)]
    pose = snapshot.read_dict(run / "mac_pose.json").get("confirmed_at")
    times = {}
    for rows in (markers, *evidence):
        for m in rows if isinstance(rows, list) else ():
            if confirmed(m):
                times[m["id"]] = min(times.get(m["id"], math.inf), confirm_time(m))
    for m in valid:
        mid = m["id"]
        stamp = snapshot.number(pose.get(str(mid))) if isinstance(pose, dict) else None
        m["confirmed_at"] = stamp if stamp is not None else snapshot.number(times[mid])
    if valid and any(m.get("confirmed_at") is None for m in valid):
        try:
            with snapshot.regular_file(run / "events.jsonl") as f:
                left = snapshot.LOG_LIMIT
                while left > 0:
                    line = f.readline(min(262144, left))
                    if not line.endswith(b"\n"):
                        break
                    left -= len(line)
                    if b"target_confirmed" not in line:
                        continue
                    row = json.loads(line)
                    if isinstance(row, dict) and row.get("event") == "target_confirmed":
                        for m in valid:
                            if m["id"] == row.get("id") and m.get("confirmed_at") is None:
                                m["confirmed_at"] = snapshot.number(row.get("time"))
        except (OSError, ValueError):
            pass
    return normalize(markers, *evidence)


def state(previous):
    day = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y%m%d")
    run = snapshot.current_run(RUNS)
    identity = run_identity(run) if run else ""
    data = snapshot.snapshot(RUNS, previous_log=previous, render=False)
    out = {k: data[k] for k in ("run", "mission", "review", "closed", "submission", "markers")}
    out["run_identity"] = identity
    if run:
        mission = snapshot.read_dict(run / "mission.json")
        records = snapshot.read_json(run / "markers.json")
        # Capture strict verdicts before mac_snapshot filtering or deduplication
        # can hide malformed duplicates or ordinary unconfirmed observations.
        yes, no = evidence_ids(mission.get("targets"), records)
        positive, negative = explicit_verdicts(mission.get("targets"), records)
        out["file_negative_ids"] = sorted(no)
        out["file_conflict_ids"] = sorted(yes & no)
        out["file_explicit_yes"] = sorted(positive)
        out["file_explicit_no"] = sorted(negative)
        out["markers"] = order(run, data["markers"], mission.get("targets"), records)
    out["submission"]["verified"] &= data["map_source"] == "official"
    out.update(today=day, rows=list(daily(day)), log_key=data.get("log_key"))
    if ((run.name if run else None) != out["run"] or snapshot.current_run(RUNS) != run
            or (run and run_identity(run) != identity)):
        raise ValueError("run changed")
    print(json.dumps(out, separators=(",", ":"), allow_nan=False))


def photo(name, mid):
    if not re.fullmatch(RUN, name) or not re.fullmatch(MID, mid):
        raise ValueError("invalid photograph")
    run = RUNS / name
    if snapshot.current_run(RUNS) != run:
        raise ValueError("not current")
    mission = snapshot.read_dict(run / "mission.json")
    records = snapshot.read_json(run / "markers.json")
    targets = mission.get("targets") or records
    eligible = order(run, targets, records) if isinstance(targets, list) else []
    if mid not in [str(t["id"]) for t in eligible if confirmed(t) and snapshot.marker_id(t["id"])]:
        raise ValueError("not confirmed")
    directory = os.open(run, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fd = os.open(f"detection_{mid}.png", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= MAX_FILE:
                raise ValueError("not a still")
            blob = f.read(info.st_size)
            if (len(blob) != info.st_size or not is_png(blob)
                    or info.st_mtime_ns != os.fstat(fd).st_mtime_ns or snapshot.current_run(RUNS) != run):
                raise ValueError("incomplete")
            sys.stdout.buffer.write(blob)
    finally:
        os.close(directory)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "demo"))
    import mac_snapshot as snapshot

    if len(sys.argv) == 2 and re.fullmatch(r"[0-9a-f]{64}|-", sys.argv[1]):
        state(None if sys.argv[1] == "-" else sys.argv[1])
    elif len(sys.argv) == 3:
        photo(*sys.argv[1:])
    else:
        sys.exit(2)
