"""Print one bounded, display-only snapshot of the current field run."""

import base64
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

LOG_TAIL = 64 * 1024
MAP_LIMIT = 4 * 1024 * 1024
PNG_EDGE = 512
MISSION_REASONS = {"all_targets_found", "aborted", "timeout", "clock_stalled", "interrupted"}
EVENTS = {
    "started", "finished", "results_saved", "target_confirmed", "approach_confirm_cancelled",
    "marker_pull", "marker_pull_result", "robot_offline", "robot_online", "bump",
    "recovery_start", "recovery_end", "estop", "estop_release",
}


def regular_file(path):
    """Avoid following a replaced symlink or waiting for a writer on a FIFO."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("expected regular file")
    return os.fdopen(fd, "rb")


def read_small(path, limit):
    with regular_file(path) as stream:
        if os.fstat(stream.fileno()).st_size > limit:
            raise ValueError("file too large")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file grew")
    return data


def read_json(path):
    try:
        return json.loads(read_small(path, 128 * 1024))
    except (OSError, ValueError, RecursionError):
        return None


def read_dict(path):
    value = read_json(path)
    return value if isinstance(value, dict) else {}


def number(value):
    if type(value) in (float, int) and abs(value) <= 1e15 and math.isfinite(value):
        return value
    return None


def marker_id(value):
    return type(value) is int and 0 <= value < 65536


def known(value, choices):
    return value if isinstance(value, str) and value in choices else None


def event_tail(path, size):
    try:
        with regular_file(path) as stream:
            length = os.fstat(stream.fileno()).st_size
            offset = max(0, length - size)
            stream.seek(offset)
            data = stream.read(min(length, size))
    except (OSError, ValueError):
        return []
    # Even if an append is in progress, emit only records terminated by a newline.
    events = []
    for line in data.split(b"\n")[int(bool(offset)):-1]:
        try:
            value = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(value, dict) or not known(value.get("event"), EVENTS):
            continue
        when = number(value.get("time"))
        if when is None:
            continue
        event = {"event": value["event"], "time": when}
        if marker_id(value.get("id")):
            event["id"] = value["id"]
        reason = known(value.get("reason"), MISSION_REASONS)
        if reason:
            event["reason"] = reason
        events.append(event)
    return events


def map_signature(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected regular map")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def map_preview(pgm, yaml):
    # Both the lightweight producer and OpenCV's saved map use binary 8-bit PGM.
    # Consume exactly the separator after maxval (the first pixel can be whitespace).
    separator = rb"(?:[ \t\r\n]|\#[^\n]*\n)+"
    header = re.match(rb"P5" + separator + rb"(\d+)" + separator + rb"(\d+)" +
                      separator + rb"255(?:\r\n|[\n\r\t ])", pgm[:1024])
    if not header:
        raise ValueError("invalid PGM")
    w, h = (int(item) for item in header.groups())
    if not w or not h or len(pgm) - header.end() != w * h:
        raise ValueError("incomplete PGM")
    if yaml is None:
        geometry = re.search(rb"(?m)^# geometry ([^\r\n]+)", header.group())
        if not geometry:
            raise ValueError("missing live map geometry")
        resolution, x, y, yaw = (float(v) for v in geometry[1].split())
    else:
        fields = dict(line.split(":", 1) for line in yaml.decode("ascii").splitlines() if ":" in line)
        resolution = float(fields["resolution"])
        x, y, yaw = json.loads(fields["origin"])
    if any(number(v) is None for v in (resolution, x, y, yaw)) or resolution <= 0:
        raise ValueError("invalid map geometry")

    step = (max(w, h) + PNG_EDGE - 1) // PNG_EDGE
    width, height = (w + step - 1) // step, (h + step - 1) // step
    pixels = memoryview(pgm)[header.end():]
    # Map origin is at the lower left. Anchor decimation to the bottom row.
    rows = [b"\0" + bytes(pixels[r * w:(r + 1) * w:step]) for r in range((h - 1) % step, h, step)]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) +
           png_chunk(b"IDAT", zlib.compress(b"".join(rows), level=3)) + png_chunk(b"IEND", b""))
    return {"png": base64.b64encode(png).decode("ascii"), "width": width, "height": height,
            "resolution": resolution * step, "origin": [x, y, yaw]}


def read_map(run, previous, finished):
    live = (run / "mac_map.pgm",)
    saved = (run / "map.pgm", run / "map.yaml")
    for paths in ((saved, live) if finished else (live, saved)):
        try:
            signatures = [map_signature(p) for p in paths]
            key = hashlib.sha256(repr((run.name, paths[0].name, signatures)).encode()).hexdigest()
            if key == previous:
                return key, None
            pgm = read_small(paths[0], MAP_LIMIT + 1024)
            yaml = read_small(paths[1], 4096) if len(paths) == 2 else None
            preview = map_preview(pgm, yaml)
            if signatures == [map_signature(p) for p in paths]:
                return key, preview
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
    return None, None


def snapshot(runs, previous=None):
    mission = {"state": "idle", "reason": None, "elapsed_sec": 0, "time_limit_sec": 600}
    result = {"run": None, "closed": False, "mission": mission, "markers": [], "robot": None,
              "events": [], "map_key": None, "map": None}
    try:
        runs = runs.resolve(strict=True)
        run = (runs / "current").resolve(strict=True)
        if run.parent != runs or not re.fullmatch("[0-9]{8}_[0-9]{6}", run.name) or not run.is_dir():
            return result
    except (OSError, RuntimeError):
        return result
    result["run"] = run.name
    result["closed"] = read_dict(run / "launch_identity.json").get("closed") is True
    report = read_dict(run / "mission.json")
    mission["state"] = known(report.get("state"), ("waiting", "running", "finished")) or "waiting"
    mission["reason"] = known(report.get("reason"), MISSION_REASONS)
    mission["elapsed_sec"] = max(0, number(report.get("elapsed_sec")) or 0)
    limit = number(report.get("time_limit_sec"))
    if limit is not None and limit > 0:
        mission["time_limit_sec"] = limit

    pose = read_dict(run / "mac_pose.json")
    point = {key: number(pose.get(key)) for key in ("x", "y", "yaw")}
    if all(v is not None for v in point.values()):
        result["robot"] = point
    events = event_tail(run / "events.jsonl", LOG_TAIL) + event_tail(run / "operator_events.jsonl", 8192)
    events.sort(key=lambda e: e["time"])
    result["events"] = events[-30:]
    confirmed_at = {e["id"]: e["time"] for e in events if e["event"] == "target_confirmed" and "id" in e}
    saved_times = pose.get("confirmed_at")
    targets = report.get("targets") or read_json(run / "markers.json")
    if isinstance(targets, list):
        for t in targets:
            if not isinstance(t, dict) or t.get("confirmed") is not True or not marker_id(t.get("id")):
                continue
            mid = t["id"]
            stamp = number(saved_times.get(str(mid))) if isinstance(saved_times, dict) else None
            result["markers"].append({"id": mid, "x": number(t.get("x")), "y": number(t.get("y")),
                                      "confirmed": True, "confirmed_at": confirmed_at.get(mid) if stamp is None else stamp})
    result["map_key"], result["map"] = read_map(run, previous, mission["state"] == "finished")
    return result


def main(args):
    if len(args) > 1 or (args and not re.fullmatch("[a-f0-9]{64}", args[0])):
        print("expected an optional 64-character lowercase hex map key", file=sys.stderr)
        return 2
    runs = Path(os.environ.get("TB4_DEMO_RUNS") or Path.home() / "tb4_demo" / "runs")
    print(json.dumps(snapshot(runs, args[0] if args else None), separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
