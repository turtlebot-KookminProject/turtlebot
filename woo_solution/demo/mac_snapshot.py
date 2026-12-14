"""Print one bounded, display-only snapshot of the current field run."""

import base64
import csv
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

REQUIRED = ("map.pgm", "map.yaml", "markers.json", "markers.csv", "mission.json", "events.jsonl")
LOG_TAIL = 64 * 1024
LOG_LIMIT = 16 * 1024 * 1024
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
        if (not isinstance(value, dict) or not isinstance(value.get("event"), str)
                or number(value.get("time")) is None):
            continue
        if not known(value["event"], EVENTS):
            continue
        when = value["time"]
        event = {"event": value["event"], "time": when}
        if marker_id(value.get("id")):
            event["id"] = value["id"]
        reason = known(value.get("reason"), MISSION_REASONS)
        if reason:
            event["reason"] = reason
        events.append(event)
    return events


def signature(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return ()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        return ()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def pgm_header(pgm):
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
    return header, w, h


def geometry(resolution, origin):
    if (not isinstance(origin, list) or len(origin) != 3 or number(resolution) is None
            or resolution <= 0 or any(number(v) is None for v in origin)):
        raise ValueError("invalid map geometry")
    return resolution, origin


def saved_geometry(path):
    # Parse only the flat YAML emitted by Autopilot.finish. Never follow its image path.
    text = read_small(path, 4096).decode("ascii").replace("\r\n", "\n")
    try:
        import yaml
    except ImportError:
        pass  # The strict writer grammar below also works on a stdlib-only host.
    else:
        try:
            if not isinstance(yaml.safe_load(text), dict):
                raise TypeError("expected a YAML mapping")
        except yaml.YAMLError as exc:
            raise ValueError("invalid map YAML") from exc

    # SafeLoader accepts duplicate keys and additional YAML constructs. Enforce
    # the same seven flat fields and complete numeric values in both environments.
    fields = {}
    for line in text.split("\n"):
        if not line.strip(" "):
            continue
        match = re.fullmatch(r"([a-z_]+): +([!-~][ -~]*)", line)
        if not match or match[1] in fields:
            raise ValueError("invalid or duplicate map field")
        fields[match[1]] = match[2].rstrip(" ")
    if (set(fields) != {"image", "mode", "resolution", "origin", "negate", "free_thresh", "occupied_thresh"}
            or fields["image"] != "map.pgm" or fields["mode"] != "trinary" or fields["negate"] != "0"):
        raise ValueError("invalid map metadata")
    free, occupied = (number(json.loads(fields[k])) for k in ("free_thresh", "occupied_thresh"))
    if free is None or occupied is None or not 0 <= free < occupied <= 1:
        raise ValueError("invalid map thresholds")
    return geometry(json.loads(fields["resolution"]), json.loads(fields["origin"]))


def map_preview(pgm, header, w, h, geo, *, render):
    if geo is None:
        comment = re.search(rb"(?m)^# geometry ([^\r\n]+)", header.group())
        if not comment:
            raise ValueError("missing live map geometry")
        res, *origin = map(float, comment[1].split())
        geo = geometry(res, origin)
    if not render:
        return None
    resolution, origin = geo
    step = (max(w, h) + PNG_EDGE - 1) // PNG_EDGE
    width, height = (w + step - 1) // step, (h + step - 1) // step
    pixels = memoryview(pgm)[header.end():]
    # Map origin is at the lower left. Anchor decimation to the bottom row.
    rows = [b"\0" + bytes(pixels[r * w:(r + 1) * w:step]) for r in range((h - 1) % step, h, step)]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) +
           png_chunk(b"IDAT", zlib.compress(b"".join(rows), level=3)) + png_chunk(b"IEND", b""))
    return {"png": base64.b64encode(png).decode("ascii"), "width": width, "height": height,
            "resolution": resolution * step, "origin": origin}


def read_map(run, previous, finished, stamps, invalid, *, render=True):
    for source in (("official", "preview") if finished else ("preview", "official")):
        official = source == "official"
        path = run / ("map.pgm" if official else "mac_map.pgm")
        files = [path, run / "map.yaml"] if official else [path]
        before = [stamps[p.name] if official else signature(p) for p in files]
        key = hashlib.sha256(repr(("map-v2", run.name, path.name, before)).encode()).hexdigest()
        # The Mac supplies only a previously decoded map key, never a browser-provided key.
        if all(before) and key == previous:
            return key, None, source
        geo = None
        if official:
            try:
                geo = saved_geometry(files[1])
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                invalid.add("map.yaml")
        try:
            pgm = read_small(path, MAP_LIMIT + 1024)
            header, w, h = pgm_header(pgm)
            if official and geo is None:
                continue
            preview = map_preview(pgm, header, w, h, geo, render=render)
            if all(before) and before == [signature(p) for p in files]:
                return key, preview, source
        except (OSError, ValueError):
            if official:
                invalid.add("map.pgm")
    return None, None, None


def confirmed(rows):
    if not isinstance(rows, list):
        return None
    points = {}
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not marker_id(row.get("id")) or row["id"] in seen
                or type(row.get("confirmed")) is not bool
                or number(row.get("x")) is None or number(row.get("y")) is None):
            return None
        seen.add(row["id"])
        if row["confirmed"]:
            points[row["id"]] = (row["x"], row["y"])
    return points


def csv_points(path):
    try:
        data = read_small(path, 128 * 1024).decode("ascii")
        rows = csv.reader(data.splitlines(), strict=True)
        if next(rows, None) != ["id", "x", "y"]:
            return None
        return confirmed([{"id": int(i), "x": float(x), "y": float(y), "confirmed": True}
                          for i, x, y in rows])
    except (OSError, ValueError, csv.Error):
        return None


def verified_log(run, stamp, reason, previous, reported):
    """Bind the full log's confirmations to the Mac's existing 64-hex cache key."""
    if not stamp or stamp[2] > LOG_LIMIT or not reason:
        return None, set()

    def key(ids):
        return hashlib.sha256(repr((run.name, stamp, reason, sorted(ids))).encode()).hexdigest()

    # Recover a previously checked ID set only if its digest matches. A changed
    # report, including one which dropped all IDs, cannot erase the log evidence.
    if previous:
        for candidate in (set(reported or ()), set()):
            if key(candidate) == previous:
                return previous, candidate
    ids = set()
    try:
        with regular_file(run / "events.jsonl") as stream:
            remaining = stamp[2]
            finished = False
            while remaining:
                line = stream.readline(min(remaining, 256 * 1024))
                if not line.endswith(b"\n"):
                    return None, ids
                remaining -= len(line)
                row = json.loads(line)
                if (not isinstance(row, dict) or not isinstance(row.get("event"), str)
                        or not row["event"] or number(row.get("time")) is None):
                    return None, ids
                if row["event"] == "target_confirmed":
                    if not marker_id(row.get("id")):
                        return None, ids
                    ids.add(row["id"])
                if row["event"] == "finished":
                    if finished or row.get("reason") != reason:
                        return None, ids
                    finished = True
            return (key(ids) if finished else None), ids
    except (OSError, ValueError, RecursionError):
        return None, ids


def submission(run, stamps, invalid, report, markers, source, previous_log):
    expected = confirmed(report.get("targets"))
    reason = known(report.get("reason"), MISSION_REASONS)
    if (report.get("state") != "finished" or not reason or report.get("frame") != "map"
            or expected is None or (reason == "all_targets_found" and len(expected) < 3)
            or (number(report.get("time_limit_sec")) or 0) <= 0
            or number(report.get("elapsed_sec")) is None or report["elapsed_sec"] < 0):
        invalid.add("mission.json")
    log_key, logged = None, set()
    if reason and report.get("state") == "finished":
        log_key, logged = verified_log(run, stamps["events.jsonl"], reason, previous_log, expected)
        if log_key is None:
            invalid.add("events.jsonl")

    # All three files derive from report(). A failed transform can omit the
    # same confirmed ID from every one of them, even when coordinates agree.
    missing_ids = set()
    for name, points in (("mission.json", expected), ("markers.json", confirmed(markers)),
                         ("markers.csv", csv_points(run / "markers.csv"))):
        if points is None:
            invalid.add(name)
            continue
        absent = logged.difference(points)
        missing_ids.update(absent)
        if absent or (expected is not None and points != expected):
            invalid.add(name)
    missing = []
    for name in REQUIRED:
        now = signature(run / name)
        if now is None:
            missing.append(name)
        elif not now or now != stamps[name]:
            invalid.add(name)
    bad = sorted(invalid.difference(missing))
    proof = {"verified": source == "official" and not missing and not bad and not missing_ids,
             "missing": missing, "invalid": bad}
    if missing_ids:
        proof["missing_ids"] = sorted(missing_ids)
    return proof, log_key


def current_run(runs):
    try:
        root = runs.resolve(strict=True)
        current = root / "current"
        run = current.resolve(strict=True)
        if (current.is_symlink() and run.parent == root and re.fullmatch("[0-9]{8}_[0-9]{6}", run.name)
                and run.is_dir()):
            return run
    except (OSError, RuntimeError):
        pass
    return None


def snapshot(runs, previous=None, previous_log=None, *, render=True):
    mission = {"state": "idle", "reason": None, "elapsed_sec": 0, "time_limit_sec": 600}
    result = {"run": None, "closed": False, "review": False, "mission": mission, "markers": [], "robot": None,
              "events": [], "map_key": None, "map": None, "map_source": None,
              "submission": {"verified": False, "missing": list(REQUIRED), "invalid": []}}
    run = current_run(runs)
    if run is None:
        return result
    stamps = {name: signature(run / name) for name in REQUIRED}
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
    mission_events = event_tail(run / "events.jsonl", LOG_TAIL)
    events = mission_events + event_tail(run / "operator_events.jsonl", 8192)
    events.sort(key=lambda e: e["time"])
    result["events"] = events[-30:]
    confirmed_at = {e["id"]: e["time"] for e in events if e["event"] == "target_confirmed" and "id" in e}
    saved_times = pose.get("confirmed_at")
    markers = read_json(run / "markers.json")
    targets = report.get("targets") or markers
    if isinstance(targets, list):
        for t in targets:
            if not isinstance(t, dict) or t.get("confirmed") is not True or not marker_id(t.get("id")):
                continue
            mid = t["id"]
            stamp = number(saved_times.get(str(mid))) if isinstance(saved_times, dict) else None
            result["markers"].append({"id": mid, "x": number(t.get("x")), "y": number(t.get("y")),
                                      "confirmed": True, "confirmed_at": confirmed_at.get(mid) if stamp is None else stamp})
    invalid = set()
    finished = mission["state"] == "finished"
    # A damaged or missing mission report must not hide the review warning.
    result["review"] = (finished or result["closed"] or any(e["event"] == "finished" for e in mission_events)
                        or any(stamps[name] is not None for name in ("map.pgm", "map.yaml", "markers.csv", "markers.json")))
    result["map_key"], result["map"], result["map_source"] = read_map(
        run, previous, result["review"], stamps, invalid, render=render)
    proof, log_key = submission(run, stamps, invalid, report, markers, result["map_source"], previous_log)
    result["submission"] = proof
    if log_key and "events.jsonl" not in proof["invalid"] + proof["missing"]:
        result["log_key"] = log_key
    if render and proof.get("missing_ids"):
        # The deployed page displays these diagnostics with textContent. Keep
        # the host command's filename allowlist and structured IDs separate.
        ids = ", ".join(map(str, proof["missing_ids"]))
        proof["invalid"].append(f"확정 ID {ids} 누락")
    if current_run(runs) != run:
        result["submission"]["verified"] = False
    return result


def main(args):
    if len(args) > 2 or any(not re.fullmatch("[a-f0-9]{64}", arg) for arg in args):
        print("expected optional lowercase hex map and log keys", file=sys.stderr)
        return 2
    runs = Path(os.environ.get("TB4_DEMO_RUNS") or Path.home() / "tb4_demo" / "runs")
    print(json.dumps(snapshot(runs, *args), separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
