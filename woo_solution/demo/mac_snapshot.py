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
from typing import NamedTuple

REQUIRED = ("map.pgm", "map.yaml", "markers.json", "markers.csv", "mission.json", "events.jsonl")
LOG_TAIL = 64 * 1024
LOG_LIMIT = 16 * 1024 * 1024
MAP_LIMIT = 4 * 1024 * 1024
PNG_EDGE = 512
MISSION_REASONS = {"all_targets_found", "aborted", "timeout", "clock_stalled", "interrupted"}
PROMOTION_REASONS = {"timeout", "aborted"}
EVENTS = {
    "timeout_candidate_promoted",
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


class Submitted(NamedTuple):
    confirmed: dict
    promoted: dict

    def csv(self):
        return {**self.confirmed, **{mid: xyz[:2] for mid, xyz in self.promoted.items()}}


def promotion_xyz(row):
    # CSV carries only XY. If the writer includes Z, compare it in both
    # JSON files and the event too, without accepting non-finite values.
    x, y, z = (number(row.get(field)) for field in ("x", "y", "z"))
    if x is None or y is None or ("z" in row and z is None):
        return None
    return x, y, z


def submitted(rows, reason):
    if not isinstance(rows, list):
        return None
    confirmed, promoted, seen = {}, {}, set()
    for row in rows:
        if (not isinstance(row, dict) or not marker_id(row.get("id")) or row["id"] in seen
                or type(row.get("confirmed")) is not bool or type(row.get("timeout_promoted", False)) is not bool
                or number(row.get("x")) is None or number(row.get("y")) is None):
            return None
        mid = row["id"]
        seen.add(mid)
        if row.get("timeout_promoted"):
            xyz = promotion_xyz(row)
            if (reason not in PROMOTION_REASONS or row["confirmed"] or xyz is None
                    or row.get("submission_source", "timeout_fallback_candidate") != "timeout_fallback_candidate"):
                return None
            promoted[mid] = xyz
        elif row.get("submission_source") == "timeout_fallback_candidate":
            return None
        elif row["confirmed"]:
            confirmed[mid] = (row["x"], row["y"])
        # The OFF writer retains ordinary observations even after finding all
        # targets. Only confirmations and audited promotions belong in the CSV.
    return Submitted(confirmed, promoted)


def csv_points(path):
    try:
        data = read_small(path, 128 * 1024).decode("ascii")
        rows = csv.reader(data.splitlines(), strict=True)
        if next(rows, None) != ["id", "x", "y"]:
            return None
        points = {}
        for raw_id, raw_x, raw_y in rows:
            mid, x, y = int(raw_id), number(float(raw_x)), number(float(raw_y))
            if not marker_id(mid) or mid in points or x is None or y is None:
                return None
            points[mid] = (x, y)
        return points
    except (OSError, ValueError, csv.Error):
        return None


def verified_log(run, stamp, reason, previous, reported):
    """Bind confirmations and promotion coordinates to one full-log digest."""
    ids, promoted = set(), {}
    if not stamp or stamp[2] > LOG_LIMIT:
        return None, ids, promoted

    def key(confirmed_ids, candidates):
        evidence = (run.name, stamp, reason, sorted(confirmed_ids), sorted(candidates.items()))
        return hashlib.sha256(repr(evidence).encode()).hexdigest()

    # Reconstruct both roles from the current report only on an exact cache
    # match. Even a coordinated change to all three output files must rescan.
    if previous and reported is not None:
        for candidate in (set(reported.confirmed), set()):
            if key(candidate, reported.promoted) == previous:
                return previous, candidate, reported.promoted
    try:
        with regular_file(run / "events.jsonl") as stream:
            remaining = stamp[2]
            finished = False
            while remaining:
                line = stream.readline(min(remaining, 256 * 1024))
                if not line.endswith(b"\n"):
                    return None, ids, promoted
                remaining -= len(line)
                row = json.loads(line)
                if (not isinstance(row, dict) or not isinstance(row.get("event"), str)
                        or not row["event"] or number(row.get("time")) is None):
                    return None, ids, promoted
                mid = row.get("id")
                if row["event"] == "target_confirmed":
                    if not marker_id(mid):
                        return None, ids, promoted
                    ids.add(mid)
                elif row["event"] == "finished":
                    if finished or reason is None or row.get("reason") != reason:
                        return None, ids, promoted
                    finished = True
                elif row["event"] == "timeout_candidate_promoted":
                    # The writer emits promotion evidence only after finish()
                    # has written the report, marker lists and official map.
                    xyz = promotion_xyz(row)
                    if (not finished or reason not in PROMOTION_REASONS or row.get("reason") != reason
                            or not marker_id(mid) or mid in promoted or xyz is None):
                        return None, ids, promoted
                    promoted[mid] = xyz
            valid = finished and ids.isdisjoint(promoted)
            return (key(ids, promoted) if valid else None), ids, promoted
    except (OSError, ValueError, RecursionError):
        return None, ids, promoted


def submission(run, stamps, invalid, report, markers, source, previous_log):
    reason = known(report.get("reason"), MISSION_REASONS)
    expected = submitted(report.get("targets"), reason)
    if (report.get("state") != "finished" or not reason or report.get("frame") != "map"
            or expected is None or (reason == "all_targets_found" and len(expected.confirmed) < 3)
            or (number(report.get("time_limit_sec")) or 0) <= 0
            or number(report.get("elapsed_sec")) is None or report["elapsed_sec"] < 0):
        invalid.add("mission.json")
    log_key, logged, promoted = None, set(), {}
    if reason and report.get("state") == "finished":
        log_key, logged, promoted = verified_log(run, stamps["events.jsonl"], reason, previous_log, expected)
        if log_key is None:
            invalid.add("events.jsonl")
    elif not report and (stamps["markers.json"] or stamps["markers.csv"]):
        # Lost mission.json: recover confirmations through finish for diagnostics
        # only. With no mission reason the log cannot certify a result or cache key.
        _, logged, _ = verified_log(run, stamps["events.jsonl"], None, None, None)

    # Confirmed IDs must remain confirmed even when all three lists were
    # derived from the same damaged report. Promotions require exact evidence.
    missing_ids = set()
    for name, rows in (("mission.json", expected), ("markers.json", submitted(markers, reason))):
        if rows is None:
            invalid.add(name)
            if not stamps[name] or (name == "mission.json" and "targets" not in report):
                missing_ids.update(logged)
            continue
        absent = logged.difference(rows.confirmed)
        missing_ids.update(absent)
        if absent or rows.promoted != promoted or (expected is not None and rows != expected):
            invalid.add(name)

    points = csv_points(run / "markers.csv")
    if points is None:
        invalid.add("markers.csv")
        if not stamps["markers.csv"]:
            missing_ids.update(logged)
    else:
        absent = logged.difference(points)
        missing_ids.update(absent)
        if absent or (expected is not None and points != expected.csv()):
            invalid.add("markers.csv")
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
    # Only the mission writer can attest to marker confirmations or promotions.
    operator = event_tail(run / "operator_events.jsonl", 8192)
    events = mission_events + [e for e in operator if e["event"] in ("estop", "estop_release")]
    events.sort(key=lambda e: e["time"])
    result["events"] = events[-30:]
    confirmed_at = {e["id"]: e["time"] for e in events if e["event"] == "target_confirmed" and "id" in e}
    saved_times = pose.get("confirmed_at")
    markers = read_json(run / "markers.json")
    targets = report.get("targets") or markers
    if isinstance(targets, list):
        for t in targets:
            if (not isinstance(t, dict) or t.get("confirmed") is not True or not marker_id(t.get("id"))
                    or t.get("timeout_promoted", False) is not False
                    or t.get("submission_source") == "timeout_fallback_candidate"):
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
    if proof["verified"]:
        # Never display an unaudited fallback as a confirmed detection.
        for row in report["targets"]:
            if row.get("timeout_promoted") is True:
                result["markers"].append({"id": row["id"], "x": row["x"], "y": row["y"],
                                          "confirmed": False, "timeout_promoted": True, "confirmed_at": None})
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
