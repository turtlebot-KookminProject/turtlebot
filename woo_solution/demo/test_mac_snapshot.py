import base64
import json
import re
import struct
import zlib

import mac_snapshot as ms
import pytest

MAP_YAML = ("image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [1.0, -4.0, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "20261214_120000"
    path.mkdir()
    (tmp_path / "current").symlink_to(path)
    return path


def write(path, obj):
    path.write_text(json.dumps(obj))


def log(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


def test_snapshot_real_artifact_fields_and_privacy(run):
    private = "/private/internal"
    targets = [
        {"id": 34, "x": 1.0, "y": 2.0, "confirmed": True, "extra": private},
        {"id": 19, "x": 1.0, "y": 2.0, "confirmed": False},
        {"id": 35, "x": -1.0, "y": 3.0, "confirmed": True},
    ]
    write(run / "mission.json", {"state": "running", "time_limit_sec": 600, "elapsed_sec": 19.5,
                                 "targets": targets, "reason": private})
    write(run / "mac_pose.json", {"x": 0., "y": 1., "yaw": 2., "confirmed_at": {"34": 20}})
    write(run / "launch_identity.json", {"closed": False, "token": private})
    log(run / "events.jsonl", [{"event": "target_confirmed", "time": 22, "id": 35},
                                {"event": "demo_metrics", "time": 23, "private": private}])
    log(run / "operator_events.jsonl", [{"event": "estop", "time": 21, "extra": private},
                                         {"event": "estop_release", "time": 25}])
    result = ms.snapshot(run.parent)
    assert result["run"] == run.name and result["closed"] is False
    assert result["mission"] == {"state": "running", "time_limit_sec": 600, "elapsed_sec": 19.5, "reason": None}
    assert result["markers"] == [{"id": 34, "x": 1., "y": 2., "confirmed": True, "confirmed_at": 20},
                                 {"id": 35, "x": -1., "y": 3., "confirmed": True, "confirmed_at": 22}]
    assert result["robot"] == {"x": 0., "y": 1., "yaw": 2.}
    assert [e["event"] for e in result["events"]] == ["estop", "target_confirmed", "estop_release"]
    assert private not in json.dumps(result)


def test_live_map_unchanged_reads_neither_pgm_nor_yaml(run, monkeypatch):
    path = run / "mac_map.pgm"
    path.write_bytes(b"P5\n# geometry 0.05 -2 4 0.1\n2 2\n255\n\n\r #")
    first = ms.snapshot(run.parent)
    assert re.fullmatch("[a-f0-9]{64}", first["map_key"])
    image = first["map"].copy()
    png = base64.b64decode(image.pop("png"), validate=True)
    assert image == {"resolution": 0.05, "origin": [-2, 4, 0.1], "width": 2, "height": 2}
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    chunk = png.index(b"IDAT")
    size = struct.unpack(">I", png[chunk - 4:chunk])[0]
    assert zlib.decompress(png[chunk + 4:chunk + 4 + size]) == b"\0\n\r\0 #"
    original = ms.read_small

    def watch(file, limit):
        assert file.suffix not in {".yaml", ".pgm"}
        return original(file, limit)

    monkeypatch.setattr(ms, "read_small", watch)
    cached = ms.snapshot(run.parent, first["map_key"])
    assert cached["map"] is None and cached["map_key"] == first["map_key"]
    monkeypatch.setattr(ms, "read_small", original)
    path.write_bytes(b"P5\n# geometry 0.05 -2 4 0.1\n3 1\n255\n\x00\xfe\xcd")
    changed = ms.snapshot(run.parent, first["map_key"])
    assert changed["map"] and changed["map_key"] != first["map_key"]


def test_finished_prefers_official_map_and_closed_flag(run):
    write(run / "mission.json", {"state": "finished", "reason": "all_targets_found"})
    write(run / "markers.json", [{"id": 22, "x": 2.5, "y": 8., "confirmed": True}])
    (run / "mac_map.pgm").write_bytes(b"P5\n# geometry 1 0 0 0\n1 1\n255\n\x00")
    (run / "map.pgm").write_bytes(b"P5\n2 1\n255\n\xfe\xcd")
    (run / "map.yaml").write_text(MAP_YAML)
    result = ms.snapshot(run.parent)
    assert result["map"]["width"] == 2
    assert result["map"]["origin"] == [1., -4., 0.]
    assert result["markers"][0]["id"] == 22 and result["markers"][0]["confirmed_at"] is None
    assert result["closed"] is False
    write(run / "launch_identity.json", {"closed": True, "run": str(run)})
    result = ms.snapshot(run.parent, result["map_key"])
    assert result["closed"] is True and result["map"] is None and result["map_key"]


def test_bounded_incomplete_and_hostile_inputs(run, tmp_path):
    path = run / "events.jsonl"
    with path.open("wb") as f:
        f.write(b'{"event":"started","time":1}\n')
        f.seek(ms.LOG_TAIL * 2)
        f.write(b'\n{"event":"finished","time":9,"reason":"timeout"}\n{"event":"bump","time":9')
    (run / "map.pgm").write_bytes(b"P5\n65000 65000\n255\n")
    (run / "map.yaml").write_text("image: /tmp/private\n")
    (run / "mission.json").write_text('{"state":')
    (run / "markers.json").symlink_to(path)
    result = ms.snapshot(run.parent)
    assert result["mission"]["state"] == "waiting"
    assert result["events"] == [{"event": "finished", "time": 9, "reason": "timeout"}]
    assert result["map_key"] is None and result["markers"] == []
    (tmp_path / "current").unlink()
    (tmp_path / "current").symlink_to(tmp_path.parent)
    assert ms.snapshot(tmp_path)["run"] is None


def test_cli_one_json_and_invalid_arguments(run, monkeypatch, capsys):
    monkeypatch.setenv("TB4_DEMO_RUNS", str(run.parent))
    assert ms.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["run"] == run.name
    assert ms.main(["a" * 64]) == 0
    capsys.readouterr()
    for args in (["A" * 64], ["a" * 63], ["$(private)"], ["a" * 64, "/private"]):
        assert ms.main(args) != 0
        outputs = capsys.readouterr()
        assert not outputs.out and "private" not in outputs.err


@pytest.fixture
def saved(run):
    rows = [{"id": 27, "x": 1.5, "y": -2., "confirmed": True},
            {"id": 28, "x": 0., "y": 1., "confirmed": False}]
    write(run / "mission.json", {"state": "finished", "reason": "aborted", "targets": rows,
                                 "elapsed_sec": 42., "time_limit_sec": 600., "frame": "map"})
    log(run / "events.jsonl", [{"event": "finished", "reason": "aborted", "time": 42}])
    write(run / "markers.json", rows)
    (run / "markers.csv").write_text("id,x,y\n27,1.5,-2.0\n")
    (run / "map.pgm").write_bytes(b"P5\n2 1\n255\n\xfe\xcd")
    (run / "map.yaml").write_text(MAP_YAML)
    (run / "mac_map.pgm").write_bytes(b"P5\n# geometry 1 0 0 0\n1 1\n255\n\x00")
    return run


@pytest.mark.parametrize("name", ms.REQUIRED)
def test_submission_rechecks_missing_files_even_with_cached_map(saved, name):
    original = ms.snapshot(saved.parent)
    assert original["submission"] == {"verified": True, "missing": [], "invalid": []}
    assert original["map_source"] == "official"
    cached = ms.snapshot(saved.parent, original["map_key"])
    assert cached["map"] is None and cached["submission"]["verified"]
    (saved / name).unlink()
    data = ms.snapshot(saved.parent, original["map_key"])
    assert data["submission"]["verified"] is False
    assert data["submission"]["missing"] == [name] and data["review"]
    if name.startswith("map."):
        assert data["map_source"] == "preview" and data["map"]["width"] == 1


@pytest.mark.parametrize(("name", "value"), [
    ("map.pgm", b"P5\n2 1\n255\n\x00"),
    ("map.yaml", MAP_YAML.replace("map.pgm", "mac_map.pgm").encode()),
    ("map.yaml", MAP_YAML.replace("0.05", "NaN").encode()),
    ("map.yaml", MAP_YAML.replace("0.25", "0.9").encode()),
    ("map.yaml", b"image: map.pgm\nresolution: 0.05\norigin: [0,0,0]\n"),
    ("markers.csv", b"id,x,y\n27,1.5,-3\n"),
    ("markers.csv", b"id,x,y\n27,1.5,-2\n27,1.5,-2\n"),
    ("markers.json", b'[{"id":27,"confirmed":true,"x":1.5,"y":NaN}]'),
    ("markers.json", b"[]"),
    ("mission.json", b'{"state":"finished","reason":"aborted"}'),
    ("events.jsonl", b'{"event":"finished","reason":"timeout","time":42}\n'),
    ("events.jsonl", b'{"event":"finished","reason":"aborted","time":42}\n{'),
    ("events.jsonl", b'{"event":"results_saved","reason":"aborted","time":42}\n'),
])
def test_submission_rejects_inconsistent_or_damaged_files(saved, name, value):
    first = ms.snapshot(saved.parent)
    log(saved / "operator_events.jsonl", [{"event": "finished", "reason": "aborted", "time": 42}])
    (saved / name).write_bytes(value)
    result = ms.snapshot(saved.parent, first["map_key"])
    assert result["submission"]["verified"] is False
    assert name in result["submission"]["invalid"]
    if name.startswith("map."):
        assert result["map_source"] == "preview"
        cached = ms.snapshot(saved.parent, result["map_key"])
        assert cached["map"] is None and not cached["submission"]["verified"]


@pytest.mark.parametrize("name", ms.REQUIRED)
def test_submission_never_follows_file_links(saved, name):
    path = saved / name
    path.symlink_to(path.rename(saved.parent / "other"))
    proof = ms.snapshot(saved.parent)["submission"]
    assert name in proof["invalid"] and not proof["verified"]


def test_switched_current_cannot_verify_previous_run(saved, monkeypatch):
    other = saved.parent / "20261214_120001"
    other.mkdir()
    original = ms.read_map

    def switch(*args, **kwargs):
        current = saved.parent / "current"
        current.unlink()
        current.symlink_to(other)
        return original(*args, **kwargs)

    monkeypatch.setattr(ms, "read_map", switch)
    assert not ms.snapshot(saved.parent)["submission"]["verified"]


def test_full_log_and_cache_separate_from_map(saved, monkeypatch):
    path = saved / "events.jsonl"
    final = path.read_bytes()
    early = b'{"event":"started","time":1}\n'
    middle = b'{"event":"metric","time":2}\n' * 3000
    path.write_bytes(early + middle + final)
    original = ms.snapshot(saved.parent)
    assert original["submission"]["verified"] and re.fullmatch("[a-f0-9]{64}", original["log_key"])
    loads = ms.json.loads

    def watch(line):
        assert line != early
        return loads(line)

    with monkeypatch.context() as patch:
        patch.setattr(ms.json, "loads", watch)
        cached = ms.snapshot(saved.parent, original["map_key"], original["log_key"])
        assert cached["submission"]["verified"] and cached["map"] is None
    path.write_bytes(b"!" + early[1:] + middle + final)
    bad = ms.snapshot(saved.parent, original["map_key"], original["log_key"])
    assert bad["submission"]["invalid"] == ["events.jsonl"]
    assert not bad["submission"]["verified"] and "log_key" not in bad and bad["map"] is None


def test_empty_confirmations_are_valid_only_for_partial_mission(saved):
    report = ms.read_dict(saved / "mission.json")
    report["targets"] = []
    write(saved / "mission.json", report)
    write(saved / "markers.json", [])
    (saved / "markers.csv").write_text("id,x,y\n")
    assert ms.snapshot(saved.parent)["submission"]["verified"]
    report["reason"] = "all_targets_found"
    write(saved / "mission.json", report)
    log(saved / "events.jsonl", [{"event": "finished", "reason": "all_targets_found", "time": 42}])
    assert not ms.snapshot(saved.parent)["submission"]["verified"]


def final_rows(run, reason, rows):
    write(run / "mission.json", {"state": "finished", "reason": reason, "targets": rows,
                                 "elapsed_sec": 42., "time_limit_sec": 600., "frame": "map"})
    write(run / "markers.json", rows)
    (run / "markers.csv").write_text(
        "id,x,y\n" + "".join(f"{r['id']},{r['x']},{r['y']}\n" for r in rows
                             if r["confirmed"] or r.get("timeout_promoted") is True)
    )


def promoted_run(run, reason):
    rows = [
        {"id": 27, "x": 1.01, "y": -3.97, "confirmed": True},
        {"id": 28, "x": 1.02, "y": -3.98, "confirmed": False},
        {"id": 29, "x": 1.06, "y": -3.99, "z": 0.5, "confirmed": False,
         "timeout_promoted": True, "submission_source": "timeout_fallback_candidate"},
    ]
    records = [
        {"event": "target_confirmed", "time": 10, "id": 27},
        {"event": "finished", "time": 42, "reason": reason},
        {"event": "timeout_candidate_promoted", "time": 42, "reason": reason, "id": 29,
         "x": 1.06, "y": -3.99, "z": 0.5, "observations": 15},
    ]
    final_rows(run, reason, rows)
    log(run / "events.jsonl", records)
    return rows, records


def repoll(run, first):
    return ms.snapshot(run.parent, first["map_key"], first.get("log_key"))


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
def test_verified_promotion_survives_cache_and_stays_unconfirmed(saved, reason):
    promoted_run(saved, reason)
    first = ms.snapshot(saved.parent)
    cached = repoll(saved, first)
    assert first["log_key"] == cached["log_key"] and cached["map"] is None
    for result in (first, cached):
        assert result["submission"] == {"verified": True, "missing": [], "invalid": []}
        assert result["markers"] == [
            {"id": 27, "x": 1.01, "y": -3.97, "confirmed": True, "confirmed_at": 10},
            {"id": 29, "x": 1.06, "y": -3.99, "confirmed": False, "confirmed_at": None,
             "timeout_promoted": True},
        ]
        assert result["events"][-1] == {"event": "timeout_candidate_promoted", "time": 42,
                                        "id": 29, "reason": reason}


@pytest.mark.parametrize("case", [
    "none", "ordinary", "ordinary-in-csv", "promotion-flag", "promotion-source", "promoted-row", "promotion-event",
])
def test_found_three_only_submits_confirmed_rows(saved, case):
    rows, records = promoted_run(saved, "all_targets_found")
    reason = "all_targets_found"
    targets = [{**rows[0], "id": mid} for mid in (1, 2, 3)]
    events = [{**records[0], "id": mid} for mid in (1, 2, 3)] + [records[1]]
    if case in ("ordinary", "ordinary-in-csv"):
        targets.append(rows[1])
    elif case == "promotion-flag":
        targets.append({**rows[1], "timeout_promoted": True})
    elif case == "promotion-source":
        targets.append({**rows[1], "submission_source": "timeout_fallback_candidate"})
    elif case == "promoted-row":
        targets.append(rows[2])
    elif case == "promotion-event":
        events.append(records[2])
    final_rows(saved, reason, targets)
    if case == "ordinary-in-csv":
        with (saved / "markers.csv").open("a") as stream:
            stream.write("28,1.02,-3.98\n")
    log(saved / "events.jsonl", events)
    first = ms.snapshot(saved.parent)
    for result in (first, repoll(saved, first)):
        assert result["submission"]["verified"] is (case in ("none", "ordinary"))
        assert [m["id"] for m in result["markers"]] == [1, 2, 3]
        assert all(m["confirmed"] for m in result["markers"])


@pytest.mark.parametrize("fault", [
    "no-event", "operator-only", "wrong-reason", "before-finish", "duplicate-event",
    "event-id", "event-x", "event-z", "not-finite", "confirmed-id", "same-id", "bool-flag",
    "json-coordinate", "csv-coordinate", "coordinated-xy", "wrong-role", "both-roles", "missing-promotion",
])
def test_forged_promotions_rejected_on_cached_and_fresh_reads(saved, fault):
    rows, events = promoted_run(saved, "timeout")
    first = ms.snapshot(saved.parent)
    assert first["submission"]["verified"]
    if fault in ("no-event", "operator-only"):
        removed = events.pop()
        if fault == "operator-only":
            log(saved / "operator_events.jsonl", [removed])
    elif fault == "wrong-reason":
        events[-1]["reason"] = "aborted"
    elif fault == "before-finish":
        events[1], events[2] = events[2], events[1]
    elif fault == "duplicate-event":
        events.append(events[-1])
    elif fault in ("event-id", "event-x", "event-z"):
        events[-1][fault.split("-")[1]] += 1
    elif fault == "not-finite":
        events[-1]["y"] = float("inf")
    elif fault == "confirmed-id":
        events.insert(0, {**events[0], "id": 29})
    elif fault == "same-id":
        rows[-1]["id"] = 27
        final_rows(saved, "timeout", rows)
    elif fault == "bool-flag":
        rows[-1]["timeout_promoted"] = 1
        final_rows(saved, "timeout", rows)
    elif fault == "json-coordinate":
        rows[-1]["y"] = -3.98
        write(saved / "markers.json", rows)
    elif fault == "csv-coordinate":
        path = saved / "markers.csv"
        path.write_text(path.read_text().replace("-3.99", "-3.98"))
    elif fault == "coordinated-xy":
        rows[-1]["x"] = 1.07
        final_rows(saved, "timeout", rows)
    elif fault == "both-roles":
        rows[-1]["confirmed"] = True
        final_rows(saved, "timeout", rows)
    elif fault == "wrong-role":
        final_rows(saved, "timeout", [rows[0], {"id": 29, "x": 1.06, "y": -3.99, "confirmed": True}])
    else:
        final_rows(saved, "timeout", rows[:-1])
    if events != [json.loads(line) for line in (saved / "events.jsonl").read_text().splitlines()]:
        log(saved / "events.jsonl", events)
    for result in (repoll(saved, first), ms.snapshot(saved.parent)):
        assert result["submission"]["verified"] is False
        assert not any(t.get("timeout_promoted") for t in result["markers"])
        if fault == "operator-only":
            assert not any(e["event"] == "timeout_candidate_promoted" for e in result["events"])
        if fault == "both-roles":
            assert not any(t["id"] == 29 for t in result["markers"])


@pytest.mark.parametrize("name", ["mission.json", "markers.json", "markers.csv", "all"])
def test_promotion_cannot_hide_missing_confirmed_id(saved, name):
    rows, events = promoted_run(saved, "aborted")
    events[1:1] = [{"event": "metric", "time": 30, "padding": "x" * 70000}]
    log(saved / "events.jsonl", events)
    first = ms.snapshot(saved.parent)
    assert first["submission"]["verified"] and not any(e["event"] == "target_confirmed" for e in first["events"])
    if name == "mission.json":
        write(saved / name, {**ms.read_dict(saved / name), "targets": rows[1:]})
    elif name == "markers.json":
        write(saved / name, rows[1:])
    elif name == "markers.csv":
        (saved / name).write_text("id,x,y\n29,1.06,-3.99\n")
    else:
        final_rows(saved, "aborted", rows[1:])
    for result in (repoll(saved, first), ms.snapshot(saved.parent)):
        assert result["submission"]["verified"] is False
        assert result["submission"]["missing_ids"] == [27]


def test_promotion_cache_binds_ids_and_coordinates_beyond_tail(saved, monkeypatch):
    rows, events = promoted_run(saved, "timeout")
    events.append({"event": "metric", "time": 43, "padding": "x" * 70000})
    log(saved / "events.jsonl", events)
    first = ms.snapshot(saved.parent)
    assert first["submission"]["verified"] and not first["events"]
    loads = ms.json.loads

    def watch(line):
        assert b"timeout_candidate_promoted" not in line
        return loads(line)

    with monkeypatch.context() as patch:
        patch.setattr(ms.json, "loads", watch)
        assert repoll(saved, first)["submission"]["verified"]
    for field, value in (("id", 30), ("x", 1.07), ("z", 0.6)):
        # The same role, ID and coordinates must be recovered on a cache hit.
        changed = [*rows[:-1], {**rows[-1], field: value}]
        final_rows(saved, "timeout", changed)
        assert not repoll(saved, first)["submission"]["verified"]
    final_rows(saved, "timeout", rows)
    assert repoll(saved, first)["submission"]["verified"]


@pytest.mark.parametrize(("name", "bad"), [
    ("map.yaml", MAP_YAML.replace("image: ", "image:").encode()),
    ("map.yaml", (MAP_YAML + "unexpected: [\n").encode()),
    ("map.pgm", b"P5\n2 1\n255\n\xfe"),
])
def test_promotion_does_not_override_map_validation(saved, name, bad):
    promoted_run(saved, "timeout")
    first = ms.snapshot(saved.parent)
    assert first["submission"]["verified"]
    (saved / name).write_bytes(bad)
    bad_result = repoll(saved, first)
    assert bad_result["map_source"] == "preview"
    assert not bad_result["submission"]["verified"] and name in bad_result["submission"]["invalid"]


@pytest.mark.parametrize("name", ["markers.csv", "markers.json", "mission.json"])
def test_missing_list_names_confirmed_ids_even_with_promotions(saved, name):
    promoted_run(saved, "timeout")
    first = ms.snapshot(saved.parent)
    (saved / name).unlink()
    proof = repoll(saved, first)["submission"]
    assert not proof["verified"] and proof["missing"] == [name]
    assert proof["missing_ids"] == [27]
