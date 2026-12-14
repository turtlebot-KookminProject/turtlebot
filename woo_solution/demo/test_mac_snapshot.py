import base64
import json
import re
import struct
import zlib

import mac_snapshot as ms
import pytest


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
    (run / "map.yaml").write_text("image: map.pgm\nresolution: 0.05\norigin: [1.0, -4.0, 0.0]\n")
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
