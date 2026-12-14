"""Host audio tests. Every subprocess test replaces both audio backends."""
import json
import os
import select
import signal
import subprocess
import sys
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import laptop_sfx as sfx
import pytest


def append(path, *records):
    with path.open("ab") as stream:
        for record in records:
            stream.write(json.dumps(record).encode() + b"\n")


def test_evidence_stream_and_fallback(tmp_path):
    cues = sfx.MissionCues(tmp_path)
    events = tmp_path / "events.jsonl"
    markers = tmp_path / "markers.json"
    events.write_bytes(b'{"event":"started","time":1}\n{"event":"target_con')
    assert list(cues.read()) == ["start"]
    with events.open("ab") as stream:
        stream.write(b'firmed","id":12,"time":2}\nnot-json\n')
    assert list(cues.read()) == ["marker"]
    markers.write_text('[{"id": 7, "confirmed": true')
    assert list(cues.read()) == []
    markers.write_text(json.dumps([{"id": 12, "confirmed": True}, {"id": 7, "confirmed": True},
                                  {"id": 2, "confirmed": False}]))
    assert list(cues.read()) == ["marker"]
    append(events, {"event": "target_confirmed", "id": 7, "time": 4},
           {"event": "target_confirmed", "id": 2, "time": 6},
           {"event": "finished", "reason": "all_targets_found", "time": 7})
    assert list(cues.read()) == ["complete"]
    assert list(cues.read()) == [] and cues.finished


def test_regrown_started_line_reports_new_confirmation(tmp_path):
    events = tmp_path / "events.jsonl"
    cues = sfx.MissionCues(tmp_path)
    events.write_bytes(b'{"event":"started","time":1}\n')
    old = events.stat()
    assert list(cues.read()) == ["start"]
    events.write_bytes(b'{"event":"target_confirmed","id":27,"time":2}\n')
    assert events.stat().st_ino == old.st_ino and events.stat().st_size > old.st_size
    assert list(cues.read()) == ["marker"]
    assert cues.confirmed == {27} and list(cues.read()) == []


@pytest.mark.parametrize("unchanged", ["prefix", "boundary", "both-ends"])
def test_regrowth_validates_both_content_samples(tmp_path, unchanged):
    events = tmp_path / "events.jsonl"
    cues = sfx.MissionCues(tmp_path)
    known = b'{"event":"target_confirmed","id":14,"time":2}\n'
    new = b'{"event":"target_confirmed","id":27,"time":3}\n'
    telemetry = json.dumps({"event": "telemetry", "padding": "x" * 1000}).encode() + b"\n"
    if unchanged == "prefix":
        original, rewritten = telemetry + known, telemetry + new + known
    elif unchanged == "boundary":
        original, rewritten = known + telemetry, new + telemetry + known
    else:
        original, rewritten = telemetry + known + telemetry, telemetry + new + telemetry + known
    events.write_bytes(original)
    old = events.stat()
    assert list(cues.read()) == ["marker"]
    events.write_bytes(rewritten)
    assert events.stat().st_size > old.st_size and events.stat().st_ino == old.st_ino
    assert list(cues.read()) == ["marker"] and cues.confirmed == {14, 27}
    assert list(cues.read()) == []


def test_approach_and_relay_warnings(tmp_path):
    cues = sfx.MissionCues(tmp_path)
    events = tmp_path / "events.jsonl"
    operator = tmp_path / "operator_events.jsonl"
    append(events, {"event": "inspection", "id": 8, "time": 1},
           {"event": "action_result", "kind": "approach", "status": 5, "time": 2},
           {"event": "approach_retired", "id": 8, "time": 3},
           {"event": "inspection", "id": 8, "time": 4},
           {"event": "goal_rejected", "kind": "approach", "time": 5},
           {"event": "inspection", "id": 11, "time": 6},
           {"event": "target_confirmed", "id": 11, "time": 7},
           {"event": "approach_confirm_cancelled", "id": 11, "time": 8},
           {"event": "action_result", "kind": "approach", "status": 5, "time": 9},
           {"event": "action_result", "kind": "explore", "status": 6, "time": 10},
           {"event": "inspection", "id": 15, "time": 11},
           {"event": "action_result", "kind": "approach", "status": 4, "time": 12},
           {"event": "inspection", "id": 15, "time": 13},
           {"event": "goal_response_lost", "kind": "approach", "time": 14})
    assert list(cues.read()) == ["warn", "warn", "marker", "warn"]
    append(operator, {"event": "dashboard_action", "action": "estop", "time": 15},
           {"event": "estop", "source": "relay", "time": 16},
           {"event": "estop_release", "source": "relay", "time": 17},
           {"event": "estop", "source": "relay", "time": 18})
    assert list(cues.read()) == ["warn", "warn"]
    # Rotation and truncation may repeat records. Preserve their already consumed identities.
    events.rename(tmp_path / "old")
    events.write_bytes((tmp_path / "old").read_bytes())
    operator.write_text('{"event":"estop","source":"relay","time":16}\n')
    assert list(cues.read()) == []


def test_marker_pull_coverage_results(tmp_path):
    cues = sfx.MissionCues(tmp_path)
    events = tmp_path / "events.jsonl"
    append(events, {"event": "marker_pull", "id": 10, "time": 1},
           {"event": "marker_pull_result", "outcome": "goal_failed", "status": 6, "time": 2},
           {"event": "action_result", "kind": "coverage", "status": 6, "time": 3},
           {"event": "marker_pull", "id": 10, "time": 4},
           {"event": "action_result", "kind": "coverage", "status": 5, "time": 5},
           {"event": "marker_pull", "id": 10, "time": 6},
           {"event": "target_confirmed", "id": 10, "time": 7},
           {"event": "action_result", "kind": "coverage", "status": 5, "time": 8})
    assert list(cues.read()) == ["warn", "warn", "marker"]


@pytest.mark.parametrize(("reason", "sound"), [("aborted", "warn"), ("timeout", "warn"),
                                              ("clock_stalled", "warn"), ("all_targets_found", "complete")])
def test_finish_fallback(tmp_path, reason, sound):
    cues = sfx.MissionCues(tmp_path)
    append(tmp_path / "events.jsonl", {"event": "finished", "reason": reason, "time": 45})
    assert list(cues.read()) == [sound]
    assert cues.finished


@pytest.fixture
def fake_audio(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "played.jsonl"
    program = """import json, os, sys, time, wave
from pathlib import Path
name, wav = Path(sys.argv[0]).name, Path(sys.argv[1])
with wave.open(str(wav), "rb") as stream:
    record = [name, wav.stem, stream.getparams()[:4], os.environ.get("XDG_RUNTIME_DIR"), os.getpid()]
with open(os.environ["PLAYED"], "a") as f:
    f.write(json.dumps(record) + "\\n")
mode = os.environ.get(name)
if mode == "hang" or mode == "hang-" + wav.stem:
    time.sleep(60)
sys.exit(1 if mode == "fail" else 0)
"""
    for name in ("pw-play", "aplay"):
        path = bindir / name
        path.write_text("#!" + sys.executable + "\n" + program)
        path.chmod(0o700)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("PLAYED", str(log))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    return log


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("mode", ["ok", "missing", "fail", "hang"])
def test_mock_backends_and_wav(mode, fake_audio, monkeypatch):
    if mode == "missing":
        (fake_audio.parent / "bin" / "pw-play").unlink()
    monkeypatch.setenv("pw-play", mode)
    player = sfx.Player()
    if mode == "hang":
        player.timeout = 0.4
    try:
        player.submit("warn")
        deadline = time.monotonic() + 5
        while player.busy and time.monotonic() < deadline:
            player.tick()
            time.sleep(0.01)
        assert player.played == 1
        rows = records(fake_audio)
        expected = {"ok": ["pw-play"], "missing": ["aplay"], "fail": ["pw-play", "aplay"],
                    "hang": ["pw-play", "aplay"]}
        assert [r[0] for r in rows] == expected[mode]
        for _, sound, (channels, width, rate, length), runtime, pid in rows:
            assert sound == "warn" and (channels, width, rate) == (1, 2, 16000)
            assert 0 < length < rate and runtime == f"/run/user/{os.getuid()}"
            assert not Path(f"/proc/{pid}").exists()
    finally:
        player.close()


def test_sound_cli(fake_audio):
    cmd = [sys.executable, sfx.__file__, "--test-sound"]
    assert subprocess.run(cmd, check=False, capture_output=True, timeout=8).returncode == 0
    assert [r[1] for r in records(fake_audio)] == list(sfx.TONES)
    assert subprocess.run(cmd, check=False, env={**os.environ, "PATH": ""}, capture_output=True, timeout=3).returncode == 1


@pytest.mark.parametrize("end", ["signal", "closed", "new-run", "finished"])
def test_owned_watcher_exit(end, tmp_path, fake_audio, monkeypatch):
    run = tmp_path / "20261214_000001"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    events = run / "events.jsonl"
    append(events, {"event": "started", "time": 1}, {"event": "target_confirmed", "id": 1, "time": 2})
    if end != "finished":
        monkeypatch.setenv("pw-play", "hang")
    reader, writer = os.pipe()
    try:
        process = subprocess.Popen([sys.executable, sfx.__file__, "--run-dir", str(run), "--ready-fd", str(writer)],
                                   pass_fds=(writer,))
    finally:
        os.close(writer)
    try:
        assert select.select([reader], [], [], 5)[0] and os.read(reader, 1) == b"1"
        append(events, {"event": "target_confirmed", "id": 2, "time": 3})
        deadline = time.monotonic() + 5
        while not records(fake_audio) and time.monotonic() < deadline:
            time.sleep(0.02)
        rows = records(fake_audio)
        assert [r[1] for r in rows] == ["marker"]
        if end == "signal":
            process.send_signal(signal.SIGTERM)
        elif end == "closed":
            (run / "launch_identity.json").write_text('{"closed":true}')
        elif end == "new-run":
            (tmp_path / "current").unlink()
            (tmp_path / "current").symlink_to("/container/path/20261214_000002")
        else:
            append(events, {"event": "finished", "reason": "timeout", "time": 6})
        assert process.wait(timeout=5) == 0
        rows = records(fake_audio)
        assert [r[1] for r in rows] == (["marker", "warn"] if end == "finished" else ["marker"])
        assert all(not Path(f"/proc/{row[-1]}").exists() for row in rows)
    finally:
        os.close(reader)
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


@contextmanager
def gated_watcher(run):
    gate_read, gate_write = os.pipe()
    ready_read, ready_write = os.pipe()
    with os.fdopen(gate_write, "wb", buffering=0) as gate, os.fdopen(ready_read, "rb", buffering=0) as ready:
        try:
            proc = subprocess.Popen([sys.executable, sfx.__file__, "--run-dir", str(run),
                                     "--gate-fd", str(gate_read), "--ready-fd", str(ready_write)],
                                    pass_fds=(gate_read, ready_write))
        finally:
            os.close(gate_read)
            os.close(ready_write)
        try:
            yield proc, gate, ready
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


@pytest.fixture
def registration(tmp_path, monkeypatch):
    run = tmp_path / "20261214_000001"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    state = {"uid": os.getuid(), "token": "a" * 32, "run": str(run)}
    (run / "launch_identity.json").write_text(json.dumps(state))
    monkeypatch.setenv("TB4_SFX_INSTANCE", state["token"])
    return run, state


@pytest.mark.parametrize("fault", ["token", "uid", "path", "closed-value", "identity-link",
                                   "current-other", "current-missing", "identity-missing", "malformed"])
def test_registration_requires_its_own_open_launch(registration, fault):
    run, state = registration
    identity = run / "launch_identity.json"
    current = run.parent / "current"
    token = state["token"]
    assert sfx.registered_status(run, token) == "active"
    identity.write_text(json.dumps({**state, "closed": True}))
    assert sfx.registered_status(run, token) == "closed"
    if fault in ("token", "uid", "path", "closed-value"):
        field, value = {"token": ("token", "b" * 32), "uid": ("uid", os.getuid() + 1),
                        "path": ("run", str(run.parent)), "closed-value": ("closed", 0)}[fault]
        identity.write_text(json.dumps({**state, field: value}))
    elif fault == "identity-link":
        real = identity.rename(run.parent / "other.json")
        identity.symlink_to(real)
    elif fault.startswith("current"):
        current.unlink()
        if fault == "current-other":
            other = run.parent / "other" / run.name
            other.mkdir(parents=True)
            current.symlink_to(other)
    elif fault == "identity-missing":
        identity.unlink()
    else:
        identity.write_text("{")
    assert sfx.registered_status(run, token) == "unverified"


def test_registered_watcher_silences_pending_audio_and_recovers(registration, fake_audio, monkeypatch):
    run, state = registration
    identity = run / "launch_identity.json"
    events = run / "events.jsonl"
    monkeypatch.setenv("pw-play", "hang-start")
    with gated_watcher(run) as (proc, gate, ready):
        gate.write(b"1")
        assert select.select([ready], [], [], 4)[0] and ready.read(1) == b"1"
        append(events, {"event": "started", "time": 1}, {"event": "target_confirmed", "id": 11, "time": 2})
        deadline = time.monotonic() + 4
        while not records(fake_audio) and time.monotonic() < deadline:
            time.sleep(0.02)
        rows = records(fake_audio)
        assert [r[1] for r in rows] == ["start"]
        fd = os.pidfd_open(rows[0][-1])
        try:
            identity.write_text(json.dumps({**state, "uid": state["uid"] + 1}))
            append(events, {"event": "target_confirmed", "id": 12, "time": 3})
            assert select.select([fd], [], [], 1)[0] and proc.poll() is None
        finally:
            os.close(fd)
        identity.write_text(json.dumps(state))
        time.sleep(0.35)  # Allow the next healthy poll to establish a silent baseline.
        append(events, {"event": "target_confirmed", "id": 13, "time": 4})
        deadline = time.monotonic() + 4
        while len(records(fake_audio)) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [r[1] for r in records(fake_audio)] == ["start", "complete"]
        (run.parent / "current").unlink()
        assert proc.wait(timeout=4) == 0


@pytest.mark.parametrize("gate_byte", [b"", b"0"])
def test_uncommitted_gate_is_silent(tmp_path, fake_audio, gate_byte):
    with gated_watcher(tmp_path) as (proc, gate, ready):
        append(tmp_path / "events.jsonl", {"event": "started", "time": 1})
        assert not select.select([ready], [], [], 0.25)[0]
        gate.write(gate_byte)
        gate.close()
        assert proc.wait(timeout=4) == 1
        assert ready.read() == b"" and not fake_audio.exists()


@pytest.mark.parametrize("end", ["closed", "new-run", "signal", "kill"])
def test_gated_post_finish_estop_and_child_exit(end, tmp_path, fake_audio, monkeypatch):
    run = tmp_path / "20261214_000003"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    monkeypatch.setenv("pw-play", "hang-warn")
    with gated_watcher(run) as (proc, gate, ready):
        append(run / "events.jsonl", {"event": "started", "time": 1})
        gate.write(b"1")
        assert select.select([ready], [], [], 4)[0] and ready.read(1) == b"1"
        append(run / "events.jsonl", {"event": "finished", "reason": "all_targets_found", "time": 2})
        deadline = time.monotonic() + 5
        while not records(fake_audio) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [r[1] for r in records(fake_audio)] == ["complete"]
        append(run / "operator_events.jsonl", {"event": "dashboard_action", "action": "estop", "time": 3},
               {"event": "estop", "source": "relay", "time": 4})
        while len(records(fake_audio)) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        rows = records(fake_audio)
        assert [r[1] for r in rows] == ["complete", "warn"]
        # A pidfd becomes readable at exit even when a namespace's init defers orphan reaping.
        player_fd = os.pidfd_open(rows[-1][-1])
        try:
            if end == "closed":
                (run / "launch_identity.json").write_text('{"closed":true}')
            elif end == "new-run":
                (tmp_path / "current").unlink()
                (tmp_path / "current").symlink_to("/container/path/20261214_000004")
            elif end == "signal":
                proc.terminate()
            else:
                proc.kill()
            assert proc.wait(timeout=4) == (-signal.SIGKILL if end == "kill" else 0)
            assert select.select([player_fd], [], [], 2)[0]
        finally:
            os.close(player_fd)


def test_distinct_pcm_cues(tmp_path):
    data = set()
    for name, notes in sfx.TONES.items():
        path = tmp_path / (name + ".wav")
        sfx.write_wav(path, notes)
        with wave.open(str(path)) as f:
            pcm = f.readframes(f.getnframes())
        assert pcm != bytes(len(pcm)) and pcm not in data
        data.add(pcm)
