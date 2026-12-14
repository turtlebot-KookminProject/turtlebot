"""Offline proof boundaries for a wired lease that never reached the write handshake."""

import ast
import errno
import fcntl
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import backup_safety_lease as lease
import pytest
import run_guard as guard

TOKEN = "a" * 32
STATE = {"backup_safety_lease": True, "token": TOKEN}
STOP = {
    "event": "lease_runner_stop",
    "acquired": False,
    "original": None,
    "restored_verified": False,
    "launch_instance": TOKEN,
}
ERROR = {"event": "lease_error", "error": "unexpected safety_override value: None"}
START = {"event": "lease_runner_start", "mode": "backup_only"}
LOG = "backup_safety_lease.log"
WARNING = "backup_safety_lease_unacquired.json"


def write(run, *rows):
    (run / LOG).write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def leftovers(run):
    """Private files of an unfinished publication."""
    return sorted(path.name for path in run.iterdir() if path.name.startswith("." + WARNING))


@pytest.mark.parametrize(
    "diagnostic",
    [
        ERROR,
        {"event": "lease_error", "error": "motion_control parameter service not found"},
        {"event": "lease_exit", "code": 255},
        {"event": "lease_output", "text": "ssh: connection timed out"},
        {"event": "lease_error", "robot_safety_override": "none"},
    ],
)
@pytest.mark.parametrize("legacy", [True, False])
def test_prewrite_only(tmp_path, capsys, diagnostic, legacy):
    (tmp_path / "run_args.json").write_text(json.dumps(STATE))
    stop = STOP.copy()
    if legacy:
        del stop["launch_instance"]
    write(tmp_path, START, {"event": "lease_ssh_connected"}, diagnostic, stop)
    if diagnostic["event"] == "lease_output":
        with pytest.raises(guard.Unverified):
            guard.require_restored(tmp_path, {} if legacy else STATE)
        assert not capsys.readouterr().err
        return
    guard.require_restored(tmp_path, {} if legacy else STATE)
    out, err = capsys.readouterr()
    assert not out and "WARN:" in err and "never acquired" in err
    assert ("safety_override=none" in err) == ("robot_safety_override" in diagnostic)


@pytest.mark.parametrize(
    "row",
    [
        "{",
        "",
        "[]",
        "null",
        "0",
        "{}",
        '{"event":"lease_original","event":"lease_exit"}',
        '{"event":"lease_exit","time":NaN}',
        '{"event":"lease_exit","code":Infinity}',
        {"event": "lease_exit", "code": True},
        {"event": "lease_error", "time": "bad"},
        {"event": "lease_original"},
        {"event": "lease_acquired"},
        {"event": "lease_restored"},
        {"event": "lease_exit", "changed": True},
        {"event": "lease_exit", "changed": 0},
        {"event": "lease_exit", "acquired": True},
        {"event": "lease_exit", "restored_verified": True},
        {"event": "lease_error", "error": "failed to set safety_override=backup_only"},
        {"event": "lease_error", "error": "restore failed: service timeout"},
        {"event": "lease_output", "text": "partial lease_original"},
        {"event": "lease_output", "text": "ssh: lease_acquired"},
        {"event": "lease_output", "text": "ssh", "line": "lease_original"},
        {"event": "lease_output", "text": '"old":"none"'},
        {"event": "lease_output", "text": '{"eve'},
        {"event": "lease_output", "text": {"event": "lease_original"}},
        {"event": "lease_exit", "launch_instance": "b" * 32},
        {"event": "lease_set_override"},
        STOP,
        START,
        *[
            dict(event="lease_error", **{key: value})
            for key in ("original", "old")
            for value in ("none", "full", "backup_only", "", False)
        ],
    ],
)
def test_bad_history_cannot_be_erased(tmp_path, row):
    write(tmp_path, START, row, ERROR, {"event": "lease_exit", "code": 1}, STOP)
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize(
    "changes",
    [
        {"acquired": True},
        {"acquired": 0},
        {"original": "none"},
        {"original": False},
        {"restored_verified": True},
        {"restored_verified": 0},
        {"changed": True},
        {"old": "none"},
        {"never_mutated": False},
        {"unacquired_reason": "failed to set safety_override=full"},
        {"backup_limit_active": False},
        {"robot_safety_override": "full"},
        {"launch_instance": "b" * 32},
        {"launch_instance": None},
        {"event": "lease_exit"},
    ],
)
def test_bad_summary(tmp_path, changes):
    write(tmp_path, START, ERROR, {**STOP, **changes})
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize("missing", list(STOP))
def test_required_summary_fields(tmp_path, missing):
    write(tmp_path, START, ERROR, {k: v for k, v in STOP.items() if k != missing})
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


def test_no_missing_file_symlink_or_special_file(tmp_path):
    log = tmp_path / LOG
    for kind in ("absent", "link", "fifo"):
        if kind == "link":
            write(tmp_path, START, ERROR, STOP)
            log.symlink_to(log.rename(tmp_path / "other"))
        elif kind == "fifo":
            log.unlink()
            os.mkfifo(log)
        with pytest.raises(guard.Unverified):
            guard.require_restored(tmp_path, STATE)


def test_verified_path_checks_integrity_but_permits_real_changes(tmp_path, capsys):
    ok = dict(STOP, acquired=True, original="none", restored_verified=True)
    write(
        tmp_path,
        START,
        {"event": "lease_original", "old": "none"},
        {"event": "lease_acquired", "old": "none", "changed": True},
        {"event": "lease_restored", "restored": "none", "verified": True},
        ok,
    )
    guard.require_restored(tmp_path, STATE)
    assert not capsys.readouterr().err
    write(tmp_path, START, "{", ok)
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


def test_local_queries_do_not_start_processes(tmp_path, monkeypatch):
    run = tmp_path / "20261214_230344"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    (tmp_path / "current.pid").write_text("72")
    state = dict(STATE, pid=72, uid=os.getuid(), namespace=guard.namespace(), run=str(run))
    identity = run / "launch_identity.json"
    identity.write_text(json.dumps(state))
    monkeypatch.setattr(guard.psutil, "pids", list)
    monkeypatch.setattr(guard.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected child")))
    monkeypatch.setattr(guard.time, "sleep", Mock(side_effect=AssertionError("unexpected wait")))
    write(run, START, ERROR, STOP)
    assert guard.read_state(tmp_path) == state
    for action in ("status", "idle", "idle"):
        guard.control(action, tmp_path, [])
    assert guard.read_state(tmp_path) is None and json.loads(identity.read_text())["closed"]
    assert not (run / "events.jsonl").exists()
    write(run, START, {"event": "lease_original"}, STOP)
    with pytest.raises(guard.Unverified):
        guard.read_state(tmp_path)


def run_child(run, monkeypatch, payload, rc):
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as stream:
        stream.write(payload)
    child = Mock()
    child.stdout = os.fdopen(reader, "rb", buffering=0)
    child.poll.return_value = rc
    spawn = Mock(return_value=child)
    monkeypatch.setenv(guard.TOKEN, TOKEN)
    monkeypatch.delenv("TB4_TEARDOWN_SESSION", raising=False)
    monkeypatch.setattr(lease.signal, "signal", Mock())
    monkeypatch.setattr(lease.subprocess, "Popen", spawn)
    monkeypatch.setattr(lease.time, "sleep", Mock(side_effect=AssertionError("unexpected wait")))
    assert lease.main(run, check_seconds=1) == 1
    spawn.assert_called_once()
    child.stdin.write.assert_not_called()
    return json.loads((run / LOG).read_text().splitlines()[-1])


@pytest.mark.parametrize(
    "error,rc", [(ERROR["error"], 1), ("motion_control parameter service not found", 1), (None, 255)]
)
def test_one_append_no_ssh_probe(tmp_path, monkeypatch, error, rc):
    events = tmp_path / "events.jsonl"
    before = b'{"event":"started","time":1}\n'
    events.write_bytes(before)
    write_once = Mock(wraps=os.write)
    monkeypatch.setattr(lease.os, "write", write_once)
    payload = (json.dumps(dict(ERROR, error=error)) + "\n").encode() if error else b""
    stop = run_child(tmp_path, monkeypatch, payload, rc)
    # One write to a private file, renamed into place. The shared event file keeps its bytes.
    write_once.assert_called_once()
    assert events.read_bytes() == before and not leftovers(tmp_path)
    assert (tmp_path / WARNING).read_bytes() == write_once.call_args.args[1]
    warning = json.loads((tmp_path / WARNING).read_text())
    assert warning["event"] == "backup_safety_lease_unacquired" and isinstance(warning["time"], float)
    for row in (warning, stop):
        assert row["acquired"] is False and row["original"] is None and row["restored_verified"] is False
        assert row["backup_limit_active"] is True and row["robot_safety_override"] is None
        assert row["launch_instance"] == TOKEN
    assert warning["unacquired_reason"] == stop["unacquired_reason"] == (error or "SSH lease exit 255")
    guard.require_restored(tmp_path, STATE)


def test_append_failure_neither_redirects_nor_erases_proof(tmp_path, monkeypatch, capsys):
    linked, refused = tmp_path / "linked", tmp_path / "refused"
    for run in (linked, refused):
        run.mkdir()
        (run / "private").write_text("intact")
        (run / "events.jsonl").symlink_to("private")
    # A planted link is replaced, never followed.
    (linked / WARNING).symlink_to("private")
    stop = run_child(linked, monkeypatch, b"", 255)
    assert not (linked / WARNING).is_symlink() and not capsys.readouterr().err
    assert json.loads((linked / WARNING).read_text())["unacquired_reason"] == stop["unacquired_reason"]
    # A failed publication costs only the warning.
    (refused / WARNING).mkdir()
    run_child(refused, monkeypatch, b"", 255)
    assert "cannot publish" in capsys.readouterr().err and not any((refused / WARNING).iterdir())
    for run in (linked, refused):
        assert (run / "private").read_text() == "intact" and (run / "events.jsonl").is_symlink()
        assert not leftovers(run)
        guard.require_restored(run, STATE)


def test_no_unacquired_event_for_attempted_override(tmp_path, monkeypatch):
    stop = run_child(tmp_path, monkeypatch, b'{"event":"lease_original","old":"none"}\n', 1)
    assert stop["original"] == "none" and not (tmp_path / "events.jsonl").exists()
    assert not (tmp_path / WARNING).exists()
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


def test_prewrite_stalled_child_has_bounded_shutdown(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    callbacks = []
    child = Mock()
    child.poll.return_value = None

    def advance(dt):
        callbacks[0]()
        clock.now += dt
        assert clock.now < 3

    def wait(timeout):
        advance(timeout)
        child.poll.return_value = -15

    child.wait.side_effect = wait
    clock.sleep = advance
    clock.monotonic = clock.time = lambda: clock.now
    monkeypatch.setattr(lease, "time", clock)
    monkeypatch.setattr(lease.signal, "signal", lambda sig, cb: callbacks.append(cb))
    monkeypatch.setenv(guard.TOKEN, TOKEN)
    monkeypatch.delenv("TB4_TEARDOWN_SESSION", raising=False)
    spawn = Mock(return_value=child)
    monkeypatch.setattr(lease.subprocess, "Popen", spawn)
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb", buffering=0) as child.stdout, os.fdopen(writer, "wb"):
        assert lease.main(tmp_path) == 1
    spawn.assert_called_once()
    child.terminate.assert_called_once()
    child.stdin.write.assert_called_once_with(b".")
    guard.require_restored(tmp_path, STATE)


def test_retry_before_ack_produces_only_one_warning(tmp_path, monkeypatch):
    children = []
    # A transport exit before any output can retry. Any lease_output is ambiguous.
    for response in (b"", (json.dumps(ERROR) + "\n").encode()):
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb") as out:
            out.write(response)
        child = Mock(stdout=os.fdopen(reader, "rb", buffering=0))
        child.poll.return_value = 255 if not children else 1
        children.append(child)
    spawn = Mock(side_effect=children)
    monkeypatch.setattr(lease.subprocess, "Popen", spawn)
    monkeypatch.setattr(lease.signal, "signal", Mock())
    monkeypatch.setenv(guard.TOKEN, TOKEN)
    monkeypatch.delenv("TB4_TEARDOWN_SESSION", raising=False)
    monkeypatch.setattr(
        lease, "time", SimpleNamespace(time=lambda: 1.0, monotonic=iter([1.0, 6.0]).__next__, sleep=Mock())
    )
    assert lease.main(tmp_path) == 1
    assert spawn.call_count == 2
    assert json.loads((tmp_path / WARNING).read_text())["unacquired_reason"] == ERROR["error"]
    assert not (tmp_path / "events.jsonl").exists() and not leftovers(tmp_path)
    guard.require_restored(tmp_path, STATE)


CONNECTED = {"event": "lease_ssh_connected", "mode": "backup_only"}
ORIGINAL = {"event": "lease_original", "old": "none"}
ACQUIRED = {"event": "lease_acquired", "old": "none", "active": "backup_only", "changed": True}
RESTORED = {"event": "lease_restored", "restored": "none", "verified": True, "unchanged": False}
SUCCESS = dict(STOP, acquired=True, original="none", restored_verified=True)
GOOD = [START, CONNECTED, ORIGINAL, ACQUIRED, RESTORED, SUCCESS]
UNCHANGED = [
    START,
    CONNECTED,
    dict(ACQUIRED, old="backup_only", changed=False),
    dict(RESTORED, restored="backup_only", unchanged=True),
    dict(SUCCESS, original="backup_only"),
]


@pytest.mark.parametrize(
    "history",
    [
        [*GOOD[:4], dict(RESTORED, verified=False), dict(SUCCESS, restored_verified=False), *UNCHANGED],
        [START, *GOOD],
        [*GOOD, SUCCESS],
        [*GOOD, *GOOD],
        [*GOOD[:4], dict(RESTORED, verified=False), SUCCESS],
        [*GOOD[:4], SUCCESS],
        [START, RESTORED, SUCCESS],
        [START, dict(ORIGINAL, old="full"), *GOOD[3:]],
        [*GOOD[:3], dict(ACQUIRED, old="full"), RESTORED, SUCCESS],
        [*GOOD[:3], dict(ACQUIRED, changed=False), RESTORED, SUCCESS],
        [*GOOD[:3], dict(ACQUIRED, active="full"), RESTORED, SUCCESS],
        [*GOOD[:4], dict(RESTORED, unchanged=True), SUCCESS],
        [*GOOD[:4], dict(RESTORED, verified=1), SUCCESS],
        [*GOOD[:4], dict(RESTORED, restored="backup_only"), SUCCESS],
        [*GOOD[:5], dict(SUCCESS, original="full")],
        [*GOOD[:5], dict(ERROR, error="restore failed: service timeout"), SUCCESS],
        [*GOOD[:5], {"event": "lease_exit", "code": 1}, SUCCESS],
        [*GOOD[:5], ACQUIRED, SUCCESS],
        [*GOOD[:5], RESTORED, SUCCESS],
        [*GOOD[:5], dict(SUCCESS, changed=True, verified=False)],
        [dict(SUCCESS, original=None)],
    ],
)
def test_g1_positive_summary_cannot_override_history(tmp_path, history):
    write(tmp_path, *history)
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize(
    "history",
    [
        GOOD,
        UNCHANGED,
        [START, CONNECTED, {"event": "lease_exit", "code": 255}, *GOOD[1:]],
        [
            *GOOD[:4],
            {"event": "lease_check_complete", "check_seconds": 1},
            RESTORED,
            {"event": "lease_exit", "code": 0},
            SUCCESS,
        ],
        [SUCCESS],
        [{k: v for k, v in SUCCESS.items() if k != "original"}],
    ],
)
def test_restored_compatibility(tmp_path, history):
    write(tmp_path, *history)
    guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize(
    "history",
    [
        [START, ERROR, dict(STOP, launch_instance="b" * 32)],
        [START, dict(ERROR, launch_instance="b" * 32), STOP],
        [dict(SUCCESS, launch_instance="b" * 32)],
        [START, dict(CONNECTED, launch_instance="b" * 32), *GOOD[2:]],
        [START, ERROR, dict(STOP, launch_instance=42)],
    ],
)
def test_g2_explicit_foreign_token_in_legacy_run(tmp_path, history):
    (tmp_path / "run_args.json").write_text(json.dumps(STATE))
    write(tmp_path, *history)
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, {"token": TOKEN})


@pytest.mark.parametrize("instance", [None, TOKEN])
def test_legacy_null_or_matching_token(tmp_path, instance):
    (tmp_path / "run_args.json").write_text(json.dumps(STATE))
    write(tmp_path, START, ERROR, dict(STOP, launch_instance=instance))
    guard.require_restored(tmp_path, {"token": TOKEN})


@pytest.mark.parametrize(
    "history",
    [
        [STOP],
        [CONNECTED, ERROR, STOP],
        [START, {"event": "lease_exit", "code": 0}, STOP],
        [START, CONNECTED, {"event": "lease_exit", "code": 1}, CONNECTED, STOP],
        [START, ERROR, CONNECTED, STOP],
        [START, ERROR, {"event": "lease_exit", "code": 1}, ERROR, STOP],
        [START, dict(ERROR, old=None), STOP],
        [START, dict(ERROR, original=None), STOP],
        [START, dict(ERROR, changed=False), STOP],
        [START, dict(ERROR, error="write failed"), STOP],
        *[
            [START, {"event": "lease_output", "text": part}, STOP]
            for part in (
                '"acquired":true',
                '"active":"backup_only"',
                '"restored":"none"',
                '"verified":false',
                "failed to set override",
                "restore failed",
                "plain ssh diagnostic",
            )
        ],
    ],
)
def test_g3_no_unknown_prewrite_proof(tmp_path, history):
    write(tmp_path, *history)
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize(
    "payload",
    [
        b'"acquired":true',
        b'{"event":"lease_acq',
        b'{"event":"lease_error","changed":true}\n',
        b'{"event":"lease_acquired"}\n',
        b'{"event":"lease_error","error":"restore failed"}\n',
        b'{"event":"lease_error","error":"failed to set safety_override=full"}\n',
        b'{"event":"lease_original","event":"lease_error"}\n',
        b"plain text\n",
    ],
)
def test_g3_runner_never_warns_on_ambiguous_channel(tmp_path, monkeypatch, payload):
    stop = run_child(tmp_path, monkeypatch, payload, 1)
    assert "backup_limit_active" not in stop and not (tmp_path / "events.jsonl").exists()
    assert not (tmp_path / WARNING).exists()
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


def test_g3_child_exit_with_an_open_descendant_writer(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = 1
    monkeypatch.setenv(guard.TOKEN, TOKEN)
    monkeypatch.delenv("TB4_TEARDOWN_SESSION", raising=False)
    monkeypatch.setattr(lease.signal, "signal", Mock())
    monkeypatch.setattr(lease.subprocess, "Popen", Mock(return_value=child))
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb", buffering=0) as child.stdout, os.fdopen(writer, "wb", buffering=0) as pipe:
        pipe.write(b'{"event":"lease_ori')
        assert lease.main(tmp_path) == 1
    assert any(
        json.loads(line)["event"] == "lease_output" for line in (tmp_path / LOG).read_text().splitlines()
    )
    assert not (tmp_path / "events.jsonl").exists() and not (tmp_path / WARNING).exists()
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("damage", ["duplicate", "link", "nonfinite", "overflow", "disabled"])
def test_g4_metadata_cannot_disable_guard(tmp_path, legacy, damage):
    run = tmp_path / "20261214_230344"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    identity = run / "launch_identity.json"
    metadata = run / "run_args.json" if legacy else identity
    if legacy:
        identity.write_text(json.dumps({"closed": True, "token": TOKEN}))
    prefix = '{"closed":true,"token":"' + TOKEN + '",'
    injected = {
        "duplicate": '"backup_safety_lease":true,',
        "nonfinite": '"nested":[NaN],',
        "overflow": '"nested":[{"n":1e999}],',
    }
    payload = prefix + injected.get(damage, "") + '"backup_safety_lease":false}'
    if damage == "link":
        (run / "other").write_text(payload)
        metadata.symlink_to("other")
    else:
        metadata.write_text(payload)
    if damage == "disabled":
        write(run, *GOOD[:4], dict(RESTORED, verified=False), dict(SUCCESS, restored_verified=False))
    with pytest.raises(guard.Unverified):
        guard.read_state(tmp_path)


@pytest.mark.parametrize("kind", ["fifo", "dangling"])
def test_g4_bad_closed_identity_is_not_absence(tmp_path, kind):
    run = tmp_path / "20261214_230344"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    identity = run / "launch_identity.json"
    if kind == "fifo":
        os.mkfifo(identity)
    else:
        identity.symlink_to("missing")
    with pytest.raises(guard.Unverified):
        guard.read_state(tmp_path)


@pytest.mark.parametrize("kind", ["link", "dangling", "fifo", "alias"])
def test_g5_reject_unsafe_log_before_any_write(tmp_path, monkeypatch, kind):
    log = tmp_path / LOG
    victim = tmp_path / "events.jsonl"
    reader = None
    if kind == "fifo":
        os.mkfifo(log)
        reader = os.open(log, os.O_RDONLY | os.O_NONBLOCK)
    else:
        if kind != "dangling":
            victim.touch()
        if kind == "alias":
            os.link(victim, log)
        else:
            log.symlink_to(victim)
    monkeypatch.setenv("TB4_TEARDOWN_SESSION", TOKEN)
    lease.completion_marker(tmp_path).touch()
    monkeypatch.setattr(lease.signal, "signal", Mock())
    monkeypatch.setattr(lease.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected child")))
    try:
        assert lease.main(tmp_path) == 1
        if reader is not None:
            assert os.read(reader, 1) == b""
        elif kind == "dangling":
            assert not victim.exists()
        else:
            assert not victim.read_bytes()
    finally:
        if reader is not None:
            os.close(reader)


@pytest.mark.parametrize("fault", ["retry", "error", "zero", "other_writer", "different_prefix"])
def test_g6_short_event_write(tmp_path, monkeypatch, fault):
    """A short or failed write stays in the private file. The shared event file keeps every byte."""
    events = tmp_path / "events.jsonl"
    base = b'{"event":"started","time":1}\n'
    concurrent = b'{"event":"finished","time":2}\n'
    events.write_bytes(base)
    real = os.write
    attempts = []

    def write_part(fd, data):
        attempts.append(data)
        if len(attempts) == 1:
            return real(fd, b"x" * 11 if fault == "different_prefix" else data[:11])
        if fault == "retry":
            return real(fd, data[:11])
        if fault == "zero":
            return 0
        if fault == "other_writer":
            with events.open("ab") as f:
                f.write(concurrent)
        raise OSError("injected after 11 bytes")

    monkeypatch.setattr(lease.os, "write", write_part)
    stop = run_child(tmp_path, monkeypatch, b"", 255)
    assert len(attempts) >= 2 and not leftovers(tmp_path)
    assert events.read_bytes() == base + (concurrent if fault == "other_writer" else b"")
    if fault == "retry":
        assert b"".join(attempts[i][:11] for i in range(len(attempts))) == (tmp_path / WARNING).read_bytes()
        assert json.loads((tmp_path / WARNING).read_text())["unacquired_reason"] == stop["unacquired_reason"]
    else:
        assert not (tmp_path / WARNING).exists()
    guard.require_restored(tmp_path, STATE)


def test_g5_event_alias_created_after_log_open(tmp_path, monkeypatch):
    """An alias that appears beside the open log receives no bytes, and an aliased log proves nothing."""
    write_event = lease._write_event

    def alias(log_file, event, **fields):
        write_event(log_file, event, **fields)
        if event == "lease_runner_stop":
            os.link(tmp_path / LOG, tmp_path / "events.jsonl")

    monkeypatch.setattr(lease, "_write_event", alias)
    stop = run_child(tmp_path, monkeypatch, b"", 255)
    assert stop["event"] == "lease_runner_stop"
    with pytest.raises(guard.Unverified):
        guard.require_restored(tmp_path, STATE)
    (tmp_path / "events.jsonl").unlink()
    guard.require_restored(tmp_path, STATE)


def test_g6_lock_held_through_rollback(tmp_path, monkeypatch):
    """G6a retired the lock. Rollback removes a private file, so the shared one is never locked or cut."""
    events = tmp_path / "events.jsonl"
    events.touch()
    write_bytes = os.write
    unlink = os.unlink
    checks = []

    def unlocked(stage):
        with events.open("rb") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checks.append(stage)

    def fail_after_prefix(fd, data):
        unlocked("write")
        if len(checks) == 1:
            return write_bytes(fd, data[:11])
        raise OSError("no space")

    def rollback(path, **kwargs):
        if Path(path).name.startswith("." + WARNING):
            unlocked("rollback")
        unlink(path, **kwargs)

    monkeypatch.setattr(lease.os, "write", fail_after_prefix)
    monkeypatch.setattr(lease.os, "unlink", rollback)
    monkeypatch.setattr(lease.os, "ftruncate", Mock(side_effect=AssertionError("no truncation")))
    run_child(tmp_path, monkeypatch, b"", 255)
    assert checks == ["write", "write", "rollback"]
    assert not events.read_bytes() and not leftovers(tmp_path) and not (tmp_path / WARNING).exists()


# T39-R2: G4a, G4b, G5a and G6a.

FAILED = [*GOOD[:4], dict(RESTORED, verified=False), dict(SUCCESS, restored_verified=False)]
UNACQUIRED = [START, CONNECTED, ERROR, {"event": "lease_exit", "code": 1}, STOP]
HISTORY = {"failed_restore": FAILED, "truncated": FAILED[:4], "restored": GOOD, "unacquired": UNACQUIRED,
           "no_log": None}


def field_run(runs, history, *, enabled=True, args=True):
    """A runs folder whose current link names one closed field run."""
    run = runs / "20261214_230344"
    run.mkdir()
    (runs / "current").symlink_to(run)
    state = {"token": TOKEN, "backup_safety_lease": enabled, "pid": 72, "uid": os.getuid(),
             "namespace": guard.namespace(), "run": str(run), "closed": True}
    (run / "launch_identity.json").write_text(json.dumps(state))
    if args is not None:
        (run / "run_args.json").write_text(json.dumps({"speed": 0.3, "backup_safety_lease": args}))
    if history:
        write(run, *history)
    return run


def listing(runs):
    return sorted((os.path.join(folder, name), os.lstat(os.path.join(folder, name)).st_size)
                  for folder, folders, files in os.walk(runs) for name in [*folders, *files]
                  if name != ".launch.lock")


def refused(runs, run, monkeypatch):
    """Every entry point of the guard refuses. Nothing is launched, closed or rewritten."""
    launch = Mock()
    monkeypatch.setattr(guard, "launch", launch)
    monkeypatch.setattr(guard.psutil, "pids", list)
    before = listing(runs)
    with pytest.raises(guard.Unverified):
        guard.read_state(runs)
    for action in ("status", "idle", "stop", "launch"):
        with pytest.raises(guard.Unverified):
            guard.control(action, runs, [str(run)] if action == "launch" else [])
    launch.assert_not_called()
    assert listing(runs) == before


@pytest.mark.parametrize("setting", ["enabled", "disabled", "no_args"])
@pytest.mark.parametrize("evidence", ["failed_restore", "truncated", "unacquired", "no_log"])
def test_g4a_run_without_identity_or_pid_is_not_a_first_run(tmp_path, monkeypatch, capsys, evidence, setting):
    run = field_run(tmp_path, HISTORY[evidence], enabled=setting != "disabled",
                    args=None if setting == "no_args" else setting == "enabled")
    (run / "launch_identity.json").unlink()
    refused(tmp_path, run, monkeypatch)
    assert not capsys.readouterr().out


@pytest.mark.parametrize("trace", ["run_folder_removed", "link_to_nothing", "current_is_an_empty_folder",
                                   "dangling_pid_link_only", "current_removed", "only_the_lease_log_left"])
def test_g4a_broken_trace_is_not_a_first_run(tmp_path, monkeypatch, capsys, trace):
    run = field_run(tmp_path, FAILED)
    current = tmp_path / "current"
    if trace == "link_to_nothing":
        current.unlink()
        current.symlink_to("20261214_000000")
    elif trace in ("current_removed", "only_the_lease_log_left"):
        # The pointer is lost. The run folder still says that a launch happened.
        current.unlink()
        if trace == "only_the_lease_log_left":
            (run / "launch_identity.json").unlink()
            (run / "run_args.json").unlink()
    else:
        shutil.rmtree(run)
        if trace == "current_is_an_empty_folder":
            current.unlink()
            current.mkdir()
        elif trace == "dangling_pid_link_only":
            current.unlink()
            (tmp_path / "current.pid").symlink_to("missing")
    refused(tmp_path, run, monkeypatch)
    assert not capsys.readouterr().out


@pytest.mark.parametrize("trace", ["identity_removed", "current_removed"])
@pytest.mark.parametrize("script", ["field.sh", "demo.sh"])
def test_g4a_shell_start_asks_the_guard_before_anything_else(tmp_path, script, trace):
    """Both real shells and the guard. A start with a lost record ends at the guard, before any option is read."""
    demo = tmp_path / "tb4_demo" / "demo"
    runs = demo.parent / "runs"
    demo.mkdir(parents=True)
    runs.mkdir()
    run = field_run(runs, FAILED)
    (runs / "current" if trace == "current_removed" else run / "launch_identity.json").unlink()
    for name in ("demo.sh", "run_guard.py"):
        (demo / name).write_bytes((guard.HERE / name).read_bytes())
    (demo / "demo.sh").chmod(0o700)
    (demo / "demo_env.bash").write_text(f'export TB4_DEMO_PYTHON="{sys.executable}"\n')
    (demo / "improved_profile.bash").write_text("TB4_IMPROVED_RUN=(--test-invalid)\n")
    (demo / "psutil.py").write_text("Error = RuntimeError\ndef pids(): return []\n")
    (tmp_path / "python3").symlink_to(sys.executable)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.defpath}", "TB4_NO_CLEANUP": "1", "TB4_SKIP_PRE": "1",
           "TB4_NO_DASH": "1", "TB4_FIELD_ARM": "profile", "TB4_RVIZ_SOFTWARE": "1"}
    before = listing(runs)
    command = ([guard.HERE.parent / "field.sh", "start-real"] if script == "field.sh"
               else [demo / "demo.sh", "start", "--test-invalid"])
    result = subprocess.run(["bash", *command], env=env, capture_output=True, text=True, timeout=10, check=False)
    assert result.returncode == 2 and "field run guard" in result.stderr
    assert "unknown option" not in result.stderr and listing(runs) == before


@pytest.mark.parametrize("trace", ["current_loop", "pid_without_current", "current_is_a_file"])
def test_traces_that_already_failed_stay_blocked(tmp_path, trace):
    if trace == "current_loop":
        (tmp_path / "current").symlink_to("current")
    elif trace == "pid_without_current":
        (tmp_path / "current.pid").write_text("72")
    else:
        (tmp_path / "current").write_text("")
    # The command reports either error and exits without a launch.
    with pytest.raises((guard.Unverified, OSError)):
        guard.read_state(tmp_path)


def test_only_a_folder_without_traces_is_a_first_run(tmp_path, monkeypatch, capsys):
    # A start that failed before the launch leaves its folder, but neither an identity nor a lease log.
    failed_start = tmp_path / "20261213_101010"
    failed_start.mkdir()
    for name in ("run_args.json", "origin_reset.json", "launch.log"):
        (failed_start / name).write_text("{}")
    (tmp_path / "20261213_101011").touch()
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "backup_safety_lease.log").touch()
    (tmp_path / "dashboard.log").touch()
    launch = Mock()
    monkeypatch.setattr(guard, "launch", launch)
    monkeypatch.setattr(guard.psutil, "pids", list)
    assert guard.read_state(tmp_path) is None
    for action in ("status", "idle", "stop"):
        guard.control(action, tmp_path, [])
    assert capsys.readouterr().out == "stopped\n"
    new = tmp_path / "20261214_231500"
    new.mkdir()
    guard.control("launch", tmp_path, [str(new), "ros2"])
    launch.assert_called_once_with(tmp_path, new.resolve(), ["ros2"])


ARGS = {
    "opposite": '{"backup_safety_lease": false}',
    "number": '{"backup_safety_lease": 1}',
    "text": '{"backup_safety_lease": "true"}',
    "null": '{"backup_safety_lease": null}',
    "duplicate": '{"backup_safety_lease": true, "backup_safety_lease": true}',
    "nonfinite": '{"backup_safety_lease": true, "speed": NaN}',
    "overflow": '{"backup_safety_lease": true, "speed": [1e999]}',
    "list": "[true]",
    "broken": '{"backup_safety_lease": true',
}


@pytest.mark.parametrize("history", ["restored", "unacquired"])
@pytest.mark.parametrize("damage", [*ARGS, "link", "dangling", "hardlink", "fifo", "folder"])
def test_g4b_current_run_args_cannot_contradict_identity(tmp_path, monkeypatch, damage, history):
    run = field_run(tmp_path, HISTORY[history])
    assert guard.read_state(tmp_path) is None
    args = run / "run_args.json"
    agreeing = args.read_text()
    args.unlink()
    if damage in ARGS:
        args.write_text(ARGS[damage])
    elif damage == "dangling":
        args.symlink_to("missing")
    elif damage == "fifo":
        os.mkfifo(args)
    elif damage == "folder":
        args.mkdir()
    else:
        (run / "args").write_text(agreeing)
        if damage == "link":
            args.symlink_to("args")
        else:
            os.link(run / "args", args)
    refused(tmp_path, run, monkeypatch)


@pytest.mark.parametrize("log", ["no_log", "unacquired"])
def test_g4b_disabled_identity_cannot_hide_enabled_args(tmp_path, monkeypatch, log):
    run = field_run(tmp_path, HISTORY[log], enabled=False, args=True)
    refused(tmp_path, run, monkeypatch)


@pytest.mark.parametrize("enabled,args,history", [
    (True, True, "restored"), (True, True, "unacquired"), (False, False, "no_log"), (False, False, "unacquired"),
    (True, None, "restored"), (False, None, "no_log"), (True, "other_keys", "restored"),
])
def test_agreeing_or_absent_run_args_keep_working(tmp_path, enabled, args, history):
    run = field_run(tmp_path, HISTORY[history], enabled=enabled, args=None if args == "other_keys" else args)
    if args == "other_keys":
        (run / "run_args.json").write_text('{"speed": 0.3}')
    assert guard.read_state(tmp_path) is None


@pytest.mark.parametrize("history", ["restored", "unacquired"])
@pytest.mark.parametrize("alias", ["events.jsonl", "spare"])
@pytest.mark.parametrize("name", [LOG, "launch_identity.json", "run_args.json"])
def test_g5a_hardlinked_evidence_is_not_proof(tmp_path, monkeypatch, name, alias, history):
    run = field_run(tmp_path, HISTORY[history])
    if name == "run_args.json":
        # An identity without the flag defers to run_args.json, as older runs do.
        identity = run / "launch_identity.json"
        state = json.loads(identity.read_text())
        del state["backup_safety_lease"]
        identity.write_text(json.dumps(state))
    assert guard.read_state(tmp_path) is None
    os.link(run / name, run / alias)
    refused(tmp_path, run, monkeypatch)
    (run / alias).unlink()
    assert guard.read_state(tmp_path) is None


def autopilot_event():
    """The product's own event writer, compiled from its source. It appends without any lock."""
    package = importlib.util.find_spec("autopilot_package")
    source = Path(package.submodule_search_locations[0], "autopilot.py").read_text()
    autopilot = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Autopilot")
    method = next(n for n in autopilot.body if isinstance(n, ast.FunctionDef) and n.name == "event")
    module = compile(ast.Module([method], []), "autopilot.py", "exec")
    code = next(const for const in module.co_consts if isinstance(const, types.CodeType))
    return types.FunctionType(code, {"json": json})


def cut_publication(run, when, event, monkeypatch):
    """11 bytes, then ENOSPC. The autopilot records `finished` during the fault or during the rollback."""
    run.mkdir()
    app = SimpleNamespace(out=run, events=[], now=lambda: 300.0, get_logger=Mock())
    event(app, "started")
    before = (run / "events.jsonl").read_bytes()
    real_write, real_truncate, real_unlink = os.write, os.ftruncate, os.unlink
    calls = []

    def finish():
        if len(app.events) == 1:
            peer = threading.Thread(target=event, args=(app, "finished"), kwargs={"reason": "timeout"})
            peer.start()
            peer.join()

    def write(fd, data):
        calls.append(len(data))
        if len(calls) == 1:
            return real_write(fd, data[:11])
        if when == "fault":
            finish()
        raise OSError(errno.ENOSPC, "No space left on device")

    def truncate(fd, size):
        finish()
        real_truncate(fd, size)

    def unlink(path, **kwargs):
        if Path(os.fspath(path)).name.startswith("." + WARNING):
            finish()
        real_unlink(path, **kwargs)

    monkeypatch.setattr(lease.os, "write", write)
    monkeypatch.setattr(lease.os, "ftruncate", truncate)
    monkeypatch.setattr(lease.os, "unlink", unlink)
    stop = run_child(run, monkeypatch, b"", 255)
    monkeypatch.undo()
    assert len(app.events) == 2  # The autopilot wrote while the runner was still failing.
    finished = (json.dumps(app.events[-1]) + "\n").encode()
    return stop, len(calls), before, finished


@pytest.mark.parametrize("when", ["fault", "rollback"])
def test_g6a_partial_write_cannot_cut_the_autopilot_finish(tmp_path, monkeypatch, when):
    event = autopilot_event()
    for trial in range(20):
        run = tmp_path / str(trial)
        stop, calls, before, finished = cut_publication(run, when, event, monkeypatch)
        assert calls == 2 and stop["backup_limit_active"] is True
        assert (run / "events.jsonl").read_bytes() == before + finished, trial
        assert not (run / WARNING).exists() and not leftovers(run)
        guard.require_restored(run, STATE)


def test_g6a_runner_never_opens_the_event_file(tmp_path, monkeypatch):
    events = tmp_path / "events.jsonl"
    events.write_bytes(b'{"event":"started","time":1}\n')
    before = events.stat()
    real_open = os.open
    opened = []

    def record(path, flags, *args, **kwargs):
        opened.append((Path(os.fspath(path)).name, flags))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(lease.os, "open", record)
    stop = run_child(tmp_path, monkeypatch, b"", 255)
    assert "events.jsonl" not in [name for name, _ in opened]
    after = events.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
    private = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    pending = [flags for name, flags in opened if name.startswith("." + WARNING)]
    assert len(pending) == 1 and pending[0] & private == private
    assert not pending[0] & (os.O_APPEND | os.O_TRUNC)
    published = (tmp_path / WARNING).lstat()
    assert stat.S_ISREG(published.st_mode) and published.st_nlink == 1 and not leftovers(tmp_path)
    assert json.loads((tmp_path / WARNING).read_text())["unacquired_reason"] == stop["unacquired_reason"]


@pytest.mark.parametrize("stage", ["create", "zero", "fsync", "close", "rename"])
def test_g6a_failed_publication_touches_nothing_else(tmp_path, monkeypatch, capsys, stage):
    events = tmp_path / "events.jsonl"
    base = b'{"event":"started","time":1}\n'
    events.write_bytes(base)
    real_open, real_close = os.open, os.close
    private = []

    def fail(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    def create(path, flags, *args, **kwargs):
        mine = Path(os.fspath(path)).name.startswith("." + WARNING)
        if mine and stage == "create":
            fail()
        fd = real_open(path, flags, *args, **kwargs)
        if mine:
            private.append(fd)
        return fd

    def close(fd):
        real_close(fd)
        if stage == "close" and fd in private:
            private.remove(fd)
            fail()

    monkeypatch.setattr(lease.os, "open", create)
    monkeypatch.setattr(lease.os, "close", close)
    if stage == "zero":
        monkeypatch.setattr(lease.os, "write", Mock(return_value=0))
    elif stage in ("fsync", "rename"):
        monkeypatch.setattr(lease.os, {"fsync": "fsync", "rename": "replace"}[stage], fail)
    stop = run_child(tmp_path, monkeypatch, b"", 255)
    assert "cannot publish " + WARNING in capsys.readouterr().err
    assert events.read_bytes() == base and not (tmp_path / WARNING).exists() and not leftovers(tmp_path)
    assert stop["backup_limit_active"] is True and stop["unacquired_reason"] == "SSH lease exit 255"
    guard.require_restored(tmp_path, STATE)


def accepted_by_the_event_writer(path):
    """The acceptance rule of the autopilot diagnostic that forwards this file to events.jsonl."""
    info = path.lstat()
    data = json.loads(path.read_bytes(), object_pairs_hook=guard._unique_object)
    reason = data.get("unacquired_reason")
    return (stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 16 * 1024
            and isinstance(reason, str) and bool(reason.strip())
            and data.get("backup_limit_active") is True and data.get("acquired") is False
            and data.get("original", False) is None and data.get("robot_safety_override", False) is None)


@pytest.mark.parametrize("error,rc", [
    (ERROR["error"], 1), ("motion_control parameter service not found", 1), ("motion_control not found", 1),
    (None, 255), (None, 1),
])
def test_g6a_published_warning_satisfies_the_event_writer(tmp_path, monkeypatch, error, rc):
    payload = (json.dumps(dict(ERROR, error=error)) + "\n").encode() if error else b""
    stop = run_child(tmp_path, monkeypatch, payload, rc)
    published = tmp_path / WARNING
    assert published.is_file() and not published.is_symlink()
    assert accepted_by_the_event_writer(published)
    record = json.loads(published.read_text())
    assert record.pop("event") == "backup_safety_lease_unacquired" and isinstance(record.pop("time"), float)
    assert record == {key: value for key, value in stop.items() if key not in ("time", "event")}
    assert record["unacquired_reason"] == (error or f"SSH lease exit {rc}")
    assert not (tmp_path / "events.jsonl").exists()


@pytest.mark.parametrize("planted", ["link", "alias_of_events", "stale"])
def test_g6a_planted_warning_path_is_replaced_not_followed(tmp_path, monkeypatch, planted):
    events = tmp_path / "events.jsonl"
    base = b'{"event":"started","time":1}\n'
    events.write_bytes(base)
    target = tmp_path / WARNING
    if planted == "link":
        target.symlink_to("events.jsonl")
    elif planted == "alias_of_events":
        os.link(events, target)
    else:
        target.write_text('{"unacquired_reason": "an earlier attempt"}')
    stop = run_child(tmp_path, monkeypatch, b"", 255)
    assert events.read_bytes() == base and events.lstat().st_nlink == 1
    info = target.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not os.path.samestat(info, events.stat())
    assert json.loads(target.read_text())["unacquired_reason"] == stop["unacquired_reason"] == "SSH lease exit 255"
