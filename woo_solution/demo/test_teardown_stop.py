"""Guarded field stop tests. Every process and signal target is a test double."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import run_guard as guard


@pytest.fixture
def field(tmp_path, monkeypatch):
    run = tmp_path / "20261212_165006"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    (tmp_path / "current.pid").write_text("72")
    state = {"pid": 72, "start": 104, "namespace": ["test-boot", "pid:[17]"], "uid": 1000,
             "token": "a" * 32, "run": str(run)}
    (run / "launch_identity.json").write_text(json.dumps(state))
    monkeypatch.setattr(guard, "namespace", lambda: ["test-boot", "pid:[17]"])
    monkeypatch.setattr(guard.os, "getuid", lambda: 1000)
    return tmp_path, state


def process(pid, state, *, token=None, cmd=None, start=105):
    proc = Mock(pid=pid)
    proc.cmdline.return_value = cmd or ["python", "wired_motion_trace.py"]
    proc.exe.return_value = "/usr/bin/python3"
    proc.status.return_value = "running"
    proc.uids.return_value = SimpleNamespace(effective=1000)
    proc.environ.return_value = {guard.TOKEN: token or state["token"]}
    proc.ticks = start
    return proc


def table(monkeypatch, processes, sessions):
    monkeypatch.setattr(guard.psutil, "pids", lambda: list(processes))
    monkeypatch.setattr(guard.psutil, "Process", processes.__getitem__)
    monkeypatch.setattr(guard.os, "getsid", sessions.__getitem__)
    monkeypatch.setattr(guard.os, "getpgid", sessions.__getitem__)
    monkeypatch.setattr(guard, "pid_namespace", lambda p: "pid:[17]")
    monkeypatch.setattr(guard, "start_time", lambda proc: proc.ticks)


@pytest.mark.parametrize("change", ["namespace", "metadata_missing", "pid_file", "run_id", "run_path"])
def test_conflict_keeps_pid_without_signal(field, monkeypatch, change):
    root, state = field
    identity = Path(state["run"]) / "launch_identity.json"
    args = []
    if change == "namespace":
        monkeypatch.setattr(guard, "namespace", lambda: ["test-boot", "pid:[26]"])
    if change == "metadata_missing":
        identity.unlink()
    if change == "pid_file":
        (root / "current.pid").write_text("92")
    if change == "run_path":
        identity.write_text(json.dumps({**state, "run": str(root / "20261212_111111")}))
    if change == "run_id":
        args = ["20261212_111111"]
    send = Mock()
    monkeypatch.setattr(guard, "send", send)
    with pytest.raises((guard.Unverified, FileNotFoundError)):
        guard.control("stop", root, args)
    send.assert_not_called()
    assert (root / "current.pid").exists()


@pytest.mark.parametrize("kind", ["dashboard", "console", "sshd", "token", "owner", "cmdline",
                                  "reused", "foreign_leader", "wrong_namespace"])
def test_ambiguous_session_blocks_all_signals(field, monkeypatch, kind):
    root, state = field
    argv = ["python", "/opt/ros/bin/ros2", "launch", str(guard.HERE / "demo.launch.py"),
            "run_dir:=" + state["run"]]
    leader = process(72, state, cmd=argv, start=104)
    child = process(73, state)
    sessions = {72: 72, 73: 72}
    if kind in {"dashboard", "console", "sshd"}:
        child.cmdline.return_value = ["sshd" if kind == "sshd" else f"/demo/demo_{kind}.py"]
    if kind == "token":
        child.environ.return_value = {guard.TOKEN: "b" * 32}
    if kind == "owner":
        child.uids.return_value = SimpleNamespace(effective=1001)
    if kind == "cmdline":
        leader.cmdline.return_value = ["/bin/bash"]
    if kind == "reused":
        leader.ticks += 1
    if kind == "foreign_leader":
        sessions[72] = 91
    table(monkeypatch, {72: leader, 73: child}, sessions)
    if kind == "wrong_namespace":
        monkeypatch.setattr(guard, "pid_namespace", lambda p: "pid:[99]")
    send = Mock()
    monkeypatch.setattr(guard, "send", send)
    with pytest.raises(guard.Unverified):
        guard.control("stop", root, [])
    send.assert_not_called()
    assert (root / "current.pid").exists()


def test_missing_leader_drains_only_verified_members(field, monkeypatch):
    root, state = field
    proc = process(73, state)
    others = {90: process(90, state, token="b" * 32), 91: process(91, state, cmd=["demo_console.py"])}
    processes = {**others, 73: proc}
    table(monkeypatch, processes, {73: 72, 90: 90, 91: 91})
    sent = []

    def send(member, identity, sig):
        pid = member[0].pid
        sent.append((pid, sig))
        del processes[pid]

    monkeypatch.setattr(guard, "send", send)
    monkeypatch.setattr(guard.time, "sleep", lambda _: None)
    guard.control("stop", root, [Path(state["run"]).name])
    assert sent == [(73, guard.signal.SIGINT)]
    assert processes == others
    assert not (root / "current.pid").exists()
    guard.control("stop", root, [])


def test_pidfd_opened_before_identity_recheck(field, monkeypatch):
    _, state = field
    proc = process(73, state)
    table(monkeypatch, {73: proc}, {73: 72})
    closed = Mock()
    sender = Mock()

    def open_pidfd(pid):
        assert pid == 73
        proc.ticks += 1
        return 456

    monkeypatch.setattr(guard.os, "pidfd_open", open_pidfd)
    monkeypatch.setattr(guard.os, "close", closed)
    monkeypatch.setattr(guard.signal, "pidfd_send_signal", sender)
    with pytest.raises(guard.Unverified):
        guard.send((proc, 105), state, guard.signal.SIGINT)
    sender.assert_not_called()
    closed.assert_called_once_with(456)


def test_shell_stop_keeps_dashboard_and_console():
    field = (guard.HERE.parent / "field.sh").read_text()
    demo = (guard.HERE / "demo.sh").read_text()
    assert 'stop)   TB4_STOP_OWN_DASH=1 ./demo.sh stop "${@:2}" ;;' in field
    assert "pkill" not in field and "kill -INT" not in demo


def test_manual_stop_lets_launch_finalize_first(field, monkeypatch):
    root, state = field
    argv = ["ros2", "launch", str(guard.HERE / "demo.launch.py"), "run_dir:=" + state["run"]]
    leader = process(72, state, cmd=argv, start=104)
    child = process(73, state)
    processes = {72: leader, 73: child}
    table(monkeypatch, processes, {72: 72, 73: 72})
    sent = []

    def shutdown(member, identity, sig):
        sent.append((member[0].pid, sig))
        processes.clear()

    monkeypatch.setattr(guard, "send", shutdown)
    monkeypatch.setattr(guard.time, "sleep", lambda _: None)
    guard.control("stop", root, [])
    assert sent == [(72, guard.signal.SIGINT)]
    assert not (root / "current.pid").exists()


def test_unresponsive_member_keeps_record_after_term(field, monkeypatch):
    root, state = field
    child = process(73, state)
    table(monkeypatch, {73: child}, {73: 72})
    times = iter(range(0, 1000, 100))
    monkeypatch.setattr(guard.time, "monotonic", times.__next__)
    sender = Mock()
    monkeypatch.setattr(guard, "send", sender)
    with pytest.raises(guard.Unverified, match="still active"):
        guard.control("stop", root, [])
    assert [call.args[2] for call in sender.call_args_list] == [guard.signal.SIGINT, guard.signal.SIGTERM]
    assert (root / "current.pid").is_file()


def test_launch_commits_identity_before_releasing_child(tmp_path, monkeypatch):
    run = tmp_path / "20261213_121314"
    run.mkdir()
    argv = ["ros2", "launch", str(guard.HERE / "demo.launch.py"), "run_dir:=" + str(run)]
    spawn = Mock(return_value=SimpleNamespace(pid=51))
    monkeypatch.setattr(guard.subprocess, "Popen", spawn)
    monkeypatch.setattr(guard.psutil, "Process", lambda pid: pid)
    monkeypatch.setattr(guard, "start_time", lambda proc: 99)

    def release(fd, byte):
        state = guard.read_state(tmp_path)
        assert state["pid"] == 51 and state["start"] == 99
        assert state["token"] == spawn.call_args.kwargs["env"][guard.TOKEN]
        assert (tmp_path / "current").resolve() == run
        assert byte == b"1"
        return 1

    monkeypatch.setattr(guard.os, "write", release)
    guard.control("launch", tmp_path, [str(run), *argv])
    assert spawn.call_args.kwargs["start_new_session"]
    assert spawn.call_args.args[0][-4:] == argv


@pytest.mark.parametrize(("field_stop", "own", "keep", "closed"), [
    ("1", True, "0", True), ("1", False, "0", False),
    ("1", True, "1", False), ("0", True, "0", False),
])
def test_only_creator_field_stop_closes_dashboard(field, monkeypatch, field_stop, own, keep, closed):
    root, state = field
    own_identity = {"pid": 97, "token": "c" * 32}
    if own:
        state["dashboard"] = own_identity
        (Path(state["run"]) / "launch_identity.json").write_text(json.dumps(state))
    monkeypatch.setenv("TB4_STOP_OWN_DASH", field_stop)
    monkeypatch.setenv("TB4_KEEP_DASH", keep)
    monkeypatch.setattr(guard, "stop", Mock())
    check = Mock()
    monkeypatch.setattr(guard, "check_dashboard", check)
    guard.control("stop", root, [])
    assert check.called == closed
    if closed:
        check.assert_called_once_with(own_identity, True)


def test_detached_lease_ssh_is_observed_without_signalling(field, monkeypatch):
    _, state = field
    ssh = process(77, state, cmd=["ssh", "lease"])
    ssh.name.return_value = "ssh"
    ssh.exe.return_value = "/usr/bin/ssh"
    table(monkeypatch, {77: ssh}, {77: 77})
    monkeypatch.setattr(guard.os, "pidfd_open", lambda _: 16)
    monkeypatch.setattr(guard.os, "close", Mock())
    sender = Mock()
    monkeypatch.setattr(guard.signal, "pidfd_send_signal", sender)
    found = guard.members(state)
    assert len(found) == 1
    guard.send(found[0], state, guard.signal.SIGTERM)
    sender.assert_not_called()


@pytest.mark.parametrize(("token_ok", "sid", "keep", "closed"), [
    (True, 72, "0", True), (False, 72, "0", False),
    (True, 73, "0", False), (True, 72, "1", False),
])
def test_auto_stop_only_signals_same_launch_dashboard(field, monkeypatch, token_ok, sid, keep, closed):
    _, state = field
    state["dashboard"] = {"pid": 90}
    run = Path(state["run"])
    (run / "launch_identity.json").write_text(json.dumps(state))
    monkeypatch.setenv(guard.TOKEN, state["token"] if token_ok else "c" * 32)
    monkeypatch.setenv("TB4_KEEP_DASH", keep)
    monkeypatch.setattr(guard.os, "getsid", lambda _: sid)
    check = Mock()
    monkeypatch.setattr(guard, "check_dashboard", check)
    guard.close_auto_dashboard(run)
    assert check.called == closed
    if closed:
        check.assert_called_once_with(state["dashboard"], True, wait=False)


def test_other_run_in_same_group_rejected(field, monkeypatch):
    root, state = field
    child = process(73, state, cmd=["python", "node.py", "run_dir:=/runs/20261212_111111"])
    table(monkeypatch, {73: child}, {73: 72})
    send = Mock()
    monkeypatch.setattr(guard, "send", send)
    with pytest.raises(guard.Unverified, match="different run"):
        guard.control("stop", root, [])
    send.assert_not_called()
    assert (root / "current.pid").exists()
