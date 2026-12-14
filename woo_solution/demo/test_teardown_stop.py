"""Guarded field stop tests. Every process and signal target is a test double."""
import json
import os
import subprocess
import sys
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
    (run / "run_args.json").write_text(json.dumps({"backup_safety_lease": False}))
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


@pytest.mark.parametrize("matches", [False, True])
def test_dashboard_checks_target_namespace_with_pidfd_open(field, monkeypatch, matches):
    _, state = field
    proc = process(72, state, cmd=["python3", str(guard.HERE / "demo_dashboard.py")], start=104)
    table(monkeypatch, {72: proc}, {})
    opened, closed, sender = Mock(return_value=456), Mock(), Mock()

    def target_namespace(pid):
        assert pid == 72
        opened.assert_called_once_with(pid)
        closed.assert_not_called()
        return "pid:[17]" if matches else "pid:[26]"

    monkeypatch.setattr(guard.os, "pidfd_open", opened)
    monkeypatch.setattr(guard.os, "close", closed)
    monkeypatch.setattr(guard, "pid_namespace", target_namespace)
    monkeypatch.setattr(guard.signal, "pidfd_send_signal", sender)
    if matches:
        guard.check_dashboard(state, True, wait=False)
        sender.assert_called_once_with(456, guard.signal.SIGTERM)
    else:
        with pytest.raises(guard.Unverified, match="PID namespace"):
            guard.check_dashboard(state, True, wait=False)
        sender.assert_not_called()
    closed.assert_called_once_with(456)


VERIFIED = {"event": "lease_runner_stop", "acquired": True, "restored_verified": True}


@pytest.mark.parametrize("action", ["stop", "idle", "launch", "status"])
@pytest.mark.parametrize("last", [None, {**VERIFIED, "restored_verified": False}])
def test_dead_stack_does_not_clear_unverified_lease(field, monkeypatch, action, last):
    root, state = field
    run = Path(state["run"])
    (run / "run_args.json").write_text(json.dumps({"backup_safety_lease": True}))
    if last:
        (run / "backup_safety_lease.log").write_text(json.dumps(last) + "\n")
    table(monkeypatch, {}, {})
    monkeypatch.setattr(guard.time, "sleep", Mock())
    with pytest.raises(guard.Unverified, match="lease restoration unverified"):
        guard.control(action, root, [])
    assert (root / "current.pid").read_text() == "72"
    assert guard.read_state(root) == state


@pytest.mark.parametrize("bad", ["", "{", "null", '{"event":"lease_runner_start"}',
                                 json.dumps({**VERIFIED, "acquired": False}),
                                 json.dumps({**VERIFIED, "restored_verified": "true"}),
                                 json.dumps({**VERIFIED, "launch_instance": "b" * 32})])
def test_only_final_confirmation_from_this_launch_counts(field, monkeypatch, bad):
    root, state = field
    run = Path(state["run"])
    state["backup_safety_lease"] = True
    (run / "launch_identity.json").write_text(json.dumps(state))
    (run / "run_args.json").unlink()
    log = run / "backup_safety_lease.log"
    ok = json.dumps({**VERIFIED, "launch_instance": state["token"]}) + "\n"
    log.write_text(ok + bad + "\n")
    table(monkeypatch, {}, {})
    with pytest.raises(guard.Unverified, match="lease restoration unverified"):
        guard.control("idle", root, [])
    assert (root / "current.pid").exists()
    log.write_text(ok)
    guard.control("idle", root, [])
    assert not (root / "current.pid").exists()
    assert guard.read_state(root) is None


def test_legacy_closed_flag_cannot_mask_failed_lease(field):
    root, state = field
    run = Path(state["run"])
    (run / "run_args.json").write_text(json.dumps({"backup_safety_lease": True}))
    (run / "launch_identity.json").write_text(json.dumps({**state, "closed": True}))
    (root / "current.pid").unlink()
    with pytest.raises(guard.Unverified, match="lease restoration unverified"):
        guard.control("idle", root, [])
    (run / "backup_safety_lease.log").write_text(json.dumps(VERIFIED) + "\n")
    assert guard.read_state(root) is None


@pytest.mark.parametrize("cmd", ["stop", "start", "status"])
def test_shell_reports_unverified_lease_before_next_action(tmp_path, cmd):
    # Isolate the shell from ROS and from every real process.
    run = tmp_path / "20261212_165006"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    (tmp_path / "current.pid").write_text("72")
    state = {"pid": 72, "uid": os.getuid(), "namespace": guard.namespace(), "token": "a" * 32,
             "run": str(run), "backup_safety_lease": True}
    (run / "launch_identity.json").write_text(json.dumps(state))
    for filename in ("demo.sh", "run_guard.py"):
        (tmp_path / filename).write_bytes((guard.HERE / filename).read_bytes())
    (tmp_path / "demo_env.bash").touch()
    (tmp_path / "psutil.py").write_text("Error = RuntimeError\ndef pids(): return []\n")
    result = subprocess.run(["bash", str(tmp_path / "demo.sh"), cmd, *(["--invalid"] if cmd == "start" else [])],
                            env={"PATH": os.defpath, "TB4_DEMO_RUNS": str(tmp_path), "TB4_DEMO_PYTHON": sys.executable},
                            capture_output=True, text=True, timeout=5, check=False)
    assert result.returncode == 2 and "lease restoration unverified" in result.stderr
    assert (tmp_path / "current.pid").exists()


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
    monkeypatch.setenv("TB4_WIRED", "1")
    monkeypatch.delenv("TB4_BACKUP_OVERRIDE", raising=False)

    def release(fd, byte):
        state = guard.read_state(tmp_path)
        assert state["pid"] == 51 and state["start"] == 99
        assert state["token"] == spawn.call_args.kwargs["env"][guard.TOKEN]
        assert state["backup_safety_lease"] is True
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


@pytest.mark.parametrize("action", ["start", "start-real"])
@pytest.mark.parametrize("case", ["unverified", "residue", "new", "fallback", "shared", "wrong_token",
                                  "late_residue", "pid_lookup", "identity_write"])
def test_field_start_dashboard_ownership(tmp_path, action, case):
    # Run both real shells and the guard. Only this temporary HOME has a dashboard.
    demo = tmp_path / "tb4_demo" / "demo"
    runs = demo.parent / "runs"
    demo.mkdir(parents=True)
    runs.mkdir()
    for name in ("demo.sh", "run_guard.py"):
        (demo / name).write_bytes((guard.HERE / name).read_bytes())
    (demo / "demo.sh").chmod(0o700)
    (demo / "demo_env.bash").write_text(f'export TB4_DEMO_PYTHON="{sys.executable}"\n')
    (demo / "improved_profile.bash").write_text("TB4_IMPROVED_RUN=(--test-invalid)\n")
    (demo / "demo_dashboard.py").write_text("""
import os, time
from pathlib import Path
Path.home().joinpath("started").write_text(str(os.getpid()))
time.sleep(15)
""")
    if case == "unverified":
        run = runs / "20261212_165006"
        run.mkdir()
        (runs / "current").symlink_to(run)
        identity = json.dumps({"backup_safety_lease": True, "closed": True})
        (run / "launch_identity.json").write_text(identity)
        (run / "backup_safety_lease.log").write_text(json.dumps({**VERIFIED, "restored_verified": False}))
    if case == "residue":
        (runs / "current.pid").write_text("72")  # unidentifiable residue, never signal this PID
    if case == "identity_write":
        (runs / ".dashboard_identity.json.tmp").mkdir()

    def stub(name, body):
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o700)

    (tmp_path / "python3").symlink_to(sys.executable)
    stub("systemctl", """
case "$2" in
  is-active) [[ $CASE == shared ]] ;;
  show)
    if [[ $CASE == pid_lookup && ! -f $HOME/retry ]]; then touch "$HOME/retry"; exit 7; fi
    cat "$HOME/started" ;;
  *) touch "$HOME/unscoped"; exit 1 ;;
esac
""")
    stub("systemd-run", """
touch "$HOME/create"
[[ $CASE == fallback || $CASE == identity_write ]] && exit 1
for arg; do
  if [[ $arg == --setenv=* ]]; then export "${arg#--setenv=}"; fi
done
if [[ $CASE == wrong_token ]]; then export TB4_LAUNCH_INSTANCE=foreign; fi
if [[ $CASE == late_residue ]]; then echo 72 > "$HOME/tb4_demo/runs/current.pid"; fi
if [[ $CASE == pid_lookup ]]; then
  bash -c 'sleep .3; exec python3 "$HOME/tb4_demo/demo/demo_dashboard.py"' </dev/null >/dev/null 2>&1 &
  echo $! > "$HOME/started"
  exit 0
fi
python3 "$HOME/tb4_demo/demo/demo_dashboard.py" </dev/null >/dev/null 2>&1 &
for _ in {1..100}; do [[ -s $HOME/started ]] && exit 0; sleep .02; done
exit 1
""")
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.defpath}", "CASE": case,
           "TB4_NO_CLEANUP": "1", "TB4_SKIP_PRE": "1", "TB4_FIELD_ARM": "profile", "TB4_RVIZ_SOFTWARE": "1"}
    result = subprocess.run(["bash", str(guard.HERE.parent / "field.sh"), action],
                            env=env, capture_output=True, text=True, timeout=10, check=False)
    expected = {"pid_lookup": 7, "identity_write": 1}.get(case, 2)
    assert result.returncode == expected and not (tmp_path / "unscoped").exists(), result.stderr
    created = case not in {"unverified", "residue", "shared"}
    assert (tmp_path / "create").exists() == created
    if case == "unverified":
        assert "lease restoration unverified" in result.stderr
        assert (run / "launch_identity.json").read_text() == identity
    elif case in {"residue", "late_residue"}:
        assert (runs / "current.pid").read_text().strip() == "72"
        assert "field run guard" in result.stderr
    elif expected == 2:
        assert "unknown option --test-invalid" in result.stderr
    if created:
        pid = int((tmp_path / "started").read_text())
        try:
            proc = guard.psutil.Process(pid)
            live = proc.status() != guard.psutil.STATUS_ZOMBIE
            if live and proc.cmdline()[1:] == [str(demo / "demo_dashboard.py")]:
                proc.terminate()
        except guard.psutil.NoSuchProcess:
            live = False
        assert live == (case == "wrong_token")
        assert not (runs / "dashboard_identity.json").exists()
