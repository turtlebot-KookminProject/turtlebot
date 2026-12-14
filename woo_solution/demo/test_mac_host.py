"""Exercise the real field helper and guard with disposable, offline launch/rviz/player doubles."""
import json
import os
import select
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import mac_host as host
import pytest

HERE = Path(__file__).resolve().parent


def executable(path, text):
    path.write_text(text)
    path.chmod(0o700)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    base = tmp_path / "tb4_demo"
    demo = base / "demo"
    demo.mkdir(parents=True)
    runs = base / "runs"
    runs.mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    for src in ("mac_host.py", "mac_snapshot.py", "run_guard.py", "laptop_sfx.py", "demo.sh"):
        shutil.copy(HERE / src, demo / src)
    shutil.copy(HERE.parent / "field.sh", base)
    (demo / "demo.sh").rename(demo / "original.sh")
    (demo / "improved_profile.bash").write_text("TB4_IMPROVED_RUN=()\n")
    (demo / "demo_env.bash").write_text('export TB4_DEMO_PYTHON="' + sys.executable + '"\n')
    # The stub exits before any real ROS, audio or transport execution is possible.
    executable(tools / "ssh", "#!/bin/bash\nexit 98\n")
    for name in ("pw-play", "aplay"):
        executable(tools / name, '#!/bin/bash\necho played >> "$HOME/sound"\n')
    executable(tools / "docker", """#!/bin/bash
set -eu
[[ $1 == exec ]] || exit 90
shift
while [[ $1 == -e ]]; do export "$2"; shift 2; done
[[ $1 == woo-tb4-runtime ]] || exit 90
shift
echo docker >> "$HOME/docker"
exec "$@"
""")
    executable(demo / "demo.sh", """#!/bin/bash
set -eu
if [[ $1 != start ]]; then exec ./original.sh "$@"; fi
[[ $* != *--no-rviz* && $TB4_NO_DASH == 1 && $TB4_NO_RVIZ == 0 ]] || exit 91
[[ $TB4_MAC_REVIEW == 1 && $TB4_AUTO_STOP_AFTER_DONE_S == 0 && $TB4_DASH_TELEMETRY == 0 ]] || exit 92
echo "$TB4_SLIM_RVIZ $*" > "$HOME/start"
r="$TB4_DEMO_RUNS/20261214_111222"
mkdir "$r"
python3 run_guard.py launch "$TB4_DEMO_RUNS" "$r" ros2 launch "$PWD/demo.launch.py" run_dir:="$r"
for i in {1..100}; do [[ ! -e "$r/ready" ]] || exit 0; sleep .02; done
exit 93
""")
    shutil.copy("/bin/sleep", tools / "rviz2")
    executable(tools / "ros2", "#!" + sys.executable + """
import json, os, signal, subprocess, sys, time
from pathlib import Path
if sys.argv[1]=='launch':
    path=Path(sys.argv[3].split(':=')[1])
    view=subprocess.Popen(['rviz2','25'])
    def shutdown(*_):
        view.terminate()
        view.wait()
        if not os.environ.get('FAIL_LEASE'):
            proof={'event':'lease_runner_stop','acquired':True,'restored_verified':True,
                   'launch_instance':os.environ['TB4_LAUNCH_INSTANCE']}
            (path/'backup_safety_lease.log').write_text(json.dumps(proof)+'\\n')
        sys.exit(0)
    signal.signal(signal.SIGINT,shutdown)
    (path/'ready').write_text(str(view.pid))
    time.sleep(25)
    shutdown()
elif sys.argv[1:3]==['service','call']:
    event='started' if sys.argv[3]=='/mission/start' else 'finished'
    path=Path(os.environ['TB4_DEMO_RUNS'])/'current'
    with (path/'events.jsonl').open('a') as f:
        print(json.dumps({'event':event,'reason':'aborted','time':time.time()}),file=f)
    print('Trigger_Response(success=True, message=...)')
else:
    sys.exit(94)
""")
    for k, v in {"HOME": str(tmp_path), "PATH": str(tools) + ":" + os.environ["PATH"],
                 "TB4_RVIZ_SOFTWARE": "1", "TB4_FIELD_ARM": "profile", "TB4_SKIP_PRE": "1",
                 "TB4_NO_CLEANUP": "1", "TB4_AUTO_STOP_AFTER_DONE_S": "5", "TB4_NO_RVIZ": "1",
                 "TB4_NO_DASH": "0", "TB4_BACKUP_OVERRIDE": "1"}.items():
        monkeypatch.setenv(k, v)
    return runs


@pytest.mark.parametrize(("mode", "action", "slim", "sfx", "failure"), [
    ("native", "start", "0", "0", False), ("docker", "start-real", "1", "1", False),
    ("docker", "start-real", "1", "1", True)])
def test_full_stop_and_review_hold(rig, monkeypatch, mode, action, slim, sfx, failure):
    home = rig.parent.parent
    owner = rig / ".mac-sfx.json"
    run = rig / "current"
    if failure:
        monkeypatch.setenv("FAIL_LEASE", "1")

    def call(verb):
        return subprocess.run([sys.executable, "-B", rig.parent / "demo/mac_host.py", verb, mode,
                               slim, sfx if verb in host.START else "0"], capture_output=True, timeout=13, check=False)

    fds = []
    try:
        assert call(action).returncode == 0
        args = (home / "start").read_text()
        assert args.startswith(slim + " ") and ("--dev-glass-guard" in args) == (action == "start")
        assert (home / "docker").exists() == (mode == "docker")
        fds = [os.pidfd_open(int((run / "ready").read_text())), os.pidfd_open(int((rig / "current.pid").read_text()))]
        assert owner.exists() == (sfx == "1")
        if sfx == "1":
            fds.append(os.pidfd_open(json.loads(owner.read_text())["host"]["pid"]))
            assert call(action).returncode != 0
        assert call("go").returncode == 0
        aborted = call("abort")
        assert aborted.returncode == 0
        proof = json.loads(aborted.stdout)
        assert not proof["verified"] and proof["map_source"] is None
        assert {"map.pgm", "map.yaml", "mission.json", "markers.csv", "markers.json"} == set(proof["missing"])
        stack, status = call("status").stdout.splitlines()
        assert stack == b"running" and json.loads(status) == proof
        assert not select.select(fds, [], [], .4)[0]
        assert (home / "sound").exists() == (sfx == "1")
        assert (call("stop").returncode != 0) == failure
        assert all(select.select([fd], [], [], .5)[0] for fd in fds)
        assert not owner.exists()
        assert (rig / "current.pid").exists() == failure
        assert json.loads((run / "launch_identity.json").read_text()).get("closed", False) != failure
        if not failure:
            assert call("stop").returncode == 0
            stack, status = call("status").stdout.splitlines()
            assert stack == b"stopped" and json.loads(status) == proof
    finally:
        if (rig / "current.pid").exists() or owner.exists():
            call("stop")
        for fd in fds:
            os.close(fd)


def test_host_ownership_conflict_never_signals(rig, monkeypatch):
    monkeypatch.setattr(host, "RUNS", rig)
    monkeypatch.setattr(host, "OWNER", rig / ".mac-sfx.json")
    run = rig / "20261214_111222"
    run.mkdir()
    state = {"uid": os.getuid(), "run": str(run), "token": "a" * 32}
    (run / "launch_identity.json").write_text(json.dumps(state))
    signal = Mock()
    monkeypatch.setattr(host.signal, "pidfd_send_signal", signal)
    foreign = {"host": host.identity(os.getpid()), "launch": state["token"], "run": str(run)}
    host.OWNER.write_text(json.dumps(foreign))
    with pytest.raises(ValueError, match="unverified"):
        host.stop_sound()
    assert host.OWNER.exists()
    foreign["host"]["start"] -= 1
    host.OWNER.write_text(json.dumps(foreign))
    host.stop_sound()
    assert not host.OWNER.exists()
    signal.assert_not_called()


def test_concurrent_commands(rig, monkeypatch):
    monkeypatch.setattr(host, "RUNS", rig)
    field = Mock(return_value=0)
    monkeypatch.setattr(host, "field", field)
    with host.locked(".mac-control.lock"):
        for action in ("go", "start", "start-real", "release", "undock"):
            with pytest.raises(BlockingIOError):
                host.dispatch(action, "docker", "0", "0")
        field.assert_not_called()
        assert host.dispatch("estop", "docker", "0", "0") == 0
        field.assert_called_once_with("estop", "docker", "0")


def test_absent_rviz_and_rejected_trigger(monkeypatch):
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, b"Trigger_Response(success=False)"))
    monkeypatch.setattr(host.subprocess, "run", runner)
    monkeypatch.setattr(host, "rviz_running", lambda: False)
    assert host.ros_side("go") == 3
    runner.assert_not_called()
    assert host.ros_side("start") == 3
    assert host.ros_side("abort") != 0
    monkeypatch.setattr(host, "rviz_running", lambda: True)
    assert host.ros_side("go") != 0


def test_host_audio_cleanup_even_without_docker(rig, monkeypatch):
    monkeypatch.setattr(host, "RUNS", rig)
    monkeypatch.setattr(host, "OWNER", rig / ".mac-sfx.json")
    run = rig / "20261214_111222"
    run.mkdir()
    (rig / "current").symlink_to(run)
    state = {"uid": os.getuid(), "run": str(run), "token": "e" * 32}
    (run / "launch_identity.json").write_text(json.dumps(state))
    host.start_sound(run, state)
    fd = os.pidfd_open(json.loads(host.OWNER.read_text())["host"]["pid"])
    try:
        monkeypatch.setattr(host, "field", Mock(side_effect=FileNotFoundError))
        with pytest.raises(FileNotFoundError):
            host.dispatch("stop", "docker", "0", "0")
        assert select.select([fd], [], [], 1)[0]
        assert not host.OWNER.exists()
    finally:
        os.close(fd)
        host.stop_sound()


@pytest.mark.parametrize("fault", ["identity", "link", "both", "stop-after-loss"])
def test_registered_child_exits_without_host_signal_after_loss(rig, monkeypatch, fault):
    monkeypatch.setattr(host, "RUNS", rig)
    monkeypatch.setattr(host, "OWNER", rig / ".mac-sfx.json")
    run = rig / "20261214_111222"
    run.mkdir()
    link = rig / "current"
    link.symlink_to(run)
    state = {"uid": os.getuid(), "run": str(run), "token": "e" * 32}
    identity = run / "launch_identity.json"
    identity.write_text(json.dumps(state))
    host.start_sound(run, state)
    pid = json.loads(host.OWNER.read_text())["host"]["pid"]
    fd = os.pidfd_open(pid)
    try:
        with monkeypatch.context() as patch:
            send = Mock()
            patch.setattr(host.signal, "pidfd_send_signal", send)
            if fault != "link":
                identity.unlink()
            if fault in ("link", "both"):
                link.unlink()
            assert not select.select([fd], [], [], .25)[0]
            if fault == "stop-after-loss":
                host.stop_sound()
            assert select.select([fd], [], [], 4)[0]
            host.stop_sound()
            assert not host.OWNER.exists()
            send.assert_not_called()
    finally:
        os.close(fd)
        if host.OWNER.exists():
            identity.write_text(json.dumps(state))
            host.stop_sound()
        os.waitpid(pid, 0)


def test_host_does_not_accept_redirected_launch_identity(rig, monkeypatch):
    monkeypatch.setattr(host, "RUNS", rig)
    run = rig / "20261214_111222"
    run.mkdir()
    state = {"uid": os.getuid(), "run": str(run), "token": "e" * 32}
    other = rig / "elsewhere"
    other.write_text(json.dumps(state))
    (run / "launch_identity.json").symlink_to(other)
    with pytest.raises(OSError):
        host.launch_info(run)
