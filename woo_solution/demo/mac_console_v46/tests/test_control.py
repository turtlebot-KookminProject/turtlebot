"""Offline host dispatch and Linux ownership tests, with no SSH, Docker, ROS or audio."""
import contextlib
import importlib
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from control import ACTIONS, PROFILES, command

REF = Path(os.environ["REF"])
RUN = "20261215_122422"


@pytest.fixture
def host(tmp_path, monkeypatch):
    root = tmp_path / "tb4_demo"
    demo = root / "demo"
    demo.mkdir(parents=True)
    for name in ("run_guard.py", "mac_host.py", "mac_snapshot.py", "demo.sh"):
        shutil.copy(REF / name, demo / name)
    shutil.copy(REF / "field.sh", root / "field.sh")
    (demo / "demo.sh").chmod(0o700)
    (demo / "demo_env.bash").write_text('export TB4_DEMO_PYTHON="$TEST_PYTHON"\n')
    (demo / "laptop_sfx.py").write_text(
        "import os,signal,sys\n"
        "if os.read(int(sys.argv[6]), 1) != b'1': sys.exit(1)\n"
        "os.write(int(sys.argv[4]), b'1')\n"
        "signal.pause()\n"
    )
    for name in list(os.environ):
        if name.startswith(("TB4_", "FIELD_", "BASH_ENV")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.syspath_prepend(str(demo))
    for module in ("mac_host", "mac_snapshot", "run_guard"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    module = importlib.import_module("mac_host")
    assert module.HERE == demo
    active = []
    original = subprocess.Popen

    def track(*args, **kwargs):
        child = original(*args, **kwargs)
        active.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", track)
    module.children = active
    yield module
    for p in active:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=5)
    for name in ("mac_host", "mac_snapshot", "run_guard"):
        sys.modules.pop(name, None)


def test_fixed_actions_only():
    assert ACTIONS == ("undock", "start-real", "go", "abort", "stop", "estop", "release")
    assert set(PROFILES) == {"p0", "full", "c"}
    for action in set(ACTIONS) - {"start-real"}:
        argv = shlex.split(command(action, "p0", 123, 1, 2))
        assert argv[:3] == ["python3", "-IB", "-c"]
        assert argv[4:] == [action, "v46_all", "0", "123", "1", "2"]
    for action in ("start", "cam", "rearm", "go;true", "stop\n", "../stop"):
        with pytest.raises(ValueError):
            command(action, "p0", 123, 0, 0)
    with pytest.raises(ValueError):
        command("start-real", "p0;true", 123, 0, 0)


def prepare(monkeypatch, profile, action="start-real"):
    argv = shlex.split(command(action, profile, 123, int(action == "stop"), int(action == "estop")))
    assert argv[:3] == ["python3", "-IB", "-c"]
    monkeypatch.setattr(sys, "argv", ["-c", *argv[4:]])
    with pytest.raises(SystemExit) as exc:
        exec(compile(argv[3], "<mock-gram>", "exec"), {"__name__": "__main__"})  # noqa: S102 - fixed local wrapper with mock Docker only
    return exc.value.code


def make_run(host):
    run = host.RUNS / RUN
    run.mkdir(parents=True)
    (host.RUNS / "current").symlink_to(run)
    (host.RUNS / "current.pid").write_text("1234")
    state = {"uid": os.getuid(), "pid": 1234, "run": str(run), "token": secrets.token_hex(16)}
    (run / "launch_identity.json").write_text(json.dumps(state))


@pytest.mark.parametrize("profile,arm,group", [
    ("p0", "v46_all", "0"), ("full", "v46_all", "1"), ("c", "v45_all", "0"),
])
def test_real_dispatch_and_watch_registration(host, monkeypatch, profile, arm, group):
    make_run(host)
    calls, sounds, locks = [], [], []
    real_dispatch, real_lock = host.dispatch, host.locked
    real_start, real_stop = host.start_sound, host.stop_sound

    def dispatch(*args):
        calls.append(args)
        return real_dispatch(*args)

    @contextlib.contextmanager
    def lock(name, **kwargs):
        with real_lock(name, **kwargs):
            locks.append(name)
            try:
                yield
            finally:
                locks.pop()

    def start(*args):
        assert locks == [".mac-control.lock", ".launch.lock"]
        sounds.append("start")
        return real_start(*args)

    def stop():
        assert locks and locks[0] == ".mac-control.lock"
        sounds.append("stop")
        return real_stop()

    def docker(argv, **kwargs):
        assert locks == [".mac-control.lock"]
        assert argv[:2] == ["docker", "exec"]
        action = calls[-1][0]
        assert argv[-6:] == ["woo-tb4-runtime", "python3", "-B", str(host.HERE / "mac_host.py"),
                             "--field", action]
        opts = argv[2:-6]
        assert len(opts) % 2 == 0 and set(opts[::2]) == {"-e"}
        settings = dict(setting.split("=", 1) for setting in opts[1::2])
        assert len(opts) == 2 * len(settings)
        expected = {"TB4_NO_DASH": "1", "TB4_NO_RVIZ": "0", "TB4_SLIM_RVIZ": "1",
                        "TB4_DASH_TELEMETRY": "0", "TB4_AUTO_STOP_AFTER_DONE_S": "0",
                        "TB4_MAC_REVIEW": "1", "TB4_DEMO_RUNS": str(host.RUNS)}
        if action == "start-real":
            expected.update(TB4_NO_DASH="0", TB4_FIELD_ARM=arm, TB4_V46_P1_ENABLED=group,
                            TB4_LAPTOP_SFX="1", TB4_REARM_ENABLED="0", TB4_RGB_RES="720",
                            TB4_NO_CLEANUP="1")
        assert settings == expected
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(host, "dispatch", dispatch)
    monkeypatch.setattr(host, "locked", lock)
    monkeypatch.setattr(host, "start_sound", start)
    monkeypatch.setattr(host, "stop_sound", stop)
    monkeypatch.setattr(subprocess, "run", docker)
    assert prepare(monkeypatch, profile) == 0
    assert subprocess.run is docker
    assert calls == [("start-real", "docker", "1", "1")]
    assert host.OWNER.is_file() and not locks
    assert len(host.children) == 1 and host.children[0].poll() is None
    assert prepare(monkeypatch, profile, "stop") == 0
    assert calls[-1] == ("stop", "docker", "1", "1")
    assert sounds == ["stop", "start", "stop"]
    assert not host.OWNER.exists() and not locks
    assert host.children[0].wait(timeout=2) is not None


def test_estop_bypasses_both_locks(host, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected lock")

    def docker(argv, **kwargs):
        assert argv[-2:] == ["--field", "estop"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(host, "locked", forbidden)
    monkeypatch.setattr(subprocess, "run", docker)
    assert prepare(monkeypatch, "full", "estop") == 0


@pytest.mark.parametrize("failure", ("docker", "sound", "duplicate"))
def test_prepare_failures_are_not_replayed(host, monkeypatch, failure):
    make_run(host)
    calls = []

    def docker(*args, **kwargs):
        calls.append("docker")
        return SimpleNamespace(returncode=int(failure == "docker"))

    def fail_sound(*args):
        calls.append("sound")
        raise OSError

    if failure == "duplicate":
        def field(*args):
            return subprocess.run(["docker", "exec", "-e", "TB4_NO_DASH=1", "-e", "TB4_NO_DASH=1",
                                   "woo-tb4-runtime", "python3", "-B", str(host.HERE / "mac_host.py"),
                                   "--field", "start-real"], check=False).returncode

        monkeypatch.setattr(host, "field", field)
    monkeypatch.setattr(host, "start_sound", fail_sound)
    monkeypatch.setattr(subprocess, "run", docker)
    assert prepare(monkeypatch, "p0") == (4 if failure == "sound" else 1)
    assert calls == {"docker": ["docker"], "sound": ["docker", "sound"], "duplicate": []}[failure]
    assert subprocess.run is docker


@pytest.mark.parametrize("ownership", ("new", "shared", "mismatch"))
def test_fallback_dashboard_to_real_stop(host, monkeypatch, capsys, ownership):
    """Exercise the real guard + mac_host --field stop → field.sh → demo.sh → run_guard."""
    guard = importlib.import_module("run_guard")
    demo, runs = host.HERE, host.RUNS
    run = runs / RUN
    run.mkdir(parents=True)
    (demo / "demo_dashboard.py").write_text("import signal\nsignal.pause()\n")
    fake = demo / "ros2"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import signal\nfrom pathlib import Path\n"
        "Path(__file__).with_suffix('.ready').touch()\nsignal.pause()\n"
    )
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", f"{demo}:{os.environ['PATH']}")
    monkeypatch.setenv("TB4_BACKUP_OVERRIDE", "0")
    field = (host.ROOT / "field.sh").read_text()
    assert 'FIELD_OWN_DASH_PID=$(field_guard dash-start "$HOME/tb4_demo/runs")' in field
    assert "export FIELD_OWN_DASH_TOKEN FIELD_OWN_DASH_PID" in field
    assert "TB4_STOP_OWN_DASH=1 ./demo.sh stop" in field

    monkeypatch.setenv("FIELD_OWN_DASH_TOKEN", secrets.token_hex(16))
    guard.control("dash-start", runs, [])
    pid = capsys.readouterr().out.strip()
    dashboard = host.children[0]
    assert int(pid) == dashboard.pid
    if ownership == "shared":
        monkeypatch.setenv("FIELD_OWN_DASH_TOKEN", secrets.token_hex(16))
        guard.control("dash-start", runs, [])
        assert capsys.readouterr().out.strip() == ""
        monkeypatch.delenv("FIELD_OWN_DASH_TOKEN")
    else:
        monkeypatch.setenv("FIELD_OWN_DASH_PID", pid)

    # A local signal.pause stub holds the launch identity. No ROS node or service is started.
    guard.control("launch", runs, [str(run), "ros2", "launch", str(demo / "demo.launch.py"), f"run_dir:={run}"])
    deadline = time.monotonic() + 5
    while not fake.with_suffix(".ready").is_file():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    state = guard.read_state(runs)
    assert ("dashboard" in state) is (ownership != "shared")
    if ownership == "mismatch":
        state["dashboard"]["start"] += 1
        (run / "launch_identity.json").write_text(json.dumps(state))
    leader = host.children[1]
    # Reap both children as their parent while the normal stop verifier waits.
    for proc in (dashboard, leader):
        threading.Thread(target=proc.wait, daemon=True).start()
    rc = host.ros_side("stop")
    assert leader.wait(timeout=3) is not None
    if ownership == "mismatch":
        assert rc != 0 and dashboard.poll() is None and (runs / "current.pid").exists()
    else:
        assert rc == 0 and not (runs / "current.pid").exists()
        assert json.loads((run / "launch_identity.json").read_text())["closed"]
        if ownership == "new":
            assert dashboard.wait(timeout=3) is not None
        else:
            assert dashboard.poll() is None
    # Only the test fixture owns a shared or deliberately mismatched process.
    guard.control("dash-stop", runs, [])
    assert dashboard.wait(timeout=3) is not None
    assert host.children[0].returncode is not None
