"""Exercise the lease producer, field-arm consumer, submission verifier and shell controls together."""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import backup_safety_lease as lease
import mac_snapshot
import run_guard
import test_field_v46_abort_meta as policy_cases
from autopilot_package.autopilot import Autopilot
from demo_autopilot import DemoAutopilot

lease_demo = policy_cases.lease_demo
DEMO = Path(__file__).resolve().parent
FIELD_RUN = "20261214_230344"
NOTICE = "backup_safety_lease_unacquired"
LOG = "backup_safety_lease.log"


def install_shell(home):
    """Exercise the actual shell files; all ROS/robot access terminates at local stand-ins."""
    root = home / "tb4_demo"
    demo, bin_dir = root / "demo", home / "bin"
    demo.mkdir(parents=True)
    bin_dir.mkdir()
    shutil.copy2(DEMO.parent / "field.sh", root / "field.sh")
    for f in [*(DEMO.glob("field_arm_*.bash")), *(DEMO / p for p in (
            "demo.sh", "run_guard.py", "make_params.py", "improved_profile.bash"))]:
        shutil.copy2(f, demo / f.name)
    (demo / "demo.sh").chmod(0o700)
    shutil.copytree(DEMO / "base", demo / "base")
    (demo / "demo_env.bash").write_text(
        f"export TB4_DEMO_PYTHON={shlex.quote(sys.executable)}\n"
        "export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET\n"
    )
    (demo / "reset_origin.py").write_text(
        "from pathlib import Path\n(Path.home() / 'mock_origin_reset').touch()\n")
    (demo / "wait_ready.py").write_text(
        "import time\nfrom pathlib import Path\n"
        "for _ in range(250):\n"
        "    if (Path.home() / 'mock_stack').exists(): break\n"
        "    time.sleep(.02)\n"
        "else: raise SystemExit('mock stack launch did not arrive')\n")
    # No ssh, live ros2, cleanup, dashboard or system-service binary is reachable via PATH.
    for name in ("awk", "bash", "cat", "date", "dirname", "env", "grep", "hostname", "id",
                 "mkdir", "readlink", "sed", "sha256sum", "sort", "timeout", "uname"):
        (bin_dir / name).symlink_to(shutil.which(name, path=os.defpath))
    (bin_dir / "python3").symlink_to(sys.executable)
    ros = bin_dir / "ros2"
    ros.write_text(
        '#!/bin/bash\n'
        'if [[ "$1 $2 $3" == "topic info /map" ]]; then echo "Publisher count: 0"\n'
        'elif [[ "$1" == launch && "$2" == "$HOME/tb4_demo/demo/demo.launch.py" ]]; then\n'
        '  printf "%s\\n" "$@" > "$HOME/mock_stack"\n'
        'else exit 93; fi\n')
    ros.chmod(0o700)
    return {"HOME": str(home), "PATH": str(bin_dir), "TB4_FIELD_ARM": "v46_all", "TB4_NO_CLEANUP": "1",
                "TB4_SKIP_PRE": "1", "TB4_NO_DASH": "1", "TB4_NO_RVIZ": "0", "TB4_RVIZ_SOFTWARE": "1",
                "TB4_STATIC_PEERS": "", "PYTHONDONTWRITEBYTECODE": "1"}


def produce(run, reference, monkeypatch):
    rows = [json.loads(line) for line in (reference / LOG).read_text().splitlines()]
    error, = [r for r in rows if r["event"] == "lease_error"]
    rc, = [r["code"] for r in rows if r["event"] == "lease_exit"]
    assert error["error"] == "unexpected safety_override value: None" and rc == 1
    assert rows[-1]["event"] == "lease_runner_stop" and rows[-1]["acquired"] is False
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as output:
        output.write((json.dumps(error) + "\n").encode())
    child = Mock()
    child.poll.return_value = rc
    warning = run / (NOTICE + ".json")
    published = []
    real_replace = os.replace

    def observe_replace(source, dest):
        assert Path(dest) == warning and not warning.exists()
        assert Path(source).parent == run and Path(source).name.startswith("." + warning.name)
        published.append(Path(source).read_bytes())
        assert json.loads(published[-1])["event"] == NOTICE
        return real_replace(source, dest)

    with os.fdopen(reader, "rb", buffering=0) as child.stdout, monkeypatch.context() as local:
        local.setenv(run_guard.TOKEN, rows[-1]["launch_instance"])
        local.delenv("TB4_TEARDOWN_SESSION", raising=False)
        local.setattr(lease.signal, "signal", Mock())
        start_transport = Mock(return_value=child)
        local.setattr(lease.subprocess, "Popen", start_transport)
        local.setattr(lease.os, "replace", observe_replace)
        assert lease.main(run) == rc
        start_transport.assert_called_once()
        child.stdin.write.assert_not_called()
    assert published == [warning.read_bytes()] and not list(run.glob("." + warning.name + "*"))
    stop = json.loads((run / LOG).read_text().splitlines()[-1])
    assert stop["event"] == "lease_runner_stop" and stop["restored_verified"] is False
    assert stop["backup_limit_active"] is True and stop["launch_instance"] == rows[-1]["launch_instance"]
    assert stop["original"] is None and stop["acquired"] is False and stop["robot_safety_override"] is None
    assert json.loads(published[0])["unacquired_reason"] == stop["unacquired_reason"] == error["error"]
    return error["error"]


def field5():
    reference = Path(os.environ.get("TB4_V46_BRIDGE_ARCHIVE", DEMO.parents[2] / "field_runs_2026" / FIELD_RUN))
    assert (reference / LOG).is_file(), "Point TB4_V46_BRIDGE_ARCHIVE to the archived 20261214_230344 run"
    return reference


def arm_policy(demo, env):
    result = subprocess.run(
        ["bash", "-ec", ('source ./improved_profile.bash; source ./field_arm_v46_all.bash; '
         'printf "%s" "$TB4_AUTOPILOT_PARAMS"')], cwd=demo,
        env={**env, "TB4_FIELD_ARM": "v46_all", "TB4_RGB_RES": "720",
             "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard"},
        check=True, capture_output=True, text=True, timeout=15)
    params = json.loads(result.stdout)
    assert params["run_meta_diagnostics_enabled"] is True
    return params


def test_field5_warning_during_mission_reaches_actual_finish(lease_demo, monkeypatch):
    n, warning = lease_demo
    assert isinstance(n, DemoAutopilot) and not n.finished
    params = arm_policy(DEMO, {"PATH": os.environ["PATH"]})
    n.run_meta_diagnostics_enabled = params["run_meta_diagnostics_enabled"]
    n.timeout_promote_skip_on_abort = params["timeout_promote_skip_on_abort"]
    n.timeout_promote_candidates = params["timeout_promote_candidates"]
    reason = produce(n.out, field5(), monkeypatch)
    assert warning.is_file()
    n._virtual_timer_tick()
    assert all(e["event"] != NOTICE for e in n.events)
    n.finish("aborted")
    n.finish("aborted")
    monkeypatch.setattr(Autopilot, "destroy_node", Mock(), raising=False)
    n.destroy_node()
    rows = [json.loads(line) for line in (n.out / "events.jsonl").read_text().splitlines()]
    finished, = [i for i, event in enumerate(rows) if event["event"] == "finished"]
    emitted, = [i for i, event in enumerate(rows) if event["event"] == NOTICE]
    assert finished < emitted and rows[emitted]["backup_limit_active"] is True
    assert rows[emitted]["unacquired_reason"] == reason
    assert mac_snapshot.snapshot(n.out.parent, render=False)["submission"]["verified"] is True


def test_field5_unacquired_lease_to_submission_and_next_v46_start(tmp_path, monkeypatch):
    reference = field5()
    env = install_shell(tmp_path)
    root = tmp_path / "tb4_demo"
    runs, demo = root / "runs", root / "demo"
    run = runs / FIELD_RUN
    run.mkdir(parents=True)
    for name in (*mac_snapshot.REQUIRED, "run_args.json", "launch_identity.json"):
        shutil.copyfile(reference / name, run / name)
    (runs / "current").symlink_to(run)
    state_file = run / "launch_identity.json"
    state = json.loads(state_file.read_text())
    # The recorded process has ended. Keep the run's real token and lease policy, reserving
    # an impossible Linux PID so no process on the host can be the original session leader.
    state.update(run=str(run), uid=os.getuid(), namespace=run_guard.namespace(), pid=2**31-1)
    state_file.write_text(json.dumps(state))
    (runs / "current.pid").write_text(str(state["pid"]))
    params = arm_policy(demo, env)
    before = mac_snapshot.snapshot(runs, render=False)
    assert before["submission"]["verified"] is True
    events = run / "events.jsonl"
    original = events.read_bytes()
    reason = produce(run, reference, monkeypatch)
    assert events.read_bytes() == original

    # Replay teardown of the already finished official submission, keeping its confirmed targets,
    # CSV, map, and complete journal. Exercise the real DemoAutopilot event writer twice.
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.out, n.events, n.finished = run, [json.loads(line) for line in original.splitlines()], True
    n.run_meta_diagnostics_enabled = params["run_meta_diagnostics_enabled"]
    n.timeout_promote_candidates = params["timeout_promote_candidates"]
    n.get_logger = Mock()
    final_time = n.events[-1]["time"]
    n.now = lambda: final_time
    terminal_reason = json.loads((run / "mission.json").read_text())["reason"]
    n.finish(terminal_reason)
    monkeypatch.setattr(Autopilot, "destroy_node", Mock(), raising=False)
    n.destroy_node()
    data = events.read_bytes()
    assert data.startswith(original)
    line, = data[len(original):].splitlines(keepends=True)
    assert line.endswith(b"\n")
    diagnostic = json.loads(line)
    assert diagnostic == {"time": final_time, "event": NOTICE, "unacquired_reason": reason,
                              "backup_limit_active": True, "acquired": False, "original": None, "robot_safety_override": None}
    assert [r for r in n.events if r["event"] == NOTICE] == [diagnostic]
    after = mac_snapshot.snapshot(runs, render=False)
    assert after["submission"]["verified"] is True and after["markers"] == before["markers"]

    for action in ("status", "stop", "start-real"):
        result = subprocess.run(["bash", root / "field.sh", action], env=env, cwd=demo,
                                capture_output=True, text=True, timeout=25, check=False)
        assert result.returncode == 0, f"{action}: {result.stderr[-1200:]}"
        assert "never acquired" in result.stderr
        if action == "status":
            assert "stack: stopped" in result.stdout and (runs / "current.pid").exists()
        if action == "stop":
            assert json.loads(state_file.read_text())["closed"] is True and not (runs / "current.pid").exists()
        if action != "start-real":
            assert not (tmp_path / "mock_stack").exists()
    new_run = (runs / "current").resolve()
    assert new_run.parent == runs and new_run != run
    assert (tmp_path / "mock_origin_reset").exists()
    assert "run_dir:=" + str(new_run) in (tmp_path / "mock_stack").read_text().splitlines()
    assert "rviz:=true" in (tmp_path / "mock_stack").read_text().splitlines()
    live_params = json.loads((new_run / "autopilot_params.json").read_text())
    assert live_params["run_meta_diagnostics_enabled"] is n.run_meta_diagnostics_enabled
    assert events.read_bytes() == data
