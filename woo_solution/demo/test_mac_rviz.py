"""Review-hold contracts. The real launch file executes against capture doubles."""
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mac_preview
import mac_snapshot
import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent


def test_rviz_geometry_and_latched_layers():
    original, slim = [yaml.safe_load((HERE / name).read_text())["Visualization Manager"]
                      for name in ("demo.rviz", "demo_slim.rviz")]
    assert original["Global Options"]["Frame Rate"] == 30
    assert slim["Global Options"]["Frame Rate"] == 10 and slim["Global Options"]["Fixed Frame"] == "map"
    keep = {"Grid", "Robot frames", "ArUco IDs and positions", "SLAM map"}
    assert slim["Displays"] == [d for d in original["Displays"] if d["Name"] in keep]
    assert len(slim["Displays"]) == 4 and all(d["Enabled"] for d in slim["Displays"])
    assert {d["Topic"]["Value"] for d in slim["Displays"] if "Topic" in d} == {
        "/map", "/aruco_average_positions"}


@pytest.mark.parametrize("slim", ["0", "1"])
def test_mac_review_keeps_rviz_and_lease_grace(tmp_path, monkeypatch, slim):
    modules = {k: Mock() for k in ("ament_index_python.packages", "launch", "launch.actions",
                                  "launch.event_handlers", "launch.events", "launch.launch_description_sources",
                                  "launch.substitutions", "launch_ros.actions")}
    for k, val in modules.items():
        monkeypatch.setitem(sys.modules, k, val)
    modules["ament_index_python.packages"].get_package_share_directory.return_value = "/share/slam_toolbox"
    modules["launch.substitutions"].LaunchConfiguration.side_effect = lambda k: SimpleNamespace(perform=lambda c: c[k])
    acts = modules["launch.actions"]
    defaults = {}
    acts.DeclareLaunchArgument.side_effect = lambda k, **kw: defaults.update({k: kw.get("default_value")})
    for k, v in {"TB4_WIRED": "1", "TB4_AUTO_STOP_AFTER_DONE_S": "0", "TB4_SLIM_RVIZ": slim,
                 "TB4_MAC_REVIEW": "1", "TB4_AUTOPILOT_PARAMS": "{}"}.items():
        monkeypatch.setenv(k, v)
    launch = runpy.run_path(str(HERE / "demo.launch.py"))
    launch["generate_launch_description"]()
    launch["setup"]({**defaults, "record": "true", "run_dir": str(tmp_path)})
    rviz, = [call.kwargs for call in modules["launch_ros.actions"].Node.call_args_list
             if call.kwargs.get("executable") == "rviz2"]
    assert rviz["arguments"] == ["-d", str(HERE / ("demo_slim.rviz" if slim == "1" else "demo.rviz"))]
    lease, = [call.kwargs for call in acts.ExecuteProcess.call_args_list
              if any(s.endswith("backup_safety_lease.py") for s in call.kwargs["cmd"])]
    assert lease["sigterm_timeout"] == "30" and lease["sigkill_timeout"] == "4"
    assert all(call.args[0] != "TB4_TEARDOWN_SESSION" for call in acts.SetEnvironmentVariable.call_args_list)


def test_pose_and_changed_maps_only(tmp_path, monkeypatch):
    run = tmp_path / "20261214_000010"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    monkeypatch.setattr(mac_preview.Thread, "start", lambda _: None)
    writer = mac_preview.Preview()
    grid = np.array([[0, 100, -1], [100, 100, -1]])
    node = SimpleNamespace(events=[{"event": "target_confirmed", "id": 3, "time": 2.5}],
                           _pose=lambda: (3., 2., 1.), out=run, map_version=1, map_msg=object(),
                           grid_info=Mock(return_value=(grid, .1, (1., -2., .2))))
    writer.tick(node)
    writer.save(*writer.updates.get_nowait())
    first = mac_snapshot.snapshot(tmp_path)
    assert first["robot"] == {"x": 3., "y": 2., "yaw": 1.}
    assert first["map"]["origin"] == [1., -2., .2]
    assert json.loads((run / "mac_pose.json").read_text())["confirmed_at"] == {"3": 2.5}
    writer.tick(node)
    writer.save(*writer.updates.get_nowait())
    node.grid_info.assert_called_once()
    node.map_version += 1
    writer.tick(node)
    writer.save(*writer.updates.get_nowait())
    assert mac_snapshot.snapshot(tmp_path, first["map_key"])["map"] is None
    node.map_version += 1
    grid[0, 0] = 100
    writer.tick(node)
    writer.save(*writer.updates.get_nowait())
    assert mac_snapshot.snapshot(tmp_path, first["map_key"])["map"] is not None
    assert not (run / "map.pgm").exists()
    node._pose = Mock(side_effect=RuntimeError("missing TF"))
    writer.tick(node)
    assert writer.updates.empty()


def test_manual_stop_waits_for_late_restoration(tmp_path, monkeypatch):
    import os

    import backup_safety_lease as lease
    import run_guard

    monkeypatch.delenv("TB4_TEARDOWN_SESSION", raising=False)
    monkeypatch.setenv("TB4_LAUNCH_INSTANCE", "e" * 32)
    now = [0.]
    stop = []
    child = Mock()
    child.poll.side_effect = lambda: 0 if now[0] >= 20 else None
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb", buffering=0) as child.stdout, os.fdopen(writer, "wb", buffering=0) as stream:
        stream.write(b'{"event":"lease_acquired","old":"none"}\n')

        def advance(dt):
            assert now[0] <= 21
            if not now[0]:
                stop[0]()
            now[0] += dt
            if now[0] >= 20 and not stream.closed:
                stream.write(b'{"event":"lease_restored","restored":"none","verified":true}\n')
                stream.close()

        monkeypatch.setattr(lease, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0],
                                                         sleep=advance))
        monkeypatch.setattr(lease.signal, "signal", lambda sig, cb: stop.append(cb))
        monkeypatch.setattr(lease.subprocess, "Popen", Mock(return_value=child))
        assert lease.main(tmp_path) == 0
        child.terminate.assert_not_called()
        child.kill.assert_not_called()
        run_guard.require_restored(tmp_path, {"backup_safety_lease": True, "token": "e" * 32})
