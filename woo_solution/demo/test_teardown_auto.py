"""Offline completion and OFF-equivalence tests. No ROS graph or device access."""
import ast
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from v45_off import V45Off

HERE = Path(__file__).resolve().parent
BASE = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"
HASHES = {
    "demo_autopilot.py": "b12d9ac0b9bdd1b5c484cd7892171f501352da7b2fd5c90e4230bc2364904513",
    "demo.launch.py": "978b08c81c83c7f23c3cd92f5d28ba016c1931a938fcc906a7cc4ca009008801",
}
AUTO_HELPERS = {"_auto_stop_result_stamps", "_arm_auto_stop", "_complete_auto_stop"}


class MacOff(ast.NodeTransformer):
    """Unwrap only the display-only paths, with the legacy viewer subscribed."""
    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test in {"os.environ.get('TB4_DASH_TELEMETRY') != '0' and self.plan_pub.get_subscription_count()",
                    "os.environ.get('TB4_DASH_TELEMETRY') != '0'",
                    "os.environ.get('TB4_SLIM_RVIZ') != '1' or self.blocked_viz.get_subscription_count()"}:
            assert not node.orelse
            return node.body
        if test == "os.environ.get('TB4_MAC_REVIEW') == '1'":
            assert ast.unparse(node) == (
                "if os.environ.get('TB4_MAC_REVIEW') == '1':\n"
                "    from mac_preview import Preview\n    node._mac_preview = Preview()")
            return []
        if test == "getattr(self, '_mac_preview', None)":
            assert ast.unparse(node) == "if getattr(self, '_mac_preview', None):\n    self._mac_preview.tick(self)"
            return []
        return self.generic_visit(node)

    def visit_IfExp(self, node):
        test = ast.unparse(node.test)
        if test == "os.environ.get('TB4_SLIM_RVIZ') == '1'":
            assert ast.literal_eval(node.body) == "demo_slim.rviz"
            return node.orelse
        if test == "auto_stop_delay or os.environ.get('TB4_MAC_REVIEW') == '1'":
            node.test = node.test.values[0]
        return self.generic_visit(node)


class AutoStopOff(MacOff):
    """Fold only known false conditions and remove the three now-unreferenced helpers."""
    def visit_If(self, node):
        cond = node.test
        guard = ast.unparse(cond.values[0] if isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And) else cond)
        if guard == "getattr(self, '_auto_stop_delay', 0)" or (
            isinstance(node.test, ast.NamedExpr)
            and node.test.target.id in {"auto_stop_delay", "delay"}
            and ast.unparse(node.test.value) == "float(os.environ.get('TB4_AUTO_STOP_AFTER_DONE_S') or 0)"
        ):
            return [self.visit(s) for s in node.orelse]
        return super().visit_If(node)

    def visit_ExceptHandler(self, node):
        self.generic_visit(node)
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_IfExp(self, node):
        node = super().visit_IfExp(node)
        if isinstance(node, ast.IfExp) and ast.unparse(node.test) == "auto_stop_delay":
            return self.visit(node.orelse)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name in AUTO_HELPERS:
            return None
        return self.generic_visit(node)


@pytest.mark.parametrize("filename", HASHES)
def test_whole_file_off_equivalence(filename):
    if source := os.getenv("T13_BASELINE_DIR"):
        old = (Path(source) / filename).read_bytes()
    else:
        git = subprocess.run(["git", "show", f"{BASE}:woo_solution/demo/{filename}"],
                             cwd=HERE, capture_output=True, check=False)
        if git.returncode:
            pytest.skip("provide T13_BASELINE_DIR in a source export")
        old = git.stdout
    assert hashlib.sha256(old).hexdigest() == HASHES[filename]
    normalized = AutoStopOff().visit(V45Off().visit(ast.parse((HERE / filename).read_bytes())))
    assert ast.dump(normalized) == ast.dump(ast.parse(old))


@pytest.fixture(scope="module")
def pilot_type():
    # Execute the real finish and final audit methods, with a base writer and
    # executor double so these tests can run on an ordinary Python host.
    tree = ast.parse((HERE / "demo_autopilot.py").read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DemoAutopilot")
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name in AUTO_HELPERS | {"finish", "_finish_nflb_f1_audit"}]

    class BaseWriter:
        def finish(self, reason):
            self.finished = True
            self.write_results(reason)

    env = {"Autopilot": BaseWriter, "cv2": cv2, "json": json, "math": math, "os": os,
           "Clock": SimpleNamespace, "ClockType": SimpleNamespace(STEADY_TIME="steady")}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "demo_autopilot.py", "exec"), env)  # noqa: S102
    return env["DemoAutopilot"]


@pytest.fixture
def node(pilot_type, tmp_path):
    n = pilot_type()
    n.out = tmp_path
    n.finished = False
    n.map_msg = object()
    n._auto_stop_delay = 2.5
    n._auto_stop_done = Future()
    n._auto_stop_marker = tmp_path / ".auto_stop_test.done"
    n.now = lambda: 0.0  # stalled ROS clock throughout
    n.get_logger = Mock()
    n.create_timer = Mock()
    n.perimeter = n.batch = n.raised = n.room = n.room_reg = n.bump_walls = None
    n.trail = SimpleNamespace(points=[])
    n.blocked = SimpleNamespace(zones=[], skipped=0)
    n.events = []
    n.seen_face = n.view_exhausted = n.too_high_skip = []
    n.scan_half_fov = n.seen_min_distance = n._novel_min_distance = lambda: 0
    n._end_furniture_dwell = n._flush_nflb_f1_events = Mock()
    n.nflb_last_call_enabled = True
    for name in ("depth_skipped_blur", "scan_w", "blur_w", "seen_range", "seen_edge", "scan_clearance",
                 "virtual_clearance", "view_rules", "face_bins", "goals_lost", "goals_rejected", "late_cancelled",
                 "nav_outages", "nav_down_total", "goal_prefilter", "strike_limit", "abort_snapshots",
                 "scan_repositions", "clearance_relaxed", "room_rejected", "recoveries", "bump_recoveries",
                 "unblocks", "no_progress", "idle_escapes", "track_reseed", "track_reseeds", "raised_skipped_views"):
        setattr(n, name, 0)

    def event(name, **kwargs):
        n.events.append({"event": name, **kwargs})

    def write_results(reason):
        event("base_save")
        (n.out / "mission.json").write_text(json.dumps({"state": "finished", "reason": reason}))
        for name in ("markers.csv", "markers.json", "planner_metrics.json", "visibility_memory.npz"):
            (n.out / name).write_bytes(b"result")
        if n.map_msg is not None:
            (n.out / "map.yaml").write_text("image: map.pgm")
            for filename in ("map.pgm", "map_with_markers.png"):
                assert cv2.imwrite(str(n.out / filename), np.ones((8, 8), np.uint8))

    n.write_results = write_results
    n.event = event
    return n


@pytest.mark.parametrize("reason", ["all_targets_found", "timeout", "aborted", "clock_stalled"])
def test_saved_once_then_steady_grace(node, reason):
    assert not node._auto_stop_done.done()
    node.create_timer.assert_not_called()
    node.finish(reason)
    node.finish("aborted")
    assert [e["event"] for e in node.events] == ["demo_metrics", "base_save", "nflb_last_call_audit", "results_saved"]
    assert node.events[-1] == {"event": "results_saved", "grace_sec": 2.5, "reason": reason, "run_id": node.out.name}
    assert (node.out / "trail.json").read_text() == "[]"
    node.create_timer.assert_called_once()
    delay, callback = node.create_timer.call_args.args
    assert delay == 2.5 and node.create_timer.call_args.kwargs["clock"].clock_type == "steady"
    assert not node._auto_stop_marker.exists() and not node._auto_stop_done.done()
    callback()
    callback()
    assert node._auto_stop_marker.is_file() and node._auto_stop_done.result(timeout=0)
    node._auto_stop_timer.cancel.assert_called_once()


@pytest.mark.parametrize("error", ["missing", "stale", "corrupt", "trail", "audit", "notification", "dropped", "base"])
def test_write_error_never_arms(node, error):
    if error == "trail":
        (node.out / "trail.json").mkdir()
    if error == "dropped":
        node._nflb_f1_dropped_t = [1]
    if error in ("audit", "notification"):
        event = node.event

        def audit_failure(name, **kwargs):
            if name == ("nflb_last_call_audit" if error == "audit" else "results_saved"):
                raise OSError("full disk")
            event(name, **kwargs)

        node.event = audit_failure
    if error in ("missing", "stale", "corrupt", "base"):
        if error == "stale":
            node.write_results("older")
        if error == "corrupt":
            def write_corrupt(reason):
                for name in ("map.pgm", "map_with_markers.png"):
                    (node.out / name).write_bytes(b"broken")

            node.write_results = write_corrupt
        else:
            node.write_results = Mock(side_effect=OSError("disk") if error == "base" else None)
    if error == "base":
        with pytest.raises(OSError):
            node.finish("timeout")
    else:
        node.finish("timeout")
    node.finish("aborted")
    node.create_timer.assert_not_called()
    assert not node._auto_stop_done.done()
    assert "results_saved" not in [e["event"] for e in node.events]


def test_no_map_and_manual_exit(node):
    node.map_msg = None
    node.finish("interrupted")
    node.create_timer.assert_not_called()


def test_abort_before_first_map(node):
    node.map_msg = None
    node.finish("aborted")
    node.create_timer.assert_called_once()


@pytest.mark.parametrize("result", ["mission.json", "markers.csv", "markers.json", "map.yaml"])
@pytest.mark.parametrize("fault", ["stale", "missing"])
def test_unwritten_result_withholds_notification(node, result, fault):
    write = node.write_results
    path = node.out / result
    if fault == "stale":
        path.write_text('{"state":"finished","reason":"timeout"}')
    original_write = Path.write_text
    original_bytes = Path.write_bytes
    from unittest.mock import patch

    def partial_write(reason):
        with patch.object(Path, "write_text", lambda p, s: 0 if p == path else original_write(p, s)), \
             patch.object(Path, "write_bytes", lambda p, s: 0 if p == path else original_bytes(p, s)):
            write(reason)

    node.write_results = partial_write
    node.finish("timeout")
    node.create_timer.assert_not_called()


@pytest.mark.parametrize("bad_mission", ['{"state":"running","reason":"timeout"}', '{"state":"finished","reason":"aborted"}',
                                         "invalid"])
def test_wrong_mission_state_or_reason(node, bad_mission):
    write = node.write_results

    def wrong_reason(reason):
        write(reason)
        (node.out / "mission.json").write_text(bad_mission)

    node.write_results = wrong_reason
    node.finish("timeout")
    node.create_timer.assert_not_called()


@pytest.mark.parametrize("fail_once", [False, True])
def test_notification_sees_base_result_files(node, monkeypatch, fail_once):
    base_src = HERE.parent / "ws_src/autopilot_package/autopilot_package/autopilot.py"
    cls = next(n for n in ast.parse(base_src.read_bytes()).body if isinstance(n, ast.ClassDef)
               and n.name == "Autopilot")
    finish = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "finish")
    env = {"np": np, "csv": csv, "json": json, "Bool": SimpleNamespace, "Twist": SimpleNamespace}
    exec(compile(ast.Module(body=[finish], type_ignores=[]), str(base_src), "exec"), env)  # noqa: S102
    monkeypatch.setattr(type(node).__base__, "finish", env["finish"])
    node.map_msg = None
    node.cancel, node.stop, node.velocity = Mock(), Mock(), Mock()
    node.adaptive = True
    node.visibility = SimpleNamespace(seen=[], cell_size=.1)
    node.timings = {}

    def report(reason):
        record = {"state": "finished", "reason": reason, "targets": []}
        (node.out / "mission.json").write_text(json.dumps(record))
        return record

    node.report = report
    event = node.event

    def check_files(name, **kwargs):
        nonlocal fail_once
        if fail_once and name == "demo_metrics":
            fail_once = False
            raise OSError("transient metrics write failure")
        if name == "results_saved":
            for result in ("planner_metrics.json", "visibility_memory.npz", "mission.json", "markers.csv",
                           "markers.json", "trail.json"):
                assert (node.out / result).stat().st_size > 0
            assert node.events[-1]["event"] == "nflb_last_call_audit"
        event(name, **kwargs)

    node.event = check_files
    if fail_once:
        with pytest.raises(OSError, match="transient metrics"):
            node.finish("timeout")
        assert not node.finished
        node.create_timer.assert_not_called()
    node.finish("timeout")
    node.finish("timeout")
    assert node.finished
    assert sum(e["event"] == "results_saved" for e in node.events) == 1
    node.create_timer.assert_called_once()
    node.cancel.assert_called_once()
    node.stop.publish.assert_called_once()
    node.velocity.publish.assert_called_once()


def test_autopilot_is_critical_launch_child():
    src = (HERE / "demo.launch.py").read_text()
    assert "critical_nodes = [detector, autopilot, guard]" in src
    assert "OnProcessExit(\n            target_action=critical," in src
    assert 'EmitEvent(event=Shutdown(reason="critical demo process exited"))' in src


@pytest.mark.parametrize("setting", ["0", "", "0.01", "-1", "nan", "inf"])
def test_main_spin_and_cleanup(monkeypatch, tmp_path, setting):
    monkeypatch.setenv("TB4_AUTO_STOP_AFTER_DONE_S", setting)
    token = "a" * 32
    monkeypatch.setenv("TB4_TEARDOWN_SESSION", token)
    monkeypatch.setitem(sys.modules, "rclpy.executors", SimpleNamespace(ExternalShutdownException=RuntimeError))
    monkeypatch.setitem(sys.modules, "rclpy.task", SimpleNamespace(Future=Future))
    ros, node = Mock(), Mock(out=tmp_path)
    tree = ast.parse((HERE / "demo_autopilot.py").read_bytes())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    env = {"rclpy": ros, "DemoAutopilot": lambda: node, "os": os}
    exec(compile(ast.Module(body=[main], type_ignores=[]), "demo_autopilot.py", "exec"), env)  # noqa: S102
    if setting in ("-1", "nan", "inf"):
        with pytest.raises(ValueError, match="steady-clock timer"):
            env["main"]()
        ros.spin.assert_not_called()
        ros.spin_until_future_complete.assert_not_called()
    else:
        env["main"]()
        if setting == "0.01":
            ros.spin_until_future_complete.assert_called_once_with(node, node._auto_stop_done)
            assert node._auto_stop_marker == tmp_path / f".auto_stop_{token}.done"
        else:
            ros.spin.assert_called_once_with(node)
    node.destroy_node.assert_called_once()
    ros.try_shutdown.assert_called_once()


def test_dashboard_error_does_not_block_saved_shutdown(node, monkeypatch):
    monkeypatch.setenv("FIELD_OWN_DASH_PID", "500")
    failed = Mock(side_effect=PermissionError)
    monkeypatch.setitem(sys.modules, "run_guard", SimpleNamespace(close_auto_dashboard=failed))
    node.finish("timeout")
    assert not failed.called
    node.create_timer.call_args.args[1]()
    failed.assert_called_once_with(node.out)
    assert node._auto_stop_done.done()
