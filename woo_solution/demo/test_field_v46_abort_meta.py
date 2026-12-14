"""T42. Use the production final writer, callback, confirmation predicates and field profiles."""

import ast
import json
import os
import subprocess
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mac_snapshot
import pytest
from autopilot_package import run_policy
from test_field_v44_timeout_promote import (
    APP,
    DEMO,
    ROOT,
    pinned,
    read_outputs,
    row,
    terminal,
)
from v45_off import V46Off


@pytest.mark.parametrize("path", [APP, DEMO])
def test_off_equals_c422ebc8(path):
    old = ast.parse(pinned("c422ebc8", path))
    new = V46Off().visit(ast.parse((ROOT / path).read_bytes()))
    assert ast.dump(new) == ast.dump(old)


@pytest.mark.parametrize("promote,skip,diagnostics", list(product([False, True], repeat=3)))
@pytest.mark.parametrize("reason", ["aborted", "timeout", "all_targets_found"])
def test_submission_and_events(tmp_path, monkeypatch, reason, promote, skip, diagnostics):
    run = tmp_path / "20261214_212530"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    monkeypatch.setenv("TB4_FIELD_ARM", "v46_all")
    ids = [1, 2, 3] if reason == "all_targets_found" else [1]
    confirmed = [row(mid, confirmed=True, x=mid + 2.) for mid in ids]
    n = terminal(run, [*confirmed, row(817), row(0, quality_observations=0)], promote)
    n.timeout_promote_skip_on_abort = skip
    n.run_meta_diagnostics_enabled = diagnostics
    n.tier1_hop_summary_log = True
    before = deepcopy(n.tracks)
    for mid in ids:
        n.event("target_confirmed", id=mid)
    n.finish(reason)
    n.finish(reason)
    assert n.tracks == before
    rows, csv, events, _ = read_outputs(n)
    extra = [817] if promote and (reason == "timeout" or (reason == "aborted" and not skip)) else []
    assert [r[0] for r in csv] == [*ids, *extra]
    assert [r["id"] for r in rows if r["confirmed"]] == ids
    assert [r["id"] for r in rows if r.get("timeout_promoted")] == extra
    assert [e["id"] for e in events if e["event"] == "timeout_candidate_promoted"] == extra
    assert mac_snapshot.snapshot(tmp_path)["submission"]["verified"]
    policies = [e for e in events if e["event"] == "run_policy_meta"]
    summaries = [e for e in events if e["event"] == "confirm_gate_reject_summary"]
    assert len(policies) == int(diagnostics)
    assert [s["id"] for s in summaries] == ([817, 0] if diagnostics else [])
    if diagnostics:
        assert policies[0]["field_arm"] == "v46_all"
        assert policies[0]["timeout_promote_skip_on_abort"] is skip
        assert policies[0]["timeout_promote_candidates"] is promote
        assert policies[0]["tier1_hop_summary_log"] is True
        assert all(s["phase"] == "finish" and s["reason"] == reason for s in summaries)


@pytest.mark.parametrize("status,cancelled,confirmed,diagnostics,emit", [
    (4, False, False, True, True), (4, False, True, True, False),
    (4, True, False, True, False), (5, True, False, True, False),
    (6, False, False, True, False), (4, False, False, False, False),
])
def test_arrival_callback(tmp_path, status, cancelled, confirmed, diagnostics, emit):
    n = terminal(tmp_path, [row(817, observations=60, quality_observations=60, confirmed=confirmed), row(1)])
    n.run_meta_diagnostics_enabled = diagnostics
    n.confirm_max_range_m = 1.65
    n.tracks[817].update(quality_ranges=[1.722389] * 60, quality_closest=1.3, quality_stamps=list(range(60)))
    n.action_kind, n.cancel_requested = "approach", cancelled
    n._approach_hypothesis, n.targeting = (817, 0, None), 1
    n._mark_close_approach_failed = Mock()
    before = deepcopy(n.tracks)
    future = Mock()
    future.result.return_value = SimpleNamespace(status=status)
    n.result(future)
    assert n.tracks == before
    assert n.observe_until == n.now() + 2 and n.force_scan and n.need_scan
    rows = [e for e in n.events if e["event"] == "confirm_gate_reject_summary"]
    assert len(rows) == int(emit)
    if emit:
        assert rows[0] == {
            "event": "confirm_gate_reject_summary", "time": n.now(), "phase": "arrival", "id": 817,
            "quality_n": 60, "min_range_m": 1.722, "range_source": "quality_ranges",
            "confirm_max_range_m": 1.65, "reject_reason": "range_exceeded",
        }


@pytest.mark.parametrize("quality,distance,span,reason", [
    (4, 1., 1., "insufficient_quality"), (5, 1.65001, 1., "range_exceeded"),
    (5, 1.65, 1., "not_close_enough"), (5, 1., 0.79, "insufficient_span"),
    (5, 1., 1., "pending_confirmation"), (5, float("inf"), 1., "missing_range"),
])
def test_reasons_do_not_mutate_hypothesis(tmp_path, quality, distance, span, reason):
    n = terminal(tmp_path, [row(1, observations=quality, quality_observations=quality)])
    n.confirm_max_range_m, n.confirm_close_range_m, n.confirm_close_gate = 1.65, 1.4, True
    n.tracks[1].update(quality_stamps=[0.] * (quality - 1) + [span], quality_ranges=[distance] * quality)
    before = deepcopy(n.tracks)
    run_policy.reject_summary(n, 1, "arrival")
    assert n.events[-1]["reject_reason"] == reason
    json.dumps(n.events, allow_nan=False)
    assert n.tracks == before


def test_diagnostics_failure_keeps_output(tmp_path, caplog):
    n = terminal(tmp_path, [row(723)])
    n.run_meta_diagnostics_enabled = True
    record = n.event

    def fail_diagnostics(name, **kw):
        if name in ("run_policy_meta", "confirm_gate_reject_summary"):
            raise OSError("injected")
        record(name, **kw)

    n.event = fail_diagnostics
    n.finish("timeout")
    assert read_outputs(n)[1] == [(723, 1., 1.)]
    assert caplog.text.count("Run policy diagnostic unavailable") == 2


@pytest.mark.parametrize("promotion", ["0", "1"])
def test_only_explicit_v46_all(promotion):
    env = {
        "PATH": os.environ["PATH"], "TB4_RGB_RES": "720",
        "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard",
        "TB4_TIMEOUT_PROMOTE_CANDIDATES": promotion,
    }
    # Exercise only the selector. Never execute field.sh or its startup actions.
    launcher = (ROOT / "woo_solution/field.sh").read_text()
    start = launcher.index('    case "${TB4_FIELD_ARM:-')
    selector = launcher[start:launcher.index("    esac", start)] + "    esac"
    script = 'source ./improved_profile.bash 2>/dev/null\n' + selector + '\necho "$TB4_AUTOPILOT_PARAMS"'

    def profile(arm):
        return json.loads(subprocess.check_output(
            ["bash", "-ec", script], cwd=Path(__file__).parent, env={**env, "TB4_FIELD_ARM": arm},
        ))

    base = profile("v45_all")
    assert profile("") == base
    assert base["timeout_promote_candidates"] is (promotion == "1")
    assert not ({"timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled"} & base.keys())
    assert profile("v46_all") == dict(base, **dict.fromkeys(V46Off.flags, True), nflb_unseen_face_yaw_bias=False)


@pytest.mark.skipif(not os.getenv("T26_REPLAY"), reason="requires the T26 mock ROS fixtures")
@pytest.mark.parametrize("kind", ["approach", "coverage"])
@pytest.mark.parametrize("diagnostics", [True, False])
def test_demo_inspection_and_marker_pull(tmp_path, kind, diagnostics):
    import fixtures as f

    node = f.record(f.wire(f.scene()))
    node._wrap_send(node.nav)
    f.add(node)
    node.out, node.get_logger = tmp_path, Mock()
    f.enable_events(node)
    node.run_meta_diagnostics_enabled = diagnostics
    if kind == "approach":
        node.event("inspection", id=42)
    else:
        node.pulls.active = (42, 1)
    node.navigate([5., 6.], 0., kind)
    f.ack(node)
    f.finish(node, 4)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    summaries = [e for e in events if e["event"] == "confirm_gate_reject_summary"]
    assert len(summaries) == int(diagnostics)
    if diagnostics:
        assert (summaries[0]["phase"], summaries[0]["id"], summaries[0]["reject_reason"]) == (
            "arrival", 42, "range_exceeded")


@pytest.mark.skipif(not os.getenv("T26_REPLAY"), reason="requires the T26 mock ROS fixtures")
@pytest.mark.parametrize("flags", list(product([False, True], repeat=4)))
@pytest.mark.parametrize("promote", [False, True])
def test_first_request_precedes_meta(flags, promote, monkeypatch):
    import fixtures as f

    monkeypatch.setenv("TB4_FIELD_ARM", "from_env")

    def first(enabled):
        n = f.record(f.wire(f.scene()))
        for key, state in zip(sorted(f.switches), flags, strict=True):
            setattr(n, key, state)
        n.timeout_promote_candidates = promote
        n.timeout_promote_skip_on_abort = n.run_meta_diagnostics_enabled = enabled
        n.field_arm = "from_param"
        n.started, n.trail, n.requested = None, f.Trail(), True
        n._wrap_send(n.nav)
        n.origin_checked, n._record_origin_check, n.stop = False, Mock(), Mock()
        n.nav.server_is_ready.return_value = True
        n.navigation_readiness = SimpleNamespace(ready=False)
        n.stall_attribution, n._log_tick_profile = True, Mock()
        writes = []
        record = n.event

        def log(name, **kw):
            if name == "run_policy_meta":
                writes.append((len(n.requests), n._in_tick, n._log_tick_profile.call_count, kw["field_arm"]))
            record(name, **kw)

        n.event = log
        with monkeypatch.context() as scoped:
            scoped.setattr(f.demo.v13, "frontier_goals", n._frontier_then_local)
            for t in (12., 12.1):
                n.t = t
                f.feed(n, 42, t, [5., 6., .9], {"size_m": .19, "depth_z_m": 3.}, n.cam)
                f.demo_tick(n)
                assert n.started is None and not n.requests and not writes
            n.t, n.navigation_readiness.ready = 12.2, True
            f.demo_tick(n)
            f.demo_tick(n)
        assert writes == ([(1, False, 3, "from_param")] if enabled else [])
        assert len(n.requests) == 1 and n.pending and n.started == n.action_start == 12.2
        return (n.action_kind, n.goal_xy, n.stop.publish.call_count, n._record_origin_check.call_count,
                [e for e in n.events if e[0] != "run_policy_meta"])

    assert first(True) == first(False)


LEASE_EVENT = "backup_safety_lease_unacquired"
LEASE_PAYLOAD = {
    "unacquired_reason": "SSH lease exit 255",
    "backup_limit_active": True,
    "acquired": False,
    "original": None,
    "robot_safety_override": None,
}


@pytest.fixture
def lease_demo(tmp_path):
    from demo_autopilot import DemoAutopilot
    from test_field_v44_k3 import reportable

    run = tmp_path / "20261214_212530"
    run.mkdir()
    (tmp_path / "current").symlink_to(run)
    n = terminal(run, [row(817)], cls=DemoAutopilot)
    reportable(n)
    n.timeout_promote_skip_on_abort = n.run_meta_diagnostics_enabled = True
    n.perimeter = n.batch = n.camera_k = None
    n.scan_fov_param = n.goals_lost = n.goals_rejected = n.late_cancelled = 0
    n.blocked = SimpleNamespace(zones=[], skipped=0)
    n.virtual = False
    n.event("started")
    return n, run / (LEASE_EVENT + ".json")


def publish_warning(path, **fields):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps({**LEASE_PAYLOAD, **fields}))
    pending.replace(path)


@pytest.mark.parametrize("phase", ["timer", "finish", "destroy", "off"])
def test_single_writer_lease_bridge(lease_demo, phase, monkeypatch):
    from autopilot_package.autopilot import Autopilot

    n, warning = lease_demo
    n.run_meta_diagnostics_enabled = phase != "off"
    if phase == "off":
        monkeypatch.setattr(run_policy, "_lease_reason", Mock(side_effect=AssertionError))
    n._virtual_timer_tick()
    if phase != "destroy":
        publish_warning(warning, event="finished", time=0, launch_instance="must_not_be_forwarded")
    if phase in ("timer", "off"):
        n._virtual_timer_tick()
        assert not any(e["event"] == LEASE_EVENT for e in n.events)
        n._virtual_timer_tick()
    n.finish("aborted")
    if phase == "destroy":
        publish_warning(warning)
    elif phase == "timer":
        publish_warning(warning, unacquired_reason="second publication")
    n.finish("aborted")
    monkeypatch.setattr(Autopilot, "destroy_node", Mock(), raising=False)
    n.destroy_node()
    _, csv, events, _ = read_outputs(n)
    assert not csv and warning.is_file()
    assert sum(e["event"] == "finished" for e in events) == 1
    warnings = [e for e in events if e["event"] == LEASE_EVENT]
    expected = {"time": n.now(), "event": LEASE_EVENT, **LEASE_PAYLOAD}
    assert warnings == ([] if phase == "off" else [expected])
    if phase in ("timer", "finish"):
        assert events.index(expected) > next(i for i, e in enumerate(events) if e["event"] == "finished")
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


@pytest.mark.parametrize("bad", [
    "absent", "symlink", "directory", "fifo", "broken", "binary", "oversize", "duplicate", "list",
    "no_original", "no_override", "no_reason", "wrong_acquired", "wrong_active", "bad_reason", "unknown_override",
])
def test_lease_malformed_never_blocks_finish(lease_demo, bad):
    n, path = lease_demo
    if bad == "symlink":
        regular = path.with_suffix(".target")
        publish_warning(regular)
        path.symlink_to(regular)
    elif bad == "directory":
        path.mkdir()
    elif bad == "fifo":
        os.mkfifo(path)
    elif bad == "broken":
        path.write_text('{"unacquired_reason":')
    elif bad == "binary":
        path.write_bytes(b"\xff")
    elif bad == "oversize":
        publish_warning(path, padding="x" * 65536)
    elif bad == "duplicate":
        path.write_text('{"acquired": true, ' + json.dumps(LEASE_PAYLOAD)[1:])
    elif bad == "list":
        path.write_text("[]")
    elif bad != "absent":
        payload = LEASE_PAYLOAD.copy()
        if bad.startswith("no_"):
            del payload[{"no_override": "robot_safety_override", "no_original": "original",
                         "no_reason": "unacquired_reason"}[bad]]
        else:
            payload.update({"wrong_acquired": {"acquired": 0}, "wrong_active": {"backup_limit_active": 1},
                            "bad_reason": {"unacquired_reason": " "},
                            "unknown_override": {"robot_safety_override": "unknown"}}[bad])
        path.write_text(json.dumps(payload))
    n._virtual_timer_tick()
    n.finish("aborted")
    assert not any(e["event"] == LEASE_EVENT for e in read_outputs(n)[2])
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def test_lease_retry_replacement_and_reentrant_event(lease_demo):
    n, path = lease_demo
    path.write_text("{")
    n._virtual_timer_tick()
    publish_warning(path)
    record = n.event

    def reenter(name, **kw):
        if name == LEASE_EVENT:
            run_policy.consume_lease_warning(n)
        record(name, **kw)

    n.event = reenter
    n._virtual_timer_tick()
    n.finish("aborted")
    assert sum(e["event"] == LEASE_EVENT for e in read_outputs(n)[2]) == 1


def test_lease_write_error_does_not_retract_finished(lease_demo, caplog):
    n, path = lease_demo
    publish_warning(path)
    record = n.event

    def fail_after_write(name, **kw):
        record(name, **kw)
        if name == LEASE_EVENT:
            raise OSError("injected late failure")

    n.event = fail_after_write
    n._virtual_timer_tick()
    n.finish("aborted")
    assert "Could not record the lease warning" in caplog.text
    events = read_outputs(n)[2]
    assert [e["event"] for e in events if e["event"] in (LEASE_EVENT, "finished")] == ["finished", LEASE_EVENT]
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]
