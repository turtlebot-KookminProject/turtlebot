"""T42-R reproductions. These run unchanged against 636ad413 and the repair."""

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import mac_snapshot
import pytest
from autopilot_package import run_policy
from autopilot_package.autopilot import Autopilot
from test_field_v44_timeout_promote import read_outputs, row, terminal
from test_field_v46_abort_meta import LEASE_EVENT, LEASE_PAYLOAD, publish_warning
from test_field_v46_abort_meta import lease_demo as lease_demo  # noqa: PLC0414 - shared pytest fixture


def warnings(node):
    return [e for e in node.events if e["event"] == LEASE_EVENT]


@pytest.mark.parametrize("operation", ["read", "append"])
@pytest.mark.parametrize("path", ["timer", "abort"])
def test_p1_a_no_warning_io_before_stop(lease_demo, monkeypatch, operation, path):
    n, warning = lease_demo
    publish_warning(warning)
    blocked, release = Event(), Event()
    order = []
    for key, method in (("cancel", n.cancel), ("stop", n.stop.publish), ("zero", n.velocity.publish)):
        method.side_effect = lambda *_, name=key: order.append(name)

    def hold():
        blocked.set()
        assert release.wait(5)

    read, append = run_policy._lease_reason, Path.open

    def delayed_read(file):
        if operation == "read":
            hold()
        return read(file)

    def delayed_append(file, mode="r", *args, **kwargs):
        if (operation == "append" and file.name == "events.jsonl" and mode == "a"
                and n.events[-1]["event"] == LEASE_EVENT):
            hold()
        return append(file, mode, *args, **kwargs)

    monkeypatch.setattr(run_policy, "_lease_reason", delayed_read)
    monkeypatch.setattr(Path, "open", delayed_append)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = (executor.submit(n._virtual_timer_tick) if path == "timer"
                else executor.submit(n.finish, "aborted"))
        try:
            if path == "timer":
                task.result(timeout=1)
                assert not blocked.is_set()
            else:
                assert blocked.wait(2)
                assert order == ["cancel", "stop", "zero"]
        finally:
            release.set()
        task.result(timeout=2)
    if path == "timer":
        n.finish("aborted")
    assert len(warnings(n)) == 1
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def assert_retry_after_rejection(n, path):
    run_policy.consume_lease_warning(n)
    assert not warnings(n) and not getattr(n, "_lease_warning_consumed", False)
    publish_warning(path, unacquired_reason="fresh")
    n.finish("aborted")
    assert [e["unacquired_reason"] for e in warnings(n)] == ["fresh"]
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def test_p2_a_hardlink_rejected_on_open_fd(lease_demo):
    n, path = lease_demo
    previous = path.parent.parent / "previous.json"
    publish_warning(previous)
    os.link(previous, path)
    assert_retry_after_rejection(n, path)
    assert json.loads(previous.read_text()) == LEASE_PAYLOAD


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_p2_b_nonfinite_in_nested_extra_field(lease_demo, number):
    n, path = lease_demo
    raw = json.dumps({**LEASE_PAYLOAD, "extra": [{"ignored": [False, ["VALUE"]]}]})
    path.write_text(raw.replace('"VALUE"', number))
    assert_retry_after_rejection(n, path)


@pytest.mark.parametrize("failure", ["open", "write", "partial", "short"])
def test_p2_c_retry_only_missing_bytes(lease_demo, monkeypatch, failure):
    n, path = lease_demo
    publish_warning(path)
    append = Path.open
    failed = []

    def fail_once(file, mode="r", *args, **kwargs):
        if (file.name == "events.jsonl" and mode == "a" and not failed
                and n.events[-1]["event"] == LEASE_EVENT):
            failed.append(True)
            if failure == "open":
                raise OSError(errno.EIO, "open")
            handle = append(file, mode, *args, **kwargs)
            write = handle.write

            def write_error(data):
                if failure == "short":
                    return write(data[:11])
                if failure == "partial":
                    write(data[:11])
                raise OSError(errno.EIO, "write")

            handle.write = write_error
            return handle
        return append(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_once)
    run_policy.consume_lease_warning(n)
    assert failed and len(warnings(n)) == 1
    assert not getattr(n, "_lease_warning_consumed", False)
    first = warnings(n)[0].copy()
    n.now = lambda: 601.25
    publish_warning(path, unacquired_reason="replacement")
    run_policy.consume_lease_warning(n)
    n.finish("aborted")
    assert warnings(n) == [first]
    assert n._lease_warning_consumed
    read_outputs(n)
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def gate_case(tmp_path):
    n = terminal(tmp_path, [row(817, observations=5, quality_observations=5, closest_m=1.)])
    n.run_meta_diagnostics_enabled = True
    n.confirm_max_range_m, n.confirm_close_range_m, n.confirm_close_gate = 1.65, 1.4, True
    n.confirm_close_min_obs, n.confirm_close_fallback_s = 4, 30.
    n.now = lambda: 100.
    n.last_clock, n.last_status, n.robot = 99., 0., lambda: (0., 0.)
    n.action_kind, n.pending_structures = "approach", []
    tr = n.tracks[817]
    tr.update(quality_ranges=[1.6] * 5, quality_closest=1.6, quality_stamps=[0., .25, .5, .75, 1.],
              hypothesis_gen=3, parent_confirm_gen=3, parent_confirm_ready_at=99.)
    return n, tr


def gate_and_tick(n, tr):
    before = deepcopy(tr)
    run_policy.reject_summary(n, 817, "arrival")
    summary = n.events[-1]
    assert tr == before

    class EndOfGate(Exception):
        pass

    # The first scheduled status report follows the complete runtime fallback loop.
    n.report = Mock(side_effect=EndOfGate)
    with pytest.raises(EndOfGate):
        Autopilot.tick(n)
    return summary, [e["reason"] for e in n.events if e["event"] == "confirm_close_gate_fallback"]


@pytest.mark.parametrize("failure,ready,expected", [
    (3, 99., "approach_unreachable"), (None, 70., "timeout"),
    (3, 68., "approach_unreachable"), (2, 70., "timeout"),
])
def test_p2_d_fallback_matches_tick(tmp_path, failure, ready, expected):
    n, tr = gate_case(tmp_path)
    tr.update(close_approach_failed=failure is not None, close_approach_failed_gen=failure,
              parent_confirm_ready_at=ready)
    summary, actual = gate_and_tick(n, tr)
    assert actual == [expected] and tr["confirmed"]
    assert summary["reject_reason"] == "pending_confirmation"
    assert summary["fallback_reason"] == expected


def test_p2_d_missing_quality_range(tmp_path):
    n, tr = gate_case(tmp_path)
    del tr["quality_ranges"], tr["quality_closest"]
    summary, actual = gate_and_tick(n, tr)
    assert not actual and not tr["confirmed"]
    assert summary["reject_reason"] == "missing_quality_range"


@pytest.mark.parametrize("change", ["early", "reseed", "failure_gen", "jump", "not_ready"])
def test_current_hypothesis_still_requires_close_obs(tmp_path, change):
    n, tr = gate_case(tmp_path)
    tr.update(parent_confirm_ready_at=70.001, close_points=[[1., 2., 3.]])
    if change == "reseed":
        tr.update(parent_confirm_gen=2, parent_confirm_ready_at=10.)
    elif change == "failure_gen":
        tr.update(close_approach_failed=True, close_approach_failed_gen=2)
    elif change == "jump":
        tr.update(parent_confirm_ready_at=30., close_approach_failed=True,
                  parent_confirm_anchor=[9., 8., 4.])
    elif change == "not_ready":
        tr.update(parent_confirm_ready_at=None, close_approach_failed=True)
    summary, actual = gate_and_tick(n, tr)
    assert summary["reject_reason"] == "not_close_enough" and "fallback_reason" not in summary
    assert not actual and not tr["confirmed"]
    if change == "jump":
        assert not tr["close_points"] and tr["hypothesis_gen"] == 4


@pytest.mark.parametrize("use_legacy", [False, True])
def test_tick_diagnostic_switch_parity(tmp_path, use_legacy):
    n, tr = gate_case(tmp_path)
    tr.update(parent_confirm_gen=None, parent_confirm_ready_at=70., close_approach_failed=True,
              close_approach_failed_gen=None)
    n.run_meta_diagnostics_enabled = not use_legacy
    summary, actual = gate_and_tick(n, tr)
    assert summary["fallback_reason"] == "approach_unreachable" and actual == ["approach_unreachable"]


def test_reentrant_write_and_late_failure_are_idempotent(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    record = n.event

    def reentrant(name, **kw):
        if name == LEASE_EVENT:
            run_policy.consume_lease_warning(n)
            record(name, **kw)
            raise OSError(errno.EIO, "after successful close")
        record(name, **kw)

    n.event = reentrant
    n.finish("aborted")
    assert n._lease_warning_consumed and not n._lease_warning_busy
    monkeypatch.setattr(Autopilot, "destroy_node", Mock(), raising=False)
    n.destroy_node()
    assert len(warnings(n)) == 1
    read_outputs(n)
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def test_disk_retry_after_intervening_event(lease_demo, monkeypatch):
    n, path = lease_demo
    publish_warning(path)
    original = Path.open

    def deny(file, mode="r", *args, **kwargs):
        if file.name == "events.jsonl" and "a" in mode:
            raise OSError(errno.EIO, "transient failure")
        return original(file, mode, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "open", deny)
        run_policy.consume_lease_warning(n)
    assert len(warnings(n)) == 1 and not getattr(n, "_lease_warning_consumed", False)
    n.event("probe_after_error")
    n.finish("aborted")
    log = [json.loads(line) for line in (n.out / "events.jsonl").read_text().splitlines()]
    assert [e for e in log if e["event"] == LEASE_EVENT] == warnings(n)
    assert sum(e["event"] == "probe_after_error" for e in log) == 1
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]
