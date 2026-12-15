"""T42-R2 P2-E reproductions: no event may be joined to an unfinished lease warning line.

Tests named test_p2e_* fail on d9f70854, test_t51fix_* on c2e78ab1.
"""

import errno
import json
import logging
import os
import resource
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mac_snapshot
import pytest
from autopilot_package import run_policy
from autopilot_package.autopilot import Autopilot
from test_field_v46_abort_meta import LEASE_EVENT, publish_warning
from test_field_v46_abort_meta import lease_demo as lease_demo  # noqa: PLC0414 - shared pytest fixture


def storage(monkeypatch, n, *, partial=11, refused=1):
    """Cut the warning's own append after `partial` characters, then refuse the next appends (None: all)."""
    opened, hits = Path.open, []

    def faulty(file, mode="r", *args, **kwargs):
        if file.name != "events.jsonl" or "a" not in mode:
            return opened(file, mode, *args, **kwargs)
        if mode == "a" and not hits and n.events[-1]["event"] == LEASE_EVENT:
            hits.append("partial")
            handle = opened(file, mode, *args, **kwargs)
            write = handle.write

            def cut(text):
                write(text[:partial])
                raise OSError(errno.EIO, "write")

            handle.write = cut
            return handle
        if hits and (refused is None or hits.count("refused") < refused):
            hits.append("refused")
            raise OSError(errno.EIO, "open")
        return opened(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", faulty)
    return hits


def rows(n):
    """Every newline-terminated record of the log. None stands for a record that is not JSON."""
    raw = (n.out / "events.jsonl").read_bytes()
    assert raw.endswith(b"\n"), raw[-80:]
    out = []
    for line in raw.split(b"\n")[:-1]:
        try:
            out.append(json.loads(line))
        except ValueError:
            out.append(None)
    return out


def names(events):
    return [e["event"] for e in events]


def whole(n, events=None):
    """Memory and file agree line by line, with one warning, and the first and cached submission checks pass."""
    events = n.events if events is None else events
    assert rows(n) == events
    assert names(events).count(LEASE_EVENT) == 1
    first = mac_snapshot.snapshot(n.out.parent)
    assert first["submission"]["verified"], first["submission"]
    assert mac_snapshot.snapshot(n.out.parent, first["map_key"], first["log_key"])["submission"]["verified"]


def auto_stop(n):
    n._auto_stop_delay, n.create_timer = 2.5, Mock()


def destroy(n, monkeypatch):
    monkeypatch.setattr(Autopilot, "destroy_node", Mock(), raising=False)
    n.destroy_node()


def late_accept(n, kind="approach"):
    """Nav2 accepts a request the node had given up on. accepted() cancels it and logs late_goal_cancelled."""
    future, handle = Mock(), Mock(accepted=True)
    future.result.return_value = handle
    n._abandoned, n._req_kind = {future}, kind
    n.accepted(future)
    return handle


@pytest.mark.parametrize("partial", [1, 11, 54])
def test_p2e_two_failed_writes_then_abort_service_and_destroy(lease_demo, monkeypatch, partial):
    n, warning = lease_demo
    publish_warning(warning)
    auto_stop(n)
    hits = storage(monkeypatch, n, partial=partial)
    assert n.abort_service(None, SimpleNamespace()).success
    assert hits == ["partial", "refused"]
    whole(n)
    assert names(n.events)[-2:] == [LEASE_EVENT, "results_saved"] and n.create_timer.call_count == 1
    destroy(n, monkeypatch)
    whole(n)
    assert names(n.events).count("results_saved") == 1
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]


@pytest.mark.parametrize("partial", [1, 11, 54])
def test_p2e_late_goal_cancelled_follows_the_restored_warning(lease_demo, monkeypatch, partial):
    n, warning = lease_demo
    publish_warning(warning)
    hits = storage(monkeypatch, n, partial=partial)
    n.finish("aborted")
    assert hits == ["partial", "refused"] and "results_saved" not in names(n.events)
    late_accept(n).cancel_goal_async.assert_called_once_with()
    assert n.late_cancelled == 1 and names(n.events)[-2:] == [LEASE_EVENT, "late_goal_cancelled"]
    whole(n)
    destroy(n, monkeypatch)
    whole(n)


def test_p2e_unrecovered_storage_withholds_results_saved_and_auto_stop(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    auto_stop(n)
    with monkeypatch.context() as broken:
        hits = storage(broken, n, refused=None)
        assert n.abort_service(None, SimpleNamespace()).success
        assert hits[:2] == ["partial", "refused"]
        # The log is the complete record from before the warning. Nothing was joined to a fragment.
        assert rows(n) == [e for e in n.events if e["event"] != LEASE_EVENT]
        assert "results_saved" not in names(n.events)
        n.create_timer.assert_not_called()
        assert any("Auto-stop withheld" in str(call) for call in n.get_logger.return_value.error.call_args_list)
        assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]
    destroy(n, monkeypatch)
    whole(n)
    assert "results_saved" not in names(n.events)
    n.create_timer.assert_not_called()


def test_p2e_event_refused_by_storage_is_written_after_recovery(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    with monkeypatch.context() as broken:
        storage(broken, n, refused=None)
        n.finish("aborted")
        future, handle = Mock(), Mock(accepted=True)
        future.result.return_value = handle
        n._abandoned, n._req_kind = {future}, "approach"
        with pytest.raises(OSError, match="events.jsonl|open"):
            n.accepted(future)
        handle.cancel_goal_async.assert_called_once_with()
        assert rows(n) == [e for e in n.events if e["event"] not in (LEASE_EVENT, "late_goal_cancelled")]
    destroy(n, monkeypatch)
    assert names(n.events)[-2:] == [LEASE_EVENT, "late_goal_cancelled"]
    whole(n)


@pytest.fixture
def file_size_limit():
    """The process limit as it was. Restored whatever the test did."""
    saved = resource.getrlimit(resource.RLIMIT_FSIZE)
    yield saved
    resource.setrlimit(resource.RLIMIT_FSIZE, saved)


@pytest.mark.parametrize("extra", [1, 11, 54])
def test_p2e_file_size_limit_refuses_both_writes_then_recovers(lease_demo, monkeypatch, caplog, file_size_limit, extra):
    # Python ignores SIGXFSZ, so the kernel reports EFBIG instead of ending the process.
    assert signal.getsignal(signal.SIGXFSZ) is signal.SIG_IGN
    n, warning = lease_demo
    publish_warning(warning)
    auto_stop(n)
    soft, hard = file_size_limit
    log, calls, consume = n.out / "events.jsonl", [], run_policy.consume_lease_warning

    def bounded(node):
        # The limit spans the warning's own append and the immediate retry, and nothing else.
        if not calls:
            resource.setrlimit(resource.RLIMIT_FSIZE, (log.stat().st_size + extra, hard))
        calls.append(None)
        try:
            consume(node)
        finally:
            if len(calls) == 2:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    monkeypatch.setattr(run_policy, "consume_lease_warning", bounded)
    try:
        with caplog.at_level(logging.ERROR, logger=run_policy.logger.name):
            assert n.abort_service(None, SimpleNamespace()).success
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    refused = [r.exc_info[1].errno for r in caplog.records if r.name == run_policy.logger.name and r.exc_info]
    assert refused == [errno.EFBIG, errno.EFBIG] and len(calls) >= 2
    whole(n)
    assert names(n.events)[-2:] == [LEASE_EVENT, "results_saved"] and n.create_timer.call_count == 1
    destroy(n, monkeypatch)
    whole(n)
    assert names(n.events).count("results_saved") == 1
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]


def test_p2e_pending_warning_never_delays_the_stop_commands(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    hits = storage(monkeypatch, n, refused=0)
    run_policy.consume_lease_warning(n)
    assert hits == ["partial"] and not getattr(n, "_lease_warning_consumed", False)
    order, opened = [], Path.open
    for key, method in (("cancel", n.cancel), ("stop", n.stop.publish), ("zero", n.velocity.publish)):
        method.side_effect = lambda *_, name=key: order.append(name)

    def watch(file, mode="r", *args, **kwargs):
        if file.name == "events.jsonl":
            order.append("log")
        return opened(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watch)
    n.event("probe_before_finish")
    n.finish("aborted")
    assert order[:3] == ["cancel", "stop", "zero"] and "log" in order
    whole(n)


def test_p2e_events_after_a_failed_warning_keep_the_memory_order(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    with monkeypatch.context() as broken:
        storage(broken, n, partial=0, refused=None)
        run_policy.consume_lease_warning(n)
    assert names(n.events)[-1] == LEASE_EVENT and not getattr(n, "_lease_warning_consumed", False)
    n.event("probe_after_error")
    n.finish("aborted")
    whole(n)


@pytest.mark.parametrize("fault", ["none", "retried", "after_the_whole_line"])
def test_control_late_goal_cancelled_without_a_second_failure(lease_demo, monkeypatch, fault):
    n, warning = lease_demo
    publish_warning(warning)
    if fault != "none":
        storage(monkeypatch, n, partial=11 if fault == "retried" else 4096, refused=0)
    n.finish("aborted")
    late_accept(n).cancel_goal_async.assert_called_once_with()
    assert names(n.events)[-2:] == [LEASE_EVENT, "late_goal_cancelled"]
    whole(n)


def test_control_healthy_storage_arms_auto_stop_once(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    auto_stop(n)
    assert n.abort_service(None, SimpleNamespace()).success
    destroy(n, monkeypatch)
    whole(n)
    assert names(n.events)[-2:] == [LEASE_EVENT, "results_saved"] and n.create_timer.call_count == 1
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]


def test_control_diagnostics_off_appends_directly(lease_demo, monkeypatch):
    n, warning = lease_demo
    publish_warning(warning)
    n.run_meta_diagnostics_enabled = False
    n._lease_warning_pending = (0, b'{"never": "read"}\n')
    monkeypatch.setattr(run_policy, "_lease_reason", Mock(side_effect=AssertionError))
    monkeypatch.setattr(run_policy, "log_terminal_event", Mock(side_effect=AssertionError), raising=False)
    n.event("probe")
    assert rows(n) == n.events
    n.finish("aborted")
    destroy(n, monkeypatch)
    assert rows(n) == n.events and LEASE_EVENT not in names(n.events)
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]


def _terminal_case(n, name, monkeypatch):
    """Use the archived map, estimates and pre-finish journal in the field suite."""
    from test_field_v44_timeout_promote import row, terminal

    path = n.out.parent / name
    if path != n.out:
        current = n.out.parent / "current"
        current.unlink()
        n.out = n.out.rename(path)
        current.symlink_to(path)
    reason = "aborted" if name.endswith("212530") else "all_targets_found"
    if os.getenv("T51_FIX_RUNS"):
        import cv2
        import numpy as np
        import yaml

        src = Path(os.environ["T51_FIX_RUNS"]) / name
        mission = json.loads((src / "mission.json").read_bytes())
        assert mission["reason"] == reason
        targets = json.loads((src / "markers.json").read_bytes())
        meta = yaml.safe_load((src / "map.yaml").read_text())
        image = cv2.imread(str(src / "map.pgm"), cv2.IMREAD_GRAYSCALE)
        grid = np.flipud(np.where(image > 240, 0, np.where(image < 30, 100, -1))).astype(np.int8)
        n.grid_info = lambda: (grid, meta["resolution"], meta["origin"])
        lines = (src / "events.jsonl").read_bytes().splitlines(keepends=True)
        events = [json.loads(line) for line in lines]
        n.events = events[:names(events).index("finished")]
        (path / "events.jsonl").write_bytes(b"".join(lines[:len(n.events)]))
        n.started = next(e["time"] for e in n.events if e["event"] == "started")
        n.now = lambda: n.started + mission["elapsed_sec"]
    else:
        targets = [] if reason == "aborted" else [row(i, confirmed=True, x=2.0 + k) for k, i in enumerate((1, 723, 817))]
        for t in targets:
            n.event("target_confirmed", id=t["id"])
    n.tracks = terminal(path, targets).tracks
    if os.getenv("TB4_V46_BRIDGE_ARCHIVE"):
        from test_v46_lease_bridge import field5, produce

        produce(path, field5(), monkeypatch)
    else:
        publish_warning(path / (LEASE_EVENT + ".json"))
    return reason


@pytest.mark.parametrize("name", ["20261214_212530", "20261214_213440"])
@pytest.mark.parametrize("target", ["results_saved", "late_goal_cancelled"])
@pytest.mark.parametrize("extra", [1, 11, 54])
def test_t51fix_rlimit_after_warning(lease_demo, monkeypatch, file_size_limit, name, target, extra):
    """A real EFBIG after a successful warning must not corrupt the next late cancellation."""
    assert signal.getsignal(signal.SIGXFSZ) is signal.SIG_IGN
    n, _ = lease_demo
    reason = _terminal_case(n, name, monkeypatch)
    log, record, cuts = n.out / "events.jsonl", n.event, []

    def bounded(event, **fields):
        if event != target or cuts:
            return record(event, **fields)
        assert rows(n) == n.events and n.events[-1]["event"] == LEASE_EVENT
        resource.setrlimit(resource.RLIMIT_FSIZE, (log.stat().st_size + extra, file_size_limit[1]))
        try:
            record(event, **fields)
        except OSError as exc:
            cuts.append(exc.errno)
            raise
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, file_size_limit)

    n.event = bounded
    if target == "results_saved":
        auto_stop(n)
    n.finish(reason)
    if target == "late_goal_cancelled":
        with pytest.raises(OSError):
            late_accept(n)
    else:
        n.create_timer.assert_not_called()
    assert cuts == [errno.EFBIG]
    late_accept(n, "coverage").cancel_goal_async.assert_called_once_with()
    assert names(n.events)[-3:] == [LEASE_EVENT, target, "late_goal_cancelled"]
    assert n.events[-1]["kind"] == "coverage"
    whole(n)
    destroy(n, monkeypatch)
    whole(n)


@pytest.mark.parametrize("target", ["results_saved", "late_goal_cancelled", "action_result"])
@pytest.mark.parametrize("fault", ["eio", "short", "false_full_count", "after_warning_retry"])
def test_t51fix_destroy_recovers_last_event(lease_demo, monkeypatch, target, fault):
    n, warning = lease_demo
    publish_warning(warning)
    if target == "results_saved":
        auto_stop(n)
    if fault == "after_warning_retry":
        first = storage(monkeypatch, n, refused=0)
    opened, writes = Path.open, []

    def intercept(path, mode="r", *args, **kwargs):
        handle = opened(path, mode, *args, **kwargs)
        if path.name == "events.jsonl" and "a" in mode and n.events[-1]["event"] == target and not writes:
            write = handle.write

            def cut(raw):
                writes.append(write(raw[:11]))
                if fault == "short":
                    return writes[0]
                if fault == "false_full_count":
                    return len(raw)  # Only a read-back can detect this loss.
                raise OSError(errno.EIO, "injected write failure")

            handle.write = cut
        return handle

    monkeypatch.setattr(Path, "open", intercept)
    assert n.abort_service(None, SimpleNamespace()).success
    if target == "results_saved":
        n.create_timer.assert_not_called()
    else:
        try:
            if target == "late_goal_cancelled":
                late_accept(n)
            else:
                n.event(target, kind="coverage", status=5)
        except OSError:
            pass  # A synchronous caller can receive the error. The log still owes this line.
    if fault == "after_warning_retry":
        assert first == ["partial"]
    assert writes == [11] and names(n.events)[-2:] == [LEASE_EVENT, target]
    n.now = lambda: 700.  # Restoration must use the original serialized event.
    destroy(n, monkeypatch)
    whole(n)


@pytest.mark.parametrize("failure", ["once", "until_destroy", "permanent"])
def test_t51fix_warning_owed_before_stat(lease_demo, monkeypatch, failure):
    n, warning = lease_demo
    publish_warning(warning, unacquired_reason="first publication")
    auto_stop(n)
    order, errors = [], []
    for key, method in (("cancel", n.cancel), ("stop", n.stop.publish), ("zero", n.velocity.publish)):
        method.side_effect = lambda *_, name=key: order.append(name)
    read, stat = run_policy._lease_reason, Path.stat

    def parse(path):
        reason = read(path)
        if reason:
            order.append("parsed")
            path.unlink()  # Only the consumer's pending record can retain this payload.
        return reason

    def unavailable(path, *args, **kwargs):
        if path == n.out / "events.jsonl" and "parsed" in order and (failure != "once" or not errors):
            errors.append(errno.EIO)
            raise OSError(errno.EIO, "events.jsonl stat")
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(run_policy, "_lease_reason", parse)
        broken.setattr(Path, "stat", unavailable)
        assert n.abort_service(None, SimpleNamespace()).success
        assert errors and order == ["cancel", "stop", "zero", "parsed"]
        assert n.stop.publish.call_args.args[0].data is True
        twist = n.velocity.publish.call_args.args[0]
        assert all(getattr(v, axis) == 0 for v in (twist.linear, twist.angular) for axis in "xyz")
        if failure != "once":
            n.create_timer.assert_not_called()
            assert "results_saved" not in names(n.events)
        if failure == "permanent":
            destroy(n, monkeypatch)
    if failure == "permanent":
        assert "results_saved" not in names(rows(n)) and LEASE_EVENT not in names(rows(n))
        assert getattr(n, "_lease_warning_pending", None) is not None
        n.create_timer.assert_not_called()
        return
    destroy(n, monkeypatch)
    whole(n)
    assert next(e for e in n.events if e["event"] == LEASE_EVENT)["unacquired_reason"] == "first publication"
    expected = [LEASE_EVENT, "results_saved"] if failure == "once" else [LEASE_EVENT]
    assert names(n.events)[-len(expected):] == expected
    assert n.create_timer.call_count == int(failure == "once")


def test_t51fix_recover_without_sidecar_preserves_other_complete_rows(lease_demo, monkeypatch):
    n, _ = lease_demo
    n.finish("aborted")
    log = n.out / "events.jsonl"
    before = log.read_bytes()
    original = Path.open

    def fail(path, mode="r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if path == log and "a" in mode:
            write = stream.write

            def cut(raw):
                write(raw[:11])
                raise OSError(errno.EIO, "torn last record")

            stream.write = cut
        return stream

    with monkeypatch.context() as broken:
        broken.setattr(Path, "open", fail)
        with pytest.raises(OSError):
            n.event("action_result", kind="coverage", status=5)
    other = b'{"event":"external"}\n'
    with log.open("ab") as stream:
        stream.write(other)
    destroy(n, monkeypatch)
    assert log.read_bytes() == before + other + (json.dumps(n.events[-1]) + "\n").encode()


@pytest.fixture
def abort_run(lease_demo, monkeypatch, auto):
    """Replay 212530 through the approved arm and the real offline T39 producer."""
    from test_v46_integration import enable, params

    n, _ = lease_demo
    small_grid = n.grid_info
    _terminal_case(n, "20261214_212530", monkeypatch)
    enable(n, params(TB4_CPP_VIS=os.getenv("TB4_CPP_VIS", "0")))
    auto_stop(n)
    if not auto:
        n._auto_stop_delay = 0
    order, record = [], n.event
    for key, method in (("cancel", n.cancel), ("stop", n.stop.publish), ("zero", n.velocity.publish)):
        method.side_effect = lambda *_, name=key: order.append(name)

    def observe(event, **fields):
        order.append(event)
        return record(event, **fields)

    n.event = observe
    return n, order, small_grid


def _first_abort(n, order):
    # Turn a propagated storage error into evidence of the first call's command order.
    errors = []
    try:
        reply = n.abort_service(None, SimpleNamespace())
    except OSError as exc:
        errors.append(exc.errno)
    assert order[:3] == ["cancel", "stop", "zero"], (order, errors)
    assert not errors and reply.success and n.finished
    assert n.stop.publish.call_args.args[0].data is True
    twist = n.velocity.publish.call_args.args[0]
    assert all(getattr(v, axis) == 0 for v in (twist.linear, twist.angular) for axis in "xyz")


def _check_repeated_abort(n, start, monkeypatch, armed):
    first = n.events[start:]
    assert names(first)[:2] == ["demo_metrics", "finished"]
    assert first[0]["scan_angular"] == n.scan_w and first[0]["blocked_zones"] == len(n.blocked.zones)
    assert first[1]["reason"] == "aborted"
    assert names(first)[-1] == ("results_saved" if armed else LEASE_EVENT)
    assert n.abort_service(None, SimpleNamespace()).success
    destroy(n, monkeypatch)
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]
    assert n.create_timer.call_count == int(armed)
    assert n.events[start:] == first
    whole(n)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("extra", [0, 1, 11, 54])
def test_t51fix2_limit_before_abort(abort_run, file_size_limit, monkeypatch, extra):
    """A real process-wide limit from before abort_service through its return, with no write stub."""
    n, order, small_grid = abort_run
    assert signal.getsignal(signal.SIGXFSZ) is signal.SIG_IGN
    # The original PGM exceeds the entire 212530 journal. Isolate the log fault
    # from an independent image failure; the metrics-only cases use the original map.
    n.grid_info = small_grid
    if not os.getenv("T51_FIX_RUNS"):
        n.event("fixture_history", text="x" * 16384)
        order.clear()
    log = n.out / "events.jsonl"
    before, start = log.read_bytes(), len(n.events)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (len(before) + extra, file_size_limit[1]))
        _first_abort(n, order)
        assert log.read_bytes() == before
        assert "results_saved" not in names(n.events[start:])
        n.create_timer.assert_not_called()
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, file_size_limit)
    _check_repeated_abort(n, start, monkeypatch, armed=False)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("fault", [0, 1, 11, 54, "eio", "short", "healthy"])
def test_t51fix2_metrics_only(abort_run, file_size_limit, monkeypatch, auto, fault):
    """A transient error may release the timer only after the entire batch is readable."""
    n, order, _ = abort_run
    log = n.out / "events.jsonl"
    start, hits = len(n.events), []
    opened, record = Path.open, n.event

    def bounded(event, **fields):
        if event != "demo_metrics":
            return record(event, **fields)
        hits.append(event)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (log.stat().st_size + fault, file_size_limit[1]))
            return record(event, **fields)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, file_size_limit)

    def faulty(path, mode="r", *args, **kwargs):
        handle = opened(path, mode, *args, **kwargs)
        if path == log and "a" in mode and not hits and n.events[-1]["event"] == "demo_metrics":
            write = handle.write

            def cut(raw):
                hits.append(write(raw[:11]))
                if fault == "short":
                    return hits[0]
                raise OSError(errno.EIO, "demo_metrics")

            handle.write = cut
        return handle

    def arm(*args, **kwargs):
        assert names(n.events)[-2:] == [LEASE_EVENT, "results_saved"]
        assert rows(n) == n.events
        return Mock()

    n.create_timer.side_effect = arm
    if isinstance(fault, int):
        n.event = bounded
    elif fault != "healthy":
        monkeypatch.setattr(Path, "open", faulty)
    _first_abort(n, order)
    assert len(hits) == int(fault != "healthy")
    whole(n)
    _check_repeated_abort(n, start, monkeypatch, armed=auto)


@pytest.mark.parametrize("auto", [False, True])
def test_t51fix2_cancel_direct_turn_once(abort_run, monkeypatch, auto):
    """The real cancel path also retires the NFLB turn timer and velocity brake."""
    n, order, _ = abort_run
    start = len(n.events)
    n.goal, n._nflb_direct_turn = None, {"active": True}
    n._nflb_sweep_active = True
    n._nflb_turn_timer = timer = Mock()
    n.recovery_pub = None

    def cancel():
        order.append("cancel")
        type(n).cancel(n)

    n.cancel.side_effect = cancel
    _first_abort(n, order)
    assert n._nflb_direct_turn is None and not n._nflb_sweep_active
    timer.cancel.assert_called_once_with()
    _check_repeated_abort(n, start, monkeypatch, armed=auto)


def _abort_reply(n):
    """Keep probing after a callback exception, distinct from an explicit failure reply."""
    try:
        return n.abort_service(None, SimpleNamespace())
    except (OSError, RuntimeError) as exc:
        return SimpleNamespace(success=None, message=repr(exc))


def _saved_once(n, start, auto, monkeypatch):
    assert n.finished and getattr(n, "_submission_done", False)
    assert n._stop_cancelled and n._stop_pub_sent and n._stop_vel_sent
    assert _abort_reply(n).success is True
    whole(n)
    destroy(n, monkeypatch)
    whole(n)
    emitted = names(n.events[start:])
    assert emitted.count("demo_metrics") == emitted.count("finished") == 1
    assert emitted.count("results_saved") == n.create_timer.call_count == int(auto)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("fault", ["eio", "runtime"])
def test_t51fix3_logger_once(abort_run, monkeypatch, auto, fault):
    n, order, _ = abort_run
    start, hits = len(n.events), []

    def info(message, *args, **kwargs):
        if not hits and "demo_metrics" in message:
            hits.append(message)
            if fault == "eio":
                raise OSError(errno.EIO, "logger")
            raise RuntimeError("logger")

    n.get_logger.return_value.info.side_effect = info
    first = _abort_reply(n)
    second = _abort_reply(n)
    assert len(hits) == 1 and order[:3] == ["cancel", "stop", "zero"]
    assert first.success is True and second.success is True, (first, second)
    _saved_once(n, start, auto, monkeypatch)
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("fault", ["goal", "stop", "zero"])
def test_t51fix3_resume_stop_stage(abort_run, monkeypatch, auto, fault):
    n, _, _ = abort_run
    start, attempts, delivered = len(n.events), [], []
    stages = ["goal", "stop", "zero"]

    def send(stage):
        attempts.append(stage)
        if stage == fault and attempts.count(stage) == 1:
            raise RuntimeError(stage)
        delivered.append(stage)

    n.goal = Mock()
    n.goal.cancel_goal_async.side_effect = lambda: send("goal")
    n.cancel.side_effect = lambda: type(n).cancel(n)
    n.stop.publish.side_effect = lambda msg: send("stop")
    n.velocity.publish.side_effect = lambda msg: send("zero")
    first = _abort_reply(n)
    flags = [getattr(n, k, False) for k in ("_stop_cancelled", "_stop_pub_sent", "_stop_vel_sent")]
    assert attempts == stages and delivered == [s for s in stages if s != fault]
    assert not getattr(n, "_submission_done", False) and not n.create_timer.called
    second = _abort_reply(n)
    assert attempts == [*stages, fault] and sorted(delivered) == sorted(stages)
    assert flags == [s != fault for s in stages]
    assert first.success is False and second.success is True, (first, second)
    _saved_once(n, start, auto, monkeypatch)
    assert attempts == [*stages, fault] and n.cancel.call_count == 1 + int(fault == "goal")
    assert n.stop.publish.call_args.args[0].data is True
    twist = n.velocity.publish.call_args.args[0]
    assert all(getattr(v, axis) == 0 for v in (twist.linear, twist.angular) for axis in "xyz")


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("filename", ["mission.json.tmp", "markers.csv", "markers.json"])
def test_t51fix3_resume_submission(abort_run, monkeypatch, auto, failures, filename):
    n, _, _ = abort_run
    start, opened, writes = len(n.events), Path.open, []

    def limited(path, mode="r", *args, **kwargs):
        stream = opened(path, mode, *args, **kwargs)
        if path == n.out / filename and "w" in mode:
            write = stream.write

            def cut(raw):
                writes.append(write(raw[:3]))
                raise OSError(errno.EIO, filename)

            stream.write = cut
        return stream

    with monkeypatch.context() as broken:
        broken.setattr(Path, "open", limited)
        replies = []
        for _ in range(failures):
            replies.append(_abort_reply(n))
            assert not getattr(n, "_submission_done", False)
            assert "results_saved" not in names(n.events[start:]) and not n.create_timer.called
    restored = _abort_reply(n)
    assert writes == [3] * failures and all(r.success is False and r.message for r in replies), replies
    assert restored.success is True, restored
    _saved_once(n, start, auto, monkeypatch)
    assert [m.call_count for m in (n.cancel, n.stop.publish, n.velocity.publish)] == [1, 1, 1]


@pytest.fixture(scope="module", params=[
    ("20261214_212530", (468, 357), 167091), ("20261214_213440", (511, 263), 134408),
], ids=["212530", "213440"])
def limit_scene(request):
    """Without archives, reproduce both the PGM size and the PNG's position between the limits."""
    from bisect import bisect_left

    import cv2
    import numpy as np
    from osp_tb4.core import annotated_map_image

    name, shape, size = request.param
    if os.getenv("T51_FIX_RUNS"):
        return name, size, None
    grid = np.zeros(shape, dtype=np.int8)
    noise = np.random.default_rng(51).choice([-1, 0, 100], size=shape).astype(np.int8)

    def preview_size(rows):
        grid.fill(0)
        grid[:rows] = noise[:rows]
        preview = annotated_map_image(grid, 0.1, [0.0, 0.0, 0.0], [])
        ok, png = cv2.imencode(".png", preview)
        assert ok
        return png.size

    rows = bisect_left(range(shape[0] + 1), 102_000, key=preview_size)
    assert 94_000 < preview_size(rows) < 117_000
    return name, size, grid


@pytest.fixture
def limit_run(lease_demo, limit_scene, monkeypatch, auto):
    from test_v46_integration import enable, params

    n, _ = lease_demo
    name, size, grid = limit_scene
    _terminal_case(n, name, monkeypatch)
    if grid is not None:
        n.grid_info = lambda: (grid, 0.1, [0.0, 0.0, 0.0])
    enable(n, params(TB4_CPP_VIS=os.getenv("TB4_CPP_VIS", "0")))
    auto_stop(n)
    if not auto:
        n._auto_stop_delay = 0
    return n, size


def _abort_at_limit(n, limit, original):
    assert signal.getsignal(signal.SIGXFSZ) is signal.SIG_IGN
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, original[1]))
    try:
        return _abort_reply(n)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, original)


def _image_refused(n, reply, filename, start):
    assert reply.success is False and filename in reply.message, reply
    assert not getattr(n, "_submission_done", False)
    assert "results_saved" not in names(n.events[start:])
    n.create_timer.assert_not_called()


def _check_complete_pgm(n, size, start, auto, monkeypatch):
    import cv2
    import numpy as np
    from osp_tb4.core import occupancy_to_pgm

    pgm = n.out / "map.pgm"
    assert pgm.stat().st_size == size
    assert np.array_equal(cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED), occupancy_to_pgm(n.grid_info()[0]))
    _saved_once(n, start, auto, monkeypatch)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("cut", [None, 1, 54, 4096], ids=["120k", "minus1", "minus54", "minus4096"])
def test_t51fix4_partial_pgm_retry(limit_run, file_size_limit, auto, cut, monkeypatch):
    n, size = limit_run
    start = len(n.events)
    first = _abort_at_limit(n, 94_000, file_size_limit)
    partial = _abort_at_limit(n, 120_000 if cut is None else size - cut, file_size_limit)
    state = (n._submission_done, n.create_timer.call_count, "results_saved" in names(n.events[start:]))
    restored = _abort_reply(n)
    assert partial.success is False and "map.pgm" in partial.message, (first, partial, restored)
    assert first.success is False and "map.pgm" in first.message
    assert state == (False, 0, False) and restored.success is True
    _check_complete_pgm(n, size, start, auto, monkeypatch)


@pytest.mark.parametrize("auto", [False, True])
def test_control_fix4_exact_pgm_size(limit_run, file_size_limit, auto, monkeypatch):
    n, size = limit_run
    start = len(n.events)
    assert _abort_at_limit(n, 94_000, file_size_limit).success is False
    n.create_timer.assert_not_called()
    assert _abort_at_limit(n, size, file_size_limit).success is True
    _check_complete_pgm(n, size, start, auto, monkeypatch)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("filename,damage", [
    ("map_with_markers.png", "signature"), ("map_with_markers.png", "iend"),
    ("map_with_markers.png", "shape"), ("map_with_markers.png", "pixel"), ("map.pgm", "pixel"),
])
def test_t51fix4_corrupt_image_retry(abort_run, auto, filename, damage, monkeypatch):
    import cv2

    n, _, small_grid = abort_run
    n.grid_info = small_grid
    start, write = len(n.events), cv2.imwrite

    def corrupt(path, image):
        if Path(path).name != filename:
            return write(path, image)
        if damage == "shape":
            return write(path, image[:-1])
        if damage == "pixel":
            altered = image.copy()
            altered[0, 0] = 0 if image.flat[0] else 254
            return write(path, altered)
        path = Path(path)
        if damage == "signature":
            # The wrong container still decodes to exactly the intended pixels.
            ok, bmp = cv2.imencode(".bmp", image)
            assert ok
            path.write_bytes(bmp.tobytes())
        else:
            assert write(str(path), image)
            path.write_bytes(path.read_bytes()[:-12])  # Remove the entire IEND chunk.
        return True

    with monkeypatch.context() as broken:
        broken.setattr(cv2, "imwrite", corrupt)
        _image_refused(n, _abort_reply(n), filename, start)
    assert _abort_reply(n).success is True
    _saved_once(n, start, auto, monkeypatch)



def _tick4_interrupt(n, stage):
    n.cancel.side_effect = lambda: type(n).cancel(n)
    method = {"stop": n.stop.publish, "zero": n.velocity.publish}.get(stage)
    if method is None:
        method = n.goal.cancel_goal_async

    def fail_once(*_):
        method.side_effect = None
        raise RuntimeError(stage)

    method.side_effect = fail_once
    reply = _abort_reply(n)
    assert reply.success is False and not getattr(n, "_submission_done", False), reply


@pytest.mark.parametrize("stage", ["stop", "zero"])
@pytest.mark.parametrize("accept_before_retry", [True, False])
def test_t51fix4_tick_blocks_planned_spin_and_cancels_late_handle(lease_demo, stage, accept_before_retry):
    n, warning = lease_demo
    publish_warning(warning)
    n.now = lambda: 97.
    n._pose = lambda: (0., 0., -0.81)
    n.tracks, n.action_kind, n.sweep_queue = {}, "coverage", []
    n.hang_after = n.observe_until = n.map_version = 0
    n.scan_w, n.camera_width_px, n.camera_height_px = 0.4, 1280, 720
    n.pending = n.abeam_glance = n.perimeter_scan = n.nflb_fast_scan_turn_enabled = False
    n._req_future = n.goal = n.rec = n.robot_offline_since = n.nav_down_since = None
    n.furniture_dwell = n.furniture_goal = n.perimeter_goal = None
    n._watch_dead_end = n._robot_offline = lambda: False
    n.nav, n.spin, n._abandoned = Mock(), Mock(), set()
    n.nav.server_is_ready.return_value = True
    n._nflb = SimpleNamespace(arrival_scan_headings=Mock(return_value=[-1.6]), replan_count=0, seen_face_bins=())
    assert n._compute_nflb_arrival_headings(None) == [-1.6]
    assert n.sweep_queue == [("scan", -1.6)]
    _tick4_interrupt(n, stage)
    n.tick()

    # A previously sent request can still deliver an accepted handle even when
    # this tick was correctly suppressed. Exercise the real acceptance callback.
    future, handle = n.spin.send_goal_async.return_value, Mock(accepted=True)
    future.result.return_value = handle
    if accept_before_retry:
        n.accepted(future)
    assert _abort_reply(n).success is True
    if not accept_before_retry:
        n.accepted(future)
    assert _abort_reply(n).success is True
    n.spin.send_goal_async.assert_not_called()
    handle.cancel_goal_async.assert_called_once_with()
    whole(n)


@pytest.mark.parametrize("auto", [False, True])
def test_t51fix4_requested_start_keeps_stop_asserted(abort_run, auto, monkeypatch):
    n, _, _ = abort_run
    start, now = len(n.events), n.now()
    n.now = lambda: now
    n.started, n.goal, n.tracks = None, None, {}
    n.requested = n.navigation_readiness.ready = True
    n.nav, n.spin = Mock(), Mock()
    n.nav.server_is_ready.return_value = n.spin.server_is_ready.return_value = True
    n.robot = lambda: (0., 0.)
    n.last_clock, n.last_status, n.observe_until = -1., now, now + 1.
    n.marker_reacquire = n.pending = False
    _tick4_interrupt(n, "zero")
    Autopilot.tick(n)
    assert _abort_reply(n).success is True
    _saved_once(n, start, auto, monkeypatch)
    assert n.started is None and "started" not in names(n.events[start:])
    assert [call.args[0].data for call in n.stop.publish.call_args_list] == [True]


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("stage", ["goal", "stop", "zero"])
def test_t51fix4_deadline_keeps_212530_aborted(abort_run, auto, stage, monkeypatch):
    from test_field_v44_timeout_promote import read_outputs, row, terminal

    n, _, _ = abort_run
    if not os.getenv("T51_FIX_RUNS"):
        n.tracks = terminal(n.out, [row(817), row(723)]).tracks
    assert {817, 723} <= n.tracks.keys() and n.timeout_promote_candidates
    start, deadline = len(n.events), n.started + n.limit
    n.goal, n.last_clock = Mock(), -1.
    n.robot = lambda: (0., 0.)
    n.now = lambda: deadline - .05
    _tick4_interrupt(n, stage)
    n.now = lambda: deadline + .05
    Autopilot.tick(n)
    assert _abort_reply(n).success is True
    _saved_once(n, start, auto, monkeypatch)
    markers, csv, events, _ = read_outputs(n)
    assert json.loads((n.out / "mission.json").read_text())["reason"] == "aborted"
    assert [e["reason"] for e in events[start:] if e["event"] == "finished"] == ["aborted"]
    assert not csv and not any(m.get("timeout_promoted") for m in markers)
    assert "timeout_candidate_promoted" not in names(events[start:])


def test_t51fix4_retry_cancels_replacement_goal_once(lease_demo):
    n, warning = lease_demo
    publish_warning(warning)
    old, replacement = Mock(), Mock()
    n.goal = old
    _tick4_interrupt(n, "zero")
    old.cancel_goal_async.assert_called_once_with()
    n.goal = replacement
    assert _abort_reply(n).success is True
    assert _abort_reply(n).success is True
    old.cancel_goal_async.assert_called_once_with()
    replacement.cancel_goal_async.assert_called_once_with()
    whole(n)


def test_t51fix4_cancel_replacement_even_if_old_cancel_failed(lease_demo):
    n, warning = lease_demo
    publish_warning(warning)
    old, new = Mock(), Mock()
    n.goal = old
    _tick4_interrupt(n, "goal")
    old.cancel_goal_async.side_effect = RuntimeError("old request")
    n.goal = new
    failed = _abort_reply(n)
    assert failed.success is False
    new.cancel_goal_async.assert_called_once_with()
    old.cancel_goal_async.side_effect = None
    assert _abort_reply(n).success is True
    assert old.cancel_goal_async.call_count == 3
    new.cancel_goal_async.assert_called_once_with()
    whole(n)


def test_t51fix4_send_rechecks_after_clock_callback(lease_demo):
    n, warning = lease_demo
    publish_warning(warning)
    clock, client = n.now, Mock()

    def interrupt():
        n.now = clock
        assert _abort_reply(n).success is True
        return clock()

    n.now = interrupt
    Autopilot.send(n, client, object(), "coverage")
    client.send_goal_async.assert_not_called()
    assert not n.pending and n.cancel_requested


def test_control_fix4_release_evidence_and_late_cancel_retry(lease_demo):
    n, warning = lease_demo
    publish_warning(warning)
    n._req_kind = "scan"
    n.goal = None
    _tick4_interrupt(n, "zero")
    run_policy.observe_stop(n, SimpleNamespace(data=True))
    n.stop.publish.assert_called_once()
    run_policy.observe_stop(n, SimpleNamespace(data=False))
    assert [c.args[0].data for c in n.stop.publish.call_args_list] == [True, True]
    later, pending = Mock(), Mock()
    n._req_future, n.pending = pending, True
    handle = later.result.return_value
    handle.accepted = True
    handle.cancel_goal_async.side_effect = [RuntimeError("late"), None]
    n.accepted(later)
    assert n._req_future is pending and n.pending
    n._req_kind = "coverage"
    n.tick()
    assert n.late_cancelled == names(rows(n)).count("late_goal_cancelled") == 1
    assert LEASE_EVENT not in names(rows(n))
    n.accepted(later)
    assert handle.cancel_goal_async.call_count == 2
    assert _abort_reply(n).success is True
    assert n.stop.publish.call_count == 2 and n.velocity.publish.call_count == 2
    response = n.start_service(None, SimpleNamespace())
    assert response.success is False
    _check_late_record(n, 0, 1)
    whole(n)


def _check_late_record(n, start, at_metrics):
    assert n.late_cancelled == 1
    for records in (n.events[start:], rows(n)[start:]):
        assert [e["kind"] for e in records if e["event"] == "late_goal_cancelled"] == ["scan"]
        assert [e["late_goals_cancelled"] for e in records if e["event"] == "demo_metrics"] == [at_metrics]


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("abandoned", [False, True])
@pytest.mark.parametrize("route", ["tick", "abort"])
@pytest.mark.parametrize("failures", [0, 1, 2], ids=["immediate", "retry1", "retry2"])
@pytest.mark.parametrize("write_error", [False, True])
def test_t51fix5_late_retry(abort_run, monkeypatch, auto, submitted, abandoned, route, failures, write_error):
    n, _, _ = abort_run
    start, active = len(n.events), Mock()
    n.goal, n.action_kind = active, "coverage"
    n.cancel.side_effect = lambda: type(n).cancel(n)
    if submitted:
        assert _abort_reply(n).success is True
    else:
        _tick4_interrupt(n, "zero")
    active.cancel_goal_async.assert_called_once_with()
    future, handle = Mock(), Mock(accepted=True)
    n._req_kind, n._req_future = "scan", Mock() if abandoned else future
    n._abandoned = {future} if abandoned else set()
    future.result.return_value = handle
    handle.cancel_goal_async.side_effect = [RuntimeError("late")] * failures + [None]
    opened, cuts = Path.open, []

    def intercept(path, mode="r", *args, **kwargs):
        stream = opened(path, mode, *args, **kwargs)
        if path == n.out / "events.jsonl" and mode == "a" and not cuts:
            write = stream.write

            def cut(raw):
                if "late_goal_cancelled" in raw:
                    cuts.append(write(raw[:11]))
                    raise OSError(errno.EIO, "late event")
                return write(raw)

            stream.write = cut
        return stream

    if write_error:
        monkeypatch.setattr(Path, "open", intercept)
    if submitted and write_error and not failures:
        with pytest.raises(OSError, match="late event"):
            n.accepted(future)
    else:
        n.accepted(future)
    n._req_kind = "approach"
    for _ in range(failures):
        assert n.late_cancelled == 0
        if route == "tick":
            n.tick()
        else:
            _abort_reply(n)
    assert n.late_cancelled == 1
    if not write_error:
        assert names(rows(n)[start:]).count("late_goal_cancelled") == 1
    # Replayed callbacks and both retry paths must not resubmit a successful cancel.
    n.accepted(future)
    n.tick()
    assert _abort_reply(n).success is True
    assert handle.cancel_goal_async.call_count == failures + 1
    active.cancel_goal_async.assert_called_once_with()
    # Metrics are a snapshot. An earlier completed submission must stay unchanged.
    _check_late_record(n, start, int(not submitted))
    assert cuts == ([11] if write_error else [])
    assert n.create_timer.call_count == int(auto)
    destroy(n, monkeypatch)
    _check_late_record(n, start, int(not submitted))
    whole(n)


@pytest.mark.parametrize("route", ["tick", "abort"])
def test_t51fix5_independent_late_handles(lease_demo, route):
    n, warning = lease_demo
    publish_warning(warning)
    assert _abort_reply(n).success is True
    scan, nav = Mock(), Mock()
    for request, kind, faults in ((scan, "scan", 1), (nav, "coverage", 2)):
        n._req_kind = kind
        request.result.return_value.accepted = True
        request.result.return_value.cancel_goal_async.side_effect = [RuntimeError(kind)] * faults + [None]
        n.accepted(request)
    for expected in (["scan"], ["scan", "coverage"]):
        if route == "tick":
            n.tick()
        else:
            _abort_reply(n)
        assert n.late_cancelled == len(expected)
        assert [e["kind"] for e in rows(n) if e["event"] == "late_goal_cancelled"] == expected
    n.accepted(scan)
    n.accepted(nav)
    assert [req.result.return_value.cancel_goal_async.call_count for req in (scan, nav)] == [2, 3]
    whole(n)
