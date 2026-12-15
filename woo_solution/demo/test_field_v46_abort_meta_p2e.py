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
