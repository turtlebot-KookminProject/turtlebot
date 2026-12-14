"""T42-R2 P2-E reproductions: no event may be joined to an unfinished lease warning line.

Tests named test_p2e_* fail on d9f70854. Tests named test_control_* hold on both versions.
"""

import errno
import json
import logging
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


def late_accept(n):
    """Nav2 accepts a request the node had given up on. accepted() cancels it and logs late_goal_cancelled."""
    future, handle = Mock(), Mock(accepted=True)
    future.result.return_value = handle
    n._abandoned, n._req_kind = {future}, "approach"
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
    monkeypatch.setattr(run_policy, "log_behind_warning", Mock(side_effect=AssertionError), raising=False)
    n.event("probe")
    assert rows(n) == n.events
    n.finish("aborted")
    destroy(n, monkeypatch)
    assert rows(n) == n.events and LEASE_EVENT not in names(n.events)
    assert mac_snapshot.snapshot(n.out.parent)["submission"]["verified"]
