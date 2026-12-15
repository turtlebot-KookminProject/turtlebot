"""Field diagnostics and terminal writes. Never feed diagnostics back into confirmation."""

import errno
import json
import logging
import math
import os
import stat
from copy import deepcopy

logger = logging.getLogger(__name__)
LEASE_WARNING = "backup_safety_lease_unacquired"
MAX_WARNING_BYTES = 16 * 1024


def terminal_reason(node, reason):
    """Latch the first exit before any command, callback or submission can fail."""
    if getattr(node, "_terminal_reason", None) is None:
        node._terminal_reason = reason
        node._terminal_handles = {}
        node._terminal_cancelled = set()
        node._terminal_late_kinds = {}
    return node._terminal_reason


def cancel_targets(node, late=None):
    """Keep failed cancellations retryable even when another request takes ownership."""
    for handle in (late, getattr(node, "goal", None), getattr(node, "_active_goal_handle", None)):
        if handle is not None:
            node._terminal_handles[id(handle)] = handle
    failure = None
    for key, handle in tuple(node._terminal_handles.items()):
        if key in node._terminal_cancelled or (late is not None and handle is not late):
            continue
        # Reserve through synchronous callbacks. Keep the handle alive to prevent id reuse.
        node._terminal_cancelled.add(key)
        try:
            handle.cancel_goal_async()
        except Exception as exc:
            node._terminal_cancelled.remove(key)
            if late is not None:
                logger.exception("Late goal cancellation deferred to the next stop attempt")
                return
            # A stale handle must not prevent cancellation of a replacement.
            logger.debug("Goal cancellation still outstanding", exc_info=True)
            failure = exc
        else:
            # Journal errors must never undo a successfully dispatched cancellation.
            if key in node._terminal_late_kinds:
                node.late_cancelled = getattr(node, "late_cancelled", 0) + 1
                node.event("late_goal_cancelled", kind=node._terminal_late_kinds.pop(key))
    if failure is not None:
        raise failure


def late_request(node, future):
    """Retire a pending or abandoned request without installing a new navigation owner."""
    current = getattr(node, "_req_future", None)
    if current is None or current is future:
        node._req_future = None
        node.pending = False
    getattr(node, "_abandoned", set()).discard(future)
    try:
        handle = future.result()
    except Exception:
        logger.exception("Terminal request did not return a goal")
        return
    if handle is None or not handle.accepted or id(handle) in node._terminal_cancelled:
        return
    if id(handle) not in node._terminal_handles:
        node._terminal_late_kinds[id(handle)] = getattr(node, "_req_kind", None) or getattr(node, "action_kind", None)
    cancel_targets(node, handle)


def maintain_stop(node):
    """Retry outstanding safety commands without restarting the planner or the writer."""
    if getattr(node, "_terminal_stopping", False):
        return
    try:
        stop_once(node)
    except Exception:
        logger.exception("Terminal command still pending")


def observe_stop(node, msg):
    if not msg.data and getattr(node, "_terminal_reason", None) is not None:
        node._stop_pub_sent = False
        maintain_stop(node)


def stop_once(node):
    """Attempt all three stages, retrying only commands that did not complete."""
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool

    if not hasattr(node, "_stop_cancelled"):
        node._stop_cancelled = node._stop_pub_sent = node._stop_vel_sent = False
        node._submission_done = False
    node._terminal_log = True
    # A synchronous cancellation callback can report events or request another abort.
    node._terminal_stopping = True
    try:
        try:
            if not node._stop_cancelled:
                node.cancel()
                node._stop_cancelled = True
            cancel_targets(node)
        finally:
            try:
                if not node._stop_pub_sent:
                    node.stop.publish(Bool(data=True))
                    node._stop_pub_sent = True
            finally:
                if not node._stop_vel_sent:
                    node.velocity.publish(Twist())
                    node._stop_vel_sent = True
    finally:
        node._terminal_stopping = False
        # A failed sibling must not strand successful cancellations or advance the lease warning.
        if getattr(node, "_lease_warning_pending", None) is not None:
            consume_lease_warning(node, queued_only=True)


def abort(node, response):
    """Return success only after the parent has completed the submission."""
    response.success = False
    response.message = "Stop in progress. Results not saved yet"
    if getattr(node, "_abort_active", False) or getattr(node, "_terminal_stopping", False):
        return response
    node._abort_active = True
    try:
        if getattr(node, "_submission_done", False):
            stop_once(node)
        node._finish_from_callback("aborted")
    except Exception as exc:
        logger.exception("Abort failed during stop or submission")
        failed = getattr(node, "_failed_submission_image", None) or "results"
        response.message = f"Stop or submission failed ({type(exc).__name__}). Could not save {failed}"
        return response
    finally:
        node._abort_active = False
    if getattr(node, "_submission_done", False):
        response.success, response.message = True, "Stopped and saved current results"
    else:
        failed = getattr(node, "_failed_submission_image", None) or "current results"
        response.message = f"Stopped but failed to save {failed}"
    return response


def begin_submission(node, reason):
    """Keep the mission terminal and its reason stable across interrupted file writes."""
    reason = terminal_reason(node, reason)
    stop_once(node)
    node._failed_submission_image = None
    if not hasattr(node, "_submission_reason"):
        node.finished = True
        node.event("finished", reason=reason)
        node._submission_reason = reason
    return node._submission_reason


def verify_image(node, filename, image, reason):
    """OpenCV can report success after a short PGM write. Verify the closed file."""
    import cv2
    import numpy as np

    path = node.out / filename
    try:
        raw = path.read_bytes()
        if filename == "map.pgm":
            height, width = image.shape
            header = f"P5\n{width} {height}\n255\n".encode("ascii")
            valid = (raw.startswith(header) and len(raw) == len(header) + width * height
                     and raw[len(header):] == image.tobytes())
        else:
            valid = (raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"\x00\x00\x00\x00IEND\xae\x42\x60\x82")
                     and np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), image))
    except (OSError, cv2.error):
        valid = False
    if not valid:
        node._failed_submission_image = filename
        node.event("submission_image_write_failed", file=filename, reason=reason)
        raise OSError(errno.EIO, "Incomplete or inconsistent submission image", filename)


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate lease warning field")
    return data


def _reject_constant(token):
    raise ValueError(f"invalid JSON number: {token}")


def _finite_numbers(value):
    if isinstance(value, dict):
        return all(_finite_numbers(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_numbers(item) for item in value)
    return not isinstance(value, (int, float)) or math.isfinite(value)


def _line(data):
    return (json.dumps(data) + "\n").encode()


def _lease_reason(path):
    # The producer replaces this file atomically. Never follow a link or wait for a pipe.
    if not stat.S_ISREG(path.lstat().st_mode):
        return None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= MAX_WARNING_BYTES:
            return None
        raw = os.read(fd, MAX_WARNING_BYTES + 1)
        if len(raw) != info.st_size:
            return None
    finally:
        os.close(fd)
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
    if not isinstance(data, dict) or not _finite_numbers(data):
        return None
    reason = data.get("unacquired_reason")
    if (not isinstance(reason, str) or not reason.strip()
            or data.get("backup_limit_active") is not True or data.get("acquired") is not False
            or data.get("original", False) is not None or data.get("robot_safety_override", False) is not None):
        return None
    return reason


def _rows(data):
    return [row + b"\n" for row in data.split(b"\n")[:-1]]


def _owed(path, offset, queued):
    """Return the queued lines the log still lacks, after cutting off our own unfinished line.

    Never truncate another event: only a trailing fragment of the next owed line is removed.
    """
    try:
        with path.open("rb") as stream:
            if offset:
                stream.seek(offset - 1)
                if stream.read(1) != b"\n":
                    raise OSError(errno.EIO, "events.jsonl append offset is no longer a line boundary")
            tail = stream.read()
    except FileNotFoundError:
        if offset:
            raise
        tail = b""
    lines = _rows(queued)
    done = 0
    for row in _rows(tail):
        if done < len(lines) and row == lines[done]:
            done += 1
    fragment = tail.rsplit(b"\n", 1)[-1]
    if fragment:
        if done == len(lines) or not lines[done].startswith(fragment):
            raise OSError(errno.EIO, "events.jsonl ends with an unfinished line of another event")
        start = offset + len(tail) - len(fragment)
        # Recheck on the descriptor we truncate. A completed row is never a fragment.
        with path.open("r+b") as stream:
            stream.seek(start)
            if stream.read() != fragment:
                raise OSError(errno.EIO, "events.jsonl changed during recovery")
            stream.truncate(start)
    return b"".join(lines[done:])


def _drain(node):
    """Write the pending suffix once. Only the bytes read back can retire the obligation."""
    path = node.out / "events.jsonl"
    offset, queued = node._lease_warning_pending
    if offset is None:
        # No append was attempted yet. A stat error must leave that fact intact.
        try:
            offset = path.stat().st_size
        except FileNotFoundError:
            offset = 0
        # A callback during stat() can have added more events to the same batch.
        queued = node._lease_warning_pending[1]
        node._lease_warning_pending = (offset, queued)
    missing = _owed(path, offset, queued)
    if missing:
        # json.dumps escapes non-ASCII characters, so byte and text lengths agree.
        raw = missing.decode("ascii")
        try:
            with path.open("a") as stream:
                if stream.write(raw) != len(raw):
                    raise OSError(errno.EIO, "events.jsonl short write")
                stream.flush()
        except OSError:
            # Even close() may fail after a successful write. Keep the pending
            # bytes for reconciliation and remove only our own torn suffix.
            _owed(path, offset, queued)
            raise
        if _owed(path, offset, queued):
            raise OSError(errno.EIO, "events.jsonl append not verified")
    if node._lease_warning_pending != (offset, queued):
        # A reentrant event joined the queue during I/O.
        raise OSError(errno.EIO, "events.jsonl has additional pending records")
    node._lease_warning_pending = None
    if getattr(node, "_lease_warning_queued", False):
        node._lease_warning_consumed = True
        node._lease_warning_queued = False


def consume_lease_warning(node, *, queued_only=False):
    """Retain a validated reason even when the log cannot be opened or stat'ed."""
    if getattr(node, "_lease_warning_busy", False):
        return
    node._lease_warning_busy = True
    try:
        if not queued_only and not (getattr(node, "_lease_warning_consumed", False)
                                    or getattr(node, "_lease_warning_queued", False)):
            reason = getattr(node, "_lease_warning_due", None)
            if reason is None:
                try:
                    reason = _lease_reason(node.out / (LEASE_WARNING + ".json"))
                except (OSError, ValueError, OverflowError, RecursionError):
                    reason = None
            if reason is not None:
                node._lease_warning_due = reason
                if getattr(node, "_lease_warning_pending", None) is None:
                    node._lease_warning_pending = (None, b"")
                try:
                    node.event(LEASE_WARNING, unacquired_reason=reason, backup_limit_active=True,
                               acquired=False, original=None, robot_safety_override=None)
                except Exception:
                    logger.exception("Could not record the lease warning")
                if not getattr(node, "_lease_warning_queued", False):
                    return
        # Teardown also owes ordinary rows, even after a successful warning.
        if getattr(node, "_lease_warning_pending", None) is not None:
            _drain(node)
    except Exception:
        logger.exception("Could not record the lease warning or subsequent events")
    finally:
        node._lease_warning_busy = False


def flush_lease_warning(node):
    # Called after the stop commands or at teardown. Bound the immediate retry.
    node._lease_warning_released = True
    consume_lease_warning(node)
    if getattr(node, "_lease_warning_pending", None) is not None:
        consume_lease_warning(node)


def settle_lease_warning(node):
    """True only when there is no outstanding terminal record."""
    if getattr(node, "_lease_warning_pending", None) is not None:
        consume_lease_warning(node)
    return getattr(node, "_lease_warning_pending", None) is None


def log_terminal_event(node, data):
    """Queue before I/O, including ordinary rows after an already settled warning."""
    pending = getattr(node, "_lease_warning_pending", None)
    offset, queued = pending or (None, b"")
    line = _line(data)
    node._lease_warning_pending = (offset, queued + line)
    if data["event"] == LEASE_WARNING:
        node._lease_warning_queued = True
        node._lease_warning_due = None
    if getattr(node, "_terminal_stopping", False):
        return
    try:
        node.get_logger().info(line[:-1].decode("ascii"))
    except Exception:
        # ROS console output is optional. The queued file append below is not.
        logger.exception("Terminal console diagnostic unavailable")
    if getattr(node, "_lease_warning_busy", False):
        return
    released = getattr(node, "_lease_warning_released", False)
    if pending and not released:
        # An early warning must not trigger disk retries before the stop sequence.
        return
    node._lease_warning_busy = True
    try:
        _drain(node)
        if data["event"] == "results_saved":
            node._results_saved_verified = True
    except OSError as exc:
        if released:
            if pending:
                raise OSError(errno.EIO, "events.jsonl still has pending records") from exc
            raise
        # Do not interrupt the base submission. flush_lease_warning will retry.
        logger.exception("Terminal event deferred until after submission")
    finally:
        node._lease_warning_busy = False


def started(node):
    if node.started is None or getattr(node, "_policy_meta_written", False):
        return
    try:
        arm = (getattr(node, "field_arm", "") or os.getenv("TB4_FIELD_ARM")
               or os.getenv("TB4_FIELD_ARM_NAME") or "unknown")
        flags = {name: getattr(node, name, False) is True for name in (
            "timeout_promote_candidates", "timeout_promote_skip_on_abort",
            "run_meta_diagnostics_enabled", "tier1_hop_summary_log", "confirm_close_gate",
        )}
        # event() appends in memory before file I/O. Do not duplicate the event on a write error.
        node._policy_meta_written = True
        node.event("run_policy_meta", field_arm=arm, **flags)
    except Exception:
        logger.exception("Run policy diagnostic unavailable at mission start")


def _range(track, n):
    # Match _parent_confirm_obs: a historical minimum may have rolled out of the deque.
    ranges = track.get("quality_ranges") or ()
    closest = float(track.get("quality_closest", math.inf))
    if n and len(ranges) == n:
        minimum = min((r for r in ranges if math.isfinite(r)), default=None)
        if minimum is None:
            return None, "unavailable"
        current = max(closest, minimum) if math.isfinite(closest) else minimum
        return current, "quality_ranges"
    if math.isfinite(closest):
        return closest, "quality_closest"
    # Older snapshots can have only the minimum across all observations.
    closest = float(track.get("closest", math.inf))
    return (closest, "closest") if math.isfinite(closest) else (None, "unavailable")


def _reason(node, track, n, distance, limit, source, context):
    if n < 5:
        return "insufficient_quality"
    if distance is None:
        return "missing_range"
    stamps = track.get("quality_stamps") or ()
    # The real gate also admits a compact near subset and has a separate close gate.
    if len(stamps) == n and node._parent_confirm_obs(track) is not None:
        if (getattr(node, "confirm_close_gate", False)
                and node._r1_close_obs_count(track) < max(1, getattr(node, "confirm_close_min_obs", 4))):
            # Sync can clear close buffers on a jump. Isolate even nested deques.
            snapshot = deepcopy(track)
            node._sync_r1_hypothesis(snapshot)
            ready_at = snapshot.get("parent_confirm_ready_at")
            if ready_at is None:
                return "not_close_enough"
            fallback = node._close_gate_fallback(
                snapshot, int(snapshot.get("hypothesis_gen", 0)), node.now(), ready_at,
                float(getattr(node, "confirm_close_fallback_s", 30.0)),
            )
            if fallback is None:
                return "not_close_enough"
            context["fallback_reason"] = fallback
        return "pending_confirmation"
    # An all-observation minimum is a lower bound on the quality minimum.
    if distance > limit:
        return "range_exceeded"
    if source == "closest":
        return "missing_quality_range"
    if len(stamps) != n:
        return "incomplete_observations"
    if stamps[-1] - stamps[0] < 0.8:
        return "insufficient_span"
    return "unstable_position"


def reject_summary(node, mid, phase, **context):
    track = node.tracks.get(mid)
    if not track or track.get("confirmed"):
        return
    try:
        n = len(track.get("quality_points") or ())
        distance, source = _range(track, n)
        limit = float(getattr(node, "confirm_max_range_m", 1.9))
        reason = _reason(node, track, n, distance, limit, source, context)
        node.event("confirm_gate_reject_summary", phase=phase, id=int(mid), quality_n=n,
                   min_range_m=round(float(distance), 3) if distance is not None else None,
                   range_source=source, confirm_max_range_m=limit,
                   reject_reason=reason, **context)
    except Exception:
        logger.exception("Run policy diagnostic unavailable for marker %s at %s", mid, phase)


def approach_arrived(node, hypothesis):
    mid = hypothesis[0] if hypothesis else getattr(node, "targeting", None)
    if mid is None:
        mid = getattr(node, "_inspection_id", None)
    if mid is not None:
        reject_summary(node, mid, "arrival")


def finished(node, reason):
    started(node)  # A mission may also end inside its first tick.
    for mid in node.tracks:
        reject_summary(node, mid, "finish", reason=reason)
