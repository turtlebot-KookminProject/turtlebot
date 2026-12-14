"""Read-only field diagnostics. Never feed a diagnostic result back into confirmation."""

import json
import logging
import math
import os
import stat
from copy import deepcopy

logger = logging.getLogger(__name__)
LEASE_WARNING = "backup_safety_lease_unacquired"
MAX_WARNING_BYTES = 16 * 1024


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


def _persisted(path, offset, line, *, retry):
    """Reconcile the failed append in the same serialized callback, never truncate another event."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            tail = stream.read()
    except FileNotFoundError:
        if offset:
            return False
        tail = b""
    if line in tail.splitlines(keepends=True):
        return True
    if not retry:
        return False
    fragment = tail.rsplit(b"\n", 1)[-1]
    if not line.startswith(fragment):
        return False
    # event() already appended to memory and sent the ROS log. Resume only its missing bytes.
    remaining = line[len(fragment):]
    with path.open("ab") as stream:
        if stream.write(remaining) != len(remaining):
            return False
    return True


def consume_lease_warning(node):
    """Consume a valid sidecar once, keeping a failed event stable across retries."""
    if getattr(node, "_lease_warning_consumed", False) or getattr(node, "_lease_warning_busy", False):
        return
    node._lease_warning_busy = True
    try:
        path = node.out / "events.jsonl"
        pending = getattr(node, "_lease_warning_pending", None)
        if pending is not None:
            if not _persisted(path, *pending, retry=True):
                return
        else:
            try:
                reason = _lease_reason(node.out / (LEASE_WARNING + ".json"))
            except (OSError, ValueError, OverflowError, RecursionError):
                return
            if reason is None:
                return
            try:
                offset = path.stat().st_size
            except FileNotFoundError:
                offset = 0
            index = len(node.events)
            try:
                node.event(LEASE_WARNING, unacquired_reason=reason, backup_limit_active=True,
                           acquired=False, original=None, robot_safety_override=None)
            except Exception:
                logger.exception("Could not record the lease warning")
            # A short write may also return normally. Conversely a close or logger
            # exception may arrive after the entire line reached the file.
            if len(node.events) <= index or node.events[index]["event"] != LEASE_WARNING:
                return
            line = (json.dumps(node.events[index]) + "\n").encode()
            node._lease_warning_pending = (offset, line)
            if not _persisted(path, offset, line, retry=False):
                return
        node._lease_warning_consumed = True
        node._lease_warning_pending = None
    except Exception:
        logger.exception("Could not record the lease warning")
    finally:
        node._lease_warning_busy = False


def flush_lease_warning(node):
    # One bounded disk retry before another event can follow a partial write.
    consume_lease_warning(node)
    if getattr(node, "_lease_warning_pending", None) is not None:
        consume_lease_warning(node)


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
