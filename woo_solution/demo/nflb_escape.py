"""Optional K3 policy. History and audit belong to one mission, never to a ROS event sink.

K3 only reads the parent node. It never assigns, clears or deletes one of its attributes.
"""

import json
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4


def _waiting_for_close_obs(node, *, at=None):
    """Read the parent's current confirmation gate without advancing a track."""
    if not getattr(node, "confirm_close_gate", False):
        return False
    for tr in node.tracks.values():
        ready = tr.get("parent_confirm_ready_at")
        gen = tr.get("hypothesis_gen", 0)
        if ready is None or tr.get("confirmed") or tr.get("parent_confirm_gen") not in (None, gen):
            continue
        if tr.get("close_approach_failed") and tr.get("close_approach_failed_gen") in (None, gen):
            continue
        if (node.now() if at is None else at) - ready >= getattr(node, "confirm_close_fallback_s", 30.0):
            continue
        if (node._parent_confirm_obs(tr) is not None
                and node._r1_close_obs_count(tr) < max(1, getattr(node, "confirm_close_min_obs", 4))):
            return True
    return False


_APPROACH_IDS = ("_inspection_id", "targeting")


def _approach_ids(node):
    return {attr: mid for attr in _APPROACH_IDS if (mid := getattr(node, attr, None)) is not None}


def _answer(future):
    """The goal handle of a done request, as the parent read it. None if there is none to read."""
    try:
        return future.result() if future.done() else None
    except Exception:  # noqa: BLE001 - an unreadable answer is no answer
        return None


def _reserved(node, released=None):
    """Read reservations without asking the marker planner to select, cancel or log.

    The parent keeps the ID of an approach after its request is over, and reads it again
    for its own bookkeeping. `released` names the IDs that such a request carried. Only
    those exact values stop reserving, and only until the parent starts another approach.
    """
    if (getattr(node, "goal", None) is not None or getattr(node, "pending", False)
            or getattr(getattr(node, "pulls", None), "active", None) is not None
            or any(getattr(node, attr, None) is not None for attr in (
                "_priority_marker", "pull_choice", "_inspection_wait", "_l1_dispatch"))
            or getattr(node, "action_kind", None) in ("marker_pull", "confirm", "inspect", "inspection")):
        return True
    for attr in _APPROACH_IDS:
        mid = getattr(node, attr, None)
        if mid is not None and (released is None or attr not in released or released[attr] != mid):
            return True
    return False


def marker_busy(node):
    k3 = getattr(node, "_k3", None)
    if isinstance(k3, LocalStreak):
        return k3.busy(node)
    return _reserved(node) or _waiting_for_close_obs(node)


def _tiny_hop(node, pose, robot):
    """Apply the S3 head rule as if promoted, keeping the displaced head in the tour."""
    limit = float(getattr(node, "nflb_tiny_hop_skip_m", 0.) or 0.)
    if not limit > 0. or len(node._nflb.tour) < 2 or pose.is_verify or pose.patch_count > 1:
        return False
    return math.hypot(pose.xy[0] - robot[0], pose.xy[1] - robot[1]) < limit


@dataclass
class _Decision:
    head: object
    chosen: object
    prior: tuple
    available: bool | None = None
    promote: Callable | None = None
    observe: Callable | None = None
    robot: tuple | None = None
    protected: bool = False
    trigger: int | None = None
    row: dict | None = None


@dataclass
class _Approach:
    """One native marker approach as it left for Nav2, with the parent IDs it carried."""

    future: object
    ids: dict
    failed: bool = False
    handle: object = None


class LocalStreak:
    """One decision per five accepted NFLB requests plus a local accepted sixth."""

    BOX = 3.0

    def __init__(self, k, mode, *, out=None):
        if k != 5 or mode not in ("shadow", "active"):
            raise ValueError("K3 requires nflb_local_streak_k=5 and mode shadow or active")
        self.mode = mode
        self.run_id = uuid4().hex
        self._finished = False
        self._revision = 0
        self._sending = self.pending = self._deferred = self._held = None
        self.approach = self._unconfirmed = None
        self.stops = deque(maxlen=k)
        self.probe = self.decision = None
        self.records = []
        self.triggered = self.written = self.buffer_failures = self.write_failures = 0
        self.probe_failures = self.history_failures = self.summary_failures = 0
        self.pointer_failures = self.failure_report_failures = 0
        self.last_error = None
        self._last_counts = self.counts
        if out is not None and any((out / name).exists() for name in (
                "k3_current.json", "k3_streak.jsonl", "k3_summary.json")):
            self.flush(out, final=True)

    def local(self, xy):
        return self._in_box(self.stops, xy)

    def new_inspection(self):
        """A fresh inspection owns the parent's IDs, even when one repeats a failed request."""
        self.approach = None

    def approach_sent(self, node, future):
        """Inspections and marker reacquisition share this request. Either replaces the last one."""
        self.approach = _Approach(future, _approach_ids(node))

    def approach_unsent(self, node):
        """Filtered before Nav2, or refused by the transport. The parent keeps its IDs."""
        self.approach = _Approach(None, _approach_ids(node), failed=True)

    def released(self, node):
        """The IDs the last approach carried, once that request is over.

        It is over when it failed, or when the parent no longer holds the goal handle
        that Nav2 accepted for it. The parent drops that handle on the action result.
        """
        approach = self.approach
        if approach is None:
            return None
        if approach.failed or (approach.handle is not None and getattr(node, "goal", None) is not approach.handle):
            return approach.ids
        return None

    def reserved(self, node):
        return _reserved(node, self.released(node))

    def busy(self, node):
        return self.reserved(node) or _waiting_for_close_obs(node)

    def _in_box(self, prior, xy):
        if len(prior) != self.stops.maxlen or not all(map(math.isfinite, xy)):
            return False
        return all(max(axis) - min(axis) <= self.BOX for axis in zip(*prior, xy, strict=True))

    def _outside(self, node, decision, cost, valid, rank, budget):
        head = decision.head
        mgr = node._nflb
        if not mgr.tour or mgr.tour[0] is not head:
            raise ValueError("stale K3 tour")
        # The final selected head (including tiny-hop skips) is the baseline.
        # Replacing it must break the box formed by the preceding five requests.
        for idx, other in enumerate(mgr.tour[1:], 1):
            if not all(map(math.isfinite, (*other.xy, other.yaw))) or self._in_box(decision.prior, other.xy):
                continue
            if _tiny_hop(node, other, decision.robot):
                continue
            if mgr._is_pose_done(other) or (mgr.t1_strict_stage3 and rank(other) < rank(head)):
                continue
            seconds, reachable = cost(other)
            if not reachable or not math.isfinite(seconds) or (budget is not None and seconds > budget + 1e-6):
                continue
            if valid(other):
                return idx, seconds
        return None

    def choose(self, node, head, robot=None):
        """Consume the last graph exactly once, after tiny hops. Never dispatch or mark a pose done."""
        probe, self.probe = self.probe, None
        self.decision = None
        if not self.local(head.xy) or self.reserved(node):
            return head
        deferred = self.mode == "shadow" and getattr(node, "_in_tick", False)
        if not deferred and _waiting_for_close_obs(node):
            return head
        choice = self.decision = _Decision(head, head, tuple(self.stops), robot=tuple(robot) if robot is not None else None)
        if deferred:
            # The subsequent send itself changes pending/goal. Preserve the reservation
            # decision above, and read the close gate only after the public profile.
            snapshot = tuple(node._nflb.tour) if probe is not None else ()
            selected_at = node.now() if getattr(node, "confirm_close_gate", False) else None

            def observe(decision, *, shutdown=False):
                # A deadline may pass between selection and dispatch or profiling.
                try:
                    decision.protected = _waiting_for_close_obs(node, at=selected_at)
                except Exception as exc:  # noqa: BLE001 - diagnostic reads cannot disrupt ROS callbacks
                    self.probe_failures += 1
                    self.last_error = repr(exc)
                    return
                if decision.protected or decision.available is not None:
                    return
                if shutdown:
                    self.probe_failures += 1
                    self.last_error = "shutdown before shadow observation"
                else:
                    self._evaluate(node, decision, probe, snapshot)

            choice.observe = observe
        else:
            self._evaluate(node, choice, probe)
        return choice.chosen

    def _evaluate(self, node, choice, probe, snapshot=None):
        try:
            if probe is None or probe[0] is not choice.head:
                raise ValueError("missing current K3 graph")
            if snapshot is not None:
                tour = node._nflb.tour
                if len(snapshot) != len(tour) or any(a is not b for a, b in zip(snapshot, tour, strict=True)):
                    raise ValueError("K3 tour changed before observation")
            _, cost, valid, rank, promote, budget = probe
            alt = self._outside(node, choice, cost, valid, rank, budget)
            choice.available = alt is not None
            if alt is not None and self.mode == "active" and not self.busy(node):
                choice.chosen, choice.promote = promote(*alt)
        except Exception as exc:  # noqa: BLE001 - retain the validated head on any planner error
            self.probe_failures += 1
            self.last_error = repr(exc)

    def dispatch(self, navigate, pose, ordinal, choice, kwargs):
        """Scope binding to this NFLB send, including a synchronous ROS callback."""
        if choice is not None and choice.chosen is not pose:
            choice = None
        request = self._sending = (pose, ordinal, choice)
        try:
            navigate(pose.xy, pose.yaw, "coverage", **kwargs)
        except Exception:
            if self.pending is not None and self.pending[1] is request:
                self.resolve(self.pending[0], False)
            raise
        finally:
            self._sending = None

    def bind(self, future):
        if self._sending is None or future is None:
            return
        self.pending = (future, self._sending)
        choice = self._sending[2]
        self._sending = None
        if choice is not None and choice.observe is not None:
            self._deferred = choice

    def resolve(self, future, accepted):
        approach = self.approach
        if approach is not None and future is not None and approach.future is future:
            if accepted:
                # Follow the accepted goal to its result through the handle the parent holds.
                approach.handle = _answer(future)
            # Settle once. A late or repeated response cannot reopen this request.
            approach.future, approach.failed = None, not accepted
        if self.pending is None or self.pending[0] is not future:
            return
        request = self.pending[1]
        choice = request[2]
        if not accepted:
            self.pending = None
            if self._deferred is choice:
                self._deferred = None
            return
        self._settle()
        # Hold the acceptance until its history or row exists. Inline acceptance
        # precedes the shadow observation, so that one waits for after_tick().
        self._held, self.pending = request, None
        if choice is None or choice.observe is None:
            self._commit()

    def after_tick(self):
        """Evaluate shadow after the public profile, even if acceptance was inline."""
        self.probe = self.decision = None
        choice = self._deferred
        if choice is None:
            return
        if choice.observe is not None:
            # An interrupt leaves the decision and its acceptance held for finish().
            choice.observe(choice)
            choice.observe = None
        self._deferred = None
        if self._held is not None and self._held[2] is choice:
            self._commit()

    def _reclaim(self):
        """Teardown only. Take over an accepted request that resolve() did not get to hold.

        An interrupt can fall between the parent reading the done future and that
        handover. The future still holds the answer. One that is unanswered, refused
        or unreadable is dropped, and a request already held is not taken twice.
        """
        if self.pending is None:
            return
        future, request = self.pending
        if self._held is not request and getattr(_answer(future), "accepted", None) is True:
            self._settle()
            self._held = request
        self.pending = None

    def _settle(self):
        """Commit an acceptance whose observation was preempted, as availability unknown."""
        if self._held is None:
            return
        choice = self._held[2]
        if choice is not None and choice.observe is not None:
            # The probe can require ROS. Read only the close gate at its selection time.
            choice.observe(choice, shutdown=True)
            choice.observe = None
        self._commit()

    def _commit(self):
        # Release only after the history or row exists. _accepted() can be repeated.
        self._accepted(*self._held)
        self._held = None

    def _accepted(self, pose, dispatch, choice):
        if choice is None or choice.protected:
            try:
                x, y = map(float, pose.xy)
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError("non-finite NFLB request")
                self.stops.append((x, y))
            except Exception as exc:  # noqa: BLE001 - never invalidate an issued ROS request
                self.history_failures += 1
                self.last_error = repr(exc)
                self.stops.clear()
            return
        if choice.promote is not None:
            choice.promote()
        if choice.trigger is None:
            # Count once. A repeat after an interrupt reuses this number and row.
            choice.trigger = self.triggered = self.triggered + 1
        try:
            if choice.row is None:
                choice.row = {
                    "run_id": self.run_id, "trigger": choice.trigger, "dispatch": dispatch, "mode": self.mode,
                    "k": self.stops.maxlen, "box_m": self.BOX,
                    "prior": list(choice.prior), "candidate": tuple(map(float, choice.head.xy)),
                    "outside_available": choice.available, "promoted": pose is not choice.head,
                    "sent": tuple(map(float, pose.xy)),
                }
            if not (self.records and self.records[-1] is choice.row):
                self.records.append(choice.row)
        except Exception as exc:  # noqa: BLE001 - never invalidate an issued ROS request
            self.buffer_failures += 1
            self.last_error = repr(exc)
        self.stops.clear()

    @property
    def counts(self):
        return self._counts(self.written)

    def _counts(self, written):
        return {
            "run_id": self.run_id,
            "triggered": self.triggered, "buffered": len(self.records), "written": written,
            "unwritten": len(self.records) - written, "buffer_failures": self.buffer_failures,
            "write_failures": self.write_failures, "probe_failures": self.probe_failures,
            "history_failures": self.history_failures, "summary_failures": self.summary_failures,
            "pointer_failures": self.pointer_failures, "failure_report_failures": self.failure_report_failures,
            "missing": self.triggered - written, "last_error": self.last_error,
        }

    def _publish(self, path, data):
        # Concurrent missions must never share a temporary pointer.
        suffix = f".{self.run_id}.tmp" if path.name == "k3_current.json" else ".tmp"
        tmp = path.with_name(path.name + suffix)
        if tmp.write_bytes(data) != len(data):
            raise OSError("short K3 write")
        tmp.replace(path)

    def finish(self, out):
        if not self._finished:
            # Teardown or an interrupt may preempt the handover or the post-profile
            # observation. Preserve the accepted row exactly once, availability unknown.
            self._reclaim()
            self._settle()
            self.approach = None
            self.pending = self._sending = self._deferred = self.probe = self.decision = None
            self._finished = self.flush(out, final=True)

    def flush(self, out, *, final=False):
        """Readers load k3_current.json once, then open its two immutable files."""
        self._confirm(out)
        if not final and self._last_counts == self.counts:
            return True
        self._revision += 1
        root = out / "k3" / self.run_id
        version = root / str(self._revision)
        data = version / "k3_streak.jsonl"
        summary = version / "k3_summary.json"
        pointer = {"run_id": self.run_id, "revision": self._revision,
                   "jsonl": str(data.relative_to(out)), "summary": str(summary.relative_to(out))}
        stage = "data"
        try:
            version.mkdir(parents=True, exist_ok=True)
            payload = "".join(json.dumps(r, allow_nan=False) + "\n" for r in self.records)
            written = len(self.records)
            self._publish(data, payload.encode())
            stage = "summary"
            counts = self._counts(written)
            self._publish(summary, (json.dumps(counts) + "\n").encode())
            stage = "pointer"
            # The replace below publishes this revision. Until it is acknowledged here,
            # only the pointer on disk can tell whether that happened.
            self._unconfirmed = (self._revision, written, counts)
            self._publish(out / "k3_current.json", (json.dumps(pointer) + "\n").encode())
        except Exception as exc:  # noqa: BLE001 - diagnostics cannot break navigation or teardown
            if stage == "data":
                self.write_failures += 1
            elif stage == "summary":
                self.summary_failures += 1
            else:
                self.pointer_failures += 1
            self.last_error = repr(exc)
            # A replace that raised may still have taken effect. The pointer on disk decides.
            self._confirm(out)
            # Do not replace the previous pair with partial data. A final failure
            # still needs a discoverable loss report if that path is writable.
            if final:
                try:
                    report = {"revision": self._revision, "stage": stage, **self.counts}
                    self._publish(out / f"k3_failure.{self.run_id}.json", (json.dumps(report) + "\n").encode())
                except Exception:  # noqa: BLE001 - retain both the primary error and the failure count
                    self.failure_report_failures += 1
            return False
        self.written = written
        self._last_counts = counts
        self._unconfirmed = None
        return True

    def _confirm(self, out):
        """Recover `written` when the pointer replace was not acknowledged in memory.

        The pointer is replaced last. If it names this run and the revision that was
        being published, those rows are on disk and are not missing.
        """
        if self._unconfirmed is None:
            return
        revision, written, counts = self._unconfirmed
        try:
            current = json.loads((out / "k3_current.json").read_text())
            published = current["run_id"] == self.run_id and current["revision"] == revision
        except Exception:  # noqa: BLE001 - an absent or unreadable pointer proves nothing
            published = False
        if published:
            self.written, self._last_counts = written, counts
        self._unconfirmed = None
