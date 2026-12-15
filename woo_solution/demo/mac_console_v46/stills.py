"""Shared marker verdict and bounded, revocable in-memory stills."""
import http.client
import json
import re
import subprocess
import threading
from collections import OrderedDict

from reader import (
    MAX_FILE,
    MAX_STILLS,
    MID,
    RUN,
    evidence_ids,
    explicit_verdicts,
    is_png,
    normalize,
)

MAX_BYTES = MAX_STILLS * MAX_FILE


def confirmed(data):
    return [m["id"] for m in normalize(data.get("markers", [])) if m["confirmed"] is True]


class Stills:
    def __init__(self):
        self.photos = OrderedDict()
        self.stills_lock = threading.Lock()
        self.marker_lock = threading.Lock()
        self.reader = None
        self.marker_run = None
        self.marker_identity = ""
        self.denied = set()
        self.allowed = set()
        self.photo_version = 0
        self.photo_epoch = None

    def _live(self):
        if self.reader is None:
            return None
        try:
            data = json.loads(self.reader("/state.json"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError, TypeError, RecursionError, http.client.HTTPException):
            pass
        return None

    def _reconcile(self, state, live):
        run, identity = state.get("run"), state.get("run_identity") or ""
        if run and (self.marker_run != run or identity != self.marker_identity):
            if self.marker_run != run or (identity and self.marker_identity):
                self.denied.clear()
            self.marker_run, self.marker_identity = run, identity
            self.photos.clear()
            self.photo_version += 1
        file_rows = state.get("markers", [])
        yes, no = evidence_ids(file_rows)
        no.update(state.pop("file_negative_ids", []))
        file_conflicts = set(state.pop("file_conflict_ids", []))
        file_yes, file_no = explicit_verdicts(file_rows)
        file_yes = set(state.pop("file_explicit_yes", file_yes))
        file_no = set(state.pop("file_explicit_no", file_no))
        self.denied.update(file_conflicts)
        if run and live and live.get("run_name") == run:
            mission = live.get("mission")
            targets = mission.get("targets") if isinstance(mission, dict) else []
            seen, rejected = evidence_ids(targets)
            conflict = ((yes | seen) & (no | rejected)) | file_conflicts
            self.denied.update(conflict)
            # A display veto includes malformed observations. Two vetoes do
            # not constitute agreement. Require explicit booleans on both sides.
            live_yes, live_no = explicit_verdicts(targets)
            agreement = (file_yes & live_yes) | (file_no & live_no)
            self.denied.difference_update(agreement - conflict)
        rows = [m for m in file_rows if m["id"] not in self.denied]
        state["markers"] = rows
        state["marker_conflicts"] = sorted(self.denied) if run else []
        if run and "rows" in state:
            state["rows"] = [
                dict(row, confirmed=sum(m["confirmed"] is True for m in rows),
                     promoted=sum(m.get("timeout_promoted") is True for m in rows))
                if row.get("run") == run else row for row in state["rows"]]
        eligible = {(run, str(mid)) for mid in confirmed(state)} if run else set()
        if eligible != self.allowed:
            self.photo_version += 1
            self.allowed = eligible
        for key in self.photos.keys() - eligible:
            del self.photos[key]

    def combined(self, photo_key=None):
        # Serialize observations, not control commands or SSH photograph reads.
        # Always sample live status, including on a hit in the file-side cache.
        with self.marker_lock:
            epoch = self.epoch
            state = self._stored_state()
            # Never forward an invalid run/ID or a file-ineligible request
            # even as a read against the dashboard.
            eligible = photo_key is None or (photo_key[0] == state.get("run")
                                              and int(photo_key[1]) in confirmed(state))
            raw = self._live() if eligible else None
            if epoch != self.epoch:
                state = dict(self.stamp(), online=False, submission={"verified": False})
            self._reconcile(state, raw)
            self.photo_epoch = epoch
            return state, raw

    def photo_current(self, run, mid, data):
        with self.marker_lock:
            return self.photo_epoch == self.epoch and self.photos.get((run, mid)) is data

    def photo(self, run, mid, *, refresh=False):
        if not re.fullmatch(RUN, run) or not re.fullmatch(MID, mid) or str(int(mid)) != mid:
            return None
        key = (run, mid)
        with self.stills_lock:
            self.combined(key)
            with self.marker_lock:
                if key not in self.allowed or self.epoch != self.photo_epoch:
                    return None
                if refresh:
                    self.photos.pop(key, None)
                if key in self.photos:
                    self.photos.move_to_end(key)
                    return self.photos[key]
                version, epoch = self.photo_version, self.epoch
            try:
                data = self.read(run, mid)
            except (OSError, ValueError, subprocess.SubprocessError):
                return None
            if not is_png(data):
                return None
            # A conflict may have appeared and even resolved during the transfer.
            # Discard that transfer and force a new capture after any revocation.
            self.combined(key)
            with self.marker_lock:
                if version != self.photo_version or epoch != self.epoch or key not in self.allowed:
                    return None
                self.photos[key] = data
                while len(self.photos) > MAX_STILLS or sum(map(len, self.photos.values())) > MAX_BYTES:
                    self.photos.popitem(last=False)
                return data
