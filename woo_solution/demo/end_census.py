"""Opt-in diagnostics; never consult these counts to decide a goal."""
from collections import Counter, defaultdict


class EndCensus:
    def __init__(self, now, emit):
        self.now, self.emit = now, emit
        self.first = {}; self.counts = defaultdict(Counter); self.outcomes = Counter()
        self.last = None; self.at = float('-inf'); self.call = Counter()

    def note(self, record, reason):
        self.counts[record.id][reason] += 1
        self.call[reason] += 1

    def detected(self, record):
        self.first[record.id] = self.now()

    def result(self, reason, value=None):
        self.outcomes[reason] += 1
        t = self.now()
        if reason != self.last or t - self.at >= 10:
            self.emit('furniture_end_census', outcome=reason, counts=dict(self.call))
            self.last, self.at = reason, t
        self.call.clear()
        return value

    def finish(self, records):
        self.emit('furniture_end_census', outcome='final', outcomes=dict(self.outcomes), records=[
            dict(id=r.id, x=r.end.xy[0], y=r.end.xy[1], normal=list(r.end.normal), height=r.end.height,
                 source=r.end.sensor, attempted=r.attempted, completed=r.completed, first_seen=self.first.get(r.id),
                 counts=dict(self.counts[r.id])) for r in records])
