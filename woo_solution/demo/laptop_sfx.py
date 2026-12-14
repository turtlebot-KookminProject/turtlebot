"""Play field mission cues on the laptop host from one run's local evidence files."""
import argparse
import array
import ctypes
import json
import math
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import wave
from collections import deque
from pathlib import Path

TONES = {
    "start": ((523, 0.12),),
    "marker": ((659, 0.11), (880, 0.18)),
    "complete": ((659, 0.10), (831, 0.11), (1047, 0.22)),
    "warn": ((311, 0.15), (220, 0.22)),
}


def write_wav(path, notes):
    rate = 16000
    samples = array.array("h")
    for frequency, duration in notes:
        length = round(rate * duration)
        for i in range(length):
            envelope = min(1.0, i / 100, (length - 1 - i) / 200)
            samples.append(round(9000 * envelope * math.sin(2 * math.pi * frequency * i / rate)))
        samples.extend([0] * (rate // 40))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


def child_setup():
    if not sys.platform.startswith("linux"):
        return None
    owner = os.getpid()
    prctl = ctypes.CDLL(None).prctl
    prctl.argtypes = (ctypes.c_int,) + (ctypes.c_ulong,) * 4

    def bind_to_watcher():
        # PR_SET_PDEATHSIG survives exec. Recheck the fork-to-prctl window before playing.
        if prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != owner:
            os._exit(1)
    return bind_to_watcher


class Player:
    """One owned child, with ordered cues and a bounded attempt per audio backend."""
    timeout = 1.5

    def __init__(self):
        self.backends = [p for name in ("pw-play", "aplay") if (p := shutil.which(name))]
        self.queue = deque(maxlen=8)
        self.directory = None
        self.sound = None
        self.child = None
        self.played = 0
        self.child_setup = child_setup()

    def submit(self, sound):
        if self.backends:
            self.queue.append(sound)

    @property
    def busy(self):
        return bool(self.queue or self.sound)

    def tick(self):
        if self.child is not None:
            code = self.child.poll()
            if code is None:
                if time.monotonic() >= self.deadline:
                    self.child.kill()
                return
            self.child = None
            if code == 0:
                self.played += 1
                self.sound = None
        if self.sound is None:
            if not self.queue:
                return
            self.sound = self.queue.popleft()
            self.remaining = iter(self.backends)
        for executable in self.remaining:
            try:
                if self.directory is None:
                    self.directory = tempfile.TemporaryDirectory(prefix="tb4-sfx-")
                path = Path(self.directory.name, self.sound + ".wav")
                if not path.exists():
                    write_wav(path, TONES[self.sound])
                self.child = subprocess.Popen(
                    [executable, str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, env={**os.environ, "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"},
                    preexec_fn=self.child_setup,  # noqa: PLW1509 - The host watcher is single-threaded.
                )
            except OSError:
                continue
            self.deadline = time.monotonic() + self.timeout
            return
        self.sound = None

    def close(self):
        if self.child is not None and self.child.poll() is None:
            self.child.kill()
            self.child.wait(timeout=1)
        if self.directory is not None:
            self.directory.cleanup()


class RunFile:
    """Read a changed snapshot or the appended complete JSONL records."""
    def __init__(self, path):
        self.path = path
        self.stamp = None
        self.offset = 0

    def changes(self, *, lines=False):
        try:
            st = self.path.stat()
            stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if stamp == self.stamp or not stat.S_ISREG(st.st_mode):
                return
            with self.path.open("rb") as stream:
                if lines:
                    if self.stamp and self.stamp[:2] == stamp[:2] and self.stamp[2] <= st.st_size:
                        stream.seek(self.offset)
                    self.offset = stream.tell()
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        self.offset += len(line)
                        try:
                            yield json.loads(line)
                        except ValueError:
                            continue
                else:
                    yield json.load(stream)
            self.stamp = stamp
        except (OSError, ValueError):
            # A non-atomic markers.json write can be observed halfway through.
            pass


class MissionCues:
    def __init__(self, directory):
        self.events = RunFile(directory / "events.jsonl")
        self.operator = RunFile(directory / "operator_events.jsonl")
        self.markers = RunFile(directory / "markers.json")
        self.seen = set()
        self.confirmed = set()
        self.inspection = None
        self.pull = None
        self.warned = False
        self.started = False
        self.complete = False
        self.finished = False

    def confirm(self, mid):
        if type(mid) is not int or mid in self.confirmed or self.complete:
            return None
        self.confirmed.add(mid)
        self.complete = len(self.confirmed) == 3
        return "complete" if self.complete else "marker"

    def event(self, row):
        if not isinstance(row, dict) or self.finished:
            return None
        name = row.get("event")
        mid = row.get("id")
        approach = row.get("kind") == "approach"
        if name == "started" and not self.started:
            self.started = True
            return "start"
        if name == "target_confirmed":
            return self.confirm(mid)
        if name == "finished":
            self.finished = True
            if row.get("reason") == "all_targets_found":
                if not self.complete:
                    self.complete = True
                    return "complete"
            elif row.get("reason") in ("timeout", "aborted", "clock_stalled"):
                return "warn"
            return None
        # Marker pulls use navigation kind "coverage". Associate only their own result with a marker.
        pull_result = self.pull is not None and row.get("kind") == "coverage" and name in (
            "action_result", "goal_rejected", "goal_response_lost")
        if name not in ("inspection", "approach_confirm_cancelled", "approach_retired",
                        "marker_pull", "marker_pull_result") and not (approach or pull_result):
            return None
        # Timestamps are the producer's clock. Preserve distinct attempts, even for the same marker.
        key = json.dumps(row, sort_keys=True)
        if key in self.seen:
            return None
        self.seen.add(key)
        if name == "marker_pull":
            self.pull = mid if type(mid) is int else None
        elif name == "marker_pull_result" or pull_result:
            mid, self.pull = self.pull, None
            if mid is not None and mid not in self.confirmed and row.get("status") != 4:
                return "warn"
        elif name == "inspection":
            self.inspection = mid if type(mid) is int else None
            self.warned = False
        elif name == "approach_confirm_cancelled":
            self.warned = True   # Intentional cancellation after successful confirmation.
        elif name == "approach_retired":
            if type(mid) is int and mid not in self.confirmed and (mid != self.inspection or not self.warned):
                self.inspection, self.warned = mid, True
                return "warn"
        elif (approach and self.inspection not in self.confirmed and not self.warned
              and (name in ("goal_rejected", "goal_response_lost") or
                   (name == "action_result" and type(row.get("status")) is int and row["status"] != 4))):
            self.warned = True
            return "warn"
        return None

    def read(self, keep_estop=False):
        if self.finished and not keep_estop:
            return
        for row in self.operator.changes(lines=True):
            if isinstance(row, dict) and row.get("event") == "estop" and row.get("source") == "relay":
                key = json.dumps(row, sort_keys=True)
                if key not in self.seen:
                    self.seen.add(key)
                    yield "warn"
        if self.finished:
            return
        for row in self.events.changes(lines=True):
            if cue := self.event(row):
                yield cue
        for rows in self.markers.changes():
            if isinstance(rows, list) and not self.finished:
                for row in rows:
                    if isinstance(row, dict) and row.get("confirmed") is True and (cue := self.confirm(row.get("id"))):
                        yield cue


def gate_open(fd, stopped):
    try:
        with os.fdopen(fd, "rb", buffering=0) as gate:
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            while not stopped():
                if poll.poll(100):
                    return gate.read(1) == b"1" and not stopped()
    except (OSError, ValueError):
        pass
    return False


def watch(directory, player, stopped, ready_fd, keep_estop=False):
    cues = MissionCues(directory)
    identity = RunFile(directory / "launch_identity.json")
    current = directory.parent / "current"
    # Attachment is silent, including a restart halfway through an active mission.
    for _ in cues.read():
        pass
    if ready_fd is not None:
        try:
            os.write(ready_fd, b"1")
        finally:
            os.close(ready_fd)
    while not stopped():
        try:
            if Path(os.readlink(current)).name != directory.name:
                break
        except OSError:
            if not directory.is_dir():
                break
        if any(isinstance(row, dict) and row.get("closed") is True for row in identity.changes()):
            break
        for cue in cues.read(keep_estop):
            player.submit(cue)
        player.tick()
        if cues.finished and not keep_estop and not player.busy:
            break
        time.sleep(0.05 if player.busy else 0.2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-dir", type=Path)
    modes.add_argument("--test-sound", action="store_true")
    parser.add_argument("--ready-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gate-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)
    if args.gate_fd is not None and not gate_open(args.gate_fd, lambda: stopped):
        return 1
    player = Player()
    try:
        if args.test_sound:
            for sound in TONES:
                player.submit(sound)
            while player.busy and not stopped:
                player.tick()
                time.sleep(0.05)
            print(f"Audio backend completed {player.played}/{len(TONES)} test sounds.")
            return int(player.played != len(TONES))
        watch(args.run_dir.resolve(strict=True), player, lambda: stopped, args.ready_fd,
              keep_estop=args.gate_fd is not None)
        return 0
    finally:
        player.close()


if __name__ == "__main__":
    sys.exit(main())
