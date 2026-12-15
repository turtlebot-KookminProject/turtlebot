"""Linux only. The same verifier runs on each side of the Docker PID namespace."""
import ctypes
import hashlib
import os
import re
import select
import signal
import time
from pathlib import Path

TAG = "TB4_RELEASE_TOKEN"
LIMIT = .25
GONE = (FileNotFoundError, ProcessLookupError)
BOOT = Path("/proc/sys/kernel/random/boot_id")


def parent_guard(parent):
    # Arm before checking the parent, so a death in the fork/prctl gap also fails closed.
    if ctypes.CDLL(None).prctl(1, int(signal.SIGKILL), 0, 0, 0) or os.getppid() != parent:
        os._exit(1)


def proc_stat(pid):
    fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    return fields[0], int(fields[2]), int(fields[3]), int(fields[19])


def identity(pid, digest):
    if type(pid) is not int or pid <= 1:
        raise ValueError("unsafe PID")
    root = Path(f"/proc/{pid}")
    state, pgid, sid, start = proc_stat(pid)
    if state in (b"Z", b"X"):
        raise ProcessLookupError
    uid = root.stat().st_uid
    if uid != os.getuid():
        raise ValueError("release owner mismatch")
    prefix = TAG.encode() + b"="
    tags = [v[len(prefix):] for v in (root / "environ").read_bytes().split(b"\0") if v.startswith(prefix)]
    if (len(tags) != 1 or not re.fullmatch(rb"[0-9a-f]{32}", tags[0])
            or hashlib.sha256(tags[0]).hexdigest() != digest):
        raise ValueError("release binding mismatch")
    return {"pid": pid, "pgid": pgid, "sid": sid, "start": start, "uid": uid,
            "namespace": os.readlink(root / "ns/pid"), "boot": BOOT.read_text().strip()}


def verify(pid, digest):
    fd = os.pidfd_open(pid)
    try:
        info = identity(pid, digest)
        if info["pgid"] != pid or info["sid"] != pid:
            raise ValueError("not an isolated release")
        signal.pidfd_send_signal(fd, 0)
        return info
    finally:
        os.close(fd)


def members(leader, skip_self=False):
    # Match either field for *detection*. A signal requires both, below.
    for entry in os.scandir("/proc"):
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        if skip_self and pid == os.getpid():
            continue
        try:
            state, pgid, sid, _ = proc_stat(pid)
        except GONE:
            continue
        if state not in (b"Z", b"X") and leader in (pgid, sid):
            yield pid


def terminate_one(pid, info, digest, deadline):
    if pid == os.getpid():
        return False
    first = identity(pid, digest)
    if (any(first[k] != info[k] for k in ("boot", "uid", "namespace", "pgid", "sid"))
            or first["start"] < info["start"] or (pid == info["pid"] and first != info)):
        return False
    fd = os.pidfd_open(pid)
    try:
        if first != identity(pid, digest):
            return False
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        return bool(poll.poll(max(0, int(1000 * (deadline - time.monotonic())))))
    finally:
        os.close(fd)


def reap(info, digest, deadline, skip_self=False):
    """No numeric group signals. A vanished leader is not evidence that its session is empty."""
    leader = info["pid"]
    if (type(leader) is not int or leader <= 1 or leader != info["pgid"] or leader != info["sid"]
            or info["uid"] != os.getuid() or info["boot"] != BOOT.read_text().strip()
            or type(info["start"]) is not int or not info["namespace"]
            or (skip_self and leader != os.getpid())):
        return False
    clean = 0
    while True:
        # Take new snapshots after killing creators, including on leader exit
        # and on concurrent reaping by the supervisor in the other namespace.
        found = list(members(leader, skip_self))
        if not found:
            clean += 1
            if clean == 2:
                return True
        else:
            clean = 0
            for pid in sorted(found, key=lambda p: p != leader):
                try:
                    terminate_one(pid, info, digest, deadline)
                except (OSError, ValueError):
                    # Could be a dying task, exec transition or a stranger.
                    # A still-visible, unprovable member always prevents success.
                    continue
        if time.monotonic() >= deadline:
            return False
        time.sleep(.002)
