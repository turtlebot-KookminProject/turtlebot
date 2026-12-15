"""Streamed to a separate Gram interpreter per request. Never installed or imported on the Mac."""
import fcntl
import hashlib
import json
import os
import secrets
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import lineage

DEMO = Path.home() / "tb4_demo" / "demo"
sys.path.insert(0, str(DEMO))
import mac_host

DIRECTORY = mac_host.RUNS / ".mac-console-fence"
STATE = DIRECTORY / "sequence.json"
STALE = 5


@contextmanager
def exclusive(name):
    DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = DIRECTORY.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError
    fd = os.open(DIRECTORY / name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_nlink != 1:
            raise PermissionError
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@contextmanager
def sequence():
    # Never span mac_host, Docker, ROS, the operator gate or a network round trip.
    with exclusive("update"):
        try:
            fd = os.open(STATE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            state = {}
        else:
            with os.fdopen(fd, "rb") as file:
                meta = os.fstat(fd)
                if (not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > 4096
                        or meta.st_uid != os.getuid()):
                    raise PermissionError
                state = json.load(file)
            for key in ("owner", "stop_epoch", "estop_gen", "pending", "stopping"):
                if type(state[key]) is not int or state[key] < 0:
                    raise ValueError("invalid fence")
        before = state.copy()
        yield state
        if before != state:
            fd, name = tempfile.mkstemp(dir=DIRECTORY)
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(state, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(name, STATE)
            finally:
                Path(name).unlink(missing_ok=True)


def adopt(s, owner):
    if owner > s.get("owner", 0):
        s.update(owner=owner, stop_epoch=0, estop_gen=0, pending=s.get("pending", 0), stopping=0)


def dispatch(action):
    return mac_host.dispatch(action, "docker", "1", "1")


# The Mac embeds this module when constructing the fixed remote command.
WORKER = "__EMBED_RELEASE_WORKER__"
TAG = lineage.TAG
ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError, OverflowError)


def revoke(active):
    if active is None:
        return True
    if not isinstance(active, dict) or not all(type(active.get(k)) is int for k in ("owner", "gen", "epoch")):
        return False
    deadline = time.monotonic() + lineage.LIMIT
    proved = True
    # Always inspect BOTH sessions, even on partial failure. The Docker
    # client's exit alone says nothing about the in-container publisher.
    for name in ("publisher", "client"):
        if name == "publisher" and name not in active:
            continue
        try:
            if not lineage.reap(active[name], active["digest"], deadline):
                proved = False
        except ERRORS:
            proved = False
    return proved


def emergency(owner, gen):
    # Publish revocation under the short sequence lock. Do not acquire the
    # operator lock, the mac_host control lock, or the publisher's lock.
    try:
        with sequence() as s:
            adopt(s, owner)
            if owner == s["owner"]:
                s["estop_gen"] = max(s["estop_gen"], gen)
            else:
                s["estop_gen"] += 1
            s["pending"] += 1
            active = s.get("release")
    except ERRORS:
        dispatch("estop")
        return 1
    rc = 1
    try:
        proved = revoke(active)
        rc = dispatch("estop")
        if not proved:
            rc = 1
    finally:
        with sequence() as s:
            s["pending"] -= 1
            if rc:
                s["estop_gen"] += 1
            elif active and s.get("release") == active:
                del s["release"]
    return rc


def release_match(state, owner, epoch, gen):
    return (state["owner"] == owner and state["stop_epoch"] == epoch and not state["stopping"]
            and state["estop_gen"] == gen and not state["pending"])


def issue_release(argv, env, owner, epoch, gen):
    """No ROS publication is possible until BOTH process identities are committed."""
    tail = ["woo-tb4-runtime", "python3", "-B", str(DEMO / "mac_host.py"), "--field", "release"]
    if (argv[:2] != ["docker", "exec"] or argv[-len(tail):] != tail
            or not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal")):
        return STALE
    env = dict(env)
    env[TAG] = secrets.token_hex(16)
    digest = hashlib.sha256(env[TAG].encode()).hexdigest()
    args = [*argv[:-len(tail)], "-e", TAG, tail[0], "python3", "-IB", "-c", WORKER, "release"]
    path = DIRECTORY / "authorize"
    path.unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX) as listener:
        directory = os.open(DIRECTORY, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # Short handle avoids the UNIX socket pathname limit for long HOME.
            listener.bind(f"/proc/self/fd/{directory}/authorize")
        finally:
            os.close(directory)
        listener.listen(1)
        listener.settimeout(.03)
        client = subprocess.Popen(args, start_new_session=True, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        active = None
        try:
            active = {"owner": owner, "gen": gen, "epoch": epoch, "digest": digest,
                      "client": lineage.verify(client.pid, digest)}
            with sequence() as s:
                if "release" in s or not release_match(s, owner, epoch, gen):
                    return STALE
                s["release"] = active
            return authorize(listener, client, active)
        finally:
            path.unlink(missing_ok=True)
            if client.poll() is None:
                # No publisher can pass the handshake without a registered client.
                if active:
                    revoke(active)
                client.wait(timeout=1)
            with sequence() as s:
                current = s.get("release")
            if current and current["digest"] == digest and revoke(current):
                with sequence() as s:
                    if s.get("release") == current:
                        del s["release"]


def authorize(listener, client, active):
    owner, epoch, gen = active["owner"], active["epoch"], active["gen"]
    deadline = time.monotonic() + 4
    while client.poll() is None and time.monotonic() < deadline:
        try:
            peer, _ = listener.accept()
            break
        except TimeoutError:
            continue
    else:
        return STALE
    with peer:
        pid, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if uid != os.getuid():
            return STALE
        publisher = lineage.verify(pid, active["digest"])
        registered = dict(active, publisher=publisher)
        with sequence() as s:
            if s.get("release") != active or not release_match(s, owner, epoch, gen):
                return STALE
            s["release"] = registered
        with sequence() as s:
            if s.get("release") != registered or not release_match(s, owner, epoch, gen):
                return STALE
            peer.sendall(b"G")
        try:
            rc = client.wait(timeout=15)
        except subprocess.TimeoutExpired:
            revoke(registered)
            return 1
        # A disconnected client, nonzero Docker code or unknown application
        # result must never be interpreted as a pre-publication rejection.
        if rc or any(lineage.members(pid)) or any(lineage.members(client.pid)):
            revoke(registered)
            return 1
        return 0


def profile(argv, arm, group):
    tail = ["woo-tb4-runtime", "python3", "-B", str(DEMO / "mac_host.py"), "--field", "start-real"]
    if argv[:2] != ["docker", "exec"] or argv[-len(tail):] != tail:
        raise ValueError("unexpected prepare command")
    items = argv[2:-len(tail)]
    if len(items) % 2 or any(opt != "-e" for opt in items[::2]):
        raise ValueError("unexpected docker options")
    settings = {}
    for item in items[1::2]:
        key, sep, value = item.partition("=")
        if not sep or key in settings:
            raise ValueError("ambiguous docker environment")
        settings[key] = value
    if settings.get("TB4_NO_DASH") != "1":
        raise ValueError("unexpected host dashboard setting")
    settings.update(
        TB4_FIELD_ARM=arm, TB4_V46_P1_ENABLED=group, TB4_NO_DASH="0",
        TB4_DASH_TELEMETRY="0", TB4_NO_RVIZ="0", TB4_SLIM_RVIZ="1",
        TB4_LAPTOP_SFX="1", TB4_REARM_ENABLED="0", TB4_AUTO_STOP_AFTER_DONE_S="0",
        TB4_RGB_RES="720", TB4_NO_CLEANUP="1",
    )
    options = [arg for k, v in settings.items() for arg in ("-e", k + "=" + v)]
    return ["docker", "exec", *options, *tail]


def current():
    try:
        run = (mac_host.RUNS / "current").resolve(strict=True)
    except OSError:
        return "", ""
    try:
        info = mac_host.launch_info(run)
        data = json.dumps([run.name, info["uid"], info["pid"], info["token"]], separators=(",", ":"))
        return run.name, hashlib.sha256(data.encode()).hexdigest()
    except (OSError, ValueError, TypeError, KeyError):
        return run.name, ""


def operate(action, arm, group, owner, epoch, gen):
    if action == "estop":
        return emergency(owner, gen)
    with sequence() as s:
        adopt(s, owner)
        if owner != s["owner"]:
            return STALE
        if action == "stop":
            if epoch <= s["stop_epoch"]:
                return STALE
            # Publish before waiting. A packet delayed in SSH cannot restart a
            # stopped run, even if the Mac client already hit its timeout.
            s.update(stop_epoch=epoch, stopping=1)

    def allowed():
        with sequence() as state:
            return (owner == state["owner"] and epoch == state["stop_epoch"]
                    and (action == "stop" or not state["stopping"])
                    and (action != "release" or (gen == state["estop_gen"] and not state["pending"])))

    original = mac_host.subprocess.run

    def checked(argv, **kwargs):
        if action == "start-real":
            argv = profile(argv, arm, group)
        if not allowed():
            return mac_host.subprocess.CompletedProcess([], STALE)
        if action == "release":
            code = issue_release(argv, kwargs["env"], owner, epoch, gen)
            return subprocess.CompletedProcess([], code)
        return original(argv, **kwargs)

    with exclusive("operator"):
        if not allowed():
            return STALE
        if action == "start-real":
            prior = current()
        mac_host.subprocess.run = checked
        try:
            rc = dispatch(action)
        finally:
            mac_host.subprocess.run = original
        if action == "stop" and rc == 0:
            with sequence() as s:
                if owner != s["owner"] or epoch != s["stop_epoch"]:
                    return STALE
                s["stopping"] = 0
        if action == "start-real" and rc in (0, 4):
            name, identity = current()
            if name and identity and name != prior[0] and identity != prior[1]:
                print(json.dumps({"run": name, "run_identity": identity}))
        return rc


def main(args):
    action, arm, group, owner, epoch, gen = args
    if (action not in ("undock", "start-real", "go", "abort", "stop", "estop", "release")
            or (arm, group) not in (("v46_all", "0"), ("v46_all", "1"), ("v45_all", "0"))
            or not all(n.isascii() and n.isdecimal() and len(n) <= 20 for n in (owner, epoch, gen))):
        return 2
    # A disconnected mux client must not abandon the operator lock while the
    # Docker child can still move, publish, or register a sound watcher.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    return operate(action, arm, group, int(owner), int(epoch), int(gen))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (*ERRORS, mac_host.subprocess.SubprocessError):
        sys.exit(1)
