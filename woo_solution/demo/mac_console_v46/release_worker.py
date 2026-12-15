"""Container interlock, sent over the existing docker exec, never installed."""
import hashlib
import json
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path

import lineage


def isolated_release(report, digest):
    os.setsid()
    leader = os.getpid()
    record = lineage.verify(leader, digest)
    # The container entrypoint can also clean up after a killed publisher,
    # independently of host-side PID translations and the SSH connection.
    with os.fdopen(report, "w") as stream:
        json.dump(record, stream)
    sys.path.insert(0, str(Path.home() / "tb4_demo" / "demo"))
    import mac_host

    directory = mac_host.RUNS / ".mac-console-fence"
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(3)
        fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            channel.connect(f"/proc/self/fd/{fd}/authorize")
        finally:
            os.close(fd)
        if channel.recv(1) != b"G":
            return 1
        deadline = time.monotonic() + 15

        def still_granted():
            if time.monotonic() >= deadline or select.select([channel], [], [], 0)[0]:
                return False
            fd = os.open(directory / "sequence.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as f:
                state = json.loads(f.read(4097))
            grant = state.get("release") or {}
            return (grant.get("digest") == digest and grant.get("gen") == state["estop_gen"]
                    and grant.get("epoch") == state["stop_epoch"] and not state["stopping"]
                    and grant.get("owner") == state["owner"] and not state["pending"]
                    and "publisher" in grant)

        def foreground(cmd, **kwargs):
            expected = ["timeout", "-k", "3", "15", "bash", str(mac_host.ROOT / "field.sh"), "release"]
            if cmd != expected or kwargs.get("start_new_session") or not still_granted():
                raise ValueError("unauthorized release")
            # Supervise wall time and the actual session. An early EOF on either
            # output descriptor must never detach a late ROS publication.
            child = os.fork()
            if not child:
                # The interpreter is single-threaded. Parent death and a new
                # generation both veto the field command immediately before exec.
                lineage.parent_guard(leader)
                try:
                    with open(os.devnull, "r+b") as null:
                        for fd in range(3):
                            os.dup2(null.fileno(), fd)
                    if not still_granted():
                        os._exit(5)
                    os.execvp(cmd[4], cmd[4:])
                finally:
                    os._exit(1)
            rc = 1
            exited = 0
            try:
                while still_granted():
                    exited, status = os.waitpid(child, os.WNOHANG)
                    if exited:
                        if not status and not any(lineage.members(leader, skip_self=True)):
                            rc = 0
                        break
                    if select.select([channel], [], [], .01)[0]:
                        break
            finally:
                if not lineage.reap(record, digest, time.monotonic() + lineage.LIMIT, skip_self=True):
                    rc = 1
                if not exited:
                    os.waitpid(child, os.WNOHANG)
            return subprocess.CompletedProcess(cmd, rc)

        original = mac_host.subprocess.run
        mac_host.subprocess.run = foreground
        try:
            return mac_host.ros_side("release")
        finally:
            mac_host.subprocess.run = original


def main():
    if sys.argv[1:] != ["release"] or lineage.TAG not in os.environ:
        return 2
    digest = hashlib.sha256(os.environ[lineage.TAG].encode()).hexdigest()
    parent = os.getpid()
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if not child:
        lineage.parent_guard(parent)
        os.close(read_fd)
        try:
            os._exit(isolated_release(write_fd, digest))
        except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError):
            os._exit(1)
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as stream:
        identity = stream.read(4097)
    _, status = os.waitpid(child, 0)
    if not identity:
        return 1
    leader = json.loads(identity)
    if leader["pid"] != child or not lineage.reap(leader, digest, time.monotonic() + lineage.LIMIT):
        return 1
    return 0 if status == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
