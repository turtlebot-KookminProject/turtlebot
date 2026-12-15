"""A session alone must never give authority to signal even one PID."""
import hashlib
import os
import secrets
import select
import signal
import subprocess
import sys
import time

import lineage
import pytest

STARTER = r"""
import os, subprocess, sys
args = [sys.executable, "-IB", "-c", "import os; os.read(0, 1)"]
owned = subprocess.Popen(args)
env = os.environ.copy()
env.pop("TB4_RELEASE_TOKEN")
if sys.argv[1] == "wrong":
    import secrets
    env["TB4_RELEASE_TOKEN"] = secrets.token_hex(16)
other = subprocess.Popen(args, env=env)
print(owned.pid, other.pid, flush=True)
os.read(int(sys.argv[2]), 1)
"""


def watch(pid):
    fd = os.pidfd_open(pid)
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return fd, poll


@pytest.mark.parametrize("tag", ["missing", "wrong"])
def test_leaderless_mixed_session(tag, monkeypatch):
    # A dedicated pipe allows the non-owned member to exit on its own at teardown.
    r, w = os.pipe()
    env = dict(os.environ)
    env[lineage.TAG] = secrets.token_hex(16)
    digest = hashlib.sha256(env[lineage.TAG].encode()).hexdigest()
    with subprocess.Popen([sys.executable, "-IB", "-c", STARTER, tag, str(r)], env=env, pass_fds=(r,),
                          start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        os.close(r)
        owned, other = map(int, process.stdout.readline().split())
        record = lineage.verify(process.pid, digest)
        assert os.getsid(owned) == os.getsid(other) == record["sid"]
        assert os.getpgid(owned) == os.getpgid(other) == record["pgid"]
        a, dead = watch(owned)
        b, stranger = watch(other)
        sent = []
        send = signal.pidfd_send_signal

        def traced(fd, sig):
            # Verify the kernel fd's target, not a numeric PID supplied by a caller.
            with open(f"/proc/self/fdinfo/{fd}") as f:
                pid = int(next(line for line in f if line.startswith("Pid:")).split()[1])
            sent.append((pid, sig))
            assert pid == owned
            send(fd, sig)

        try:
            os.close(w)
            assert process.wait(2) == 0
            monkeypatch.setattr(signal, "pidfd_send_signal", traced)
            assert not lineage.reap(record, digest, time.monotonic() + .15)
            assert sent == [(owned, signal.SIGKILL)]
            assert dead.poll(100) and not stranger.poll(0)
        finally:
            process.stdin.close()
            os.close(a)
            os.close(b)
        assert not list(lineage.members(record["pid"])) or lineage.reap(record, digest, time.monotonic() + .1)
