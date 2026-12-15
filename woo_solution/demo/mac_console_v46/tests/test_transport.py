"""Fake ssh only. The fake never interprets a remote command or opens TCP."""
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from transport import LOOPBACK, TUNNEL_PORT, Master

FAKE = r'''#!/usr/bin/env python3
import os
import signal
import socket
import sys
import time
from pathlib import Path

a = sys.argv[1:]
kind = "master" if "-L" in a else "check" if "-O" in a else "client"
with open(os.environ["T52_EVENTS"], "a") as events:
    print(kind, os.getpid(), file=events)
assert "-T" in a and "-f" not in a
assert {"StrictHostKeyChecking=yes", "BatchMode=yes", "ControlPersist=no", "ForwardAgent=no"} <= set(a)
mux = Path(a[a.index("-S") + 1])
if kind == "master":
    lo = socket.inet_ntoa(bytes((127, 0, 0, 1)))
    assert a[-1] == "rnd-nt-gram"
    assert "ControlMaster=yes" in a and "ExitOnForwardFailure=yes" in a and "-N" in a
    assert a[a.index("-L")+1] == f"{lo}:18770:{lo}:8770"
    if os.getenv("T52_FAIL"):
        sys.exit(255)
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(mux))
    s.listen()
    signal.pause()
    sys.exit(0)
assert {"ControlMaster=no", "ProxyCommand=false", "ClearAllForwardings=yes"} <= set(a)
assert mux.is_socket()
if kind == "check":
    assert a[-3:] == ["-O", "check", "rnd-nt-gram"]
    sys.exit(0)
assert a[-2] == "rnd-nt-gram"
if a[-1] == "sleep":
    time.sleep(15)
if a[-1] == "fault":
    sys.exit(255)
print("ok")
'''


def install_fake(monkeypatch, tmp_path):
    path = tmp_path / "ssh"
    path.write_text(FAKE)
    path.chmod(0o700)
    log = tmp_path / "events"
    log.touch(mode=0o600)
    monkeypatch.setenv("T52_EVENTS", str(log))
    monkeypatch.setenv("TB4_MAC_HOST", "rnd-nt-gram")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return log


@pytest.fixture
def fake(monkeypatch, tmp_path):
    log = install_fake(monkeypatch, tmp_path)
    # AF_UNIX names have a short length limit.
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        yield Path(directory), log
        assert not (Path(directory) / "mux").exists()
    for entry in log.read_text().splitlines():
        with pytest.raises(ProcessLookupError):
            os.kill(int(entry.split()[1]), 0)


def events(log):
    return [line.split()[0] for line in log.read_text().splitlines()]


def test_one_tunnel_no_shell_no_replay(fake):
    directory, log = fake
    assert LOOPBACK == ".".join(map(str, (127, 0, 0, 1))) and TUNNEL_PORT == 18770
    with Master(directory) as master:
        output = master.run("opaque; exit 75", timeout=4)
        assert output.returncode == 0 and output.stdout == b"ok\n" and output.stderr is None
        assert master.run("fault", 4).returncode == 255
        with pytest.raises(subprocess.TimeoutExpired) as exc:
            master.run("sleep", 0.4)
        assert exc.value.cmd == "ssh"
    with pytest.raises(OSError):
        master.run("closed", 1)
    master.close()
    assert events(log) == ["master", "check", "client", "client", "client"]


def test_estop_does_not_wait_and_close_reaps_busy_client(fake):
    directory, log = fake
    with ThreadPoolExecutor(max_workers=1) as pool:
        with Master(directory) as master:
            pending = pool.submit(master.run, "sleep", 12)
            deadline = time.monotonic() + 4
            while "client" not in events(log) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert "client" in events(log)
            assert master.run("estop", 3).returncode == 0
            assert not pending.done()
        assert pending.result(timeout=3).returncode != 0
    assert events(log).count("master") == 1 and events(log).count("client") == 2


def test_closed_master_never_connects_directly(fake):
    directory, log = fake
    with Master(directory) as master:
        master._process.terminate()
        master._process.wait(timeout=3)
        with pytest.raises(OSError):
            master.run("ignored", 1)
    assert events(log) == ["master", "check"]


def test_startup_failure_is_clean(fake, monkeypatch):
    directory, log = fake
    monkeypatch.setenv("T52_FAIL", "1")
    with pytest.raises(OSError), Master(directory):
        pytest.fail("unexpected success")
    assert events(log) == ["master"]


def test_alias_and_directory_guard(fake, monkeypatch):
    directory, log = fake
    monkeypatch.setenv("TB4_MAC_HOST", "-unexpected")
    with pytest.raises(OSError), Master(directory):
        pytest.fail("accepted an unknown host")
    monkeypatch.delenv("TB4_MAC_HOST")
    directory.chmod(0o755)
    with pytest.raises(OSError), Master(directory):
        pytest.fail("accepted a shared directory")
    directory.chmod(0o700)
    path = directory / "mux"
    path.touch()
    with pytest.raises(OSError), Master(directory):
        pytest.fail("reused an unrelated socket")
    assert path.is_file()
    path.unlink()
    assert not log.read_text()
