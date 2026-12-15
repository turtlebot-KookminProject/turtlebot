"""One foreground OpenSSH master, a loopback tunnel, and independent mux clients."""
import os
import socket
import stat
import subprocess
import threading
import time
from pathlib import Path

LOOPBACK = socket.inet_ntoa(bytes((127, 0, 0, 1)))
TUNNEL_PORT = 18770
_HOST = "rnd-nt-gram"
_FORWARD = f"{LOOPBACK}:{TUNNEL_PORT}:{LOOPBACK}:8770"


def _reap(children):
    for process in children:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 2
    for process in children:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Master:
    def __init__(self, directory: Path):
        self._socket = directory / "mux"
        self._base = [
            "ssh", "-T", "-S", str(self._socket),
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForkAfterAuthentication=no", "-o", "ControlPersist=no",
            "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
            "-o", "PermitLocalCommand=no", "-o", "ConnectionAttempts=1",
            "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
        ]
        self._process = None
        self._closing = False
        self._starting = set()
        self._clients = set()

    def __enter__(self):
        directory = self._socket.parent.lstat()
        if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid()
                or stat.S_IMODE(directory.st_mode) != 0o700 or os.path.lexists(self._socket)
                or self._process is not None or self._closing):
            raise OSError("전용 임시 폴더를 확인하세요.")
        if os.environ.get("TB4_MAC_HOST", _HOST) != _HOST:
            raise OSError("등록된 Gram 별칭만 허용합니다.")
        try:
            self._process = subprocess.Popen(
                [*self._base, "-o", "ControlMaster=yes", "-o", "ExitOnForwardFailure=yes",
                 "-N", "-L", _FORWARD, _HOST],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 12
            while self._process.poll() is None and time.monotonic() < deadline:
                if self._socket.is_socket() and self._client(["-O", "check", _HOST], 2).returncode == 0:
                    return self
                time.sleep(0.05)
            raise OSError("Gram SSH 연결과 터널 포트를 확인하세요.")
        except BaseException:
            self.close()
            raise

    def run(self, command: str, timeout: float) -> subprocess.CompletedProcess:
        return self._client([_HOST, command], timeout)

    def _client(self, args, timeout):
        # A lost mux must fail closed. Never retry an ambiguous field action.
        # Only close() waits for pending spawns. Clients never queue behind one another.
        registered = threading.Event()
        self._starting.add(registered)
        try:
            if self._closing or self._process is None or self._process.poll() is not None:
                raise OSError("Gram SSH 연결이 닫혔습니다.")
            process = subprocess.Popen(
                [*self._base, "-o", "ControlMaster=no", "-o", "ProxyCommand=false",
                 "-o", "ClearAllForwardings=yes", *args],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            self._clients.add(process)
        finally:
            registered.set()
            self._starting.discard(registered)
        try:
            try:
                data, _ = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                raise subprocess.TimeoutExpired("ssh", timeout) from None
            return subprocess.CompletedProcess(["ssh"], process.returncode, data)
        finally:
            _reap([process])
            process.stdout.close()
            self._clients.discard(process)

    def close(self):
        self._closing = True
        for registered in self._starting.copy():
            registered.wait()
        if self._process is not None:
            _reap([*self._clients.copy(), self._process])
            self._socket.unlink(missing_ok=True)
            self._process = None

    def __exit__(self, *_):
        self.close()
