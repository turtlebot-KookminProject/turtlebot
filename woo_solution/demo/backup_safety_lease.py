"""Lease Create 3 `safety_override=backup_only` for a wired field run and restore on exit."""
import argparse
import contextlib
import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from pi_motion_trace import completion_marker
from run_guard import lease_proof, strict_record

SSH = [
    "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "ConnectTimeout=3", "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=2",
    "-o", "HostName=192.168.185.3", "tb4",
]

VALID_MODES = ("backup_only", "full")

PI_LEASE_SCRIPT = r"""
import json
import os
import select
import signal
import sys
import time

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.signals import SignalHandlerOptions

CANDIDATE_NODES = ("/_do_not_use/motion_control", "/motion_control")
VALID_VALUES = ("none", "backup_only", "full")


def emit(event, **fields):
    try:
        print(json.dumps(dict(time=time.time(), event=event, **fields)), flush=True)
    except BrokenPipeError:
        pass  # A disconnected observer must not interrupt restoration.


def discover_motion_control(node, lease_alive, timeout_s=25.0):
    candidates = [
        (
            prefix,
            node.create_client(GetParameters, f"{prefix}/get_parameters"),
            node.create_client(SetParameters, f"{prefix}/set_parameters"),
        )
        for prefix in CANDIDATE_NODES
    ]
    deadline = time.monotonic() + timeout_s
    try:
        while rclpy.ok() and time.monotonic() < deadline and lease_alive():
            rclpy.spin_once(node, timeout_sec=0.1)
            for idx, (prefix, gcli, scli) in enumerate(candidates):
                if gcli.service_is_ready() and scli.service_is_ready():
                    for j, (_, og, os_) in enumerate(candidates):
                        if j != idx:
                            node.destroy_client(og)
                            node.destroy_client(os_)
                    return prefix, gcli, scli
    except Exception:
        pass
    for _, gcli, scli in candidates:
        try:
            node.destroy_client(gcli)
        except Exception:
            pass
        try:
            node.destroy_client(scli)
        except Exception:
            pass
    return None, None, None


def get_override(node, gcli):
    req = GetParameters.Request(names=["safety_override"])
    fut = gcli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
    res = fut.result() if fut.done() else None
    if not res or not res.values:
        return None
    val = res.values[0]
    if val.type != ParameterType.PARAMETER_STRING:
        return None
    return val.string_value


def set_override(node, gcli, scli, value, lease_alive=None):
    pval = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
    req = SetParameters.Request(parameters=[Parameter(name="safety_override", value=pval)])
    for _ in range(3):
        if lease_alive is not None and not lease_alive():
            return False
        fut = scli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
        res = fut.result() if fut.done() else None
        ok = bool(res and res.results and res.results[0].successful)
        if ok and get_override(node, gcli) == value:
            return True
        time.sleep(0.1)
    return False


def main():
    target_mode = sys.argv[1] if len(sys.argv) > 1 else "backup_only"
    if target_mode not in ("backup_only", "full"):
        emit("lease_error", error=f"invalid target mode: {target_mode}")
        return 2

    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(
        f"woo_backup_lease_{os.getpid()}",
        enable_rosout=False,
        start_parameter_services=False,
    )
    prefix = None
    gcli = scli = None
    old = None
    changed = False
    stdin_fd = sys.stdin.fileno()
    last_ping = time.monotonic()

    def lease_alive():
        nonlocal last_ping
        now = time.monotonic()
        if stopping or now - last_ping > 10.0:
            return False
        while select.select([stdin_fd], [], [], 0)[0]:
            if not os.read(stdin_fd, 256):
                return False
            last_ping = now
        return True

    def confirm_original():
        nonlocal last_ping
        # A heartbeat may already be in flight. Only a distinct reply proves
        # the observer has recorded the original and disabled reconnection.
        emit("lease_original", node=prefix, old=old)
        deadline = time.monotonic() + 10.0
        while not stopping and time.monotonic() < deadline:
            if select.select([stdin_fd], [], [], 0.25)[0]:
                data = os.read(stdin_fd, 256)
                if not data:
                    break
                if b"+" in data:
                    last_ping = time.monotonic()
                    return True
        return False

    try:
        prefix, gcli, scli = discover_motion_control(node, lease_alive, timeout_s=25.0)
        if prefix is None:
            emit("lease_error", error="motion_control parameter service not found")
            return 1
        old = get_override(node, gcli)
        if old not in VALID_VALUES:
            emit("lease_error", node=prefix, error=f"unexpected safety_override value: {old!r}")
            return 1
        if not lease_alive():
            return 1
        if old != target_mode:
            if not confirm_original():
                return 1
            # A failed readback may follow a successful mutation.
            changed = True
            if not set_override(node, gcli, scli, target_mode, lease_alive):
                emit("lease_error", node=prefix, old=old, error=f"failed to set safety_override={target_mode}")
                return 1
        emit("lease_acquired", node=prefix, old=old, active=target_mode, changed=changed)

        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.05)
            select.select([stdin_fd], [], [], 0.25)
            if not lease_alive():
                if time.monotonic() - last_ping > 10.0:
                    emit("lease_timeout", node=prefix)
                break
    finally:
        restored_ok = False
        if old in VALID_VALUES:
            try:
                restored_ok = (set_override(node, gcli, scli, old) if changed
                               else get_override(node, gcli) == old)
            except Exception as exc:
                emit("lease_error", node=prefix, error=f"restore failed: {exc}")
            emit("lease_restored", node=prefix, restored=old, verified=restored_ok, unchanged=not changed)
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()
    return 0 if restored_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _write_event(log_file, event, **fields):
    log_file.write(json.dumps(dict(time=time.time(), event=event, **fields)) + "\n")
    log_file.flush()


def _open_log(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o644)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("lease log must be a private regular file")
        return fd
    except BaseException:
        os.close(fd)
        raise


UNACQUIRED = "backup_safety_lease_unacquired"


def _publish_unacquired(run_dir, summary):
    """Leave the warning for the autopilot, the only writer of events.jsonl.

    Other processes append to that file without a lock, so this one never opens it.
    The record is written to a private file and renamed into place. A failure
    removes only that private file.
    """
    record = {"time": time.time(), "event": UNACQUIRED, **summary}
    data = (json.dumps(record, allow_nan=False) + "\n").encode()
    target = run_dir / (UNACQUIRED + ".json")
    pending = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        try:
            try:
                written = 0
                while written < len(data):
                    count = os.write(fd, data[written:])
                    if count <= 0:
                        raise OSError("short lease warning write")
                    written += count
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(pending, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(pending)
            raise
    except OSError as exc:
        print(f"WARN: cannot publish {target.name}: {exc}", file=sys.stderr)


class LeaseEvidence:
    def __init__(self):
        self.pending = b""
        self.acquired = False
        self.original = None
        self.failed = False
        self.restored = False
        self.reason = None

    @property
    def verified(self):
        return self.restored and not self.failed and not self.pending

    @property
    def before_lease(self):
        return self.original is None and not self.failed and not self.pending

    def record(self, event):
        if not isinstance(event, dict):
            self.failed = True
            return
        kind = event.get("event")
        if kind == "lease_error" and isinstance(event.get("error"), str):
            self.reason = event["error"][:256]
        old = event.get("restored" if kind == "lease_restored" else "old")
        if old not in ("none", *VALID_MODES) or self.restored:
            self.failed = True
            return
        if self.original is None:
            self.original = old
            if kind == "lease_original":
                return
        if old != self.original:
            self.failed = True
        elif kind == "lease_acquired" and not self.acquired:
            self.acquired = True
        elif kind == "lease_restored" and self.acquired and event.get("verified") is True:
            self.restored = True
        else:
            # Errors, out-of-order events and negative readbacks are sticky.
            self.failed = True


def _drain_fd(fd, log_file, evidence, *, final=False):
    while True:
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            # A descendant can keep the pipe open after SSH exits. EAGAIN
            # is not EOF and a pending fragment cannot certify a lease.
            if final and evidence.pending:
                _write_event(log_file, "lease_output", text=evidence.pending.decode("utf-8", "replace"))
                evidence.pending = b""
                evidence.failed = True
            break
        except OSError as exc:
            evidence.failed = True
            _write_event(log_file, "lease_output", text=str(exc))
            data = b""
        *lines, evidence.pending = (evidence.pending + data).split(b"\n")
        if not data and evidence.pending:
            lines.append(evidence.pending)
            evidence.pending = b""
        for raw_line in lines:
            try:
                line = raw_line.decode("utf-8").strip()
                event = strict_record(line)
                if event.get("event") not in ("lease_original", "lease_acquired", "lease_restored",
                                               "lease_error", "lease_timeout"):
                    raise ValueError("not a Pi lease event")
            except (TypeError, ValueError, RecursionError):
                evidence.failed = True
                _write_event(log_file, "lease_output", text=raw_line.decode("utf-8", "replace"))
            else:
                log_file.write(line + "\n")
                log_file.flush()
                evidence.record(event)
        if not data:
            return False
    return True


def main(run_dir: Path, mode: str = "backup_only", check_seconds: float | None = None) -> int:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}")
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_cmd = (
        "source /etc/turtlebot4/setup.bash && "
        "exec python3 -u -c " + shlex.quote(PI_LEASE_SCRIPT) + " " + shlex.quote(mode)
    )
    stopping = False
    marker = completion_marker(run_dir)

    def ending():
        return stopping or (marker is not None and marker.exists())

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    proc = None
    next_connect = 0.0
    next_ping = 0.0
    evidence = LeaseEvidence()
    check_deadline = None

    log_path = run_dir / "backup_safety_lease.log"
    try:
        log_fd = _open_log(log_path)
    except OSError as exc:
        print(f"WARN: cannot open lease log: {exc}", file=sys.stderr)
        return 1
    with os.fdopen(log_fd, "a", buffering=1, encoding="utf-8") as log_file:
        _write_event(log_file, "lease_runner_start", mode=mode, check_seconds=check_seconds)
        try:
            while not ending():
                now = time.monotonic()
                if proc is None and now >= next_connect and not ending():
                    proc = subprocess.Popen(
                        [*SSH, remote_cmd],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        bufsize=0,
                        # Keep the SSH readback channel alive during launch group signals.
                        start_new_session=True,
                    )
                    os.set_blocking(proc.stdout.fileno(), False)
                    next_ping = now
                    _write_event(log_file, "lease_ssh_connected", mode=mode)

                if proc is not None:
                    before_original = evidence.original is None
                    _drain_fd(proc.stdout.fileno(), log_file, evidence)
                    confirm = (before_original and evidence.original is not None
                               and not evidence.failed and not evidence.acquired)
                    if check_seconds is not None and evidence.acquired and check_deadline is None:
                        check_deadline = time.monotonic() + max(0.0, float(check_seconds))
                    if check_deadline is not None and time.monotonic() >= check_deadline:
                        _write_event(log_file, "lease_check_complete", check_seconds=check_seconds)
                        break

                    rc = proc.poll()
                    if rc is not None:
                        _drain_fd(proc.stdout.fileno(), log_file, evidence, final=True)
                        _write_event(log_file, "lease_exit", code=rc)
                        if not evidence.reason or evidence.before_lease:
                            evidence.reason = f"SSH lease exit {rc}"
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                        proc.stdout.close()
                        proc = None
                        if rc != 255 or check_seconds is not None or not evidence.before_lease:
                            evidence.failed |= rc != 0
                            break
                        next_connect = now + 5.0
                    elif (confirm or now >= next_ping) and not ending():
                        try:
                            proc.stdin.write(b"+" if confirm else b".")
                            proc.stdin.flush()
                        except OSError:
                            if evidence.original is not None:
                                evidence.failed = True
                        next_ping = now + 2.0
                time.sleep(0.1)
        finally:
            if proc is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                # Without an original no '+' was sent, and closing stdin
                # precludes any later acknowledgement. Keep the full restore
                # grace for every possible mutation.
                closed_at = time.monotonic()
                while proc.poll() is None:
                    if time.monotonic() >= closed_at + (26.0 if evidence.original is not None else 0.75):
                        break
                    _drain_fd(proc.stdout.fileno(), log_file, evidence)
                    time.sleep(0.05)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                _drain_fd(proc.stdout.fileno(), log_file, evidence, final=True)
                evidence.failed |= proc.poll() != 0
                proc.stdout.close()
            token = os.environ.get("TB4_LAUNCH_INSTANCE")
            summary = {"acquired": evidence.acquired, "original": evidence.original,
                       "restored_verified": evidence.verified, "launch_instance": token}
            if not evidence.acquired and evidence.original is None:
                # Reuse the failed read/transport evidence. A new SSH session
                # could block teardown and cannot prove what the old one did.
                reason = evidence.reason or ("stopped before acquisition" if ending()
                                             else "no original safety_override readback")
                candidate = {**summary, "backup_limit_active": True, "robot_safety_override": None,
                             "unacquired_reason": reason}
                try:
                    lease_proof(log_path, token, legacy=token is None,
                                pending_stop={"event": "lease_runner_stop", **candidate})
                except (OSError, ValueError, TypeError, KeyError, RecursionError):
                    summary["never_mutated"] = False
                else:
                    summary = candidate
            _write_event(log_file, "lease_runner_stop", **summary)
            if summary.get("backup_limit_active"):
                _publish_unacquired(run_dir, summary)

    return 0 if evidence.verified else 1


def _cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("mode", nargs="?", default="backup_only", choices=VALID_MODES)
    ap.add_argument("--check-seconds", type=float, default=None)
    args = ap.parse_args()
    raise SystemExit(main(args.run_dir, args.mode, args.check_seconds))


if __name__ == "__main__":
    _cli()
