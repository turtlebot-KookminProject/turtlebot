"""Lease Create 3 `safety_override=backup_only` for a wired field run and restore on exit."""
import argparse
import json
import os
from pathlib import Path
import selectors
import shlex
import signal
import subprocess
import sys
import time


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

CANDIDATE_NODES = ("/_do_not_use/motion_control", "/motion_control")
VALID_VALUES = ("none", "backup_only", "full")


def emit(event, **fields):
    print(json.dumps(dict(time=time.time(), event=event, **fields)), flush=True)


def discover_motion_control(node, timeout_s=25.0):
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
        while rclpy.ok() and time.monotonic() < deadline:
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


def set_override(node, gcli, scli, value):
    pval = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
    req = SetParameters.Request(parameters=[Parameter(name="safety_override", value=pval)])
    for _ in range(3):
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

    rclpy.init()
    node = rclpy.create_node(
        f"woo_backup_lease_{os.getpid()}",
        enable_rosout=False,
        start_parameter_services=False,
    )
    prefix = None
    gcli = scli = None
    old = None
    changed = False
    try:
        prefix, gcli, scli = discover_motion_control(node, timeout_s=25.0)
        if prefix is None:
            emit("lease_error", error="motion_control parameter service not found")
            return 1
        old = get_override(node, gcli)
        if old not in VALID_VALUES:
            emit("lease_error", node=prefix, error=f"unexpected safety_override value: {old!r}")
            return 1
        if old != target_mode:
            if not set_override(node, gcli, scli, target_mode):
                emit("lease_error", node=prefix, error=f"failed to set safety_override={target_mode}")
                return 1
            changed = True
        emit("lease_acquired", node=prefix, old=old, active=target_mode, changed=changed)

        stdin_fd = sys.stdin.fileno()
        last_ping = time.monotonic()
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.05)
            rlist, _, _ = select.select([stdin_fd], [], [], 0.25)
            now = time.monotonic()
            if rlist:
                chunk = os.read(stdin_fd, 256)
                if not chunk:
                    break
                last_ping = now
            if now - last_ping > 10.0:
                emit("lease_timeout", node=prefix)
                break
    finally:
        restored_ok = True
        if changed and old is not None and gcli is not None and scli is not None:
            restored_ok = set_override(node, gcli, scli, old)
            emit("lease_restored", node=prefix, restored=old, verified=restored_ok)
        elif prefix is not None:
            emit("lease_restored", node=prefix, restored=old, verified=True, unchanged=True)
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


def _drain_fd(fd, log_file, acquired_flag):
    while True:
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            break
        except OSError:
            return False
        if not data:
            return False
        for raw_line in data.decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            log_file.write(line + "\n")
            log_file.flush()
            try:
                parsed = json.loads(line)
                if parsed.get("event") == "lease_acquired":
                    acquired_flag[0] = True
                elif parsed.get("event") == "lease_restored":
                    acquired_flag[1] = bool(parsed.get("verified", False))
            except ValueError:
                pass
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

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    proc = None
    next_connect = 0.0
    next_ping = 0.0
    acquired_state = [False, False]  # [acquired, restored_verified]
    check_deadline = None

    with (run_dir / "backup_safety_lease.log").open("a", buffering=1) as log_file:
        _write_event(log_file, "lease_runner_start", mode=mode, check_seconds=check_seconds)
        try:
            while not stopping:
                now = time.monotonic()
                if proc is None and now >= next_connect:
                    proc = subprocess.Popen(
                        [*SSH, remote_cmd],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        bufsize=0,
                    )
                    os.set_blocking(proc.stdout.fileno(), False)
                    next_ping = now
                    _write_event(log_file, "lease_ssh_connected", mode=mode)

                if proc is not None:
                    _drain_fd(proc.stdout.fileno(), log_file, acquired_state)
                    if check_seconds is not None and acquired_state[0] and check_deadline is None:
                        check_deadline = time.monotonic() + max(0.0, float(check_seconds))
                    if check_deadline is not None and time.monotonic() >= check_deadline:
                        _write_event(log_file, "lease_check_complete", check_seconds=check_seconds)
                        break

                    rc = proc.poll()
                    if rc is not None:
                        _drain_fd(proc.stdout.fileno(), log_file, acquired_state)
                        _write_event(log_file, "lease_exit", code=rc)
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                        proc = None
                        if check_seconds is not None:
                            break
                        next_connect = now + 5.0
                    elif now >= next_ping:
                        try:
                            proc.stdin.write(b".")
                            proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        next_ping = now + 2.0
                time.sleep(0.1)
        finally:
            if proc is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                deadline = time.monotonic() + 8.0
                while proc.poll() is None and time.monotonic() < deadline:
                    _drain_fd(proc.stdout.fileno(), log_file, acquired_state)
                    time.sleep(0.05)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                _drain_fd(proc.stdout.fileno(), log_file, acquired_state)
            _write_event(log_file, "lease_runner_stop")

    if check_seconds is not None:
        return 0 if (acquired_state[0] and acquired_state[1]) else 1
    return 0


def _cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("mode", nargs="?", default="backup_only", choices=VALID_MODES)
    ap.add_argument("--check-seconds", type=float, default=None)
    args = ap.parse_args()
    raise SystemExit(main(args.run_dir, args.mode, args.check_seconds))


if __name__ == "__main__":
    _cli()
