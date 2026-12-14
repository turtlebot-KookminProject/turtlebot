"""Track one field launch across stop calls. Linux signals use pinned pidfds."""
import fcntl
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
TOKEN = "TB4_LAUNCH_INSTANCE"
LINUX = sys.platform.startswith("linux")
TRANSPORTS = {"ssh", "scp", "sftp"}


class Unverified(RuntimeError):
    pass


def pid_namespace(pid):
    return os.readlink(f"/proc/{pid}/ns/pid")


def namespace():
    if LINUX:
        if int(os.readlink("/proc/self")) != os.getpid():
            raise Unverified("procfs belongs to another PID namespace")
        return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                pid_namespace("self")]
    return [os.uname().nodename, psutil.boot_time()]


def start_time(proc):
    if LINUX:
        # The comm field is parenthesized and can contain spaces or closing parentheses.
        return int(Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    return proc.create_time()


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def strict_record(text):
    obj = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_finite_number,
                     parse_float=_finite_number)
    if not isinstance(obj, dict):
        raise TypeError("expected a JSON object")
    return obj


def _open_regular(path, flags):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        # The lease writer refuses an aliased file. Evidence under a second name proves nothing.
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a private regular file")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _present(path):
    """Whether the name exists at all. A broken link or a special file is present."""
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _launched(runs):
    """Whether any run folder still holds a record written by a launch or by its lease runner."""
    return any(_present(run / name) for run in runs.iterdir() if re.fullmatch(r"\d{8}_\d{6}", run.name)
               for name in ("launch_identity.json", "backup_safety_lease.log"))


def _metadata(path):
    try:
        with open(path, encoding="utf-8", opener=_open_regular) as stream:
            return strict_record(stream.read())
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        raise Unverified(f"invalid {path.name}") from exc


# Only fields emitted by the runner and the Pi protocol may certify a lease.
_FIELDS = {
    "lease_runner_start": {"mode", "check_seconds"},
    "lease_ssh_connected": {"mode"},
    "lease_error": {"node", "error", "robot_safety_override"},
    "lease_exit": {"code"},
    "lease_original": {"node", "old"},
    "lease_acquired": {"node", "old", "active", "changed"},
    "lease_check_complete": {"check_seconds"},
    "lease_restored": {"node", "restored", "verified", "unchanged"},
    "lease_runner_stop": {"acquired", "original", "restored_verified"},
}
_UNACQUIRED_FIELDS = {"backup_limit_active", "robot_safety_override", "unacquired_reason", "never_mutated"}
_READ_ERRORS = {"motion_control parameter service not found", "motion_control not found",
                "unexpected safety_override value: None"}
_MODES = {"backup_only", "full"}


def _check_row(row, token, legacy):
    kind = row["event"]
    allowed = _FIELDS[kind]
    if kind == "lease_runner_stop" and row["acquired"] is False:
        allowed = allowed | _UNACQUIRED_FIELDS
    if (row.keys() - allowed - {"event", "time", "launch_instance"}
            or any(isinstance(v, (dict, list)) for v in row.values())
            or type(row.get("time", 0)) not in (int, float)
            or type(row.get("code", 0)) is not int
            or ("active" in row and row["active"] not in _MODES)
            or ("mode" in row and row["mode"] not in _MODES)
            or ("node" in row and not isinstance(row["node"], str))
            or (row.get("check_seconds") is not None and type(row["check_seconds"]) not in (int, float))):
        raise ValueError("invalid lease record")
    instance = row.get("launch_instance")
    if instance is not None:
        if not isinstance(instance, str) or not instance or instance != token:
            raise ValueError("wrong lease token")
    elif not legacy and ("launch_instance" in row or kind == "lease_runner_stop"):
        raise ValueError("missing lease token")


def _prewrite(rows, stop):
    if (stop["acquired"] is not False or stop["original"] is not None
            or stop["restored_verified"] is not False or stop.get("never_mutated", True) is not True
            or stop.get("backup_limit_active", True) is not True):
        raise ValueError("not an untouched lease")
    reasons = {"stopped before acquisition", "no original safety_override readback"}
    phase = "connecting"
    for row in rows:
        kind = row["event"]
        if kind == "lease_ssh_connected" and phase in ("connecting", "retry"):
            phase = "connecting"
            continue
        if kind == "lease_error" and phase == "connecting":
            phase = "error"
            if "error" not in row and row.get("robot_safety_override") == "none":
                continue
            if row["error"] in _READ_ERRORS:
                reasons.add(row["error"])
                continue
        if kind == "lease_exit" and phase in ("connecting", "error") and row["code"] != 0:
            phase = "retry" if row["code"] == 255 and phase == "connecting" else "exited"
            reasons.add(f"SSH lease exit {row['code']}")
            continue
        raise ValueError("unverified pre-write history")
    if "unacquired_reason" in stop and stop["unacquired_reason"] not in reasons:
        raise ValueError("unverified reason")


def _restored(rows, stop, mode):
    old = stop["original"]
    if old not in {"none", *_MODES}:
        raise ValueError("invalid original override")

    # A transport retry is allowed only before the original is recorded.
    history = iter(rows)
    row = next(history, {})
    while row.get("event") == "lease_ssh_connected":
        row = next(history, {})
        if row.get("event") == "lease_exit" and row["code"] == 255:
            row = next(history, {})
            if row.get("event") != "lease_ssh_connected":
                raise ValueError("missing reconnect")

    # No lease_original is emitted for an unchanged lease. Older recordings
    # may only have acquired.old and restored.restored without change flags.
    acknowledged = row.get("event") == "lease_original"
    if acknowledged:
        if row["old"] != old:
            raise ValueError("conflicting original")
        row = next(history, {})
    if row.get("event") != "lease_acquired" or row["old"] != old:
        raise ValueError("missing or conflicting acquisition")
    active = row.get("active", mode)
    changed = old != active if active is not None else acknowledged or old == "none"
    if ((mode is not None and active != mode) or row.get("changed", changed) is not changed
            or (acknowledged and not changed) or (row.get("changed") is True and not acknowledged)):
        raise ValueError("contradictory acquisition")

    row = next(history, {})
    if row.get("event") == "lease_check_complete":
        row = next(history, {})
    unchanged = not changed
    if (row.get("event") != "lease_restored" or row["verified"] is not True
            or row["restored"] != old or row.get("unchanged", unchanged) is not unchanged):
        raise ValueError("missing or conflicting readback")
    exit_row = next(history, None)
    if exit_row is not None and (exit_row["event"] != "lease_exit" or exit_row["code"] != 0
                                 or next(history, None) is not None):
        raise ValueError("unexpected records after restoration")


def lease_proof(log, token, legacy, *, pending_stop=None):
    """Validate one whole execution. The writer can check its proposed final record."""
    with open(log, encoding="utf-8", opener=_open_regular) as stream:
        rows = [strict_record(line) for line in stream]
    if pending_stop is not None:
        rows.append(pending_stop)
    for row in rows:
        _check_row(row, token, legacy)
    if not rows or rows[-1]["event"] != "lease_runner_stop":
        raise ValueError("missing lease stop")
    stop = rows.pop()
    restored = stop["acquired"] is True and stop["restored_verified"] is True
    if not rows:
        # Historical successful summaries have no trace and may omit original.
        if not restored or stop.get("original", "none") not in {"none", *_MODES}:
            raise ValueError("invalid standalone summary")
        return True, False
    if (rows[0]["event"] != "lease_runner_start"
            or any(row["event"] in ("lease_runner_start", "lease_runner_stop") for row in rows[1:])):
        raise ValueError("expected exactly one lease execution")
    modes = {row["mode"] for row in rows if "mode" in row}
    if len(modes) > 1 or len({row["node"] for row in rows if "node" in row}) > 1:
        raise ValueError("inconsistent lease target")
    if restored:
        _restored(rows[1:], stop, next(iter(modes), None))
        return True, False
    _prewrite(rows[1:], stop)
    readings = {row.get("robot_safety_override") for row in [*rows, stop]}
    if not readings <= {None, "none"}:
        raise ValueError("unexpected override")
    return False, "none" in readings


def _lease_setting(run, state):
    """Every existing record of the setting must agree. demo.sh writes it to run_args.json too."""
    settings = [state["backup_safety_lease"]] if "backup_safety_lease" in state else []
    path = run / "run_args.json"
    if not settings or _present(path):
        recorded = _metadata(path)
        if not settings or "backup_safety_lease" in recorded:
            settings.append(recorded["backup_safety_lease"])
    if any(type(value) is not bool or value is not settings[0] for value in settings):
        raise ValueError("conflicting lease setting")
    return settings[0]


def require_restored(run, state):
    legacy = "backup_safety_lease" not in state
    try:
        required = _lease_setting(run, state)
        log = run / "backup_safety_lease.log"
        if required is False and not _present(log):
            return
        restored, observed_none = lease_proof(log, state.get("token"), legacy)
        if restored:
            if not required:
                raise ValueError("lease activity despite disabled setting")
            return
        reading = "recorded safety_override=none" if observed_none else "current value unknown"
        print(f"WARN: {run.name}: backup safety lease was never acquired (original=null); "
              f"robot safety_override unchanged by lease ({reading}); allowing next run", file=sys.stderr)
        return
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    raise Unverified(f"{run.name}: backup safety lease restoration unverified; check backup_safety_lease.log")


def read_state(runs):
    pid_file = runs / "current.pid"
    current = runs / "current"
    if not (_present(current) or _present(pid_file) or _launched(runs)):
        return None  # Nothing was ever launched here.
    # Any trace of an earlier launch must lead to an identity that can be verified.
    try:
        run = current.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise Unverified("current is missing or broken; point it at the last run so that it can be verified") from exc
    if run.parent != runs or not re.fullmatch(r"\d{8}_\d{6}", run.name):
        raise Unverified("current does not point to a field run")
    state = _metadata(run / "launch_identity.json")
    if state.get("closed") and not pid_file.exists():
        require_restored(run, state)
        return None
    if (state["run"] != str(run) or state["namespace"] != namespace()
            or state["uid"] != os.getuid() or not re.fullmatch("[0-9a-f]{32}", state["token"])
            or state["pid"] < 2 or (pid_file.exists() and state["pid"] != int(pid_file.read_text()))):
        raise Unverified("run identity, owner, PID or PID namespace mismatch")
    return state


def validate(proc, state):
    if proc.uids().effective != state["uid"]:
        raise Unverified("process owner changed")
    if os.getsid(proc.pid) != state["pid"] and Path(proc.exe()).name not in TRANSPORTS:
        raise Unverified("process session changed")
    if LINUX and pid_namespace(proc.pid) != state["namespace"][1]:
        raise Unverified("process PID namespace changed")
    argv = proc.cmdline()
    if not argv or proc.environ().get(TOKEN) != state["token"]:
        raise Unverified("member has no matching launch identity")
    if any(Path(part).name in {"sshd", "demo_console.py", "demo_dashboard.py"} for part in argv):
        raise Unverified("protected process in launch session")
    if any(part.startswith("run_dir:=") and part != "run_dir:=" + state["run"] for part in argv):
        raise Unverified("member belongs to a different run")
    if proc.pid != state["pid"]:
        return
    # ros2 may be an interpreter script. Require the exact ros2 launch invocation.
    if (start_time(proc) != state["start"] or os.getpgid(proc.pid) != proc.pid
            or not any(Path(a).name == "ros2" and argv[i + 1:i + 4] == [
                "launch", str(HERE / "demo.launch.py"), "run_dir:=" + state["run"]
            ] for i, a in enumerate(argv))):
        raise Unverified("launch leader identity changed")


def members(state):
    found = []
    for pid in psutil.pids():
        try:
            proc = psutil.Process(pid)
            if os.getsid(pid) != state["pid"]:
                if pid == state["pid"]:
                    raise Unverified("leader PID was reused by another session")
                # Lease SSH can run in its own session while waiting for verified restoration.
                if (proc.name() not in TRANSPORTS or proc.uids().effective != state["uid"]
                        or proc.environ().get(TOKEN) != state["token"]):
                    continue
            if proc.status() != psutil.STATUS_ZOMBIE:
                validate(proc, state)
                found.append((proc, start_time(proc)))
        except (psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError):
            continue
    return found


def send(member, state, sig):
    proc, started = member
    try:
        # Opening first pins the kernel task even if a number is reused during validation.
        fd = os.pidfd_open(proc.pid) if LINUX else None
        try:
            validate(proc, state)
            if Path(proc.exe()).name in TRANSPORTS:
                return  # Their recorder/lease owner closes stdin and waits for restoration.
            if start_time(proc) != started or not proc.is_running():
                raise Unverified("PID was reused")
            if fd is None:
                proc.send_signal(sig)  # psutil checks the Darwin process creation time.
            else:
                signal.pidfd_send_signal(fd, sig)
        finally:
            if fd is not None:
                os.close(fd)
    except (psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError):
        pass


def stop(state):
    # Let ROS launch finalize rosbag and signal its own children first.
    interrupted = set()
    for leader_only, sig, grace in ((True, signal.SIGINT, 2), (False, signal.SIGINT, 38),
                                    (False, signal.SIGTERM, 4)):
        live = members(state)
        leaders = [member for member in live if member[0].pid == state["pid"]]
        for member in ((leaders or live) if leader_only else live):
            identity = (member[0].pid, member[1])
            if sig == signal.SIGINT and identity in interrupted:
                continue
            send(member, state, sig)
            if sig == signal.SIGINT:
                interrupted.add(identity)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not members(state):
                time.sleep(0.05)
                if not members(state):
                    return
            time.sleep(0.25)
    if members(state):
        raise Unverified("verified members still active; retaining current.pid")


def atomic_text(path, value):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(value)
    tmp.replace(path)


def owned_dashboard(*, wait_for_exec=False):
    pid = os.environ.get("FIELD_OWN_DASH_PID", "")
    token = os.environ.get("FIELD_OWN_DASH_TOKEN")
    if not token or not pid.isdecimal() or int(pid) <= 1:
        return None
    try:
        proc = psutil.Process(int(pid))
        if proc.environ().get(TOKEN) != token:
            return None
        state = {"pid": proc.pid, "start": start_time(proc), "token": token, "namespace": namespace()}
        if wait_for_exec:
            # systemd reports the wrapper's PID before bash execs the dashboard.
            deadline = time.monotonic() + 5
            while proc.name() == "bash" and time.monotonic() < deadline:
                time.sleep(0.05)
        return state
    except (psutil.NoSuchProcess, FileNotFoundError):
        return None


def launch(runs, run, argv):
    if (run.parent != runs or not re.fullmatch(r"\d{8}_\d{6}", run.name)
            or argv[:4] != ["ros2", "launch", str(HERE / "demo.launch.py"), "run_dir:=" + str(run)]):
        raise Unverified("unexpected run directory or launch command")
    token = uuid.uuid4().hex
    # A closed gate makes the child exit if recording its identity fails before commit.
    reader, writer = os.pipe()
    try:
        with (run / "launch.log").open("wb") as log:
            child = subprocess.Popen([sys.executable, __file__, "_exec", str(reader), *argv],
                                     pass_fds=(reader,), start_new_session=True,
                                     env={**os.environ, TOKEN: token}, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
        state = {"pid": child.pid, "start": start_time(psutil.Process(child.pid)),
                 "uid": os.getuid(), "namespace": namespace(), "token": token, "run": str(run)}
        state["backup_safety_lease"] = (os.environ.get("TB4_WIRED") == "1"
                                        and os.environ.get("TB4_BACKUP_OVERRIDE", "1") != "0")
        if dashboard_state := owned_dashboard():
            state["dashboard"] = dashboard_state
        atomic_text(run / "launch_identity.json", json.dumps(state))
        tmp_link = runs / ".current.new"
        tmp_link.unlink(missing_ok=True)
        tmp_link.symlink_to(run)
        tmp_link.replace(runs / "current")
        atomic_text(runs / "current.pid", str(child.pid) + "\n")
        os.write(writer, b"1")
    finally:
        os.close(reader)
        os.close(writer)


def mark_closed(runs, state):
    if read_state(runs) != state:
        raise Unverified("current run changed during stop")
    require_restored(Path(state["run"]), state)
    atomic_text(Path(state["run"]) / "launch_identity.json", json.dumps({**state, "closed": True}))
    (runs / "current.pid").unlink(missing_ok=True)


def check_dashboard(state, terminate, *, wait=True):
    if state["namespace"] != namespace():
        raise Unverified("dashboard PID namespace mismatch")
    try:
        proc = psutil.Process(state["pid"])
        fd = os.pidfd_open(proc.pid) if LINUX else None
        try:
            if LINUX and pid_namespace(proc.pid) != state["namespace"][1]:
                raise Unverified("dashboard process PID namespace changed")
            argv = proc.cmdline()
            if (proc.uids().effective != os.getuid() or start_time(proc) != state["start"]
                    or len(argv) != 2 or Path(argv[1]).resolve() != HERE / "demo_dashboard.py"
                    or not Path(argv[0]).name.startswith("python")
                    or proc.environ().get(TOKEN) != state["token"]):
                raise Unverified("dashboard process identity changed")
            if not terminate:
                return True
            if fd is None:
                proc.send_signal(signal.SIGTERM)
            else:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            if wait:
                proc.wait(timeout=5)
        finally:
            if fd is not None:
                os.close(fd)
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass
    return False


def close_auto_dashboard(run):
    """Never wait in the autopilot callback or close a pre-existing shared UI."""
    if os.environ.get("TB4_KEEP_DASH") == "1":
        return
    state = read_state(run.parent)
    if (state and state.get("dashboard") and state["run"] == str(run)
            and state["token"] == os.environ.get(TOKEN) and state["pid"] == os.getsid(0)):
        check_dashboard(state["dashboard"], True, wait=False)


def dashboard(action, runs):
    path = runs / "dashboard_identity.json"
    if action == "dash-rollback":
        # Never stop a shared unit by name or adopt a different fallback PID.
        if state := owned_dashboard(wait_for_exec=True):
            check_dashboard(state, True)
            if path.is_file() and json.loads(path.read_text()) == state:
                path.unlink()
        return
    cmd = [sys.executable, str(HERE / "demo_dashboard.py")]
    if path.exists():
        if check_dashboard(json.loads(path.read_text()), action == "dash-stop"):
            return
        path.unlink()
    if action == "dash-start":
        token = os.environ.get("FIELD_OWN_DASH_TOKEN") or uuid.uuid4().hex
        with (runs / "dashboard.log").open("wb") as log:
            child = subprocess.Popen(cmd, env={**os.environ, TOKEN: token}, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        # Let the caller roll back this PID even if persisting the identity fails.
        print(child.pid, flush=True)
        atomic_text(path, json.dumps({"pid": child.pid, "namespace": namespace(),
                                     "start": start_time(psutil.Process(child.pid)), "token": token}))


def control(action, runs, args):
    with (runs / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action in {"dash-start", "dash-stop", "dash-rollback"}:
            dashboard(action, runs)
            return
        state = read_state(runs)
        if action == "stop":
            if state and args and args != [Path(state["run"]).name]:
                raise Unverified("requested run differs from current run")
            if state:
                stop(state)
                if (state.get("dashboard") and os.environ.get("TB4_STOP_OWN_DASH") == "1"
                        and os.environ.get("TB4_KEEP_DASH") != "1"):
                    check_dashboard(state["dashboard"], True)
                mark_closed(runs, state)
        elif action in {"idle", "status", "launch"}:
            live = bool(state and members(state))
            if action == "status":
                if state and not live:
                    require_restored(Path(state["run"]), state)
                print("running" if live else "stopped")
                return
            if live:
                raise Unverified("field stack still active; use demo.sh stop first")
            if state:
                mark_closed(runs, state)
            if action == "launch":
                launch(runs, Path(args[0]).resolve(strict=True), args[1:])
        else:
            raise ValueError("unknown action")


def main():
    if sys.argv[1] == "_exec":
        fd = int(sys.argv[2])
        with os.fdopen(fd, "rb") as gate:
            if gate.read(1) != b"1":
                return 2
        os.execvp(sys.argv[3], sys.argv[3:])
    control(sys.argv[1], Path(sys.argv[2]).resolve(strict=True), sys.argv[3:])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, psutil.Error, Unverified) as error:
        sys.exit(f"field run guard: {error}")
