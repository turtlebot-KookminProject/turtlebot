"""Track one field launch across stop calls. Linux signals use pinned pidfds."""
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections import deque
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


def require_restored(run, state):
    # Older guards only recorded the lease setting in run_args, and could mark
    # a run closed even when the lease runner reported a failed restoration.
    legacy = "backup_safety_lease" not in state
    try:
        required = (json.loads((run / "run_args.json").read_text())["backup_safety_lease"]
                    if legacy else state["backup_safety_lease"])
        if required is False:
            return
        log = run / "backup_safety_lease.log"
        if required is not True or log.is_symlink() or not log.is_file():
            raise ValueError
        with log.open("rb") as stream:
            last = json.loads(deque(stream, maxlen=1).pop())
        if (last["event"] == "lease_runner_stop" and last["acquired"] is True
                and last["restored_verified"] is True
                and (legacy or last["launch_instance"] == state["token"])):
            return
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        pass
    raise Unverified(f"{run.name}: backup safety lease restoration unverified; check backup_safety_lease.log")


def read_state(runs):
    pid_file = runs / "current.pid"
    if not pid_file.exists() and not (runs / "current" / "launch_identity.json").is_file():
        return None
    run = (runs / "current").resolve(strict=True)
    if run.parent != runs or not re.fullmatch(r"\d{8}_\d{6}", run.name):
        raise Unverified("current does not point to a field run")
    state = json.loads((run / "launch_identity.json").read_text())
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
