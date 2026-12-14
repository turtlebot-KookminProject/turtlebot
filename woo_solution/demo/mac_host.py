"""Laptop entry point. Only this side owns audio. Only the ROS side owns field processes."""
import fcntl
import json
import os
import re
import select
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "tb4_demo"
RUNS = ROOT / "runs"
WATCH = HERE / "laptop_sfx.py"
OWNER = RUNS / ".mac-sfx.json"
START = ("start", "start-real")
FIELD = (*START, "go", "abort", "stop", "estop", "release", "undock", "cam", "status")
ACTIONS = (*FIELD, "test-sound")


@contextmanager
def locked(name, *, wait=True):
    with (RUNS / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def launch_info(run):
    from mac_snapshot import read_small

    if run.parent != RUNS.resolve() or not re.fullmatch(r"[0-9]{8}_[0-9]{6}", run.name):
        raise ValueError("invalid run")
    state = json.loads(read_small(run / "launch_identity.json", 64 * 1024))
    if (state["run"] != str(run) or type(state["uid"]) is not int or state["uid"] != os.getuid()
            or not re.fullmatch("[a-f0-9]{32}", state["token"])):
        raise ValueError("invalid launch")
    return state


def identity(pid):
    proc = Path("/proc") / str(pid)
    return {
        "pid": pid, "uid": proc.stat().st_uid,
        "start": int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19]),
        "namespace": os.readlink(proc / "ns/pid"),
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def stop_sound():
    """Never use a container PID on the host. Verify the host task after pinning it."""
    if not OWNER.exists():
        return
    record = json.loads(OWNER.read_text())
    expected = record["host"]
    pid = expected["pid"]
    if type(pid) is not int or pid < 2:
        raise ValueError("invalid watcher PID")
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        OWNER.unlink()
        return
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if not poll.poll(0):
            actual = identity(pid)
            if expected["namespace"] != os.readlink("/proc/self/ns/pid") and expected["boot"] == actual["boot"]:
                raise ValueError("wrong host namespace")
            if expected["boot"] != actual["boot"] or expected["start"] != actual["start"]:
                OWNER.unlink()  # old task exited, this numeric PID is unrelated
                return
            run = Path(record["run"]).resolve(strict=True)
            state = launch_info(run)
            proc = Path("/proc") / str(pid)
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            env = (proc / "environ").read_bytes().split(b"\0")
            if (expected != actual or expected["uid"] != os.getuid()
                    or os.getsid(pid) != pid or os.getpgid(pid) != pid
                    or not os.path.samefile(proc / "exe", sys.executable)
                    or cmd[1:5] != [b"-B", os.fsencode(WATCH), b"--run-dir", os.fsencode(run)]
                    or len(cmd) != 10 or cmd[5] != b"--ready-fd" or not cmd[6].isdigit()
                    or cmd[7] != b"--gate-fd" or not cmd[8].isdigit()
                    or state["token"] != record["launch"]
                    or b"TB4_SFX_INSTANCE=" + state["token"].encode() not in env):
                raise ValueError("unverified sound watcher")
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            if not poll.poll(5000):
                raise TimeoutError("watcher still active")
    except (FileNotFoundError, ProcessLookupError):
        # Missing launch proof never authorizes a signal. Allow the child to
        # observe the loss, wait out its one-second grace and exit on its own.
        if not poll.poll(2500):
            raise
    finally:
        os.close(fd)
    OWNER.unlink()


def start_sound(run, state):
    read_fd, write_fd = os.pipe()
    gate, release = os.pipe()
    child = None
    try:
        child = subprocess.Popen(
            [sys.executable, "-B", str(WATCH), "--run-dir", str(run), "--ready-fd", str(write_fd),
             "--gate-fd", str(gate)],
            env={**os.environ, "TB4_SFX_INSTANCE": state["token"]}, pass_fds=(write_fd, gate),
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        data = {"host": identity(child.pid), "launch": state["token"], "run": str(run)}
        tmp = OWNER.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        with os.fdopen(os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as handle:
            json.dump(data, handle)
        tmp.replace(OWNER)
        os.write(release, b"1")
        if not select.select([read_fd], [], [], 2)[0] or os.read(read_fd, 1) != b"1":
            raise TimeoutError("watcher startup")
    except Exception:
        if child is not None:
            child.terminate()
            child.wait(timeout=5)
            OWNER.unlink(missing_ok=True)
        raise
    finally:
        os.close(read_fd)
        os.close(write_fd)
        os.close(gate)
        os.close(release)


def rviz_running():
    # Called *inside* the launch PID namespace, including for Docker. No signals.
    import run_guard
    with locked(".launch.lock"):
        state = run_guard.read_state(RUNS.resolve())
        return bool(state and any(Path(p.exe()).name == "rviz2" for p, _ in run_guard.members(state)))


def ros_side(action):
    """Keep the original field.sh -> demo.sh -> run_guard stop and lease verification."""
    if action == "go" and not rviz_running():
        return 3
    command = ["bash", str(ROOT / "field.sh"), action]
    if action in ("go", "abort", "estop", "release"):
        command = ["timeout", "-k", "3", "15", *command]
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode:
        return 1
    if action in ("go", "abort") and not re.search(rb"success\s*=\s*True\b", result.stdout):
        return 1
    if action == "status":
        match = re.search(rb"^stack: (running|stopped)\b", result.stdout, re.MULTILINE)
        if not match:
            return 1
        print(match[1].decode())
    if action in START and not rviz_running():
        return 3  # stack may be live, never silently accept missing evaluation display
    return 0


def field(action, mode, slim):
    if action not in FIELD or mode not in ("docker", "native") or slim not in ("0", "1"):
        raise ValueError("unknown action or profile")
    settings = {"TB4_NO_DASH": "1", "TB4_NO_RVIZ": "0", "TB4_SLIM_RVIZ": slim,
                "TB4_DASH_TELEMETRY": "0", "TB4_AUTO_STOP_AFTER_DONE_S": "0",
                "TB4_MAC_REVIEW": "1", "TB4_DEMO_RUNS": str(RUNS)}
    argv = ["python3", "-B", str(HERE / "mac_host.py"), "--field", action]
    if mode == "docker":
        opts = [item for k, v in settings.items() for item in ("-e", f"{k}={v}")]
        argv = ["docker", "exec", *opts, "woo-tb4-runtime", *argv]
    return subprocess.run(argv, check=False, env={**os.environ, **settings}).returncode


def report_command(action, mode, slim):
    # A successful Trigger only acknowledges abort. Inspect the host's shared
    # run after it returns. Neither stop nor estop waits for this read.
    import mac_snapshot

    run = mac_snapshot.current_run(RUNS)
    rc = field(action, mode, slim)
    if rc:
        return rc
    data = mac_snapshot.snapshot(RUNS, render=False)
    if action == "abort" or data["review"]:
        proof = data["submission"]
        same_run = run is not None and data["run"] == run.name
        print(json.dumps({**proof, "verified": same_run and proof["verified"], "map_source": data["map_source"]}))
    return 0


def dispatch(action, mode, slim, sound):
    if (action not in ACTIONS or mode not in ("docker", "native")
            or slim not in ("0", "1") or sound not in ("0", "1")):
        return 2
    if action in ("abort", "status"):
        return report_command(action, mode, slim)
    if action == "test-sound":
        RUNS.mkdir(parents=True, exist_ok=True)
        with locked(".mac-control.lock", wait=False):
            return subprocess.run([sys.executable, "-B", str(WATCH), "--test-sound"],
                                  timeout=20, check=False, capture_output=True).returncode
    if action in (*START, "stop", "go", "undock", "release"):
        RUNS.mkdir(parents=True, exist_ok=True)
    if action in ("go", "undock", "release"):
        with locked(".mac-control.lock", wait=False):
            return field(action, mode, slim)
    if action not in (*START, "stop"):
        return field(action, mode, slim)
    # A stop cannot overtake an uncommitted start. estop is always independent.
    with locked(".mac-control.lock", wait=action == "stop"):
        if action == "stop":
            try:
                return field(action, mode, slim)
            finally:
                stop_sound()  # even if Docker is down or lease restoration failed
        rc = field(action, mode, slim)
        if rc:
            return rc
        with locked(".launch.lock"):
            stop_sound()  # also clean a previous run when the new one is muted
            if sound == "1":
                run = (RUNS / "current").resolve(strict=True)
                state = launch_info(run)
                if state.get("closed") or state["pid"] != int((RUNS / "current.pid").read_text()):
                    return 1
                try:
                    start_sound(run, state)
                except (OSError, subprocess.SubprocessError):
                    return 4  # ready but muted
        return 0


def main(args):
    if len(args) == 2 and args[0] == "--field" and args[1] in FIELD:
        return ros_side(args[1])
    if len(args) == 4:
        return dispatch(*args)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        sys.exit(1)
