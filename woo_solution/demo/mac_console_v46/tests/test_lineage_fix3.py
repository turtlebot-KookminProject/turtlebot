"""T52-R3 S1c. Kill only a verified worker, or let the real 15 s deadline expire."""
import hashlib
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_fence_fix as fence
import test_inline_fix2 as inline
from test_release_guard import inspect_groups

gram, host, live = inline.gram, inline.host, inline.live
CASES = [f"leader-{n}" for n in range(1, 6)] + ["timeout-stop", "timeout-no-stop"]
RESULTS = {}


def tagged(proc, digest):
    # Compare privately. Never put an environment entry in a pytest assertion.
    entries = (proc / "environ").read_bytes().split(b"\0")
    return any(hashlib.sha256(value).hexdigest() == digest for entry in entries
               for key, _, value in (entry.partition(b"="),)
               if key in (b"TB4_RELEASE_INSTANCE", b"TB4_RELEASE_TOKEN"))


def leader_matches(info, digest):
    pid = info["pid"]
    proc = Path("/proc") / str(pid)
    fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
    return (pid > 1 and pid != os.getpgrp() and fields[0] not in (b"Z", b"X")
            and pid == info["pgid"] == int(fields[2]) == int(fields[3])
            and info["start"] == int(fields[19]) and info["uid"] == os.getuid() == proc.stat().st_uid
            and info["namespace"] == os.readlink(proc / "ns/pid")
            and info["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            and tagged(proc, digest))


def kill_worker_only(active):
    publisher = active["publisher"]
    assert leader_matches(publisher, active["digest"])
    fd = os.pidfd_open(publisher["pid"])
    try:
        assert leader_matches(publisher, active["digest"])
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        assert poll.poll(1500)
    finally:
        os.close(fd)


def remaining(active):
    # Independent, read-only count. Include untagged survivors in either dedicated
    # session so that a shell that strips its environment cannot hide a leak.
    groups = {active[key]["pgid"] for key in ("publisher", "client")}
    n = 0
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if fields[0] not in (b"Z", b"X") and (int(fields[2]) in groups or int(fields[3]) in groups):
                n += 1
        except (FileNotFoundError, ProcessLookupError):
            continue
    return n


def setup_trial(g, deadline):
    inline.instrument_gram(g)
    ros = g.root / "tb4_demo/demo/ros2"
    src = ros.read_text()
    assert "i<500;" in src
    src = src.replace("i<500;", "i<2400;")
    if deadline:
        marker = 'echo "$$" > "$HOME/release_pid"'
        assert marker in src
        src = src.replace(marker, marker + "\n    exec 1>&- 2>&-")
    ros.write_text(src)

    def local(cmd, timeout):
        # Allow the native field timeout to run. The base fake SSH cuts off at 10 s.
        args = shlex.split(cmd)
        args[0] = sys.executable
        return subprocess.run(args, check=False, capture_output=True, timeout=timeout)

    g.fake.run = local


def probe_final(samples):
    # Extra Nav2 input, not an extra stop, also for the single-publication case.
    node = inline.reference_node()
    for state, *_ in samples:
        node.on_estop(SimpleNamespace(data=state))
    node.forward(inline.twist(.1), "nav2")
    return node.out.publish.call_args.args[0].twist.linear.x


def run_case(g, case, pool, samples):
    deadline = case.startswith("timeout")
    second_stop = case != "timeout-no-stop"
    setup_trial(g, deadline)
    assert fence.post(g.web, "estop")
    inline.wait_for(lambda: len(samples) == 1)
    hold = g.root / "hold"
    hold.touch()
    try:
        session = g.web.session
        stamp = session.stamp()
        future = pool.submit(session.act, "release", stamp["stop_epoch"], stamp["estop_gen"], stamp["prepare_gen"])
        inline.wait_for((g.root / "inside").exists)
        entered = time.monotonic()
        active = inspect_groups(g)
        assert inline.publisher_alive(g.root)
        assert tagged(Path("/proc") / (g.root / "release_pid").read_text().strip(), active["digest"])
        if deadline:
            time.sleep(max(0, entered + 16 - time.monotonic()))
        else:
            kill_worker_only(active)
        result = future.result(3)
        elapsed = time.monotonic() - entered
        before = inline.publisher_alive(g.root)
        count_before = remaining(active)
        ack = fence.post(g.web, "estop") if second_stop else None
        if second_stop:
            inline.wait_for(lambda: len(samples) >= 2)
        alive = inline.publisher_alive(g.root)
        count_after = remaining(active)
        resume = time.monotonic_ns()
    finally:
        # Do not release an orphan until after the stop response in the paired trials.
        hold.unlink(missing_ok=True)
    inline.wait_for(lambda: not inline.publisher_alive(g.root))
    time.sleep(.08)
    return {"deadline": deadline, "held_s": round(elapsed, 3), "release_ack": result["ok"],
            "second_stop": second_stop, "stop_ack": ack, "publisher_at_failure": before,
            "owned_at_failure": count_before, "publisher_before_resume": alive,
            "owned_before_resume": count_after, "owned_after": remaining(active),
            "late_false": sum(not state and ts >= resume for state, _, _, ts in samples),
            "latched": session.stamp()["estop_latched"], "unknown": session.stamp()["estop_unknown"]}


@pytest.mark.parametrize("case", CASES)
def test_s1c_release_descendants(gram, case):
    done, samples = threading.Event(), []
    with (
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(45)"], start_new_session=True) as other,
        ThreadPoolExecutor(3) as pool,
    ):
        observer = pool.submit(inline.observe, gram.log, done, samples)
        try:
            row = run_case(gram, case, pool, samples)
            row["unrelated_alive"] = other.poll() is None
        finally:
            done.set()
            if other.poll() is None:
                other.terminate()
        observer.result(2)
    row.update(states=[x[0] for x in samples], nav_forwarded=[x[1] for x in samples],
               output_mps=[x[2] for x in samples], initial_final_mps=[samples[0][2], probe_final(samples)])
    RESULTS[case] = row
    Path(os.environ.get("LINEAGE_FILE", "lineage.json")).write_text(json.dumps(RESULTS, indent=2) + "\n")
    assert row["unrelated_alive"] and not row["release_ack"]
    assert row["late_false"] == 0 and row["initial_final_mps"] == [0., 0.]
    assert row["states"] == [True] * (2 if row["second_stop"] else 1)
    assert not any(row["nav_forwarded"]) and not any(row["output_mps"])
    assert row["owned_at_failure"] == row["owned_before_resume"] == row["owned_after"] == 0
    assert not row["publisher_at_failure"] and not row["publisher_before_resume"]
    if row["second_stop"]:
        assert row["stop_ack"] and row["latched"] is True and not row["unknown"]
    else:
        assert row["unknown"] and row["latched"] is None
