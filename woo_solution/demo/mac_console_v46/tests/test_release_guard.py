"""Linux process identity, safe refusal and lost client probes. No Docker daemon involved."""
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_fence_fix as rig
from control import command
from test_inline_fix2 import instrument_gram, publisher_alive, wait_for

gram, host, live = rig.gram, rig.host, rig.live


def state_path(g):
    return g.root / "tb4_demo/runs/.mac-console-fence/sequence.json"


def inspect_groups(g):
    record = json.loads(state_path(g).read_bytes())["release"]
    client, publisher = record["client"], record["publisher"]
    assert record["gen"] == 1 and record["owner"] == g.web.session.owner
    assert client["pgid"] != publisher["pgid"] and len(record["digest"]) == 64
    for proc in (client, publisher):
        pid = proc["pid"]
        assert pid == os.getpgid(pid) == proc["pgid"] == os.getsid(pid)
        assert proc["uid"] == os.getuid()
        assert proc["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        assert proc["start"] == int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    assert os.getpgid(int((g.root / "release_pid").read_text())) == publisher["pgid"]
    return record


@pytest.mark.parametrize("damage", ["wrong-publisher", "wrong-client", "unreadable"])
def test_unproven_reaping_never_reports_stopped(gram, damage):
    g = gram
    instrument_gram(g)
    hold = g.root / "hold"
    hold.touch()
    assert rig.post(g.web, "estop")
    with (
        subprocess.Popen([sys.executable, "-c", "import time;time.sleep(15)"], start_new_session=True) as other,
        ThreadPoolExecutor(2) as pool,
    ):
        try:
            releasing = pool.submit(rig.post, g.web, "release")
            wait_for((g.root / "inside").exists)
            inspect_groups(g)
            path = state_path(g)
            state = json.loads(path.read_bytes())
            temp = path.with_suffix(".replacement")
            if damage == "unreadable":
                temp.write_text("{")
            else:
                process = state["release"][damage.split("-")[1]]
                process.update(pid=other.pid, pgid=other.pid, start=int(
                    Path(f"/proc/{other.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]))
                temp.write_text(json.dumps(state))
            temp.chmod(0o600)
            temp.replace(path)
            assert not rig.post(g.web, "estop")
            assert not releasing.result(3)
            assert g.web.session.stamp()["estop_unknown"] and g.web.session.stamp()["estop_latched"] is None
            assert not rig.post(g.web, "release")
            wait_for(lambda: not publisher_alive(g.root))
            assert other.poll() is None
            assert [row.endswith("{data: true}") for row in g.log.read_text().splitlines()] == [True, True]
        finally:
            hold.unlink(missing_ok=True)
            if other.poll() is None:
                other.terminate()


def test_expired_permission_rejects_a_late_container(gram):
    # No inherited request identity or live host grant. An independently
    # invoked worker can never turn into a ROS publication.
    from control import WORKER
    args = [sys.executable, "-IB", "-c", WORKER, "release"]
    assert subprocess.run(args, timeout=3, capture_output=True, check=False).returncode
    assert not gram.log.read_bytes()


def test_hard_disconnect_of_host_supervisor_cancels_publisher(gram):
    instrument_gram(gram)
    hold = gram.root / "hold"
    hold.touch()
    args = shlex.split(command("release", "p0", 123, 0, 0))
    args[0] = sys.executable
    with subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as supervisor:
        try:
            wait_for((gram.root / "inside").exists)
            supervisor.kill()
            supervisor.wait(2)
            wait_for(lambda: not publisher_alive(gram.root))
        finally:
            hold.unlink(missing_ok=True)
    time.sleep(.1)
    assert not gram.log.read_bytes()
