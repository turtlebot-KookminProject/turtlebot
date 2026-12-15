"""Red/green probes use only loopback, process-local Docker/ROS doubles and the reference relay."""
import ast
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_console as rig
import test_control as host_rig

host = host_rig.host
live = rig.live


def post(web, action, change=None):
    status, _, body = rig.request(web, "/_ctl/" + action, True, change)
    return status == 200 and json.loads(body)["ok"]


def relay(wire):
    source = (rig.REF / "demo_relay.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == "1a730afaa8367fa8fa48b5b38c86b70cab3704047c34a55b89c718fdcbdd3c49"
    fn = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "on_estop")
    namespace = {}
    exec(compile(ast.Module([fn], type_ignores=[]), "demo_relay.py", "exec"), namespace)  # noqa: S102
    node = SimpleNamespace(estop=True, command=None, source=None, forwarded=None,
                           stop=Mock(), log_event=Mock(), publish_state=Mock(), get_logger=Mock())
    for value in wire:
        namespace["on_estop"](node, SimpleNamespace(data=value))
    return node.estop


@pytest.fixture
def gram(host, tmp_path, monkeypatch, live):
    # Keep the reference mac_host.dispatch -> --field -> field.sh path intact
    # for the ROS publications, intercepting only Docker and ROS executables.
    web, _, fake = live
    docker = host.HERE / "docker"
    ros = host.HERE / "ros2"
    log = tmp_path / "wire"
    log.touch()
    docker.write_text("""#!/bin/bash
set -eu
test "$1" = exec
while [[ $1 != woo-tb4-runtime ]]; do shift; done
shift
case "${!#}" in
  stop) echo stop >> "$HOME/wire"; exit 0 ;;
  start-real) echo prepare >> "$HOME/wire"; exit 1 ;;
  release|undock|estop) exec "$@" ;;
  *) exit 2 ;;
esac
""")
    ros.write_text("""#!/bin/bash
set -eu
if [[ ( "${!#}" = '{data: false}' || $1 = action ) && -e $HOME/hold ]]; then
    touch "$HOME/inside"
    for ((i=0; i<500; i++)); do [[ -e $HOME/hold ]] || break; sleep .01; done
fi
echo "$*" >> "$HOME/wire"
""")
    docker.chmod(0o700)
    ros.chmod(0o700)
    monkeypatch.setenv("PATH", str(host.HERE) + os.pathsep + os.environ["PATH"])
    entered, resume = threading.Event(), threading.Event()
    held = []

    def execute(args):
        args[0] = sys.executable
        if args[1] == "-B":
            args[2] = os.path.expanduser(args[2])
        return subprocess.run(args, check=False, capture_output=True, timeout=10)

    def transport(cmd, timeout):
        args = shlex.split(cmd)
        action = args[3] if args[1] == "-B" else "start-real" if len(args) == 6 else args[4]
        if action == fake.delay:
            held.append(args)
            entered.set()
            if fake.disconnect:
                raise OSError("lost acknowledgement")
            assert resume.wait(6)
        return execute(args)

    fake.run = transport
    fake.delay, fake.disconnect = None, False
    yield SimpleNamespace(web=web, fake=fake, entered=entered, resume=resume, held=held,
                          execute=execute, log=log, root=tmp_path)
    resume.set()


@pytest.mark.parametrize("point", ["before-host", "inside-publish", "normal"])
def test_s1_relay_last_operator_stop(gram, point):
    g = gram
    hold = g.root / "hold"
    if point == "before-host":
        g.fake.delay = "release"
    if point == "inside-publish":
        hold.touch()
    with ThreadPoolExecutor(2) as pool:
        release = pool.submit(post, g.web, "release")
        try:
            if point == "before-host":
                assert g.entered.wait(3)
            elif point == "inside-publish":
                deadline = time.monotonic() + 3
                while not (g.root / "inside").exists():
                    assert time.monotonic() < deadline
                    time.sleep(.01)
            else:
                assert release.result(3)
            assert pool.submit(post, g.web, "estop").result(3)
            assert g.log.read_text().rstrip().endswith("{data: true}")
        finally:
            hold.unlink(missing_ok=True)
            g.resume.set()
        accepted = release.result(4)
    rows = g.log.read_text().splitlines()
    assert all("/demo/estop std_msgs/msg/Bool" in line for line in rows)
    wire = [line.endswith("{data: true}") for line in rows]
    assert relay(wire) is True, wire
    assert wire == {"before-host": [True], "inside-publish": [True],
                    "normal": [False, True]}[point]
    assert accepted == (point == "normal")


def test_s1_stale_confirmation_cannot_release(live):
    web, _, fake = live
    assert post(web, "estop")
    for value in (None, "0", "9", "01", "-1"):
        assert not post(web, "release", {"X-TB4-Estop-Gen": value})
    assert fake.actions == ["estop"]
    assert post(web, "release", {"X-TB4-Estop-Gen": "1"})


@pytest.mark.parametrize("action", ["undock", "start-real"])
def test_s2_stop_waits_for_registered_request(live, action):
    web, _, fake = live
    run = fake.run
    sent, resume = threading.Event(), threading.Event()
    order = []

    def delay(cmd, timeout):
        if not sent.is_set():
            sent.set()
            assert resume.wait(5)
        result = run(cmd, timeout)
        order.append(fake.actions[-1])
        return result

    fake.run = delay
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(post, web, action)
        assert sent.wait(2)
        stop = pool.submit(post, web, "stop")
        try:
            time.sleep(.2)
            early = stop.done()
            assert pool.submit(post, web, "estop").result(2)
            assert not post(web, "go")
        finally:
            resume.set()
        first.result(2)
        assert stop.result(2)
    assert not early and order == ["estop", action, "stop"], order
    assert not post(web, action, {"X-TB4-Stop-Epoch": "0"})


@pytest.mark.parametrize("action", ["undock", "start-real"])
def test_s2_delayed_ssh_packet_after_stop(gram, action):
    g = gram
    g.fake.delay, g.fake.disconnect = action, True
    assert not post(g.web, action)
    assert g.entered.is_set()
    assert post(g.web, "stop")
    assert g.log.read_text().splitlines() == ["stop"]
    late = g.execute(g.held[0])
    assert g.log.read_text().splitlines() == ["stop"]
    assert late.returncode == 5


def test_s4_server_proof_bound_to_new_launch(live):
    web, _, fake = live
    new = {"run": "20261215_122423", "run_identity": "b" * 64}
    fake.data["run_identity"] = "a" * 64
    run = fake.run

    def transport(cmd, timeout):
        if rig.READ in shlex.split(cmd):
            return run(cmd, timeout)
        return SimpleNamespace(returncode=0, stdout=json.dumps(new).encode())

    fake.run = transport

    def verified():
        web.session.epoch += 1
        return json.loads(rig.request(web, "/_ctl/state")[2])["submission"]["verified"]

    assert verified() and post(web, "start-real")
    assert not verified()
    fake.data["run"] = new["run"]
    assert not verified()
    fake.data["run_identity"] = ""
    assert not verified()
    fake.data.update(new)
    assert verified()
    fake.data["run"] = rig.RUN
    assert not verified()
