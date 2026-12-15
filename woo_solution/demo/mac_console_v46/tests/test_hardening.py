"""Dedicated emergency origin, request counters, identity handoff and browser script audit."""
import hashlib
import http.client
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import test_console as rig
import test_control as host_rig
import test_fence_fix as race
from control import command
from monitor import WAIT
from transport import LOOPBACK

live = rig.live
host = host_rig.host
gram = race.gram


def emergency(server, method="POST", path="/_ctl/estop", change=None, duplicate=None, body=b"{}"):
    priority = server.priority
    c = http.client.HTTPConnection(LOOPBACK, priority.server_port, timeout=3)
    origin = f"http://localhost:{server.server_port}"
    headers = {"Host": f"localhost:{priority.server_port}", "Origin": origin, "Sec-Fetch-Site": "same-site"}
    if method == "OPTIONS":
        headers.update({"Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "x-tb4-token,content-type"})
        body = b""
    else:
        headers.update({"X-TB4-Token": server.csrf, "Content-Type": "application/json",
                        "Content-Length": str(len(body))})
    headers.update(change or {})
    try:
        c.putrequest(method, path, skip_host=True)
        for k, v in headers.items():
            if v is not None:
                c.putheader(k, v)
        if duplicate:
            c.putheader(duplicate, headers[duplicate])
        c.endheaders(body)
        reply = c.getresponse()
        return reply.status, reply.headers, reply.read()
    finally:
        c.close()


def test_priority_preflight_and_only_estop(live):
    web, _, fake = live
    assert web.priority.server_address[0] == LOOPBACK and web.priority.server_port != web.server_port
    status, headers, _ = emergency(web, "OPTIONS")
    assert status == 204 and headers["Access-Control-Allow-Origin"] == f"http://localhost:{web.server_port}"
    assert headers["Access-Control-Allow-Methods"] == "POST" and not fake.actions
    status, headers, body = emergency(web)
    assert status == 200 and json.loads(body)["estop_latched"] is True
    assert headers["Access-Control-Allow-Origin"] == f"http://localhost:{web.server_port}"
    assert fake.actions == ["estop"]


@pytest.mark.parametrize("options", [
    {"method": "GET"}, {"path": "/_ctl/go"}, {"path": "/_ctl/release"}, {"path": "/_ctl/estop?q=1"},
    {"path": "//_ctl/estop"}, {"change": {"Origin": "null"}}, {"change": {"Origin": None}},
    {"change": {"Host": "attacker.invalid"}}, {"change": {"X-TB4-Token": None}},
    {"change": {"X-TB4-Token": "wrong"}}, {"change": {"Content-Type": "text/plain"}},
    {"change": {"Sec-Fetch-Site": "cross-site"}}, {"change": {"Transfer-Encoding": "chunked"}},
    {"duplicate": "Host"}, {"duplicate": "Origin"}, {"duplicate": "X-TB4-Token"},
    {"duplicate": "Content-Type"}, {"duplicate": "Content-Length"}, {"body": b"[]"},
    {"method": "OPTIONS", "change": {"Access-Control-Request-Headers": "anything"}},
    {"method": "OPTIONS", "change": {"Access-Control-Request-Method": "PUT"}},
    {"method": "OPTIONS", "change": {"Origin": "https://attacker.invalid"}},
], ids=lambda opts: next(iter(opts)))
def test_priority_rejects(live, options):
    web, _, fake = live
    assert emergency(web, **options)[0] == 403
    assert not fake.actions


@pytest.mark.parametrize("bad", [None, "00", "+0", "-1", "0x0", "99999999999999999999"])
def test_malformed_epoch_not_forwarded(live, bad):
    web, _, fake = live
    assert rig.request(web, "/_ctl/undock", True, {"X-TB4-Stop-Epoch": bad})[0] == 403
    assert not fake.actions


def test_prepare_fingerprint_matches_real_reader(host, monkeypatch, capsys):
    previous = host.RUNS / "20261215_111111"
    previous.mkdir(parents=True)
    current = host.RUNS / "current"
    current.symlink_to(previous)
    sample = {"run": str(previous), "pid": 789, "uid": os.getuid(), "token": secrets.token_hex(16)}
    (previous / "launch_identity.json").write_text(json.dumps(sample))
    original = subprocess.run

    def docker(argv, **kwargs):
        assert argv[-1] == "start-real"
        current.unlink()
        host_rig.make_run(host)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", docker)
    assert host_rig.prepare(monkeypatch, "p0") == 0
    ack = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(subprocess, "run", original)
    state = original([sys.executable, "-IB", "-c", rig.READ, "-"], capture_output=True, check=True)
    observed = json.loads(state.stdout)
    assert observed["run"] == ack["run"] == host_rig.RUN
    assert re.fullmatch("[a-f0-9]{64}", ack["run_identity"])
    assert observed["run_identity"] == ack["run_identity"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert host_rig.prepare(monkeypatch, "p0", "stop") == 0


def test_lost_control_state_fails_closed_but_still_attempts_stop(host, monkeypatch):
    directory = host.RUNS / ".mac-console-fence"
    directory.mkdir(mode=0o700, parents=True)
    (directory / "sequence.json").write_text("{")
    calls = []

    def docker(argv, **kwargs):
        calls.append(argv[-1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", docker)
    for action in ("release", "start-real", "estop"):
        assert host_rig.prepare(monkeypatch, "p0", action) != 0
    assert calls == ["estop"]


def test_inline_javascript_and_reference(live):
    web, _, _ = live
    for page in (rig.request(web, "/")[2].decode(), rig.patch_dash(rig.PAGE), WAIT):
        scripts = re.findall(r"<script(?: [^>]*)?>(.*?)</script>", page, re.DOTALL)
        assert scripts
        for program in scripts:
            result = subprocess.run(["node", "--check"], input=program.encode(), capture_output=True, check=False)
            assert result.returncode == 0
    for name, prefix in {
        "demo.sh": "440ceac1c9", "demo_dashboard.py": "c09f25719d", "demo_relay.py": "1a730afaa8",
        "field.sh": "e88c1a0501", "mac_host.py": "f9dbf7e733", "mac_snapshot.py": "b7da7ee0b2",
        "run_guard.py": "76f9914ed2", "laptop_sfx.py": "91944eadee",
    }.items():
        assert hashlib.sha256((rig.REF / name).read_bytes()).hexdigest().startswith(prefix)
    with pytest.raises(ValueError):
        command("go", "p0", "1;exit", 0, 0)
    assert shlex.split(command("release", "p0", 42, 7, 12))[-3:] == ["42", "7", "12"]


def test_stop_from_older_tab_cannot_reuse_verified_prompt(live):
    web, _, fake = live
    state = json.loads(rig.request(web, "/_ctl/state")[2])
    assert state["submission"]["verified"] and state["prepare_gen"] == 0
    assert race.post(web, "start-real")
    assert not race.post(web, "stop", {"X-TB4-Prepare-Gen": "0"})
    assert fake.actions == ["start-real"]
    assert race.post(web, "stop", {"X-TB4-Prepare-Gen": "unverified"})
    assert fake.actions == ["start-real", "stop"]


def test_hangup_does_not_orphan_undock_before_stop(gram):
    hold = gram.root / "hold"
    hold.touch()
    args = shlex.split(command("undock", "p0", 123, 0, 0))
    args[0] = sys.executable
    with (
        subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as sent,
        ThreadPoolExecutor(1) as pool,
    ):
        try:
            deadline = time.monotonic() + 3
            while not (gram.root / "inside").is_file():
                assert time.monotonic() < deadline
                time.sleep(.01)
            sent.send_signal(signal.SIGHUP)
            stop = pool.submit(gram.execute, shlex.split(command("stop", "p0", 123, 1, 0)))
            time.sleep(.25)
            assert sent.poll() is None and not stop.done() and not gram.log.read_bytes()
        finally:
            hold.unlink(missing_ok=True)
        assert sent.wait(3) == 0 and stop.result(3).returncode == 0
    wire = gram.log.read_text().splitlines()
    assert len(wire) == 2 and "send_goal /undock " in wire[0] and wire[1] == "stop"


def test_release_rechecks_host_generation_after_console_restart(gram):
    def run(action, owner, gen):
        return gram.execute(shlex.split(command(action, "p0", owner, 0, gen))).returncode

    assert run("estop", 30, 1) == 0
    assert run("release", 29, 1) == 5
    assert run("release", 30, 0) == 5
    assert run("estop", 30, 2) == 0
    assert run("release", 30, 1) == 5
    assert run("release", 30, 2) == 0
    assert [s.endswith("{data: true}") for s in gram.log.read_text().splitlines()] == [True, True, False]
