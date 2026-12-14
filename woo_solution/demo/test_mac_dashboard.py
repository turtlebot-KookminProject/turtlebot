"""No SSH or robot. Exercise the real loopback HTTP server and fake OpenSSH subprocesses."""
import http.client
import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import mac_dashboard as dash
import mac_host as host
import pytest


@pytest.fixture
def web(monkeypatch):
    stub = Mock(return_value=(True, "ok"))
    monkeypatch.setattr(dash, "control", stub)
    with dash.make_server(0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        try:
            assert server.server_address[0] == "127.0.0.1"
            yield server, stub
        finally:
            server.shutdown()
            thread.join(timeout=2)


def request(server, method, path, **changes):
    conn = http.client.HTTPConnection(*server.server_address, timeout=3)
    authority = f"{dash.LOOPBACK}:{server.server_port}"
    headers = {"Host": authority, "Origin": "http://" + authority, "X-TB4-Token": server.token}
    headers.update(changes)
    conn.putrequest(method, path, skip_host=True)
    for k, v in headers.items():
        if v is not None:
            conn.putheader(k, v)
    conn.endheaders()
    res = conn.getresponse()
    raw = res.read()
    conn.close()
    assert res.getheader("Cache-Control") == "no-store"
    return res.status, raw


def test_page_and_controls(web):
    server, stub = web
    with dash.make_server(0) as other:
        assert other.token != server.token
    code, html = request(server, "GET", "/", Origin=None, **{"X-TB4-Token": None})
    assert code == 200 and server.token.encode() in html and b"@TOKEN@" not in html
    assert server.nonce.encode() in html
    assert set(re.findall('data-action="([a-z-]+)"', html.decode())) == set(dash.ACTIONS) == set(host.ACTIONS)
    for action in dash.ACTIONS:
        assert request(server, "POST", "/control/" + action)[0] == 200
        stub.assert_called_with(action)


@pytest.mark.parametrize("headers", [
    {"Host": "elsewhere"}, {"host": "duplicate"}, {"Origin": None}, {"Origin": "null"},
    {"Origin": "https://elsewhere"}, {"origin": "duplicate"}, {"X-TB4-Token": None},
    {"X-TB4-Token": "bad"}, {"x-tb4-token": "duplicate"}, {"Sec-Fetch-Site": "cross-site"},
    {"Content-Length": "42"}, {"Transfer-Encoding": "chunked"},
])
def test_http_refusals(web, headers):
    server, stub = web
    assert request(server, "POST", "/control/go", **headers)[0] in (400, 403)
    stub.assert_not_called()


def test_origin_and_method_boundaries(web):
    server, stub = web
    assert request(server, "GET", "/", Host="invalid")[0] == 403
    assert request(server, "GET", "/state", **{"X-TB4-Token": None})[0] == 403
    assert request(server, "GET", "/control/go")[0] == 404
    assert request(server, "POST", "/state")[0] == 404
    for tail in ("go/../go", "cam;true", "start?x=1", "go%20test", "dashboard", "dash", "net"):
        assert request(server, "POST", "/control/" + tail)[0] == 404
    stub.assert_not_called()


def test_state_map_cache_and_untrusted_key(web, monkeypatch):
    server, _ = web
    key = "a" * 64
    result = {"map": {"png": "small"}, "map_key": key, "mission": {}}
    stub = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(result).encode()))
    monkeypatch.setattr(dash, "ssh", stub)
    assert json.loads(request(server, "GET", "/state", **{"X-Map-Key": ";bad"})[1]) == result
    assert json.loads(request(server, "GET", "/state", **{"X-Map-Key": key})[1])["map"] is None
    assert stub.call_count == 1 and "bad" not in stub.call_args.args[0]
    server.snapshots.updated = None
    result["map"] = None
    stub.return_value.stdout = json.dumps(result).encode()
    assert json.loads(request(server, "GET", "/state")[1])["map"]["png"] == "small"
    assert stub.call_args.args[0].endswith(" " + key)
    server.snapshots.updated = None
    result["map_key"] = ";bad"
    stub.return_value.stdout = json.dumps(result).encode()
    assert request(server, "GET", "/state")[0] == 502
    assert server.snapshots.latest["map_key"] == key


@pytest.mark.parametrize(("overrides", "expected"), [
    ({}, ("docker", "1", "1")),
    ({"TB4_SLIM_RVIZ": "0"}, ("docker", "0", "1")),
    ({"TB4_LAPTOP_SFX": "0"}, ("docker", "1", "0")),
    ({"TB4_SLIM_RVIZ": "0", "TB4_LAPTOP_SFX": "0"}, ("docker", "0", "0")),
])
def test_profile_defaults_and_explicit_opt_out(monkeypatch, overrides, expected):
    for name in ("TB4_MAC_RUNTIME", "TB4_SLIM_RVIZ", "TB4_LAPTOP_SFX"):
        monkeypatch.delenv(name, raising=False)
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    assert dash.profile() == expected


def test_mux_cli_mock_ssh(tmp_path):
    executable = tmp_path / "ssh"
    executable.write_text("#!" + sys.executable + """
import json, sys
from pathlib import Path
args=sys.argv[1:]
base=Path.home()
with (base/'calls').open('a') as f:
    print(json.dumps(args), file=f)
if '-O' in args:
    sys.exit(0 if (base/'socket').exists() else 1)
if '-fN' in args:
    (base/'socket').touch()
elif ' status ' in args[-1]:
    print('running')
else:
    print('untrusted diagnostic')
""")
    executable.chmod(0o700)
    for name in ("bash", "dirname", "python3"):
        (tmp_path / name).symlink_to(sys.executable if name == "python3" else "/usr/bin/" + name)
    env = {"HOME": str(tmp_path), "PATH": str(tmp_path)}
    cli = Path(dash.__file__).parents[1] / "mac_field.sh"
    for action in dash.ACTIONS:
        result = subprocess.run([cli, action], env=env, timeout=5, capture_output=True, check=True)
        assert b"untrusted" not in result.stdout + result.stderr
    log = tmp_path / "calls"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum("-fN" in row for row in calls) == 1
    assert all("ControlPath=~/.ssh/tb4-field-%C" in row and "BatchMode=yes" in row for row in calls)
    actual = [row[-2:] for row in calls if "-fN" not in row and "-O" not in row]
    assert actual == [[dash.HOST, "python3 -B ~/tb4_demo/demo/mac_host.py " + a + " docker 1 1"]
                      for a in dash.ACTIONS]
    for args in ([], ["go", "extra"], ["go;id"], ["$(id)"], ["start\nstop"], ["-V"]):
        assert subprocess.run([cli, *args], env=env, timeout=5, capture_output=True, check=False).returncode
    for name in ("TB4_MAC_RUNTIME", "TB4_LAPTOP_SFX", "TB4_SLIM_RVIZ"):
        assert subprocess.run([cli, "go"], env={**env, name: "bad;id"}, timeout=5,
                              capture_output=True, check=False).returncode
    assert len(log.read_text().splitlines()) == len(calls)


def test_remote_failure_redaction(monkeypatch):
    bad = Mock(return_value=subprocess.CompletedProcess([], 1, b"private", b"private"))
    monkeypatch.setattr(dash, "ssh", bad)
    for a in dash.ACTIONS:
        ok, message = dash.control(a)
        assert not ok and "private" not in message
    with pytest.raises(ValueError):
        dash.control("go;id")
    assert bad.call_count == len(dash.ACTIONS)
    for args in (["--field", "go;id"], ["go", "docker", "0", ";"], ["cam", "-c", "0", "0"]):
        assert host.main(args) == 2


@pytest.mark.parametrize("reply", [
    b"", b"success=True", b'{"verified":true}', b'{"verified":true,"missing":["private"]}',
    b'{"verified":true,"map_source":"preview","missing":[],"invalid":[]}',
    b'{"verified":true,"map_source":"official","missing":["map.pgm"],"invalid":[]}',
    b'{"verified":true,"map_source":"official","missing":[],"invalid":["map.yaml"]}',
])
def test_abort_success_alone_never_means_saved(monkeypatch, reply):
    monkeypatch.setattr(dash, "ssh", Mock(return_value=subprocess.CompletedProcess([], 0, reply)))
    ok, message = dash.control("abort")
    assert ok and "중단 요청 수락" in message and "저장 미확인" in message
    assert "저장 완료" not in message and "private" not in message


@pytest.mark.parametrize("verb", ["status", "abort"])
def test_only_verified_official_results_show_saved(monkeypatch, verb):
    proof = {"verified": True, "missing": [], "invalid": [], "map_source": "official"}
    prefix = b"running\n" if verb == "status" else b""
    result = subprocess.CompletedProcess([], 0, prefix + json.dumps(proof).encode())
    monkeypatch.setattr(dash, "ssh", Mock(return_value=result))
    assert "제출 파일 저장 완료" in dash.control(verb)[1]
    proof.update(verified=False, missing=["map.pgm"], invalid=["map.yaml"], map_source="preview")
    result.stdout = prefix + json.dumps(proof).encode()
    ok, message = dash.control(verb)
    assert ok and all(x in message for x in ("저장 미확인", "누락 map.pgm", "검사 실패 map.yaml", "미리보기"))
    assert "저장 완료" not in message


def test_log_cache_rejects_untrusted_keys(web, monkeypatch):
    server, _ = web
    result = {"map": {"png": "ok"}, "map_key": "a" * 64, "log_key": "b" * 64, "mission": {}}
    cmd = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(result).encode()))
    monkeypatch.setattr(dash, "ssh", cmd)
    data = json.loads(request(server, "GET", "/state", **{"X-Map-Key": ";bad"})[1])
    assert "log_key" not in data and "bad" not in cmd.call_args.args[0]
    server.snapshots.updated = None
    result["log_key"] = "b" * 64 + ";bad"
    cmd.return_value.stdout = json.dumps(result).encode()
    assert request(server, "GET", "/state")[0] == 502
    assert cmd.call_args.args[0].endswith(" " + "a" * 64 + " " + "b" * 64)
    assert server.snapshots.log_key == "b" * 64
