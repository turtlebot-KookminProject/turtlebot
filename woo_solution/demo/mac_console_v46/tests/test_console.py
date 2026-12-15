"""Loopback-only HTTP, real PAGE and filesystem-backed host snapshot tests."""
import ast
import datetime
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import preview_fixture
import pytest
from console import HERE, Console
from control import ACTIONS
from monitor import patch_dash, upstream
from session import READ, Session
from test_transport import install_fake
from transport import LOOPBACK

REF = Path(os.environ["REF"])
RUN = "20261215_122422"
PAGE = next(ast.literal_eval(s.value) for s in ast.parse((REF / "demo_dashboard.py").read_text()).body
            if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", "") == "PAGE")


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


PNG = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(b"\0\xab")) + chunk(b"IEND", b""))
GOOD = {"verified": True, "missing": [], "invalid": [], "map_source": "official"}


class FakeGram:
    def __init__(self):
        self.data = {"run": RUN, "review": True, "closed": False, "mission": {
            "state": "finished", "reason": "timeout", "elapsed_sec": 600},
            "markers": [{"id": 817, "confirmed": True}, {"id": 27, "confirmed": True},
                        {"id": 3, "confirmed": False, "timeout_promoted": True}],
            "submission": GOOD.copy(), "today": RUN[:8],
            "rows": [{"run": RUN, "arm": "V46-P0", "state": "finished", "reason": "timeout",
                      "elapsed_sec": 600, "confirmed": 2, "promoted": 1}]}
        self.captures = []
        self.actions = []
        self.offline = False
        self.image = PNG
        self.started = threading.Event()
        self.finish = threading.Event()
        self.finish.set()

    def run(self, cmd, timeout):
        args = shlex.split(cmd)
        if READ in args:
            if self.offline:
                raise OSError()
            if len(args) == 5:
                blob = json.dumps(self.data).encode()
            else:
                self.captures.append(args[-2:])
                blob = self.image(args[-1]) if callable(self.image) else self.image
        else:
            a = args[4] if "-IB" in args and len(args) == 10 else "start-real" if "-IB" in args else args[3]
            self.actions.append(a)
            if a == "abort":
                self.started.set()
                self.finish.wait(6)
            ack = {"run": "20261215_132423", "run_identity": "b" * 64} if a == "start-real" else GOOD
            blob = json.dumps(ack).encode()
        return SimpleNamespace(stdout=blob, returncode=0)


class Dashboard(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.server.paths.append(self.path)
        if not self.server.ready:
            self.send_error(503)
            return
        raw = PAGE.replace("__DASHBOARD_TOKEN__", self.server.secret).replace("__DASHBOARD_SERVER_ID__", "session")
        sample = self.server.sample
        targets = [dict(m, x=.01 * (i - 1), y=.01 * (1 - i), observations=5, quality_observations=4,
                        closest_m=None if not m["confirmed"] else 1.3) for i, m in enumerate(sample["markers"])]
        doc = {"run_name": sample["run"], "mission": {**sample["mission"], "targets": targets},
               "map": {"width": 1, "height": 1, "origin": [-.025, -.025], "resolution": 0.05, "version": 1},
               "settings": {"speed": .306, "max_w": .4, "targets": 3}, "guard": {"battery": .97},
               "robot": [0, 0, 0], "sensors": {"LiDAR": {"rate": 10, "age_ms": 3}},
               "layers": {"scan": [[.01, -.01]]}, "plan": [[.015, -.01], [-.015, -.01]],
               "costs": {name: {"width": 1, "resolution": .003, "data": "MQ==", "yaw": 0,
                                "origin": [x, -.005]} for name, x in (("global", .015), ("local", -.01))},
               "recent_events": [{"event": "target_confirmed", "text": "모의 표본 · 확정 817", "t": 24}]}
        if hasattr(self.server, "preview_map"):
            preview_fixture.decorate(doc)
        body, kind = {"/": (raw.encode(), "text/html"), "/state.json": (json.dumps(doc).encode(), "application/json"),
                      "/map.png": (getattr(self.server, "preview_map", PNG), "image/png")}[self.path]
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def live(tmp_path):
    fake = FakeGram()
    session = Session(fake, "p0", tmp_path)
    with ThreadingHTTPServer((LOOPBACK, 0), Dashboard) as dash:
        dash.ready, dash.paths, dash.secret = True, [], secrets.token_urlsafe(32)
        dash.sample = fake.data
        with Console(session, 0, lambda p: upstream(p, dash.server_port)) as web:
            pool = [threading.Thread(target=s.serve_forever, args=(0.025,)) for s in (web, dash)]
            for worker in pool:
                worker.start()
            try:
                yield web, dash, fake
            finally:
                fake.finish.set()
                web.shutdown()
                dash.shutdown()
                for worker in pool:
                    worker.join()


def request(server, path, post=False, change=None, body=b"{}"):
    conn = http.client.HTTPConnection(LOOPBACK, server.server_port, timeout=7)
    host = f"localhost:{server.server_port}"
    headers = {"Host": host}
    if post:
        headers.update({"Content-Type": "application/json", "Origin": "http://" + host,
                        "X-TB4-Token": server.csrf})
        if path != "/_ctl/estop":
            headers["X-TB4-Stop-Epoch"] = str(getattr(server.session, "stop_epoch", 0))
        if path == "/_ctl/release":
            headers["X-TB4-Estop-Gen"] = str(getattr(server.session, "estop_gen", 0))
        if path == "/_ctl/stop":
            headers["X-TB4-Prepare-Gen"] = str(getattr(server.session, "prepare_gen", 0))
    headers.update(change or {})
    try:
        conn.request("POST" if post else "GET", path, body if post else None,
                     {k: v for k, v in headers.items() if v is not None})
        r = conn.getresponse()
        return r.status, r.headers, r.read()
    finally:
        conn.close()


def test_real_page():
    page = patch_dash(PAGE)
    assert all(s in page for s in ("TB4·OPS", "전역 비용지도", "지역 비용지도", "LiDAR", "마커 기록",
                                   "경로", "이벤트 로그", 'id="sensors"', "ArUco 마커 사진 · 확정 순서",
                                   "0/3", "/dash/state.json", "/dash/map.png"))
    assert page.count('class="shot"') == 3
    assert not re.search(r'id="(?:go|abort|release|estop)"|class="actions"', page)
    assert not any(s in page for s in ("camera.mjpg", "camera.jpg", "TOKEN", "onclick", "/action/", "OAK-D"))
    with pytest.raises(ValueError):
        patch_dash("<html>bad</html>")


def test_wait_to_online(live):
    web, dash, fake = live
    dash.ready = False
    rc, h, b = request(web, "/dash/")
    assert rc == 200 and "대시보드 연결 대기" in b.decode() and b"/_ctl/dash-ready" in b
    assert not json.loads(request(web, "/_ctl/dash-ready")[2])["ready"]
    dash.ready = True
    assert json.loads(request(web, "/_ctl/dash-ready")[2])["ready"]
    rc, h, b = request(web, "/dash/")
    assert rc == 200 and h["X-Frame-Options"] == "SAMEORIGIN" and "sandbox allow-scripts" in h["Content-Security-Policy"]
    assert web.csrf.encode() not in b and dash.secret.encode() not in b and b"reload-monitor" in b
    assert json.loads(request(web, "/dash/state.json")[2])["confirmed_photos"] == [817, 27]
    assert request(web, "/dash/map.png?v=3")[2] == PNG
    assert not fake.actions and set(dash.paths) == {"/", "/state.json", "/map.png"}


def test_exact_buttons_and_action(live):
    web, dash, fake = live
    status, headers, b = request(web, "/")
    assert status == 200 and web.server_address[0] == LOOPBACK
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    assert b.count(b"<button ") == 7 and sorted(re.findall(r'data-action="([^"]+)"', b.decode())) == sorted(ACTIONS)
    assert b.count(web.csrf.encode()) == 1 and b"V46-P0" in b
    assert not fake.actions
    for action in ACTIONS:
        code, _, body = request(web, "/_ctl/" + action, True)
        assert code == 200 and json.loads(body)["ok"]
        if action == "abort":
            assert json.loads(body)["submission"]["verified"]
    assert tuple(fake.actions) == ACTIONS
    assert dash.paths == []


@pytest.mark.parametrize("change", [
    {"X-TB4-Token": None}, {"X-TB4-Token": "wrong"}, {"Origin": None}, {"Origin": "null"},
    {"Origin": "http://else.invalid"}, {"Host": "else.invalid"}, {"Content-Type": "text/plain"},
    {"Sec-Fetch-Site": "cross-site"}, {"Transfer-Encoding": "chunked"},
])
def test_control_rejects(live, change):
    web, _, fake = live
    assert request(web, "/_ctl/go", True, change)[0] == 403
    assert fake.actions == []


@pytest.mark.parametrize("path", ["/camera.mjpg", "/camera.jpg", "/dash/camera.mjpg?t=42", "/dash/camera.jpg",
                                  "/dash/../", "/dash/%2e%2e/_ctl/state", "/dash/state.json?url=x", "/_ctl/nonexistent",
                                  "/_ctl/photo/../../secret.png", "/_ctl/photo/" + RUN + "/+1.png",
                                  "/_ctl/photo/" + RUN + "/817.png?q=2", "/_ctl/photo/" + RUN + "/８.png",
                                  "/_ctl/photo/" + RUN + "/817000.png", "/_ctl/photo/" + RUN + "/3.png",
                                  "/_ctl/photo/20261214_223344/817.png", "/_ctl/photo/" + RUN + "/%2f817.png",
                                  "/dash/action/go", "/_ctl/start", "/_ctl/stop?submit=1", "/_ctl/go;id"])
def test_reject_routes(live, path):
    web, dash, fake = live
    path = path.replace("８", "%EF%BC%98")
    assert request(web, path)[0] == 404
    assert request(web, path, True)[0] == 403
    assert not fake.captures and not fake.actions and not dash.paths


def test_auth_boundary(live):
    web, _, fake = live
    assert request(web, "/_ctl/go")[0] == 404
    assert request(web, "/", change={"Origin": "null"})[0] == 403
    assert request(web, "/", change={"Host": "bad.local"})[0] == 403
    assert request(web, "/_ctl/go", True, body=b"[]")[0] == 403
    assert request(web, "/_ctl/go", True, change={"Origin": f"http://{LOOPBACK}:{web.server_port}"})[0] == 403
    assert not fake.actions


def test_cache_singleflight(live):
    web, _, fake = live
    path = "/_ctl/photo/" + RUN + "/817.png"
    with ThreadPoolExecutor(5) as pool:
        assert all(x[2] == PNG for x in pool.map(lambda _: request(web, path), range(5)))
    assert fake.captures == [[RUN, "817"]]
    assert web.session.photos == {(RUN, "817"): PNG}
    assert isinstance(web.session.photos[RUN, "817"], bytes)
    fake.data["run"] = "20261215_131313"
    web.session.epoch += 1
    assert request(web, path)[0] == 404


@pytest.mark.parametrize("bad", [b"html", b"\x89PNG\r\n\x1a\n", PNG[:-1]])
def test_reject_corrupt_photo(live, bad):
    web, _, fake = live
    fake.image = bad
    assert request(web, "/_ctl/photo/" + RUN + "/817.png")[0] == 404
    assert not web.session.photos


def test_estop_liveness(live):
    web, _, fake = live
    fake.finish.clear()
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(request, web, "/_ctl/abort", True)
        assert fake.started.wait(2)
        assert not json.loads(request(web, "/_ctl/go", True)[2])["ok"]
        assert json.loads(request(web, "/_ctl/estop", True)[2])["ok"]
        assert not future.done()
        fake.finish.set()
        assert json.loads(future.result()[2])["ok"]
    assert fake.actions == ["abort", "estop"]


def test_live_proof_invalidated(live):
    web, _, fake = live
    assert json.loads(request(web, "/_ctl/state")[2])["submission"]["verified"]
    fake.offline = True
    web.session.epoch += 1
    data = json.loads(request(web, "/_ctl/state")[2])
    assert not data["online"] and not data["submission"]["verified"]


@pytest.fixture
def record(tmp_path):
    root = tmp_path / "tb4_demo"
    demo = root / "demo"
    demo.mkdir(parents=True)
    shutil.copy(REF / "mac_snapshot.py", demo)
    day = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y%m%d")
    run = root / "runs" / (day + "_122422")
    run.mkdir(parents=True)
    (run.parent / "current").symlink_to(run)
    targets = [{"id": v, "confirmed": True, "x": 1, "y": 2} for v in (27, 817, 15)]
    mission = {"state": "finished", "reason": "all_targets_found", "elapsed_sec": 305, "time_limit_sec": 600,
               "targets": targets, "frame": "map"}
    (run / "mission.json").write_text(json.dumps(mission))
    (run / "markers.json").write_text(json.dumps(targets))
    (run / "markers.csv").write_text("id,x,y\n27,1,2\n817,1,2\n15,1,2\n")
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
        {"event": "target_confirmed", "time": 123, "id": 817},
        {"event": "target_confirmed", "time": 152, "id": 15},
        {"event": "target_confirmed", "time": 196, "id": 27},
        {"event": "finished", "time": 305, "reason": "all_targets_found"}]))
    (run / "map.pgm").write_bytes(b"P5\n2 1\n255\n\xff\x00")
    (run / "map.yaml").write_text("image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [0, 0, 0]\n"
                                  "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    (run / "detection_817.png").write_bytes(PNG)
    (run / "tb4_env.txt").write_text("TB4_FIELD_ARM_NAME=cand_hc_combo_v113_clean_rp40_v46_all\n")
    (run / "autopilot_params.json").write_text(json.dumps({k: False for k in (
        "arrival_marker_relook_once", "relook_reapproach_once", "nflb_turn_cost_and_skip_guard",
        "far_bearing_passive_bias", "unexplored_region_unblock_retry_once")}))
    return run


def read_remote(record, *args):
    return subprocess.run([sys.executable, "-IB", "-c", READ, *args], capture_output=True, timeout=5,
                          env={"HOME": str(record.parents[2])}, check=False)


def test_reader(record):
    result = json.loads(read_remote(record, "-").stdout)
    assert result["submission"]["verified"] and result["rows"][0]["confirmed"] == 3
    assert result["rows"][0]["arm"] == "V46-P0"
    assert [m["id"] for m in result["markers"]] == [817, 15, 27]
    assert read_remote(record, record.name, "817").stdout == PNG
    (record / "map.pgm").unlink()
    lost = json.loads(read_remote(record, result["log_key"]).stdout)
    assert not lost["submission"]["verified"] and "map.pgm" in lost["submission"]["missing"]


@pytest.mark.parametrize("problem", ["symlink", "hardlink", "directory", "other", "promoted", "candidate", "id", "run"])
def test_reader_fails_closed(record, problem):
    name, mid = record.name, "817"
    path = record / "detection_817.png"
    if problem in ("symlink", "hardlink", "directory"):
        path.unlink()
        other = record.parent / "external"
        other.write_bytes(PNG)
        if problem == "symlink":
            path.symlink_to(other)
        elif problem == "hardlink":
            os.link(other, path)
        else:
            path.mkdir()
    elif problem == "other":
        (record.parent / "current").unlink()
    elif problem in ("promoted", "candidate"):
        (record / "mission.json").write_text(json.dumps(
            {"targets": [{"id": 817, "confirmed": False, "timeout_promoted": problem == "promoted"}]}))
    elif problem == "id":
        mid = "../817"
    else:
        name = "../" + name
    result = read_remote(record, name, mid)
    assert result.returncode != 0 and not result.stdout


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_launcher_shutdown(monkeypatch, tmp_path, sig):
    log = install_fake(monkeypatch, tmp_path)
    with subprocess.Popen([str(HERE / "mac_console.sh"), "p0"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, start_new_session=True, text=True) as process:
        try:
            assert "V46-P0" in process.stdout.readline()
            process.send_signal(sig)
            assert process.wait(5) == 0
        finally:
            if process.poll() is None:
                process.kill()
    entries = log.read_text().splitlines()
    assert [line.split()[0] for line in entries] == ["master", "check"]
    for line in entries:
        with pytest.raises(ProcessLookupError):
            os.kill(int(line.split()[1]), 0)


def test_launcher_validation(tmp_path, monkeypatch):
    log = install_fake(monkeypatch, tmp_path)
    monkeypatch.setenv("TB4_MAC_HOST", "bad")
    for args in [[], ["p0"], ["bad"], ["c", "foo"]]:
        p = subprocess.run([str(HERE / "mac_console.sh"), *args], check=False, capture_output=True, timeout=2)
        assert p.returncode == 2
    assert not log.read_bytes()



class CDP:
    def __init__(self, sock):
        self.sock, self.number, self.errors = sock, 0, []

    def call(self, method, **params):
        self.number += 1
        self.sock.send(json.dumps({"id": self.number, "method": method, "params": params}))
        while True:
            message = json.loads(self.sock.recv())
            if message.get("method") == "Runtime.exceptionThrown":
                self.errors.append(message["params"]["exceptionDetails"]["lineNumber"])
            if message.get("id") == self.number:
                assert "error" not in message
                return message["result"]

    def js(self, script):
        val = self.call("Runtime.evaluate", expression=script, returnByValue=True)
        assert "exceptionDetails" not in val
        return val["result"].get("value")

    def wait(self, script, duration=7):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            if self.js(script):
                return
            time.sleep(.1)
        print(self.js("performance.getEntriesByType('resource').map(e=>new URL(e.name).pathname)"))
        import base64
        Path("debug.png").write_bytes(base64.b64decode(self.call("Page.captureScreenshot",format="png")["data"]))
        raise AssertionError(f"browser wait {script}, exception lines {self.errors}")


@pytest.fixture
def browser(tmp_path, monkeypatch):
    import websocket
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    sample = Path("/mnt/c/Windows/Fonts/malgun.ttf")
    if sample.exists():
        (fonts / "malgun.ttf").symlink_to(sample)
        config = tmp_path / "fonts.conf"
        config.write_text(f'<fontconfig><include>/etc/fonts/fonts.conf</include><dir>{fonts}</dir></fontconfig>')
        monkeypatch.setenv("FONTCONFIG_FILE", str(config))

    chrome = next(Path("/home/rnd/.cache/puppeteer/chrome-headless-shell").glob("*/chrome-*/chrome-headless-shell"))
    options = [str(chrome), "--remote-debugging-port=0", "--no-first-run", "--headless", "--disable-gpu",
               "--disable-dev-shm-usage", "--no-sandbox", "--disable-background-networking",
               "--disable-component-update", "--disable-sync", "--disable-extensions",
               "--disable-breakpad", "--disable-crash-reporter", "--disable-client-side-phishing-detection",
               "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost", "--no-proxy-server",
               "--window-size=1600,1000", f"--user-data-dir={tmp_path}/browser", "about:blank"]
    with subprocess.Popen(options, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True) as p:
        try:
            port = tmp_path / "browser" / "DevToolsActivePort"
            for _ in range(100):
                if port.is_file() and port.stat().st_size:
                    break
                time.sleep(.05)
            assert port.is_file()
            http_conn = http.client.HTTPConnection(LOOPBACK, int(port.read_text().splitlines()[0]), timeout=5)
            http_conn.request("GET", "/json/list")
            tabs = json.loads(http_conn.getresponse().read())
            http_conn.close()
            endpoint = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            sock = websocket.create_connection(endpoint, suppress_origin=True, timeout=5, http_no_proxy=[LOOPBACK])
            try:
                page = CDP(sock)
                page.call("Runtime.enable")
                yield page
            finally:
                sock.close()
        finally:
            p.terminate()
            p.wait(timeout=10)


def shoot(page, name):
    import base64
    Path(name).write_bytes(base64.b64decode(page.call("Page.captureScreenshot", format="png")["data"]))


def test_chromium_wait_restore_safety(live, browser):
    web, dash, fake = live
    dash.preview_map = preview_fixture.sample_map()
    fake.image = preview_fixture.sample_tag
    dash.ready = False
    page = browser
    page.call("Page.navigate", url=f"http://localhost:{web.server_port}/")
    page.wait("document.querySelector('#link')?.textContent==='Gram 연결'")
    page.wait("document.querySelector('#saved').textContent==='제출 파일 저장 완료'")
    assert page.js("document.querySelectorAll('button').length===7 && document.querySelector('#count').textContent==='2 / 3'")
    assert page.js("document.querySelector('#ids').textContent.includes('◇ 3') && !document.querySelector('#review').hidden")
    assert page.js("document.querySelector('#runs').textContent.includes('V46-P0')")
    page.wait("performance.getEntriesByType('resource').some(e=>e.name.includes('/_ctl/dash-ready'))")
    assert not fake.actions
    time.sleep(.3)
    shoot(page, "preview_wait.png")
    dash.ready = True
    page.wait("performance.getEntriesByType('resource').filter(e=>e.name.includes('/_ctl/photo/')).length>=2")
    page.wait("performance.getEntriesByType('resource').some(e=>e.name.includes('/dash/map.png'))")
    time.sleep(1.1)
    assert len(fake.captures) == 2 and not any("camera" in p for p in dash.paths)
    assert not page.errors and not fake.actions
    fake.data["markers"][2] = {"id": 91, "confirmed": True}
    fake.data["rows"][0].update(confirmed=3, promoted=0, reason="all_targets_found", elapsed_sec=298)
    fake.data["mission"].update(reason="all_targets_found", elapsed_sec=298)
    web.session.epoch += 1
    page.wait("document.querySelector('#count').textContent==='3 / 3'")
    page.wait("performance.getEntriesByType('resource').filter(e=>e.name.includes('/_ctl/photo/')).length===3")
    assert sorted(x[1] for x in fake.captures) == ["27", "817", "91"]
    time.sleep(.25)
    shoot(page, "preview.png")
    # Review state: only the evaluator's final step is lit; nothing was sent.
    assert page.js("document.querySelectorAll('button.next').length===1"
                   " && document.querySelector('[data-action=stop]').classList.contains('next')"
                   " && document.querySelector('#flow [aria-current=step]').textContent==='평가·종료'")
    frame = page.call("Page.getFrameTree")["frameTree"]["childFrames"][0]["frame"]["id"]
    world = page.call("Page.createIsolatedWorld", frameId=frame, worldName="zoom")["executionContextId"]

    def inside(script):
        return page.call("Runtime.evaluate", expression=script, contextId=world, returnByValue=True)["result"]["value"]

    ready = "document.querySelectorAll('.shot[data-state=ready][role=button][tabindex=\"0\"]').length"
    deadline = time.monotonic() + 4
    while inside(ready) != 3:
        assert time.monotonic() < deadline
        time.sleep(.1)
    inside("document.querySelectorAll('.shot[role=button]')[1].click(), true")
    assert inside("document.querySelectorAll('.shot.zoom').length") == 1
    time.sleep(.2)
    shoot(page, "preview_zoom.png")
    inside("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'})), true")
    assert inside("document.querySelectorAll('.shot.zoom').length") == 0
    page.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
    time.sleep(1.3)
    shoot(page, "preview_1440.png")
    page.call("Emulation.clearDeviceMetricsOverride")
    time.sleep(.3)
    assert len(fake.captures) == 3 and not fake.actions and not page.errors
    # A disappearing and returning dashboard must recover, not re-run a command or re-fetch photos.
    n = page.js("performance.getEntriesByType('resource').filter(e=>e.name.includes('dash-ready')).length")
    dash.ready = False
    page.wait(f"performance.getEntriesByType('resource').filter(e=>e.name.includes('dash-ready')).length>{n}")
    dash.ready = True
    page.wait("performance.getEntriesByType('resource').filter(e=>e.name.includes('/dash/map.png')).length>=2")
    assert len(fake.captures) == 3 and not fake.actions

    def click(name):
        page.js('document.querySelector(`[data-action="' + name + '"]`).click()')

    for action in ("undock", "start-real", "go", "abort", "release", "stop"):
        click(action)
        assert page.js("!document.querySelector('#prompt').hidden")
        page.js("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))")
    assert not fake.actions
    fake.finish.clear()
    click("abort")
    time.sleep(.48)
    click("abort")
    assert fake.started.wait(2)
    click("stop")
    assert page.js("document.querySelector('#prompt').classList.contains('danger')")
    shoot(page, "preview_prompt.png")
    click("estop")
    page.wait("document.querySelector('#emergency').textContent.includes('발행')")
    page.wait("document.querySelector('[data-action=release]').classList.contains('next')")
    shoot(page, "preview_estop.png")
    assert fake.actions == ["abort", "estop"]
    fake.finish.set()
    fake.data["submission"] = {"verified": False, "missing": ["map.pgm"], "invalid": []}
    web.session.epoch += 1
    page.wait("document.querySelector('#details').textContent.includes('map.pgm')")
    click("stop")
    assert page.js("document.querySelector('#prompt').classList.contains('danger')")
    page.js("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))")
    fake.offline = True
    web.session.epoch += 1
    page.wait("document.querySelector('#link').textContent==='오프라인'")
    click("stop")
    assert page.js("document.querySelector('#prompt').classList.contains('danger')")
    assert not page.errors

