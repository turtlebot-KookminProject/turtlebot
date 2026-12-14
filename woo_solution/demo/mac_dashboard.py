"""Mac-only loopback dashboard and CLI. The remote command vocabulary is closed."""
import fcntl
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACTIONS = ("start", "start-real", "go", "abort", "stop", "estop", "release", "undock", "cam",
           "status", "test-sound")
HOST = "rnd-nt-gram"
LOOPBACK = "127.0.0.1"
PORT = 8770
TIMEOUT = {"start": 240, "start-real": 240, "cam": 220, "stop": 310, "undock": 75, "status": 60}
HTML = Path(__file__).with_suffix(".html")
KEY = re.compile("[a-f0-9]{64}")


def ssh(command, timeout):
    # Serialize only connection setup. A slow start/camera operation must not queue estop.
    folder = Path.home() / ".ssh"
    folder.mkdir(mode=0o700, exist_ok=True)
    options = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
               "-o", "StrictHostKeyChecking=yes", "-o", "ClearAllForwardings=yes",
               "-o", "ForwardAgent=no", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
               "-o", "ControlPath=~/.ssh/tb4-field-%C"]
    with (folder / "tb4-field.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if subprocess.run([*options, "-O", "check", HOST], timeout=3, check=False, capture_output=True).returncode:
            subprocess.run([*options, "-o", "ControlMaster=yes", "-o", "ControlPersist=60",
                            "-fN", HOST], timeout=12, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    # No second TCP connection on a mux race, no replay of an ambiguous action.
    return subprocess.run([*options, "-o", "ControlMaster=no", "-o", "ProxyCommand=false", HOST, command],
                          timeout=timeout, check=False, stdin=subprocess.DEVNULL, capture_output=True)


def profile():
    values = (os.getenv("TB4_MAC_RUNTIME", "docker"), os.getenv("TB4_SLIM_RVIZ", "1"),
              os.getenv("TB4_LAPTOP_SFX", "1"))
    if values[0] not in ("native", "docker") or any(v not in ("0", "1") for v in values[1:]):
        raise ValueError("invalid profile")
    return values


def storage_message(raw):
    # Treat empty/legacy or malformed SSH replies as unverified, never echo diagnostics.
    allowed = ("map.pgm", "map.yaml", "markers.json", "markers.csv", "mission.json", "events.jsonl")
    try:
        proof = json.loads(raw)
    except (ValueError, RecursionError):
        return "저장 미확인"
    if not isinstance(proof, dict):
        return "저장 미확인"
    missing, invalid = proof.get("missing"), proof.get("invalid")
    if proof.get("verified") is True and proof.get("map_source") == "official" and missing == invalid == []:
        return "제출 파일 저장 완료"
    parts = ["저장 미확인"]
    for title, names in (("누락", missing), ("검사 실패", invalid)):
        if isinstance(names, list) and names and all(name in allowed for name in names):
            parts.append(title + " " + ", ".join(names))
    if proof.get("map_source") == "preview":
        parts.append("미리보기 지도")
    return " · ".join(parts)


def control(action):
    if action not in ACTIONS:
        raise ValueError("unknown action")
    # No user-supplied shell text, destinations, paths or arbitrary field.sh flags.
    args = " ".join((action, *profile()))
    result = ssh("python3 -B ~/tb4_demo/demo/mac_host.py " + args, TIMEOUT.get(action, 32))
    if result.returncode:
        if result.returncode == 3:
            return False, "RViz 실행 미확인 · 출발하지 말고 상태 확인 후 종료하세요."
        if result.returncode == 4:
            return False, "스택 준비 완료 · 효과음 등록 실패. 재시작 전 종료하세요."
        if action == "test-sound":
            return False, "효과음 재생을 확인하지 못했습니다."
        if action == "stop":
            return False, "종료 미확인 · 실행 신원과 안전 임대 복원 기록을 확인하세요."
        return False, f"{action} 실패 · 스택이 실행 중일 수 있습니다. 상태를 확인하세요."
    if action == "status":
        stack, _, report = result.stdout.strip().partition(b"\n")
        state = {b"running": "실행 중", b"stopped": "정지"}.get(stack)
        suffix = " · " + storage_message(report) if state and report else ""
        return bool(state), "스택 " + (state or "상태 미확인") + suffix
    if action == "abort":
        return True, "중단 요청 수락 · " + storage_message(result.stdout) + " · 평가 확인까지 RViz를 유지하세요."
    return True, {
        "start": "연습 준비 완료 · 노트북 RViz를 확인하세요.",
        "start-real": "실기 준비 완료 · 노트북 RViz를 확인하세요.",
        "go": "출발 요청 수락 · 임무 시계를 확인하세요.",
        "stop": "스택 및 효과음 종료 확인",
        "estop": "비상정지 발행 · 실제 정지를 확인하세요.",
        "release": "비상정지 해제 발행",
        "test-sound": "플레이어가 효과음 네 가지를 처리했습니다.",
    }.get(action, f"{action} 명령 완료")


class Snapshots:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None
        self.updated = None
        self.log_key = None

    def get(self, previous):
        with self.lock:
            if self.updated is None or time.monotonic() - self.updated >= 0.9:
                key = self.latest and self.latest.get("map_key")
                command = "python3 -B ~/tb4_demo/demo/mac_snapshot.py"
                if key:
                    command += " " + key  # validated before entering the cache
                    if self.log_key:
                        command += " " + self.log_key
                result = ssh(command, 6)
                if result.returncode or len(result.stdout) > 768 * 1024:
                    raise ValueError("snapshot unavailable")
                data = json.loads(result.stdout)
                if not isinstance(data, dict) or not isinstance(data.get("mission"), dict):
                    raise ValueError("invalid snapshot")
                new = data.get("map_key")
                if new is not None:
                    if not isinstance(new, str) or not KEY.fullmatch(new):
                        raise ValueError("invalid map key")
                    if new == key:
                        data["map"] = self.latest["map"]
                    elif not isinstance(data.get("map"), dict):
                        raise ValueError("missing map")
                log_key = data.pop("log_key", None)
                if log_key is not None and (not isinstance(log_key, str) or not KEY.fullmatch(log_key)):
                    raise ValueError("invalid log key")
                self.log_key = log_key
                self.latest = data
                self.updated = time.monotonic()
            if previous and previous == self.latest.get("map_key"):
                return {**self.latest, "map": None}
            return self.latest


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # never log tokens, arbitrary request lines or remote diagnostics

    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def reply(self, code, data):
        self.close_connection = True
        page = isinstance(data, bytes)
        raw = data if page else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if page else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'; img-src data:; connect-src 'self'; "
                         f"script-src 'nonce-{self.server.nonce}'; style-src 'nonce-{self.server.nonce}'")
        self.end_headers()
        self.wfile.write(raw)

    def handle_request(self):
        host = f"{LOOPBACK}:{self.server.server_port}"
        post = self.command == "POST"
        origins = self.headers.get_all("Origin", [])
        if (self.headers.get_all("Host") != [host] or (post or origins) and origins != ["http://" + host]
                or self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")):
            return self.reply(403, {})
        if self.headers.get_all("Content-Length", ["0"]) != ["0"] or "Transfer-Encoding" in self.headers:
            return self.reply(400, {})
        if not post and self.path == "/":
            page = HTML.read_text().replace("@TOKEN@", self.server.token).replace("@NONCE@", self.server.nonce)
            return self.reply(200, page.encode())
        tokens = self.headers.get_all("X-TB4-Token", [])
        if len(tokens) != 1 or not secrets.compare_digest(tokens[0].encode(), self.server.token.encode()):
            return self.reply(403, {})
        try:
            if not post and self.path == "/state":
                return self.reply(200, self.server.snapshots.get(self.headers.get("X-Map-Key")))
            if post and self.path in {"/control/" + a for a in ACTIONS}:
                ok, message = control(self.path.split("/")[-1])
                return self.reply(200 if ok else 502, {"ok": ok, "message": message})
        except (ValueError, OSError, subprocess.SubprocessError):
            return self.reply(502, {"ok": False, "message": "응답 미확인 · 재시도 전 상태를 확인하세요."})
        return self.reply(404, {})

    do_GET = do_POST = handle_request


def make_server(port=PORT):
    server = ThreadingHTTPServer((LOOPBACK, port), Handler)
    server.token = secrets.token_hex(32)
    server.nonce = secrets.token_hex(16)
    server.snapshots = Snapshots()
    return server


def main(args):
    if args in ([], ["dashboard"]):
        profile()
        with make_server() as server:
            print(f"http://{LOOPBACK}:{PORT}/", flush=True)
            server.serve_forever()
    elif len(args) == 1 and args[0] in ACTIONS:
        ok, message = control(args[0])
        print(message)
        return 0 if ok else 1
    else:
        print("dashboard | " + " | ".join(ACTIONS), file=sys.stderr)
        return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, subprocess.SubprocessError):
        sys.exit("설정 또는 연결 오류 · 재시도 전 상태를 확인하세요.")
