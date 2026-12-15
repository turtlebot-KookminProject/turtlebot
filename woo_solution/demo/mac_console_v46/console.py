"""Mac-only controller and read-only proxy. No robot action runs on startup or exit."""
import hmac
import http.client
import json
import re
import secrets
import signal
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from control import ACTIONS, PROFILES
from monitor import BRIDGE, WAIT, dashboard_state, patch_dash, upstream
from session import MID, RUN, Session
from transport import LOOPBACK, Master

INDEX = (HERE / "index.html").read_text(encoding="utf-8")
LABEL = {"p0": "V46-P0", "full": "V46-Full", "c": "C"}
PHOTO = re.compile(rf"/_ctl/photo/({RUN})/({MID})\.png")
FAILURES = (OSError, ValueError, TypeError, AttributeError, OverflowError, RecursionError, http.client.HTTPException)


class Console(ThreadingHTTPServer):
    request_queue_size = 32
    daemon_threads = True

    def __init__(self, session, port=8770, reader=upstream):
        self.session, self.reader = session, reader
        session.reader = lambda path: self.reader(path)
        self.csrf = secrets.token_urlsafe(32)
        super().__init__((LOOPBACK, port), View)
        self.hosts = {f"{host}:{self.server_port}" for host in ("localhost", LOOPBACK)}
        try:
            self.priority = Emergency(self)
        except Exception:
            super().server_close()
            raise

    def server_close(self):
        if hasattr(self, "priority"):
            self.priority.shutdown()
            self.priority.thread.join()
            self.priority.server_close()
        super().server_close()

    def handle_error(self, request, client_address):
        # A cancelled fetch or disconnected client must not print addresses.
        pass


class Emergency(ThreadingHTTPServer):
    """An independent browser connection pool, with no GET or other command."""
    request_queue_size = 16
    handle_error = Console.handle_error

    def __init__(self, main):
        super().__init__((LOOPBACK, 0), EmergencyView)
        self.session, self.csrf = main.session, main.csrf
        self.origins = {f"{h.split(':')[0]}:{self.server_port}": f"http://{h}" for h in main.hosts}
        self.thread = threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()


class View(BaseHTTPRequestHandler):
    server_version = "TB4"
    sys_version = ""

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(6)
        self.nonce = secrets.token_urlsafe(24)

    def one(self, name):
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else None

    def authorized(self, post=False):
        host = self.one("Host")
        if (host not in self.server.hosts or self.headers.get("Transfer-Encoding") is not None
                or self.requestline.split()[1] != self.path or not self.path.startswith("/")
                or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin")):
            return False
        if (post or "Origin" in self.headers) and self.one("Origin") != f"http://{host}":
            return False
        if not post:
            return True
        return self.valid_post()

    def valid_post(self):
        supplied = self.one("X-TB4-Token") or ""
        return (supplied.isascii() and hmac.compare_digest(supplied, self.server.csrf)
                and self.one("Content-Type") == "application/json" and self.one("Content-Length") == "2")

    def reply(self, status, data=b"", media="text/plain", frame=False):
        if isinstance(data, str):
            data, media = data.encode(), "text/html; charset=utf-8"
        elif not isinstance(data, bytes):
            data, media = json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), "application/json"
        nonce = f"'nonce-{self.nonce}'"
        policy = f"default-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; script-src {nonce}; "
        if frame:
            policy += ("sandbox allow-scripts; style-src 'unsafe-inline'; img-src blob:; "
                       "connect-src 'none'; frame-ancestors 'self'")
        else:
            policy += f"style-src {nonce}; connect-src 'self'{self.extra_origin()}; frame-src 'self'; frame-ancestors 'none'"
        self.send_response(status)
        if getattr(self, "cors", None):
            self.send_header("Access-Control-Allow-Origin", self.cors)
            self.send_header("Vary", "Origin")
            if self.command == "OPTIONS" and status == 204:
                self.send_header("Access-Control-Allow-Methods", "POST")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-TB4-Token")
                self.send_header("Access-Control-Max-Age", "600")
        for name, value in {
            "Content-Type": media, "Content-Length": str(len(data)), "Cache-Control": "no-store",
            "Content-Security-Policy": policy, "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "SAMEORIGIN" if frame else "DENY", "X-Content-Type-Options": "nosniff",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Cross-Origin-Resource-Policy": "same-origin",
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        self.reply(code)

    def extra_origin(self):
        host = self.one("Host")
        if self.path == "/" and host in getattr(self.server, "hosts", ()):
            return f" http://{host.split(':')[0]}:{self.server.priority.server_port}"
        return ""

    def counter(self, name):
        value = self.one(name) or ""
        if re.fullmatch("0|[1-9][0-9]{0,15}", value) and int(value) < 2**53:
            return int(value)
        return None

    def do_POST(self):
        if not self.authorized(post=True):
            return self.reply(403)
        if self.path not in {"/_ctl/" + a for a in ACTIONS}:
            return self.reply(403)
        if self.rfile.read(2) != b"{}":
            return self.reply(403)
        action = self.path.split("/")[-1]
        epoch = self.counter("X-TB4-Stop-Epoch")
        gen = self.counter("X-TB4-Estop-Gen")
        if (action != "estop" and epoch is None) or (action == "release" and gen is None):
            return self.reply(403)
        prepare = self.counter("X-TB4-Prepare-Gen")
        if self.one("X-TB4-Prepare-Gen") == "unverified":
            prepare = "unverified"
        if action == "stop" and prepare is None:
            return self.reply(403)
        result = self.server.session.act(action, epoch, gen, prepare)
        self.reply(200, result)

    def do_GET(self):
        if not self.authorized():
            return self.reply(403)
        path = self.path
        session = self.server.session
        if path == "/":
            bridge = f'<script nonce="{self.nonce}">{BRIDGE}</script>'
            page = INDEX.replace("</head>", bridge + "</head>").replace("@@NONCE@@", self.nonce)
            stamp = session.stamp()
            page = (page.replace("@@STOP_EPOCH@@", str(stamp["stop_epoch"]))
                    .replace("@@SESSION_ID@@", str(session.owner))
                    .replace("@@PREPARE_GEN@@", str(stamp["prepare_gen"]))
                    .replace("@@ESTOP_GEN@@", str(stamp["estop_gen"]))
                    .replace("@@ESTOP_URL@@", self.extra_origin().strip() + "/_ctl/estop"))
            return self.reply(200, page.replace("@@PROFILE@@", LABEL[session.profile])
                              .replace("@@CSRF@@", self.server.csrf))
        if path == "/_ctl/state":
            return self.reply(200, session.state())
        if path in ("/dash/", "/_ctl/dash-ready"):
            try:
                page = patch_dash(self.server.reader("/").decode(), self.nonce)
            except FAILURES:
                page = None
            if path == "/_ctl/dash-ready":
                return self.reply(200, {"ready": page is not None})
            return self.reply(200, page or WAIT.replace("@@NONCE@@", self.nonce), frame=True)
        match = PHOTO.fullmatch(path)
        if match:
            data = session.photo(*match.groups(), refresh=self.one("X-TB4-Refresh") == "1")
            if data and session.photo_current(*match.groups(), data):
                return self.reply(200, data, "image/png")
            return self.reply(404)
        try:
            if path == "/dash/state.json":
                snapshot, raw = session.combined()
                if raw is None:
                    return self.reply(503)
                return self.reply(200, dashboard_state(raw, snapshot))
            if re.fullmatch(r"/dash/map\.png(?:\?v=[0-9]{1,12})?", path):
                return self.reply(200, self.server.reader("/map.png"), "image/png")
        except FAILURES:
            return self.reply(503)
        self.reply(404)


class EmergencyView(View):
    def authorized(self, post=False):
        origin = self.server.origins.get(self.one("Host"))
        if (not origin or origin != self.one("Origin") or self.path != "/_ctl/estop"
                or self.requestline.split()[1] != self.path or "Transfer-Encoding" in self.headers
                or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-site")):
            return False
        self.cors = origin
        return not post or self.valid_post()

    def do_OPTIONS(self):
        names = (self.one("Access-Control-Request-Headers") or "").lower().split(",")
        if (not self.authorized() or self.one("Access-Control-Request-Method") != "POST"
                or sorted(h.strip() for h in names) != ["content-type", "x-tb4-token"]):
            return self.reply(403)
        self.reply(204)

    def do_GET(self):
        self.reply(403)


def main(args):
    if len(args) != 1 or args[0] not in PROFILES:
        return 2
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    try:
        with tempfile.TemporaryDirectory(prefix="tb4-") as tmp:
            # A short mux path also works with macOS's per-user temporary directory.
            root = Path(tmp)
            with Master(root) as master, Console(Session(master, args[0], root)) as server:
                print(f"TB4·OPS  {LABEL[args[0]]}  http://localhost:{server.server_port}/", flush=True)
                print("서버 종료는 Ctrl+C입니다. 실기 스택은 전체 종료 버튼으로만 종료합니다.", flush=True)
                server.timeout = 0.25
                while not done.is_set():
                    server.handle_request()
    except OSError:
        print("연결 실패 · Gram SSH 별칭과 로컬 포트 8770, 18770을 확인하세요.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
