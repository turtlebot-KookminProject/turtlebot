"""One console lifetime. Only verified snapshots authorize a confirmed still."""
import json
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

from control import ACTIONS, command
from stills import Stills, normalize

READ = Path(__file__).with_name("reader.py").read_text(encoding="utf-8")
RUN = r"[0-9]{8}_[0-9]{6}"
MID = r"[0-9]{1,5}"
TIMEOUT = {"start-real": 240, "stop": 310, "undock": 75, "estop": 24}
ACK = {
    "start-real": "실기 준비 완료 · 노트북 RViz와 출발 대기를 확인하세요.",
    "stop": "전체 종료 완료 · 스택과 효과음 종료를 확인했습니다.",
    "abort": "중단 요청 수락 · 제출 파일 확인 후 평가까지 RViz를 유지하세요.",
    "go": "출발 요청 수락 · 임무 시계를 확인하세요.",
    "undock": "도크 이탈 명령 완료 · 정지와 주변을 확인하세요.",
    "estop": "비상정지 발행 · 실제 정지를 확인하세요.",
    "release": "비상정지 해제 발행 · 주변을 확인하세요.",
}
FAIL = "응답 미확인 · 다시 누르기 전에 현장에서 로봇과 스택 상태를 확인하세요."
OFFLINE = {"online": False, "submission": {"verified": False}}
ERRORS = (OSError, ValueError, TypeError, KeyError, RecursionError, subprocess.SubprocessError)


def proof(data, official):
    if not isinstance(data, dict):
        return {"verified": False}
    return {"verified": bool(official and data.get("verified") is True
                             and data.get("missing") == data.get("invalid") == []
                             and not data.get("missing_ids")),
            **{k: data[k] for k in ("missing", "invalid", "missing_ids") if isinstance(data.get(k), list)}}


class Session(Stills):
    def __init__(self, master, profile, root):
        super().__init__()
        self.master, self.profile = master, profile
        self.owner = time.time_ns()
        self.query = threading.Lock()
        self.gate = threading.Lock()
        self.sequence = threading.Lock()
        self.stop_epoch = self.estop_gen = self.prepare_gen = self.epoch = 0
        self.stopping = False
        self.estop_latched = None
        self.estop_pending = 0
        self.estop_unknown = False
        self.safety_rev = 0
        self.cached = (0, 0, OFFLINE)
        self.log_key = "-"
        self.prepared = None  # () means a new run is required, but not yet attested.

    def read(self, *args):
        p = self.master.run(shlex.join(["python3", "-IB", "-c", READ, *args]), timeout=5)
        if p.returncode:
            raise OSError("read failed")
        return p.stdout

    def _stamp(self, data):
        # Call under the sequence mutex. Never hold this mutex over I/O.
        return dict(data, stop_epoch=self.stop_epoch, estop_gen=self.estop_gen,
                    estop_latched=self.estop_latched, prepare_gen=self.prepare_gen,
                    estop_unknown=self.estop_unknown, safety_rev=self.safety_rev)

    def stamp(self):
        with self.sequence:
            return self._stamp({})

    def state(self):
        return self.combined()[0]

    def _stored_state(self):
        with self.query:
            with self.sequence:
                epoch = self.epoch
                generation, when, old = self.cached
                if generation == epoch and time.monotonic() - when < 0.75:
                    return self._stamp(old)
                previous = self.log_key
            key = "-"
            try:
                data = json.loads(self.read(previous))
                run = data["run"]
                if run is not None and not re.fullmatch(RUN, run):
                    raise ValueError("unexpected run")
                candidate = data.pop("log_key", None)
                if candidate and re.fullmatch("[a-f0-9]{64}", candidate):
                    key = candidate
                data["markers"] = normalize(data.get("markers", []))
                data["submission"] = proof(data["submission"], run and data["review"])
                data["online"] = True
                json.dumps(data, allow_nan=False)
            except ERRORS:
                data = OFFLINE
                key = "-"
            with self.sequence:
                if epoch != self.epoch:
                    return self._stamp(OFFLINE)
                if self.prepared is not None and self.prepared != (data.get("run"), data.get("run_identity")):
                    data = {**OFFLINE, "awaiting_run": True, "online": data.get("online", False)}
                    key = "-"
                self.cached = epoch, time.monotonic(), data
                self.log_key = key
                return self._stamp(data)

    def act(self, action, stop_epoch=None, estop_gen=None, prepare_gen=None):
        if action not in ACTIONS:
            raise ValueError("invalid action")
        emergency = action == "estop"
        stop = action == "stop"
        with self.sequence:
            if emergency:
                self.estop_gen += 1
                self.estop_pending += 1
                self.estop_latched = None
            elif self.stopping or stop_epoch != self.stop_epoch:
                return self._stamp({"ok": False, "preflight_rejected": True, "message": "종료 중이거나 이전 확인입니다. 상태를 확인하세요."})
            elif stop:
                if prepare_gen not in ("unverified", self.prepare_gen):
                    return self._stamp({"ok": False, "preflight_rejected": True, "message": "새 실기 준비를 감지했습니다. 제출 상태를 다시 확인하세요."})
                self.stopping = True
                self.stop_epoch += 1
            elif action == "release" and (self.estop_unknown or self.estop_pending or estop_gen != self.estop_gen
                                          or (self.estop_gen and self.estop_latched is None)):
                return self._stamp({"ok": False, "preflight_rejected": True, "message": "정지 세대를 다시 확인하세요."})
            elif not self.gate.acquire(blocking=False):
                return self._stamp({"ok": False, "preflight_rejected": True, "message": "다른 요청이 진행 중입니다."})
            epoch, gen = self.stop_epoch, self.estop_gen
            if action in ("release", "estop"):
                previous = self.estop_latched
                self.estop_latched = None
                self.estop_unknown = True
                self.safety_rev += 1
            self.epoch += 1
            if action == "start-real":
                self.prepare_gen += 1
                self.prepared = ()
                self.log_key = "-"
        if stop:
            # Only stop waits. A pending action owns this gate until SSH has
            # returned, and the remote operator gate also covers lost clients.
            self.gate.acquire()
        try:
            result = self._send(action, epoch, gen)
            with self.sequence:
                # A lost reply is not evidence of a rejected release. Only a proven
                # no-send can restore the prior state, and only in its own generation.
                if gen == self.estop_gen and action in ("release", "estop"):
                    self.safety_rev += 1
                    if result["ok"]:
                        self.estop_latched = emergency
                        self.estop_unknown = False
                    elif action == "release" and result.get("preflight_rejected"):
                        self.estop_latched = previous
                        self.estop_unknown = False
                if action == "release" and gen != self.estop_gen:
                    result = {"ok": False, "message": "새 비상정지로 이전 해제를 폐기했습니다."}
                if not emergency and self.stop_epoch != epoch:
                    result = {"ok": False, "message": "전체 종료가 진행 중입니다."}
                return self._stamp(result)
        finally:
            with self.sequence:
                self.epoch += 1
                if emergency:
                    self.estop_pending -= 1
                else:
                    if stop:
                        self.stopping = False
                    self.gate.release()

    def _send(self, action, epoch, gen):
        try:
            cmd = command(action, self.profile, self.owner, epoch, gen)
            p = self.master.run(cmd, TIMEOUT.get(action, 32))
        except ERRORS:
            return {"ok": False, "message": FAIL}
        if type(getattr(p, "returncode", None)) is not int:
            return {"ok": False, "message": FAIL}
        if action == "start-real" and p.returncode in (0, 4):
            try:
                reply = json.loads(p.stdout.strip().split(b"\n")[-1])
                name, identity = reply["run"], reply["run_identity"]
                if re.fullmatch(RUN, name) and re.fullmatch("[a-f0-9]{64}", identity):
                    with self.sequence:
                        self.prepared = (name, identity)
            except ERRORS:
                pass  # Unknown launch identity must never revive the previous proof.
            if not p.returncode and not self.prepared:
                return {"ok": False, "message": "준비 응답 수신 · 새 실행 신원 미확인 · 출발과 중복 준비를 보류하세요."}
        if p.returncode:
            msg = {3: "RViz 실행 미확인 · 출발 금지", 4: "준비 후 효과음 등록 실패 · 중복 준비하지 마세요.",
                   5: "이전 요청을 폐기했습니다. 상태를 확인하세요."}
            default = "종료 미확인 · 실행 신원과 안전 임대 복원을 점검하세요." if action == "stop" else FAIL
            result = {"ok": False, "message": msg.get(p.returncode, default)}
            if action == "release" and p.returncode == 5:
                result["preflight_rejected"] = True
            return result
        result = {"ok": True, "message": ACK[action]}
        if action == "abort":
            try:
                reply = json.loads(p.stdout)
                result["submission"] = proof(reply, isinstance(reply, dict) and reply.get("map_source") == "official")
            except ERRORS:
                result["submission"] = {"verified": False}
        return result
