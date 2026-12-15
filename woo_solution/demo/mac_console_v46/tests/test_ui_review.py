"""T55 UI review: the layout and hint changes keep every control, CSP and read-only rule."""
import json
import re
import subprocess

import test_console as rig
from console import INDEX
from control import ACTIONS
from monitor import CSS, FRAME, WAIT, patch_dash

HANDLER = re.compile(r"<[a-z][^<>]*\son[a-z]+\s*=", re.IGNORECASE)
CODE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
IFRAME = '<iframe title="TB4·OPS 실시간 모니터링" src="/dash/" sandbox="allow-scripts" referrerpolicy="no-referrer">'


def test_ui_pages_keep_seven_controls_and_csp_shape():
    dash = patch_dash(rig.PAGE)
    assert INDEX.count("<button ") == 7 and INDEX.count(IFRAME) == 1
    assert sorted(re.findall(r'data-action="([^"]+)"', INDEX)) == sorted(ACTIONS)
    assert re.findall(r"<li>([^<]+)</li>", INDEX) == ["준비", "출발 대기", "주행", "평가·종료"]
    for page in (INDEX, WAIT, dash):
        assert not HANDLER.search(CODE.sub("", page))
        assert all('nonce="' in tag for tag in re.findall(r"<script\b[^>]*>", page))
    for page in (INDEX, WAIT):
        assert all('nonce="' in tag for tag in re.findall(r"<style\b[^>]*>", page))
    assert not re.search(r"<button\b|class=\"actions\"", dash, re.IGNORECASE)
    assert dash.count('<figure class="shot" data-state="empty">') == 3
    assert not any(s in dash for s in ("/camera.", "/action/", "TOKEN", "onclick=", "fetch("))
    # Zoom only restyles a photo that is already on screen.
    zoom = FRAME[FRAME.index("function shotZoom"):]
    assert not any(s in zoom for s in ("monitorRead", "readImage", "createObjectURL", "new Image",
                                       "postMessage", "innerHTML", "createElement"))


def test_ui_next_step_hint_is_conservative():
    source = re.search(r"function nextStep\(\) \{.*?\n\}\n", INDEX, re.DOTALL)[0]
    cases = [
        ({"phase": "wait"}, "go"),
        ({"phase": "run"}, ""),
        ({"phase": "prep"}, ""),
        ({"phase": "done", "verified": True}, "stop"),
        ({"phase": "done"}, ""),
        ({"phase": "closed", "verified": True}, ""),
        ({"phase": "wait", "latched": True}, "release"),
        ({"phase": "done", "verified": True, "latched": True}, "release"),
        ({"phase": "wait", "latched": True, "blocked": True}, ""),
        ({"phase": "wait", "blocked": True}, ""),
        ({"phase": "wait", "online": False}, ""),
        ({"phase": "wait", "latched": True, "online": False}, ""),
        ({"phase": "wait", "pending": ["abort"]}, ""),
        ({"phase": "done", "verified": True, "emergencies": [1]}, ""),
        ({"phase": "wait", "run": None}, ""),
    ]
    program = ("let pending, emergencies, online, latched, releaseBlocked, run, phaseKey, verified;\n" + source +
               f"const cases = {json.dumps([c for c, _ in cases])};\n" +
               """console.log(JSON.stringify(cases.map(c => {
                 pending = new Set(c.pending || []); emergencies = new Set(c.emergencies || []);
                 online = c.online !== false; latched = c.latched === true; releaseBlocked = c.blocked === true;
                 run = "run" in c ? c.run : "20261215_122422"; phaseKey = c.phase; verified = c.verified === true;
                 return nextStep();
               })));""")
    result = subprocess.run(["node", "-"], input=program, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [want for _, want in cases]


def test_ui_identity_cards_stay_visible_and_standby_is_read_only():
    hidden = {s.strip() for rule in re.findall(r"([^{}]+)\{display:none!important\}", CSS) for s in rule.split(",")}
    assert hidden == {"#cand", "#perc", "#explore", ".card:has(>#sota)", ".subsec:has(+#perc)"}
    dash = patch_dash(rig.PAGE)
    for title in ("전역", "지역", "LiDAR", "경로", "주행 텔레메트리", "마커 기록", "차량 · 릴레이",
                  "링크 · 인식", "이벤트 로그", "ArUco 마커 사진 · 확정 순서", 'id="sensors"', 'id="trend"'):
        assert title in dash
    assert "대시보드 연결 대기" in WAIT and "비상정지" in WAIT and "/_ctl/dash-ready" in WAIT
    script = re.search(r"<script nonce=\"@@NONCE@@\">(.*?)</script>", WAIT, re.DOTALL)[1]
    assert "fetch(" not in script and "/_ctl/estop" not in script and "postMessage('reload-monitor'" in script
    assert re.findall(r"monitorRead\('([^']+)'\)", script) == ["/_ctl/dash-ready"]
