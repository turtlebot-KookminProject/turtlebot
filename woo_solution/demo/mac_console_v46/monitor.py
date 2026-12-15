"""Read-only TB4·OPS view. The upstream dashboard is never a control endpoint here."""
import http.client
import json
import re
from pathlib import Path

from reader import is_png, normalize, promoted
from stills import confirmed
from transport import LOOPBACK, TUNNEL_PORT

HERE = Path(__file__).resolve().parent
FRAME = (HERE / "frame.js").read_text(encoding="utf-8")
BRIDGE = (HERE / "bridge.js").read_text(encoding="utf-8")
CARD = """<section class="card" id="stills">
<div class="ch"><h2 class="ct">ArUco 마커 사진 · 확정 순서</h2>
<span id="shotCount" class="tag muted">0/3</span></div><div class="shots">""" + "".join(
    f'<figure class="shot" data-state="empty"><span>확정 대기</span><figcaption>0{n} · 대기</figcaption></figure>'
    for n in (1, 2, 3)) + "</div></section>"
CSS = """
.row4{grid-template-columns:repeat(3,minmax(0,1fr))}
@media(max-width:880px){.row4{grid-template-columns:1fr}}
#cand,#perc,#explore,
.card:has(>#sota),.subsec:has(+#perc){display:none!important}
/* Compact 12/12 layout: map, telemetry, markers, photos and sensors on one laptop screen. */
header{min-height:48px;padding:6px 16px}
main,.stack,.pair,.row4{gap:8px}
main{padding:8px 12px 12px}
.card{padding:12px 14px}
.ch{margin-bottom:8px}
.ct{font-size:15px}
.tag{min-height:24px}
.mrow{padding:5px 0}
.mg{width:34px;height:34px}
td{padding:3px 4px}
.subsec{margin:8px 0 2px;padding-top:6px}
.seg{height:14px;margin:6px 0 4px}
.bar{margin-top:6px}
.ev{padding:4px 0}
#events{max-height:196px}
#trend{height:clamp(76px,calc(100vh - 890px),130px)!important;margin-top:8px!important}
.stage{height:clamp(340px,52vh,520px)}
canvas#map{position:absolute;left:78px;top:44px;width:calc(100% - 92px);height:calc(100% - 92px);
 max-width:none;max-height:none;object-fit:contain}
.ov-tl{top:12px;left:12px}
.ov-tr{left:78px;right:12px;top:10px;text-align:left;font-size:11.5px;line-height:1.45;padding:3px 10px}
.ov-tr br{display:none}
#run_name,#map_res,#ov_batt{white-space:nowrap}
#map_res,#ov_batt{margin-left:10px}
.ov-bl{left:12px;right:12px;bottom:10px;padding:5px 10px}
.shots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.shot{position:relative;margin:0;min-width:0;border:1px solid var(--line2);border-radius:3px;background:#080808;overflow:hidden}
.shot[data-state=empty]{border-style:dashed;border-color:#333}
.shot[data-state=ready]{border-color:#1f7a43}
.shot img,.shot span{width:100%;aspect-ratio:16/9;object-fit:contain;display:grid;place-items:center;background:#050505}
.shot span{color:var(--muted);font-size:12px}
.shot[data-state=loading] span{color:var(--dim)}
.shot[data-state=retry] span{color:var(--warn)}
.shot figcaption{padding:4px 8px;color:var(--dim);font-size:12px;border-top:1px solid var(--line);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.shot[data-state=ready] figcaption{color:#dcfce7;background:#08170e}
.shot[role=button]{cursor:zoom-in}
.shot[role=button]:hover{border-color:var(--ok)}
.shot[role=button]:focus-visible{outline:2px solid #f5f5f5;outline-offset:2px}
.shot.zoom{position:fixed;inset:0;z-index:40;display:grid;grid-template-rows:minmax(0,1fr) auto;gap:10px;
 padding:24px 24px 14px;border:0;border-radius:0;background:rgba(0,0,0,.94);cursor:zoom-out;outline:0}
.shot.zoom img{height:100%;aspect-ratio:auto;background:none}
.shot.zoom figcaption{text-align:center;font-size:15px;color:#fff;background:none;border:0}
.shot.zoom figcaption::after{content:"  ·  Esc 또는 클릭으로 닫기";color:var(--muted);font-size:13px}
@media(min-width:880px){
 main{grid-template-columns:minmax(0,1.08fr) minmax(0,1fr)}
 main>.stack:first-child{grid-template-rows:minmax(0,1fr) auto;align-content:stretch}
 .stage{height:auto;min-height:340px;flex:1 1 auto}
}
@media(max-height:940px) and (min-width:880px){
 .card{padding:10px 12px}
 .ch{margin-bottom:6px}
 .mrow{padding:3px 0}
 td{padding:2px 4px}
 .subsec{margin:6px 0 2px;padding-top:4px}
 .stage{min-height:300px}
}
@media(max-width:1250px){.pair{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""

WAIT = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TB4·OPS</title>
<style nonce="@@NONCE@@">
:root{color-scheme:dark;--mono:ui-monospace,"SF Mono",Menlo,"D2Coding","Noto Sans Mono CJK KR",Consolas,monospace}
*{box-sizing:border-box}
body{background:#050505;color:#f5f5f5;margin:0;font:14px/1.6 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}
header{display:flex;align-items:center;gap:12px;min-height:48px;padding:6px 16px;border-bottom:1px solid #242424}
header strong{font:700 18px var(--mono);letter-spacing:.18em}
.tag{font:600 12.5px var(--mono);color:#fef3c7;border:1px solid #92400e;background:#241806;padding:2px 10px;border-radius:2px}
main{min-height:calc(100vh - 49px);display:flex;align-items:center;justify-content:center;padding:24px}
.box{width:min(480px,100%);background:#111;border:1px solid #2b2b2b;border-left:3px solid #f59e0b;border-radius:4px;padding:22px 24px}
.box b{font:700 12px var(--mono);color:#fbbf58;letter-spacing:.2em}
.box b::before{content:"";display:inline-block;width:8px;height:8px;margin-right:8px;background:currentColor;animation:pulse 1.6s ease-in-out infinite alternate}
@keyframes pulse{to{opacity:.3}}
@media(prefers-reduced-motion:reduce){.box b::before{animation:none}}
h1{font-size:22px;margin:10px 0 6px}
p{margin:0;color:#c4c8cc;word-break:keep-all}
ol{margin:16px 0 0;padding:14px 0 0 20px;border-top:1px solid #2b2b2b;color:#a3a3a3;font-size:13px}
li+li{margin-top:4px}
li strong{color:#f5f5f5;font-weight:600}
.safe{margin-top:14px;padding:8px 10px;border:1px solid #7f1d1d;background:#1c0909;color:#fecaca;font-size:13px}</style>
<header><strong>TB4·OPS</strong><span class="tag" role="status">STANDBY · 연결 대기</span></header>
<main><div class="box"><b>STANDBY</b><h1>대시보드 연결 대기</h1>
<p>노트북 대시보드가 열리면 지도와 센서 기록이 여기에 표시됩니다. 실기 준비와 출발은 오른쪽에서 직접 선택하세요.</p>
<ol><li>오른쪽 <strong>실기 준비</strong> 후 노트북 대시보드가 켜지면 자동으로 전환됩니다.</li>
<li>연결은 1.5초마다 다시 확인하며, 조작 명령은 보내지 않습니다.</li></ol>
<p class="safe">비상정지는 오른쪽 패널 맨 위에서 항상 누를 수 있습니다.</p></div></main>
<script nonce="@@NONCE@@">
""" + FRAME.split("async function readImage", 1)[0] + """
async function probe(){
  try {
    if ((await monitorRead('/_ctl/dash-ready')).ready) {parent.postMessage('reload-monitor','*');return;}
  } catch {}
  setTimeout(probe,1500);
}
setTimeout(probe,700);
</script></html>"""


def splice(page, start, end, replacement):
    i = page.index(start)
    return page[:i] + replacement + page[page.index(end, i + len(start)):]


def patch_dash(page, nonce="@@NONCE@@"):
    """Use the real 12/12 PAGE; reject unexpected revisions instead of forwarding raw HTML."""
    camera = '<section class="card"><div class="ch"><h2 class="ct">카메라 · OAK-D</h2>'
    if page.count(camera) != 1 or page.count("<script>") != 1 or "TB4·OPS" not in page:
        raise ValueError("unexpected dashboard")
    i = page.index(camera)
    end = page.index("</section>", i) + len("</section>")
    page = page[:i] + CARD + page[end:]
    page, removed = re.subn(r'<div class="actions">[^<>]*(?:<button\b[^>]*>[^<]*</button>\s*){4}</div>',
                            "", page)
    if removed != 1 or re.search(r"<button\b|<div class=\"actions\">", page, re.IGNORECASE):
        raise ValueError("unexpected control block")
    page = re.sub(r"\.actions\{[^}]*\}", "", page)
    page = splice(page, "button{height:", "#subbar{", "")
    page = page.replace("</style>", CSS + "</style>", 1)
    # Inline handlers are forbidden by CSP. PAGE already subscribes all five map toggles.
    page = page.replace(' onchange="draw()"', "")
    page = splice(page, "const TOKEN=", "const el=id", "let misses=0;\n")
    page = splice(page, "function maybeReload(", "async function tick()", "")
    page = page.replace("updateButtons();", "")
    page = splice(page, " let r;\n try{", "  const c=el('conn');",
                  " try{\n  const next=await monitorRead('/dash/state.json');"
                  "if(S.run_name && next.run_name!==S.run_name){parent.postMessage('reload-monitor','*');return;}"
                  "S=next;misses=0;photos(S);\n")
    page = page.replace("cls(c,'warn');}\n  return;", "cls(c,'warn');}\n  if(++misses>=2)parent.postMessage('reload-monitor','*');return;")
    page = splice(page, " const p=S.perception||{};", " if(el('events'))", "")
    page = page.replace("startCamStream();", "")
    page = page.replace("camStarted=false,camRetryTimer=null,busy=false,reloading=false,", "")
    page = re.sub(r"t\.(x|y|closest_m)\.toFixed\(2\)", r"fix(t.\1)", page)
    page = page.replace("t.confirmed?'확정':'관측 중'", "t.confirmed?'확정':t.timeout_promoted?'◇ 승격':'관측 중'")
    page = page.replace("image.src='/map.png?v='+nextMap.version;",
                        "readImage(image,'/dash/map.png?v='+nextMap.version).catch(image.onerror);")
    page = re.sub(r"// Values come from[^\n]*", "", page)
    page = page.replace("<script>", f'<script nonce="{nonce}">\n{FRAME}\n', 1)
    if any(x in page for x in ("/camera.", "/action/", "TOKEN", "onclick=", "fetch(")):
        raise ValueError("unsafe upstream")
    return page


def upstream(path, port=TUNNEL_PORT):
    if path not in ("/", "/state.json", "/map.png"):
        raise ValueError("unexpected route")
    c = http.client.HTTPConnection(LOOPBACK, port, timeout=2.5)
    try:
        # Use a non-control Host so the upstream omits its control credential.
        c.request("GET", path, headers={"Host": "monitor.invalid", "Connection": "close"})
        r = c.getresponse()
        media = {"/": "text/html", "/state.json": "application/json", "/map.png": "image/png"}[path]
        limit = 512 * 1024 if path == "/" else 8 << 20
        if r.status != 200 or r.headers.get_content_type() != media:
            raise ValueError("upstream refused")
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError("oversize")
        if path == "/map.png" and not is_png(data):
            raise ValueError("not a map")
        return data
    finally:
        c.close()


def dashboard_state(raw, snapshot):
    state = raw if isinstance(raw, dict) else json.loads(raw)
    run = state.get("run_name")
    mission = state.get("mission") or {}
    targets = mission.get("targets") or []
    current = snapshot.get("markers", []) if run and run == snapshot.get("run") else []
    state["confirmed_photos"] = confirmed({"markers": current})
    # Session.combined is the single authority. Live-only ordinary observations
    # retain their extra details but cannot add a promotion or a photo slot.
    if run and run == snapshot.get("run"):
        targets = normalize(targets, keep_observations=True)
        by_id = {m["id"]: m for m in targets}
        displayed = [{**by_id.get(m["id"], {}), **m} for m in current]
        excluded = {m["id"] for m in current} | set(snapshot.get("marker_conflicts", []))
        mission["targets"] = displayed + [m for m in targets if m["id"] not in excluded
                                          and m["confirmed"] is False and not promoted(m)]
    else:
        mission["targets"] = []
    state["mission"] = mission
    # Preserve mapping, motion, guard, markers, sensors and events. Only producer
    # switches disable heavy image / plan streams; keep inactive cards out of view.
    for field in ("explore", "candidates", "perception"):
        state.pop(field, None)
    state.pop("restart", None)
    settings = state.get("settings") or {}
    state["settings"] = {k: settings[k] for k in ("targets", "time_limit", "speed", "max_w") if k in settings}
    return state
