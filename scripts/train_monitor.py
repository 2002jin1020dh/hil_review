#!/usr/bin/env python
"""온라인 학습 중 에피소드 기록 화면 (로봇·카메라는 쓰지 않음, actor 기록 파일만 읽음).

actor 기록(`runs/<run>/actor_*/logs/*.log`의 "[ACTOR] Global step N: Episode reward: R")을 따라가며
  - 진행 (스텝 / 30,000), 경과 시간, 에피소드 수, 분류기 성공 종료 수
  - 다음에 물체를 놓을 자리 (8곳을 섞은 순서, 실행마다 다름)
  - 지금 단계의 개입 규칙 (초반 / 중반 / 후반)
을 보여 주고, 사람 판정을 받습니다. 기본값: 분류기가 성공으로 끝냈으면 "성공", 시간 초과면 "실패".
  대기 중이면 [시작] 버튼 / Enter = 다음 에피소드 시작 (actor_wait.py, D-48)
  F = 직전 에피소드를 "가짜 성공"(분류기는 성공, 실제는 실패)으로 바꿈   S = 직전 시간 초과를 "실제 성공"으로 바꿈
  (목록의 각 줄을 눌러도 바뀜) -> runs/<run>/train_judgments.jsonl (가짜 성공 종료 = 핵심 측정, D-26/D-46)

  ~/miniforge3/envs/lerobot/bin/python scripts/train_monitor.py --run run-35e0a710      -> http://127.0.0.1:8766
"""

import argparse
import glob
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/home/jin/research/runs")
PAT = re.compile(r"\[ACTOR\] Global step (\d+): Episode reward: ([-\d.]+)")

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>온라인 학습 기록</title><style>
body{font-family:sans-serif;margin:0;background:#111;color:#eee}#bar{padding:18px 26px;font-size:26px;font-weight:bold;background:#1b4b57}
#info{padding:12px 26px;font-size:20px;line-height:1.7}.pos{font-size:52px;color:#f4a53e}
table{border-collapse:collapse;margin:0 26px;font-size:18px}td,th{padding:4px 12px;border-bottom:1px solid #333;cursor:pointer}
.fake{color:#ff6b6b;font-weight:bold}.ok{color:#6fd18a}.no{color:#aaa}button{font-size:20px;padding:10px 24px;border-radius:8px;border:0;margin-right:8px;cursor:pointer}
</style></head><body><div id="bar">불러오는 중...</div><div id="info"></div>
<div id="wait" style="display:none;padding:16px 26px;background:#b58900;color:#111;font-size:28px;font-weight:bold">대기 중: 물체를 <span id="wpos"></span>번 자리에 놓고 손을 뺀 뒤
<button style="background:#111;color:#fff;font-size:26px" onclick="post('/go')">시작 (Enter)</button></div>
<div style="padding:10px 26px 10px"><button style="background:#c0392b;color:#fff" onclick="post('/mark/last/fake')">직전 = 가짜 성공 (F)</button>
<button style="background:#1e8c6e;color:#fff" onclick="post('/mark/last/real')">직전 시간초과 = 실제 성공 (S)</button></div>
<table id="t"></table><script>
function post(p){fetch(p,{method:'POST'})}
document.addEventListener('keydown',e=>{if(e.key=='Enter')post('/go');if(e.key=='f'||e.key=='F')post('/mark/last/fake');if(e.key=='s'||e.key=='S')post('/mark/last/real')});
async function tick(){try{const s=await (await fetch('/status')).json();
document.getElementById('bar').textContent=s.bar;document.getElementById('wait').style.display=s.waiting?'block':'none';document.getElementById('wpos').textContent=s.next_pos;
document.getElementById('info').innerHTML=`다음 물체 자리: <b class="pos">${s.next_pos}번</b> &nbsp; (그다음 ${s.after}) <br>${s.rule}<br>${s.counts}`;
document.getElementById('t').innerHTML='<tr><th>#</th><th>스텝</th><th>끝난 방식</th><th>사람 판정 (눌러서 바꾸기)</th><th>자리</th></tr>'+
s.eps.slice().reverse().map(e=>`<tr onclick="post('/toggle/${e.n}')"><td>${e.n}</td><td>${e.step}</td><td>${e.reward>0?'분류기 성공':'시간초과/기타'}</td>
<td class="${e.human?(e.reward>0?'ok':'ok'):(e.reward>0?'fake':'no')}">${e.human?'성공':(e.reward>0?'가짜 성공':'실패')}</td><td>${e.pos}</td></tr>`).join('');
}catch(e){document.getElementById('bar').textContent='연결 끊김'}setTimeout(tick,700)}tick();</script></body></html>"""


def order_for(run_id: str):
    sys.path.insert(0, str(REPO / "src"))
    from hilreview.utils.rng import make_rng

    rng = make_rng("hil-review", "train-positions", run_id)
    while True:
        for p in rng.permutation(8):
            yield int(p) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--online-steps", type=int, default=30000)
    a = ap.parse_args()
    rd = RUNS / a.run
    out = rd / "train_judgments.jsonl"
    lock = threading.Lock()
    eps: list[dict] = []
    if out.exists():  # resume
        for line in out.read_text().splitlines():
            eps.append(json.loads(line))
    positions = order_for(a.run)
    pos_list = [next(positions) for _ in range(5000)]
    t_start = time.time()

    def save():
        out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eps))

    def follow():
        seen = {(e["log"], e["step"]) for e in eps}
        while True:
            logs = sorted(glob.glob(str(rd / "actor_*" / "logs" / "*.log")))
            for lf in logs:
                try:
                    text = Path(lf).read_text(errors="ignore")
                except OSError:
                    continue
                for m in PAT.finditer(text):
                    key = (Path(lf).parent.parent.name, int(m.group(1)))
                    if key in seen:
                        continue
                    seen.add(key)
                    r = float(m.group(2))
                    with lock:
                        n = len(eps) + 1
                        eps.append({"n": n, "log": key[0], "step": key[1], "reward": r, "human": r > 0,
                                    "pos": pos_list[n - 1], "t": time.strftime("%H:%M:%S")})
                        save()
            time.sleep(0.5)

    threading.Thread(target=follow, daemon=True).start()

    def waiting() -> bool:
        try:
            return bool(json.loads((rd / "actor_wait.json").read_text()).get("waiting"))
        except (OSError, ValueError):
            return False

    def status():
        with lock:
            n = len(eps)
            per_log: dict[str, int] = {}
            for e in eps:  # actor를 다시 켜면 스텝이 0부터 다시 셈 → actor 폴더별 최대값을 더함 (D-51)
                per_log[e["log"]] = max(per_log.get(e["log"], 0), e["step"])
            step = sum(per_log.values())
            fake = sum(1 for e in eps if e["reward"] > 0 and not e["human"])
            clf = sum(1 for e in eps if e["reward"] > 0)
            phase = "시작 후 3초 안에 물체 쪽으로 올바르게 못 가면 RB로 끝까지(집기→넣기→놓기→들기) 해 주기. 위험하면 즉시 (D-49)"
            return {"bar": f"{a.run} | 스텝 약 {step:,} / {a.online_steps:,} ({step / a.online_steps:.0%}) | 에피소드 {n} | "
                           f"기록 화면 켠 뒤 {(time.time() - t_start) / 60:.0f}분",
                    "next_pos": pos_list[n], "after": " → ".join(str(p) for p in pos_list[n + 1:n + 4]),
                    "rule": f"개입 규칙 ({phase}). Y는 누르지 않음. 복구 불가면 A.",
                    "counts": f"분류기 성공 종료 {clf} (그중 가짜 성공 {fake}) | 시간초과/기타 {n - clf}",
                    "eps": eps[-40:], "waiting": waiting()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/status"):
                self._send(200, json.dumps(status(), ensure_ascii=False).encode(), "application/json")
            else:
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if self.path == "/go":
                if waiting():
                    (rd / "go").touch()
                self._send(200, b"ok", "text/plain")
                return
            with lock:
                if eps and self.path == "/mark/last/fake" and eps[-1]["reward"] > 0:
                    eps[-1]["human"] = False
                elif eps and self.path == "/mark/last/real" and eps[-1]["reward"] <= 0:
                    eps[-1]["human"] = True
                elif self.path.startswith("/toggle/"):
                    k = int(self.path.rsplit("/", 1)[-1])
                    for e in eps:
                        if e["n"] == k:
                            e["human"] = not e["human"]
                save()
            self._send(200, b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"온라인 학습 기록 화면: http://127.0.0.1:{a.port}  (기록: {out})  끝내기: Ctrl+C")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
