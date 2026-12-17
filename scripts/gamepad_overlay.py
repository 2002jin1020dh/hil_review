#!/usr/bin/env python
"""발표 영상용: 지금 게임패드에서 무엇을 누르는지 웹 화면에 실시간 표시 (http://127.0.0.1:8768).

로봇·actor와 관계없는 별도 프로세스. 게임패드를 읽기만 함(리눅스 joystick은 여러 프로그램이 동시에 읽을 수 있음).
버튼·축 번호는 LeRobot 8c920c42 GamepadController와 check_gamepad.py로 확인한 값:
  B=2(시작, actor_wait), A=1(실패로 끝내기), X=0, Y=3, RB=5(개입), LT=6(그리퍼 열기), RT=7(그리퍼 닫기, D-41)
  왼쪽 스틱 축0(좌우)·축1(앞뒤), 오른쪽 스틱 축3(높이)
실행: ~/miniforge3/envs/lerobot/bin/python scripts/gamepad_overlay.py   (끝내기 Ctrl+C)
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
import pygame  # noqa: E402

PORT = 8768
BUTTONS = {"X": 0, "A": 1, "B": 2, "Y": 3, "RB": 5, "LT": 6, "RT": 7}
STATE = {"connected": False, "name": "", "buttons": {}, "axes": [0.0] * 4}
LOCK = threading.Lock()


def reader() -> None:
    pygame.init()
    pygame.joystick.init()
    js = None
    while True:
        try:
            pygame.event.pump()
            if js is None or not js.get_init():
                pygame.joystick.quit()
                pygame.joystick.init()
                if pygame.joystick.get_count() > 0:
                    js = pygame.joystick.Joystick(0)
                    js.init()
                else:
                    js = None
            if js is None:
                with LOCK:
                    STATE["connected"] = False
                time.sleep(0.5)
                continue
            b = {k: bool(js.get_button(i)) if i < js.get_numbuttons() else False for k, i in BUTTONS.items()}
            ax = [round(js.get_axis(i), 3) if i < js.get_numaxes() else 0.0 for i in range(4)]
            with LOCK:
                STATE.update(connected=True, name=js.get_name(), buttons=b, axes=ax)
        except pygame.error:
            js = None
        time.sleep(0.02)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>게임패드 입력</title>
<style>
 body{margin:0;background:#1c2b33;color:#fff;font-family:'Malgun Gothic','Noto Sans CJK KR',sans-serif}
 .wrap{padding:14px 18px} h1{font-size:18px;margin:0 0 10px;color:#9fc9c4}
 .row{display:flex;gap:10px;margin-bottom:10px;flex-wrap:wrap}
 .key{min-width:96px;padding:10px 12px;border-radius:12px;background:#2e3f48;color:#8fa3ad;text-align:center;transition:.05s}
 .key b{display:block;font-size:22px} .key span{font-size:13px}
 .on{background:#e8a33d;color:#1c2b33} .on.rb{background:#c2410c;color:#fff} .on.g{background:#0f766e;color:#fff}
 .big{font-size:26px;font-weight:bold;padding:10px 14px;border-radius:12px;background:#2e3f48;text-align:center;margin-bottom:10px}
 .big.on{background:#c2410c;color:#fff}
 .sticks{display:flex;gap:18px} .stick{text-align:center;font-size:13px;color:#9fc9c4}
 .pad{width:120px;height:120px;border-radius:50%;background:#2e3f48;position:relative;margin:4px auto}
 .dot{width:26px;height:26px;border-radius:50%;background:#e8a33d;position:absolute;left:47px;top:47px}
 .bar{width:26px;height:120px;border-radius:13px;background:#2e3f48;position:relative;margin:4px auto}
 .bdot{width:26px;height:26px;border-radius:50%;background:#e8a33d;position:absolute;left:0;top:47px}
 .muted{color:#8fa3ad;font-size:12px}
</style><div class="wrap">
<h1 id="nm">게임패드 연결 대기…</h1>
<div id="iv" class="big">정책이 조종 중</div>
<div class="row">
 <div class="key" id="k-RB"><b>RB</b><span>개입 (누르는 동안)</span></div>
 <div class="key" id="k-RT"><b>RT</b><span>그리퍼 닫기</span></div>
 <div class="key" id="k-LT"><b>LT</b><span>그리퍼 열기</span></div>
</div>
<div class="row">
 <div class="key" id="k-B"><b>B</b><span>에피소드 시작</span></div>
 <div class="key" id="k-A"><b>A</b><span>실패로 끝내기</span></div>
</div>
<div class="sticks">
 <div class="stick">왼쪽 스틱<div class="pad"><div class="dot" id="ls"></div></div>앞뒤 · 좌우</div>
 <div class="stick">오른쪽 스틱<div class="bar"><div class="bdot" id="rs"></div></div>높이</div>
</div>
<p class="muted">스틱 이동은 RB를 누르고 있을 때만 로봇에 전달됩니다.</p>
</div>
<script>
async function tick(){
 try{const s=await (await fetch('/state')).json();
  document.getElementById('nm').textContent=s.connected?('게임패드: '+s.name):'게임패드 연결 대기…';
  for(const k of ['RB','RT','LT','B','A']){const e=document.getElementById('k-'+k);
   e.className='key'+(s.buttons[k]?(' on'+(k=='RB'?' rb':(k=='RT'||k=='LT'?' g':''))):'');}
  const iv=document.getElementById('iv'); const on=!!s.buttons.RB;
  iv.className='big'+(on?' on':''); iv.textContent=on?'사람 개입 중 (RB)':'정책이 조종 중';
  const a=s.axes; document.getElementById('ls').style.left=(47+a[0]*47)+'px';
  document.getElementById('ls').style.top=(47+a[1]*47)+'px';
  document.getElementById('rs').style.top=(47+a[3]*47)+'px';
 }catch(e){}
 setTimeout(tick,50);}
tick();
</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/state"):
            with LOCK:
                body = json.dumps(STATE).encode()
            ctype = "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    import signal

    def _stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    threading.Thread(target=reader, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"게임패드 표시: http://127.0.0.1:{PORT}  (끝내기 Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
