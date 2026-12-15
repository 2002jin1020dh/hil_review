#!/usr/bin/env python
"""실행 하나의 보상 분류기를 카메라 실시간 영상으로 시험 (로봇에 연결하지 않음: 팔은 토크 꺼진 상태로 손으로 움직임).

입력은 온라인 actor의 RewardClassifierProcessorStep과 같게 만듦 (LeRobot 8c920c42):
  OpenCV RGB uint8 HWC → float CHW /255 → crop_params_dict(정면만) → resize 128×128 → clamp(0,1) → Classifier.predict.
설정(카메라·자르기·분류기 경로)은 configs/main/online/<run>.json에서 읽음. 분류기 경로는 화면에 출력하지 않음(블라인드).

  ~/miniforge3/envs/lerobot/bin/python scripts/clf_probe.py --run run-21c2a0e2
웹 화면 http://127.0.0.1:8767 : 왼쪽 정면(분류기 입력 128×128 확대) · 오른쪽 손목, 위에 성공 확률 p
(0.5 넘으면 빨간색 = 실행 중이면 성공 종료). [저장] 버튼 또는 s 키 = 지금 장면 저장, 터미널 Ctrl+C = 끝.
p가 0.5를 넘는 순간도 자동 저장(1초에 1장까지).
저장: ~/research/report_media/clf_probe/<run>_<시각>/ (사진 + log.csv)
"""

import argparse
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F

REPO = Path(__file__).resolve().parents[1]
MEDIA = Path.home() / "research" / "report_media" / "clf_probe"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="기본: 설정의 success_threshold")
    a = ap.parse_args()

    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    cfg = json.loads((REPO / "configs" / "main" / "online" / f"{a.run}.json").read_text())
    env = cfg["env"]
    pp = env["processor"]
    crops = pp["image_preprocessing"].get("crop_params_dict") or {}
    size = pp["image_preprocessing"]["resize_size"]
    rc = pp["reward_classifier"]
    thr = a.threshold if a.threshold is not None else float(rc.get("success_threshold", 0.5))

    clf = Classifier.from_pretrained(rc["pretrained_path"])
    clf.to("cpu").eval()
    keys = [k for k in clf.config.input_features if k.startswith("observation.image")]
    print(f"{a.run} 분류기 불러옴 (입력 {keys}, 기준 p > {thr})")

    cams = {}
    for name, c in env["robot"]["cameras"].items():
        cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=c["index_or_path"], width=c["width"],
                                              height=c["height"], fps=c["fps"]))
        cam.connect()
        cams[f"observation.images.{name}"] = cam
    missing = [k for k in keys if k not in cams]
    if missing:
        sys.exit(f"카메라 없음: {missing}")

    out = MEDIA / f"{a.run}_{time.strftime('%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.csv", "w")
    log.write("t,p\n")
    last_auto, n_saved, p_max = 0.0, 0, 0.0
    shared = {"jpg": b"", "p": 0.0, "max": 0.0, "save": False, "n": 0}
    page = ("<html><body style='font-family:sans-serif;background:#222;color:#eee'>"
            "<div id=s style='font-size:28px;margin:8px'></div><img id=i style='width:96vw;max-width:1100px'><br>"
            "<button style='font-size:24px' onclick=\"fetch('/save',{method:'POST'})\">저장 (s)</button>"
            "<script>document.addEventListener('keydown',e=>{if(e.key==='s')fetch('/save',{method:'POST'})});"
            "setInterval(async()=>{document.getElementById('i').src='/frame.jpg?'+Date.now();"
            "const j=await (await fetch('/state')).json();const el=document.getElementById('s');"
            "el.textContent=`p = ${j.p.toFixed(3)}  ${j.p>j.thr?'성공 판정(>'+j.thr+')':'아님'}   최대 ${j.max.toFixed(3)}   저장 ${j.n}장`;"
            "el.style.color=j.p>j.thr?'#ff5050':'#50d070'},150)</script></body></html>").encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/frame.jpg"):
                self._send(shared["jpg"], "image/jpeg")
            elif self.path.startswith("/state"):
                self._send(json.dumps({"p": shared["p"], "max": shared["max"], "n": shared["n"], "thr": thr}).encode(),
                           "application/json")
            else:
                self._send(page, "text/html; charset=utf-8")

        def do_POST(self):
            shared["save"] = True
            self._send(b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", 8767), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"저장 폴더: {out}\n웹 화면: http://127.0.0.1:8767  ([저장] 또는 s, 끝은 터미널 Ctrl+C)")
    try:
        while True:
            imgs = {}
            for k, cam in cams.items():
                raw = np.asarray(cam.async_read())  # RGB HWC uint8
                t = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                if k in crops:
                    t = F.crop(t, *crops[k])
                t = F.resize(t, size).clamp(0.0, 1.0)
                imgs[k] = t
            with torch.inference_mode():
                p = float(clf.predict([imgs[k] for k in keys]).probabilities.reshape(-1)[0])
            p_max = max(p_max, p)
            now = time.time()
            log.write(f"{now:.2f},{p:.4f}\n")

            tiles = []
            for k in keys:
                im = (imgs[k][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                tiles.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (384, 384), interpolation=cv2.INTER_NEAREST))
            view = np.hstack(tiles)
            hit = p > thr
            color = (0, 0, 255) if hit else (0, 160, 0)
            cv2.rectangle(view, (0, 0), (view.shape[1], 44), (255, 255, 255), -1)
            cv2.putText(view, f"p={p:.3f}  {'SUCCESS(>' if hit else 'no (<='}{thr})  max={p_max:.3f}",
                        (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            shared["jpg"] = cv2.imencode(".jpg", view)[1].tobytes()
            shared["p"], shared["max"] = p, p_max
            manual = shared["save"]
            shared["save"] = False
            if manual or (hit and now - last_auto > 1.0):
                n_saved += 1
                shared["n"] = n_saved
                tag = "manual" if manual else "auto"
                cv2.imwrite(str(out / f"{n_saved:03d}_{tag}_p{p:.3f}.png"), view)
                if tag == "auto":
                    last_auto = now
                print(f"  저장 {n_saved}: p={p:.3f} ({tag})")
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        log.close()
        for cam in cams.values():
            try:
                cam.disconnect()
            except Exception:
                pass
        print(f"끝. 최대 p={p_max:.3f}, 저장 {n_saved}장 → {out}")


if __name__ == "__main__":
    main()
