#!/usr/bin/env python
"""발표 영상용: VLM 라벨링 결과를 키프레임마다 '입력 이미지 2장 + 질문 + VLM 답 + 라벨'로 보여 주는 영상.

입력: demo_vlm/keyframes.jsonl, demo_vlm/vlm_suggestions.jsonl (hilreview vlm-label 결과)
출력: report_media/vlm_demo/vlm_labeling_walkthrough.mp4 + 예시 장면 png
"""

import json
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = Path("/home/jin/research/data/demo_vlm")
OUT = Path("/home/jin/research/report_media/vlm_demo")
F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
f22, f26, f34 = (ImageFont.truetype(F, s, index=1) for s in (22, 26, 34))
fm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
W, H, BG = 1280, 800, (28, 43, 51)
PROMPT = ("Task: put the brown cube into the white box\n"
          "The images show the same moment from 2 camera view(s): front, wrist.\n"
          "Success means: the target object is entirely inside the container, the gripper is open "
          "and no longer holding it, and the object is at rest. An object on the rim, held above the "
          "container, or still gripped is NOT success.\n"
          "Question: at this exact moment, is the task successfully completed? "
          "Answer with exactly one word: yes, no, or unsure.")
PLINES = [w for para in PROMPT.split("\n") for w in textwrap.wrap(para, 46)]
FOCUS = {"ep0003": 24, "ep0084": 20}


def render(v, i, ve, kf):
    fr = kf[v["sample_id"]]["frame_refs"]
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for x, key, cap in ((30, "observation.images.front", "입력 이미지 ① 정면 카메라"),
                        (420, "observation.images.wrist", "입력 이미지 ② 손목 카메라")):
        im.paste(Image.open(fr[key]).convert("RGB").resize((370, 370), Image.NEAREST), (x, 85))
        d.text((x, 462), cap, font=f22, fill=(159, 201, 196))
    n = len(ve)
    d.text((30, 18), f"VLM 라벨링: {v['episode_id']}  키프레임 #{i} / {n - 1}  "
                     f"(t = {kf[v['sample_id']]['timestamp_s']:.1f}초)", font=f34, fill=(255, 255, 255))
    d.text((830, 85), "질문 (이미지 2장과 함께 VLM에 보냄)", font=f22, fill=(159, 201, 196))
    for j, t in enumerate(PLINES):
        d.text((830, 118 + j * 17), t, font=fm, fill=(220, 230, 228))
    y = 118 + len(PLINES) * 17 + 14
    p, ok = v["p_success"], v["label"] == "success"
    d.text((830, y), "VLM 답", font=f22, fill=(159, 201, 196))
    d.text((830, y + 30), f"\"{v['raw_response']}\"   P(yes) = {p:.3f}", font=f26, fill=(255, 255, 255))
    by = y + 78
    d.rectangle([830, by, 1250, by + 28], fill=(46, 63, 72))
    d.rectangle([830, by, 830 + int(420 * min(p, 1.0)), by + 28], fill=(232, 163, 61))
    xt = 830 + int(420 * 0.1)
    d.line([xt, by - 6, xt, by + 34], fill=(255, 255, 255), width=3)
    d.text((xt - 30, by + 34), "기준 0.1", font=f22, fill=(255, 255, 255))
    d.rounded_rectangle([830, by + 80, 1250, by + 140], radius=12, fill=(15, 118, 110) if ok else (110, 120, 130))
    d.text((850, by + 88), "라벨: 성공 (S)" if ok else "라벨: 실패 (F)", font=f34, fill=(255, 255, 255))
    d.text((30, 655), "에피소드 전체 라벨 (▼ 지금 위치)  S = 청록 · F = 회색", font=f22, fill=(159, 201, 196))
    sw = min(30, 1220 // n)
    for j, vv in enumerate(ve):
        d.rectangle([30 + j * sw, 720, 30 + j * sw + sw - 3, 755],
                    fill=(15, 118, 110) if vv["label"] == "success" else (70, 85, 95))
    d.text((30 + i * sw + sw // 2 - 9, 690), "▼", font=f22, fill=(232, 163, 61))
    d.text((30, 515), "P(yes) = 답의 첫 토큰 확률(logprob)로 계산", font=f22, fill=(200, 210, 208))
    d.text((30, 548), "0.1 이상이면 성공 (예비 실험 P2에서 정함)", font=f22, fill=(200, 210, 208))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kf = {json.loads(l)["sample_id"]: json.loads(l) for l in open(D / "keyframes.jsonl")}
    V = sorted((json.loads(l) for l in open(D / "vlm_suggestions.jsonl")), key=lambda v: v["sample_id"])
    out = cv2.VideoWriter(str(OUT / "vlm_labeling_walkthrough.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for ep in ("ep0003", "ep0084"):
        ve = [v for v in V if v["episode_id"] == ep]
        for i, v in enumerate(ve):
            f = render(v, i, ve, kf)
            for _ in range(12 if abs(i - FOCUS[ep]) <= 2 else 5):
                out.write(f)
            if i in (10, FOCUS[ep]):
                cv2.imwrite(str(OUT / f"vlm_request_{ep}_k{i:02d}.png"), f)
    out.release()
    print(OUT)


if __name__ == "__main__":
    main()
