#!/usr/bin/env python
"""정면 카메라로 용기 위치를 기준 장면에 맞추기 (로봇은 쓰지 않음). 세션 시작 전마다 사용.

실시간 정면 화면 위에 기준 장면(configs/scene/reference_front.jpg)의 윤곽선을 초록색으로 겹쳐 보여 주고,
용기(밝고 채도 낮은 가장 큰 덩어리)의 위치 차이를 픽셀과 대략의 cm로 표시합니다. 차이가 허용값 안이면 "OK".

  ~/miniforge3/envs/lerobot/bin/python scripts/scene_check.py
키: q/Esc = 종료,  Space = 지금 화면 저장(~/research/captures)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "configs" / "scene" / "reference_front.jpg"
PX_PER_CM = 14.5  # front camera at the table plane: the 4.5 cm object is about 65 px wide (2026-12-14)


def container_box(img: np.ndarray):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 80)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    return st[i][:4].astype(int)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--tol-cm", type=float, default=0.7, help="허용 위치 차이 (cm)")
    a = ap.parse_args()
    ref = cv2.imread(a.ref)
    if ref is None:
        raise SystemExit(f"기준 장면 없음: {a.ref}")
    rbox = container_box(ref)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    cap = cv2.VideoCapture("/dev/cam_front", cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    pygame.init()
    screen = pygame.display.set_mode((640, 480 + 40))
    pygame.display.set_caption("용기 위치 맞추기 (초록 = 기준, 빨강 = 지금) q = 종료")
    font = pygame.font.SysFont("notosanscjkkr,notosanscjk,nanumgothic,sans", 20)
    out = Path.home() / "research" / "captures"
    frame = None
    try:
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE)):
                    return 0
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE and frame is not None:
                    out.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / f"{time.strftime('%Y%m%d_%H%M%S')}_scene_front.jpg"), frame)
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            view = frame.copy()
            view[edges > 0] = (0, 255, 0)
            x0, y0, w0, h0 = rbox
            cv2.rectangle(view, (x0, y0), (x0 + w0, y0 + h0), (0, 255, 0), 2)
            box = container_box(frame)
            msg, col = "용기를 찾지 못함", (255, 80, 80)
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 0, 255), 2)
                dx, dy = (x + w / 2) - (x0 + w0 / 2), (y + h / 2) - (y0 + h0 / 2)
                dcm = np.hypot(dx, dy) / PX_PER_CM
                ok_pos = dcm <= a.tol_cm and abs(w - w0) <= 8 and abs(h - h0) <= 8
                lr = "오른쪽" if dx > 0 else "왼쪽"
                ud = "아래(로봇에서 멀리)" if dy > 0 else "위(로봇 쪽)"
                msg = (f"{'OK' if ok_pos else '맞추는 중'}  차이 {dcm:.1f}cm: 화면 {lr} {abs(dx) / PX_PER_CM:.1f}cm, "
                       f"{ud} {abs(dy) / PX_PER_CM:.1f}cm | 크기 차이 {w - w0:+d},{h - h0:+d}px(기울어짐)")
                col = (80, 220, 80) if ok_pos else (255, 200, 80)
            surf = pygame.image.frombuffer(cv2.cvtColor(view, cv2.COLOR_BGR2RGB).tobytes(), (640, 480), "RGB")
            screen.fill((20, 20, 20))
            screen.blit(surf, (0, 0))
            screen.blit(font.render(msg, True, col), (8, 488))
            pygame.display.flip()
    finally:
        cap.release()
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
