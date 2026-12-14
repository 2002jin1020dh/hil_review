#!/usr/bin/env python
"""게임패드 조작 연습: MuJoCo 시뮬레이션(gym_hil PandaPickCube)에서 실제 로봇과 같은 버튼·스틱 배치로 연습.

로봇은 쓰지 않습니다. 실제 SO-101 실험(LeRobot 8c920c42 GamepadController)과 같게 맞춘 배치
(configs/gamepad/gym_hil_f310_dmode.json):
  RB 누르는 동안 = 개입(내가 조종)   왼쪽 스틱 = 앞뒤·좌우   오른쪽 스틱 위아래 = 높이
  RT = 그리퍼 닫기   LT = 그리퍼 열기 (이 로봇 기준, D-41)   Y = 성공으로 끝내기   A = 실패로 끝내기   X = 다시 하기
시뮬레이션 로봇(Panda)은 SO-101과 생김새·작업 공간이 다릅니다. 손에 익힐 것은 "버튼과 스틱의 역할"입니다.
목표 연습: 큐브를 집어 들어 올리기 -> 잠깐(약 2초) 유지 -> Y.  10Hz로 돌아갑니다(실험과 같음).

  ~/miniforge3/envs/lerobot/bin/python scripts/gamepad_practice_sim.py [--episodes 10] [--seconds 30]
종료: 창을 닫거나 터미널에서 Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym  # noqa: E402
import gym_hil  # noqa: E402,F401  registers the envs
import numpy as np  # noqa: E402

CFG = Path(__file__).resolve().parents[1] / "configs" / "gamepad" / "gym_hil_f310_dmode.json"
FPS = 10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=30.0, help="에피소드 최대 길이 (실험 기본 20초)")
    ap.add_argument("--no-viewer", action="store_true", help="창 없이 (프로그램 점검용)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    kwargs = dict(controller_config_path=str(CFG), max_episode_steps=int(a.seconds * FPS))
    if a.no_viewer:
        kwargs["use_viewer"] = False
    env = gym.make("gym_hil/PandaPickCubeGamepad-v0", **kwargs)
    neutral = np.zeros(env.action_space.shape, dtype=np.float32)
    if neutral.shape[0] == 4:
        neutral[3] = 1.0  # gripper "stay" (same neutral action as LeRobot record mode)
    print("\n연습 시작. RB를 누른 채 스틱으로 움직이고, 큐브를 들어 올린 뒤 약 2초 유지하고 Y.\n")
    results = []
    try:
        for ep in range(a.episodes):
            env.reset()
            steps = inter = 0
            t_ep = time.perf_counter()
            while True:
                t0 = time.perf_counter()
                _, reward, terminated, truncated, info = env.step(neutral)
                steps += 1
                inter += int(bool(info.get("is_intervention", False)))
                if terminated or truncated:
                    break
                time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - t0)))
            if info.get("rerecord_episode"):
                how = "X: 다시 하기"
            elif truncated and not terminated:
                how = "시간 초과"
            elif info.get("next.success") or reward > 0:
                how = "성공 (Y 또는 시뮬레이션 판정)"
            else:
                how = "실패 (A)"
            results.append(how)
            print(f"[{ep + 1}/{a.episodes}] {how} | {time.perf_counter() - t_ep:.1f}초, 개입 {inter}/{steps} 스텝 "
                  f"({inter / max(steps, 1):.0%})")
    except KeyboardInterrupt:
        print("\n중지")
    finally:
        env.close()
    if results:
        print(f"\n요약: {len(results)}회 중 성공 {sum(r.startswith('성공') for r in results)}회")
    return 0


if __name__ == "__main__":
    sys.exit(main())
