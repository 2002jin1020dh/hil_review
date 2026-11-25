#!/usr/bin/env python
"""팔로워를 손으로 움직여 끝단(EE) 작업 범위와 시작 자세를 재기 (읽기 전용: 토크를 켜거나 모터에 쓰지 않음).

lerobot-find-joint-limits와 같은 계산(LeRobot RobotKinematics, URDF, gripper_frame_link, 관절은 캘리브레이션된 도 단위)을
하지만, 리더 팔로 팔로워를 움직이는 대신 토크가 꺼진 팔로워를 직접 손으로 움직입니다(연결 순간 팔이 튀는 위험 없음).

단계 (각 단계는 Enter로 넘어감):
  1. 연결 + 토크 꺼짐 확인 + 현재 끝단 위치 표시
  2. 시작(리셋) 자세: 팔을 원하는 시작 자세에 두고 Enter -> 관절 6개 기록
  3. 훑기: 정해진 시간 동안 그리퍼 끝을 실제로 작업할 공간(물체 자리, 용기 위, 들어 올릴 높이) 전체로 천천히 움직임
     -> 끝단 x/y/z 최소·최대 기록. 테이블에 닿는 가장 낮은 높이까지 내려 주세요(그 아래로는 못 가게 됨).
  4. 결과 저장 (JSON): end_effector_bounds, fixed_reset_joint_positions

  ~/miniforge3/envs/lerobot/bin/python scripts/measure_workspace.py --out configs/workspace/provisional.json

게임패드 조종을 시작하기 전 확인 (읽기 전용): 지금 끝단이 범위 안에 있는지.
범위 밖에서 시작하면 LeRobot의 범위 제한 단계가 목표를 경계로 잘라서 팔이 곧바로 경계 쪽으로 움직입니다.
  ~/miniforge3/envs/lerobot/bin/python scripts/measure_workspace.py --check configs/workspace/provisional.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from lerobot.model import RobotKinematics
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

PORT = "/dev/so101_follower"
CALIB = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/hil_follower.json"
URDF = Path.home() / "SO-ARM100/Simulation/SO101/so101_new_calib.urdf"
FRAME = "gripper_frame_link"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_HANGUL = {"ㅂ": "q", "ㄱ": "r"}


def ask(prompt: str, allowed: str = "rq") -> str:
    while True:
        c = input(prompt).strip().lower()
        c = _HANGUL.get(c, c)
        if c == "" or c in allowed:
            return c
        print(f"  알 수 없는 입력 '{c}'. Enter 또는 {'/'.join(allowed)}")


def make_bus() -> FeetechMotorsBus:
    # identical to lerobot/robots/so_follower (use_degrees=True): body in degrees, gripper 0..100
    cal = {k: MotorCalibration(**v) for k, v in json.loads(CALIB.read_text()).items()}
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
              for i, n in enumerate(NAMES)}
    return FeetechMotorsBus(port=PORT, motors=motors, calibration=cal)


def joints(bus: FeetechMotorsBus) -> np.ndarray:
    pos = bus.sync_read("Present_Position")  # normalized with the calibration (degrees / 0..100), read only
    return np.array([pos[n] for n in NAMES], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", default=None, help="저장한 범위 파일: 지금 끝단이 그 안에 있는지만 확인하고 끝냄")
    ap.add_argument("--sweep-seconds", type=float, default=60.0)
    a = ap.parse_args()
    kin = RobotKinematics(str(URDF), FRAME, joint_names=NAMES)
    ee = lambda q: kin.forward_kinematics(q)[:3, 3]  # noqa: E731
    bus = make_bus()
    if a.check:
        ws = json.loads(Path(a.check).read_text())["end_effector_bounds"]
        lo_b, hi_b = np.array(ws["min"]), np.array(ws["max"])
        bus.connect(handshake=True)
        try:
            p = ee(joints(bus))
        finally:
            bus.disconnect(disable_torque=False)
        ok = True
        for i, ax in enumerate("xyz"):
            inside = lo_b[i] <= p[i] <= hi_b[i]
            ok &= inside
            print(f"  {ax} = {p[i]:+.3f}  범위 [{lo_b[i]:+.3f}, {hi_b[i]:+.3f}]  {'OK' if inside else '밖!'}")
        print("시작해도 됩니다: 끝단이 범위 안에 있습니다." if ok else
              "시작하지 마세요: 끝단이 범위 밖입니다. 토크가 꺼진 상태에서 팔을 시작 자세로 옮긴 뒤 다시 확인하세요.")
        return 0 if ok else 1
    if not a.out:
        raise SystemExit("--out (측정) 또는 --check (확인) 중 하나가 필요합니다")
    print("팔로워 작업 범위 측정 (읽기 전용: 토크를 켜거나 끄지 않음)\n")
    try:
        if ask("[1/4] 연결합니다. 팔로워 전원(12V)을 확인하고 Enter (q = 종료) > ", "q") == "q":
            return 1
        bus.connect(handshake=True)
        torque = {n: bus.read("Torque_Enable", n, normalize=False) for n in NAMES}
        if any(torque.values()):
            print(f"  중지: 토크가 켜진 모터가 있습니다 {torque}. 손으로 움직이면 안 됩니다. "
                  "LeRobot 프로그램을 모두 끄고(종료 시 토크가 꺼짐) 다시 실행하세요.")
            return 1
        q = joints(bus)
        print(f"  PASS: 연결, 토크 모두 꺼짐. 현재 관절(도) {np.round(q, 1).tolist()}")
        print(f"  현재 끝단 위치 (m, 로봇 기준) x={ee(q)[0]:+.3f} y={ee(q)[1]:+.3f} z={ee(q)[2]:+.3f}")

        while True:
            c = ask("\n[2/4] 팔을 실험 시작 자세(물체 위쪽, 테이블에서 떨어진 곳)에 두고 Enter (q = 종료) > ", "q")
            if c == "q":
                return 1
            reset_q = joints(bus)
            p = ee(reset_q)
            print(f"  시작 자세 관절(도) {np.round(reset_q, 1).tolist()}")
            print(f"  시작 자세 끝단 x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f}")
            if ask("  Enter = 이 자세로 확정, r = 다시 > ", "r") != "r":
                break

        while True:
            ask(f"\n[3/4] {a.sweep_seconds:.0f}초 동안 그리퍼 끝을 작업할 공간 전체로 천천히 움직이세요 "
                "(물체 자리, 용기 위, 들어 올릴 높이, 테이블 바로 위까지). 시작하려면 Enter > ", "")
            lo = hi = ee(joints(bus))
            pts = 0
            end = time.monotonic() + a.sweep_seconds
            while time.monotonic() < end:
                p = ee(joints(bus))
                lo, hi = np.minimum(lo, p), np.maximum(hi, p)
                pts += 1
                print(f"\r  x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f} | 범위 x[{lo[0]:+.3f},{hi[0]:+.3f}] "
                      f"y[{lo[1]:+.3f},{hi[1]:+.3f}] z[{lo[2]:+.3f},{hi[2]:+.3f}] (남은 {end - time.monotonic():4.1f}s)",
                      end="", flush=True)
                time.sleep(0.05)
            print()
            size = hi - lo
            print(f"  범위 크기 x {size[0] * 100:.1f}cm, y {size[1] * 100:.1f}cm, z {size[2] * 100:.1f}cm ({pts}개 측정)")
            inside = bool(np.all(ee(reset_q) >= lo) and np.all(ee(reset_q) <= hi))
            print(f"  시작 자세가 범위 안에 있음: {'예' if inside else '아니오 (다시 훑을 때 시작 자세 근처도 지나가세요)'}")
            if ask("  Enter = 이 범위로 확정, r = 다시 훑기 > ", "r") != "r" and inside:
                break
            if not inside:
                print("  시작 자세가 범위 밖이라 확정할 수 없습니다. 다시 훑어 주세요.")

        out = {"created": datetime.now().isoformat(timespec="seconds"), "provisional": True,
               "urdf": str(URDF), "target_frame_name": FRAME, "calibration_id": "hil_follower",
               "end_effector_bounds": {"min": [round(float(v), 4) for v in lo], "max": [round(float(v), 4) for v in hi]},
               "fixed_reset_joint_positions": [round(float(v), 2) for v in reset_q]}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"\n[4/4] 저장: {a.out}")
        print(json.dumps(out["end_effector_bounds"]))
        return 0
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    sys.exit(main())
