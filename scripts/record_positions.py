#!/usr/bin/env python
"""평가용 물체 시작 위치(번호 자리)의 좌표를 기록하고, 팔이 그 자리까지 IK로 부드럽게 가는지 계산으로 확인
(읽기 전용: 토크를 켜거나 모터에 쓰지 않음. 로봇은 움직이지 않음).

방법: 토크가 꺼진 팔로워의 그리퍼 끝(집게 사이)을 손으로 각 자리 한가운데에, 집을 때처럼 테이블 바로 위까지 내려
대고 Enter. 끝단 x/y/z(LeRobot RobotKinematics, URDF, gripper_frame_link)를 기록합니다.

자리마다 확인하는 것:
  1. IK 안전 범위 안인지 (--bounds 파일의 end_effector_bounds, 기본 configs/workspace/practice_ik_safe.json)
  2. 시작 자세에서 그 자리 위(집는 높이 = 대 본 높이 + --grasp-lift)까지 게임패드처럼 9mm씩 축 순서 4가지로 갈 때
     스텝당 최대 관절 변화로 세 단계 판정 (scripts/ik_safe_bounds.py와 같은 계산):
       OK   <= --max-joint-step (12도): 정상 이동 (보통 약 9도)
       주의 <= --flip-joint-step (20도): 팔 끝자락·받침 가까이에서 가파름. 뒤집힘은 아님 (조종 시 관절 제한에 조금 잘림)
       튐   그 이상 또는 위치 오차 > --max-err: IK 해가 뒤집히거나 목표에 못 감 -> 자리를 옮겨야 함

  ~/miniforge3/envs/lerobot/bin/python scripts/record_positions.py --n 10 --out configs/workspace/eval_positions.json
키: Enter = 지금 자리 기록, r = 직전 기록 지우고 다시, q = 저장하고 끝

0단계(시작 자세, 기본으로 매번 함; 사용자 요청 2026-12-14): 먼저 팔을 실험 시작 자세
(물체 자리들 위 약 10cm, 그리퍼 열림)에 두고 Enter로 관절을 기록합니다. 이후 IK 경로 확인은 이 자세에서 출발합니다.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ik_safe_bounds import path_ok  # noqa: E402
from measure_workspace import FRAME, NAMES, URDF, ask, joints, make_bus  # noqa: E402

from lerobot.model import RobotKinematics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def grade(dq: float, err_m: float, ok_step: float, flip_step: float, max_err_m: float) -> str:
    """OK: normal move (about 9 deg per 9 mm step). 주의: steeper but continuous (near the reach limit, the 10 deg/step
    joint clamp only slows it a little). 튐: the IK solution flips (tens of degrees) or misses the target."""
    if err_m > max_err_m or dq > flip_step:
        return "튐"
    return "OK" if dq <= ok_step else "주의"


def check(k, q0, p, lo, hi, lift):
    tgt = p.copy()
    tgt[2] += lift
    inside = bool(np.all(tgt >= lo) and np.all(tgt <= hi))
    # path check in a box that contains both the start and the target (so it tests the IK, not the box clipping)
    start = k.forward_kinematics(q0)[:3, 3]
    blo, bhi = np.minimum(np.minimum(lo, tgt), start) - 1e-3, np.maximum(np.maximum(hi, tgt), start) + 1e-3
    _, dq, err = path_ok(k, q0, tgt, blo, bhi, 0.009, 1e9, 1e9)  # no early stop: worst step over all 4 paths
    return tgt, inside, dq, err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="기록할 자리 수")
    ap.add_argument("--out", default=str(ROOT / "configs/workspace/eval_positions.json"))
    ap.add_argument("--bounds", default=str(ROOT / "configs/workspace/practice_ik_safe.json"))
    ap.add_argument("--grasp-lift", type=float, default=0.02, help="대 본 높이 위 집는 높이 (m)")
    ap.add_argument("--max-joint-step", type=float, default=12.0, help="이하면 OK (도)")
    ap.add_argument("--flip-joint-step", type=float, default=20.0, help="넘으면 튐 (도); 사이는 주의")
    ap.add_argument("--max-err", type=float, default=5.0, help="mm")
    ap.add_argument("--keep-start", action="store_true", help="0단계를 건너뛰고 --bounds 파일의 시작 자세를 사용")
    ap.add_argument("--new-start", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    a = ap.parse_args()
    ws = json.loads(Path(a.bounds).read_text())
    lo, hi = np.array(ws["end_effector_bounds"]["min"]), np.array(ws["end_effector_bounds"]["max"])
    q0 = (np.array(ws["fixed_reset_joint_positions"], float)
          if (a.keep_start and ws.get("fixed_reset_joint_positions")) else None)
    k = RobotKinematics(str(URDF), FRAME, joint_names=NAMES)
    print(f"평가 위치 좌표 기록 (읽기 전용) | 비교 범위: {a.bounds}")
    print(f"  IK 안전 범위 x[{lo[0]:+.3f},{hi[0]:+.3f}] y[{lo[1]:+.3f},{hi[1]:+.3f}] z[{lo[2]:+.3f},{hi[2]:+.3f}]\n")
    if ask("연결합니다. 팔로워 전원(12V) 확인 후 Enter (q = 종료) > ", "q") == "q":
        return 1
    bus = make_bus()
    bus.connect(handshake=True)
    recs: list[dict] = []
    try:
        torque = {n: bus.read("Torque_Enable", n, normalize=False) for n in NAMES}
        if any(torque.values()):
            print(f"중지: 토크가 켜진 모터가 있습니다 {torque}. LeRobot 프로그램을 모두 끄고 다시 실행하세요.")
            return 1
        if q0 is None:
            while True:
                c = ask("\n[0] 팔을 실험 시작 자세(물체 자리들 위 약 10cm, 그리퍼 열림)에 손으로 들고 Enter (q = 종료) > ", "q")
                if c == "q":
                    return 1
                q0 = joints(bus)
                s0 = k.forward_kinematics(q0)[:3, 3]
                inside0 = bool(np.all(s0 >= lo) and np.all(s0 <= hi))
                print(f"  시작 자세 관절(도) {np.round(q0, 1).tolist()}")
                print(f"  시작 자세 끝단 x={s0[0]:+.3f} y={s0[1]:+.3f} z={s0[2]:+.3f} | 범위 안: {'예' if inside0 else '아니오'}")
                if s0[0] < 0.20:
                    print("  참고: 받침에 가깝습니다 (x < 0.20). 여기서 곧장 내려가면 관절이 가팔라져 '주의'가 많이 나옵니다.")
                if ask("  Enter = 이 자세로 확정, r = 다시 > ", "r") != "r":
                    break
        while len(recs) < a.n:
            i = len(recs) + 1
            c = ask(f"\n[{i}/{a.n}] 그리퍼 끝을 {i}번 자리 한가운데, 테이블 바로 위에 대고 Enter "
                    f"(r = 직전 기록 다시, q = 저장하고 끝) > ", "rq")
            if c == "q":
                break
            if c == "r":
                if recs:
                    print(f"  {recs.pop()['n']}번 기록을 지웠습니다.")
                continue
            q = joints(bus)
            p = k.forward_kinematics(q)[:3, 3]
            tgt, inside, dq, err = check(k, q0, p, lo, hi, a.grasp_lift)
            verdict = grade(dq, err, a.max_joint_step, a.flip_joint_step, a.max_err / 1000)
            ok = verdict == "OK"
            print(f"  끝단 x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f} | 집는 높이 z={tgt[2]:+.3f} | "
                  f"최대 관절 변화 {dq:.1f}도, 오차 {err * 1000:.1f}mm -> {verdict}"
                  f"{'' if inside else '  (측정 범위 밖)'}")
            recs.append({"n": i, "ee": [round(float(v), 4) for v in p], "joints_deg": [round(float(v), 2) for v in q],
                         "grasp_target": [round(float(v), 4) for v in tgt], "inside_bounds": inside, "ik_path_ok": ok,
                         "max_joint_step_deg": round(dq, 2), "max_err_mm": round(err * 1000, 2), "verdict": verdict})
    finally:
        bus.disconnect(disable_torque=False)
    if not recs:
        print("기록 없음")
        return 1
    out = {"created": datetime.now().isoformat(timespec="seconds"), "bounds_file": a.bounds,
           "grasp_lift_m": a.grasp_lift, "start_joints_deg": [round(float(v), 2) for v in q0],
           "start_ee": [round(float(v), 4) for v in k.forward_kinematics(q0)[:3, 3]], "positions": recs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    pts = np.array([r["ee"] for r in recs])
    print(f"\n저장: {a.out}")
    cnt = {v: sum(r["verdict"] == v for r in recs) for v in ("OK", "주의", "튐")}
    print(f"자리 {len(recs)}곳: OK {cnt['OK']} / 주의 {cnt['주의']} / 튐 {cnt['튐']} | "
          f"자리들이 차지하는 범위: 앞뒤 {np.ptp(pts[:, 0]) * 100:.1f}cm, 좌우 {np.ptp(pts[:, 1]) * 100:.1f}cm")
    for r in recs:
        if r["verdict"] != "OK" or not r["inside_bounds"]:
            print(f"  {r['n']}번: {r['verdict']}{'' if r['inside_bounds'] else ' (측정 범위 밖)'}")
    print(f"기준: OK = 스텝당 관절 {a.max_joint_step:g}도 이하, 주의 = {a.flip_joint_step:g}도 이하(뒤집힘 아님), "
          f"튐 = 그 이상 또는 위치 오차 {a.max_err:g}mm 초과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
