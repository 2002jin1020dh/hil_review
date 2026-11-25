#!/usr/bin/env python
"""측정한 끝단 범위를 IK가 부드럽게 동작하는 영역으로 좁히기 (로봇 없이 계산만, LeRobot RobotKinematics).

왜: 손으로 잰 범위는 축마다 닿았던 최대치를 모은 직육면체라, 모서리(멀리+낮게+옆)는 지금 그리퍼 방향으로 닿지 않는
곳이 있습니다. 그 근처에서 LeRobot 게임패드 경로(EEReferenceAndDelta -> EEBoundsAndSafety -> InverseKinematicsRLStep,
이전 IK 해를 출발점으로 사용)의 IK 해가 뒤집혀 관절이 한 스텝에 수십 도 튀고, "EE jump > 0.05m" 안전검사로 멈춥니다.

방법: 시작 자세에서 범위 안의 격자점까지 게임패드처럼 9mm씩(축 순서 여러 가지) 이동시키며
  스텝당 최대 관절 변화 <= --max-joint-step (도), IK 위치 오차 <= --max-err (mm)
를 만족하지 않는 점이 있으면, 그 점 쪽 면을 1cm 줄이고 다시 검사합니다.

  ~/miniforge3/envs/lerobot/bin/python scripts/ik_safe_bounds.py --workspace configs/workspace/practice.json \
      --out configs/workspace/practice_ik_safe.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from lerobot.model import RobotKinematics

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ORDERS = [(0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)]  # axis orders for the straight-line moves


def path_ok(k, q0, target, lo, hi, step, max_dq, max_err) -> tuple[bool, float, float]:
    worst_dq = worst_err = 0.0
    for order in ORDERS:
        q = q0.copy()
        for ax in order:
            while True:
                ref = k.forward_kinematics(q)
                cur = ref[:3, 3]
                d = target[ax] - cur[ax]
                if abs(d) < 1e-4:
                    break
                des = ref.copy()
                move = np.zeros(3)
                move[ax] = np.sign(d) * min(step, abs(d))
                des[:3, 3] = np.clip(cur + move, lo, hi)
                qn = k.inverse_kinematics(q, des)
                dq = float(np.abs(qn[:5] - q[:5]).max())
                err = float(np.linalg.norm(k.forward_kinematics(qn)[:3, 3] - des[:3, 3]))
                worst_dq, worst_err = max(worst_dq, dq), max(worst_err, err)
                if dq > max_dq or err > max_err:
                    return False, worst_dq, worst_err
                q = qn
                if abs(d) <= step:
                    break
    return True, worst_dq, worst_err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-joint-step", type=float, default=12.0, help="스텝당 허용 관절 변화 (도); 정상 이동은 약 8도 이하, 해가 뒤집히면 수십 도")
    ap.add_argument("--max-err", type=float, default=5.0, help="허용 IK 위치 오차 (mm)")
    ap.add_argument("--step", type=float, default=0.009, help="게임패드 한 스텝 (m), 설정의 end_effector_step_sizes")
    ap.add_argument("--grid", type=int, default=4, help="축당 격자점 수")
    a = ap.parse_args()
    w = json.loads(Path(a.workspace).read_text())
    k = RobotKinematics(w["urdf"], w["target_frame_name"], joint_names=NAMES)
    lo = np.array(w["end_effector_bounds"]["min"], float)
    hi = np.array(w["end_effector_bounds"]["max"], float)
    q0 = np.array(w["fixed_reset_joint_positions"], float)
    start = k.forward_kinematics(q0)[:3, 3]
    if not (np.all(start >= lo) and np.all(start <= hi)):
        raise SystemExit("시작 자세가 범위 밖입니다")
    max_err = a.max_err / 1000
    for it in range(80):
        bad = []
        worst = (0.0, 0.0)
        for idx in itertools.product(*[np.linspace(lo[i], hi[i], a.grid) for i in range(3)]):
            tgt = np.array(idx)
            ok, dq, err = path_ok(k, q0, tgt, lo, hi, a.step, a.max_joint_step, max_err)
            worst = (max(worst[0], dq), max(worst[1], err))
            if not ok:
                bad.append(tgt)
        size = (hi - lo) * 100
        print(f"[{it}] 범위 x[{lo[0]:+.3f},{hi[0]:+.3f}] y[{lo[1]:+.3f},{hi[1]:+.3f}] z[{lo[2]:+.3f},{hi[2]:+.3f}] "
              f"({size[0]:.0f}x{size[1]:.0f}x{size[2]:.0f}cm) 실패 격자점 {len(bad)}/{a.grid ** 3}", flush=True)
        if not bad:
            break
        # shrink (by 1 cm) the face whose outermost grid layer holds the most failing points; faces already within
        # 1 cm of the start pose are not shrunk further
        b = np.array(bad)
        layer = (hi - lo) / max(a.grid - 1, 1) / 2
        cand = []
        for i in range(3):
            if hi[i] - 0.01 > start[i] + 0.01:
                cand.append((int(np.sum(b[:, i] >= hi[i] - layer[i])), "hi", i))
            if lo[i] + 0.01 < start[i] - 0.01:
                cand.append((int(np.sum(b[:, i] <= lo[i] + layer[i])), "lo", i))
        if not cand:
            raise SystemExit("모든 면이 시작 자세에 붙었는데도 실패점이 있습니다 (시작 자세 자체를 바꿔야 함)")
        _, side, ax = max(cand)
        if side == "hi":
            hi[ax] -= 0.01
        else:
            lo[ax] += 0.01
    else:
        raise SystemExit("80번 줄여도 안전 영역을 찾지 못했습니다")
    out = dict(w)
    out["end_effector_bounds"] = {"min": [round(float(v), 4) for v in lo], "max": [round(float(v), 4) for v in hi]}
    out["ik_safe"] = {"source": a.workspace, "max_joint_step_deg": a.max_joint_step, "max_err_mm": a.max_err,
                      "step_m": a.step, "grid": a.grid}
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"저장: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
