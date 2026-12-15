#!/usr/bin/env python
"""LeRobot HIL-SERL actor + "사람 시작 신호까지 대기" (LeRobot 코드는 고치지 않음, D-48).

LeRobot 8c920c42의 온라인 actor는 에피소드가 끝나면 팔을 시작 자세로 옮긴 뒤 **항상 5초**만 기다리고(설정의
reset_time_s를 전달하지 않음) 다음 에피소드를 시작함. 물체를 다시 놓기에 짧아서, 이 프로세스 안에서만
`gym_manipulator.reset_follower_position`을 감싸 **팔이 시작 자세에 도착한 직후 사람 신호를 기다리게** 함.
대기는 첫 관측(카메라 사진)을 찍기 전이므로 에피소드의 첫 장면에 새로 놓은 물체가 찍힘. 대기 중에는 환경
스텝이 진행되지 않아 학습 스텝 예산(30,000)에 포함되지 않음.

시작 신호: 기록 화면(train_monitor, http://127.0.0.1:8766)의 [시작] 버튼·Enter, 이 터미널의 Enter, 게임패드 B.
  scripts/online.sh actor <run_id>   (이 스크립트를 부름)
"""

import json
import sys
import threading
import time
from pathlib import Path

RUNS = Path("/home/jin/research/runs")
B_BUTTON = 2  # unused by LeRobot's gamepad mapping


def main() -> None:
    run_id = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    rd = RUNS / run_id
    go_flag, state_file = rd / "go", rd / "actor_wait.json"
    go_flag.unlink(missing_ok=True)
    enter = threading.Event()

    def stdin_loop():
        for _ in sys.stdin:
            enter.set()

    threading.Thread(target=stdin_loop, daemon=True).start()

    import lerobot.rl.gym_manipulator as gm

    original = gm.reset_follower_position
    counter = {"n": 0}

    def wait_for_human():
        counter["n"] += 1
        state_file.write_text(json.dumps({"waiting": True, "since": time.time(), "reset_no": counter["n"]}))
        print(f"\n[대기] 물체를 기록 화면의 '다음 자리'에 놓고 손을 뺀 뒤 시작: 기록 화면 [시작] / 여기서 Enter / 게임패드 B",
              flush=True)
        enter.clear()
        js = None
        try:
            import pygame

            if pygame.joystick.get_init() and pygame.joystick.get_count() > 0:
                js = pygame.joystick.Joystick(0)
        except Exception:
            js = None
        b_prev = True
        while True:
            if go_flag.exists() or enter.is_set():
                break
            if js is not None:
                try:
                    import pygame

                    pygame.event.pump()
                    b_now = bool(js.get_button(B_BUTTON))
                    if b_now and not b_prev:
                        break
                    b_prev = b_now
                except Exception:
                    js = None
            time.sleep(0.05)
        go_flag.unlink(missing_ok=True)
        state_file.write_text(json.dumps({"waiting": False, "since": time.time(), "reset_no": counter["n"]}))
        print("[시작]", flush=True)

    def reset_then_wait(robot_arm, target_position):
        original(robot_arm, target_position)  # arm goes to the start pose (LeRobot code)
        wait_for_human()                       # then the human places the object; the first image comes after

    gm.reset_follower_position = reset_then_wait
    import lerobot.rl.actor as actor

    try:
        actor.actor_cli()
    finally:
        state_file.write_text(json.dumps({"waiting": False, "since": time.time(), "finished": True}))


if __name__ == "__main__":
    main()
