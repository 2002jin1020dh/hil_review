#!/usr/bin/env bash
# 온라인 HIL-SERL 실행 (블라인드 실행 ID만 사용). 터미널 두 개에서:
#   scripts/online.sh learner <run_id>      (먼저, "Starting learner thread"가 보이면)
#   scripts/online.sh actor   <run_id>      (팔을 시작 자세 근처에 두고)
# - 실행할 때마다 시간이 붙은 새 출력 폴더를 씀 (LeRobot은 폴더가 있으면 시작을 거부함, D-45)
# - actor는 --policy.device cpu (LeRobot 8c920c42에서 분류기가 device 이동보다 먼저 실행됨, D-45)
# - actor는 설정의 policy.online_steps(30,000)에 도달하면 스스로 멈춤
# - 셋째 인자부터는 actor에 그대로 넘김 (예: 중단 뒤 남은 양만 --policy.online_steps=5159, D-51)
# - actor는 에피소드 사이에 사람 시작 신호까지 기다림 (기록 화면 [시작] / Enter / 게임패드 B, D-48)
set -euo pipefail
ROLE=${1:?learner 또는 actor}
RUN=${2:?실행 ID (예: run-35e0a710)}
REPO=$(cd "$(dirname "$0")/.." && pwd)
CFG=$REPO/configs/main/online/$RUN.json
[ -f "$CFG" ] || { echo "설정 없음: $CFG"; exit 1; }
RUNDIR=/home/jin/research/runs/$RUN
TS=$(date +%m%d_%H%M%S)
PY=/home/jin/miniforge3/envs/lerobot/bin/python
cd /home/jin   # lerobot/rl/queue.py가 표준 모듈 queue를 가리지 않게 (홈에서 실행)
case $ROLE in
  learner)
    OUT=$RUNDIR/learner_$TS
    echo "$TS learner $OUT" >> "$RUNDIR/launches.txt"
    echo "learner 출력: $OUT"
    exec "$PY" -m lerobot.rl.learner --config_path "$CFG" --output_dir "$OUT" ;;
  actor)
    OUT=$RUNDIR/actor_$TS
    echo "$TS actor $OUT" >> "$RUNDIR/launches.txt"
    echo "actor 출력: $OUT"
    rm -f "$RUNDIR/go"
    # actor_wait.py = LeRobot actor + 리셋 후 사람 시작 신호까지 대기 (D-48)
    exec "$PY" "$REPO/scripts/actor_wait.py" "$RUN" --config_path "$CFG" --output_dir "$OUT" --policy.device cpu "${@:3}" ;;
  *) echo "learner 또는 actor"; exit 1 ;;
esac
