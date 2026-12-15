#!/usr/bin/env python
"""시연 녹화 (LeRobot gym_manipulator record 모드와 같은 데이터) + 웹 상태 화면 + 수동 시작.

LeRobot 8c920c42는 고치지 않습니다. `lerobot.rl.gym_manipulator`의 함수(make_robot_env, make_processors,
reset_and_build_transition, step_env_and_process_transition)와 LeRobotDataset을 그대로 불러 `control_loop`와 같은
프레임을 저장하고, 다음 두 가지만 다릅니다.
  1. 에피소드가 끝나면 팔이 시작 자세로 돌아간 뒤 **사람이 시작 신호를 줄 때까지 기다립니다** (타이머 없음).
     시작 신호: 터미널 Enter, 게임패드 B, 또는 웹 화면의 [녹화 시작] 버튼.
     시작 직전에 시작 자세 리셋을 한 번 더 불러 첫 프레임이 최신 장면이 되게 합니다(팔은 이미 시작 자세라 거의 안 움직임).
  2. 음성 안내(log_say)는 끄고(이 프로세스 안에서만 함수 바꿔치기), 상태는 웹 화면에 표시합니다.
대기 중에는 env를 진행시키지 않으므로 아무 프레임도 저장되지 않습니다(팔은 시작 자세를 유지).

웹 화면: http://127.0.0.1:8765  (이 컴퓨터에서만 접속). 상태, 타이머, 다음 물체 자리, 두 카메라(학습 입력 128x128).
물체 자리: --positions 1-8 을 주면 8곳을 시드로 섞은 순서를 블록 단위로 반복해 보여 주고,
수집 방식: --modes 5:3:2 를 주면 성공 시도/가짜 성공 유도/확실한 실패를 10개 단위로 섞어 안내합니다(D-32).
에피소드마다 session_id·수집 방식·자리·결과를 <dataset root>_episodes.json 에 기록합니다(X로 다시 하면 같은 안내).

  ~/miniforge3/envs/lerobot/bin/python scripts/record_ui.py --config_path configs/practice/record_test.json \
      --positions 1-8 --modes 5:3:2 --session s1 --seed 0
게임패드: RB 누른 채 조종, RT 닫기, LT 열기 (D-41), Y 성공으로 끝, A 실패로 끝, X 다시 하기, B 다음 녹화 시작.
"""


import argparse
import json
import logging
import multiprocessing
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

import lerobot.rl.gym_manipulator as gm
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor import TransitionKey
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, OBS_STATE, REWARD
from lerobot.utils.robot_utils import precise_sleep

B_BUTTON = 2  # unused by LeRobot's GamepadController (Y3 A1 X0 RB5 LT6 RT7)


# ----------------------------------------------------------------------------- shared UI state
class UI:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = {"phase": "starting", "episode": 0, "total": 0, "saved": 0, "elapsed": 0.0, "limit": 0.0,
                       "position": None, "history": [], "message": "준비 중..."}
        self.jpeg: dict[str, bytes] = {}
        self.start_event = threading.Event()

    def set(self, **kw):
        with self.lock:
            self.status.update(kw)

    def get(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.status))

    def put_image(self, name: str, rgb: np.ndarray, crop=None, scale: int = 1):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if scale != 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if crop is not None:
            t, l, h, w = crop
            cv2.rectangle(img, (l, t), (l + w - 1, t + h - 1), (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.jpeg[name] = buf.tobytes()


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>hil-review 녹화</title>
<style>
body{font-family:sans-serif;margin:0;background:#111;color:#eee}
#bar{padding:22px 28px;font-size:30px;font-weight:bold}
.waiting{background:#b58900;color:#111}.recording{background:#c0392b}.resetting,.starting,.saving{background:#555}
.done{background:#1e8c6e}
#row{display:flex;gap:16px;padding:16px 28px;flex-wrap:wrap}
.cam{background:#222;padding:8px;border-radius:8px}.cam img{width:384px;height:288px;object-fit:contain;display:block}
#info{padding:0 28px;font-size:20px;line-height:1.7}
button{font-size:26px;padding:14px 40px;border-radius:10px;border:0;background:#1e8c6e;color:#fff;cursor:pointer}
button:disabled{background:#444;color:#888}
#hist span{display:inline-block;margin:2px 4px;padding:2px 8px;border-radius:6px;background:#333}
.pos{font-size:46px}
</style></head><body>
<div id="bar" class="starting">준비 중...</div>
<div id="info"><span id="ep"></span> &nbsp; <span id="timer"></span><br>
<span id="posline"></span><br><span id="modeline" style="font-size:26px"></span><br>
<span id="rule" style="color:#9cf"></span><br>
<div id="warn" style="color:#fff;background:#c0392b;font-size:24px;font-weight:bold;padding:0 8px;display:inline-block"></div><br>
<button id="go" onclick="fetch('/start',{method:'POST'})">녹화 시작 (Enter / 게임패드 B)</button>
<div id="hist"></div></div>
<div id="row"><div class="cam">정면<img id="f"></div><div class="cam">손목<img id="w"></div></div>
<script>
async function tick(){
 try{const s=await (await fetch('/status')).json();
  const b=document.getElementById('bar'); b.className=s.phase; b.textContent=s.message;
  document.getElementById('ep').textContent=`에피소드 ${s.episode} / ${s.total}  (저장 ${s.saved})`;
  document.getElementById('timer').textContent= s.phase=='recording'?`${s.elapsed.toFixed(1)} / ${s.limit.toFixed(0)}초`:'';
  document.getElementById('posline').innerHTML= s.position?`물체 자리: <b class="pos">${s.position}번</b>`:'';
  document.getElementById('modeline').innerHTML = s.mode?`이번 에피소드: <b>${s.mode}</b>`:'';
  document.getElementById('rule').textContent = s.rule||'';
  document.getElementById('warn').textContent = s.warning||'';
  document.getElementById('go').disabled = s.phase!='waiting';
  document.getElementById('hist').innerHTML = s.history.map(h=>`<span>${h}</span>`).join('');
  const t=Date.now(); document.getElementById('f').src='/img/front.jpg?'+t; document.getElementById('w').src='/img/wrist.jpg?'+t;
 }catch(e){document.getElementById('bar').textContent='녹화 프로그램과 연결 끊김'; }
 setTimeout(tick,300);}
tick();
document.addEventListener('keydown',e=>{if(e.key==='Enter')fetch('/start',{method:'POST'})});
</script></body></html>"""


def make_server(ui: UI, port: int, page: str | None = None, extra_post=None) -> ThreadingHTTPServer:
    page = PAGE if page is None else page
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                self._send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path.startswith("/status"):
                self._send(200, json.dumps(ui.get(), ensure_ascii=False).encode(), "application/json")
            elif self.path.startswith("/img/"):
                name = self.path[5:].split(".")[0]
                with ui.lock:
                    b = ui.jpeg.get(name)
                self._send(200, b, "image/jpeg") if b else self._send(404, b"", "text/plain")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if extra_post is not None and extra_post(self.path):
                self._send(200, b"ok", "text/plain")
                return
            if self.path.startswith("/start"):
                if ui.get()["phase"] == "waiting":
                    ui.start_event.set()
                self._send(200, b"ok", "text/plain")
            else:
                self._send(404, b"", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def stdin_watcher(ui: UI):
    for _ in sys.stdin:
        if ui.get()["phase"] == "waiting":
            ui.start_event.set()


# ----------------------------------------------------------------------------- positions
def position_order(spec: str | None, seed: int):
    if not spec:
        while True:
            yield None
    a, b = (int(v) for v in spec.split("-"))
    ids = list(range(a, b + 1))
    rng = np.random.default_rng(seed)
    while True:
        for p in rng.permutation(ids):
            yield int(p)


MODES = {
    "success_attempt": ("정상 성공 시도", "집어서 용기 가운데 위에서 놓기"),
    "near_miss": ("가짜 성공 유도", "용기 위나 바로 옆까지 가져가서 용기 바깥에 떨어뜨리기"),
    "clear_failure": ("확실한 실패 (빈 그리퍼)", "물체는 자리에 그대로 두고, 빈 그리퍼로 성공 때와 똑같이 용기 가장자리 위로 가서 "
                      "열기 → 위로 → 2초 → A (D-46)"),
}
END_RULE = "끝내기: LT로 끝까지 열기 → 물체가 멈출 때까지 → 그리퍼 위로 약 5cm → 2초 가만히 → 성공 Y / 실패 A (꼬이면 X)"


def mode_order(spec: str | None, seed: int):
    """spec '5:3:2' -> blocks of 10 with 5 success_attempt, 3 near_miss, 2 clear_failure, shuffled (D-32)."""
    if not spec:
        while True:
            yield None
    counts = [int(v) for v in spec.split(":")]
    block = [m for m, n in zip(MODES, counts) for _ in range(n)]
    rng = np.random.default_rng(seed + 1)
    while True:
        for i in rng.permutation(len(block)):
            yield block[i]


# ----------------------------------------------------------------------------- main loop
def run(cfg, extra) -> None:
    ui = UI()
    make_server(ui, extra.port)
    print(f"\n웹 상태 화면: http://127.0.0.1:{extra.port}\n")
    threading.Thread(target=stdin_watcher, args=(ui,), daemon=True).start()
    gm.log_say = lambda text, play_sounds=True, blocking=False: logging.info(text)  # voice off, this process only

    env, teleop = gm.make_robot_env(cfg.env)
    env_processor, action_processor = gm.make_processors(env, teleop, cfg.env, cfg.device)
    if hasattr(env, "reset_time_s"):
        env.reset_time_s = 0.0  # the human start signal replaces the fixed reset wait
    fps = cfg.env.fps
    dt = 1.0 / fps
    limit = float(cfg.env.processor.reset.control_time_s)
    crop = (cfg.env.processor.image_preprocessing.crop_params_dict or {}).get("observation.images.front")
    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True
    total = cfg.dataset.num_episodes_to_record
    ui.set(total=total, limit=limit, phase="resetting", message="시작 자세로 이동 중...")

    transition = gm.reset_and_build_transition(env, env_processor, action_processor)

    # dataset features: identical to lerobot.rl.gym_manipulator.control_loop (8c920c42)
    action_features = teleop.action_features if teleop else {
        "dtype": "float32", "shape": (4,), "names": ["delta_x", "delta_y", "delta_z", "gripper"]}
    features = {ACTION: action_features, REWARD: {"dtype": "float32", "shape": (1,), "names": None},
                DONE: {"dtype": "bool", "shape": (1,), "names": None}}
    if use_gripper:
        features["complementary_info.discrete_penalty"] = {"dtype": "float32", "shape": (1,),
                                                           "names": ["discrete_penalty"]}
    for key, value in transition[TransitionKey.OBSERVATION].items():
        if key == OBS_STATE:
            features[key] = {"dtype": "float32", "shape": value.squeeze(0).shape, "names": None}
        if "image" in key:
            features[key] = {"dtype": "video", "shape": value.squeeze(0).shape, "names": ["channels", "height", "width"]}
    dataset = LeRobotDataset.create(cfg.dataset.repo_id, fps, root=cfg.dataset.root, use_videos=True,
                                    image_writer_threads=4, image_writer_processes=0, features=features)

    pos_log_path = Path(str(cfg.dataset.root).rstrip("/") + "_episodes.json")
    pos_log: list[dict] = []
    positions = position_order(extra.positions, extra.seed)
    pos = next(positions)
    modes = mode_order(extra.modes, extra.seed)
    mode = next(modes)
    history: list[str] = []
    episode_idx = 0

    def show_processed(obs):
        for k, name in (("observation.images.front", "front"), ("observation.images.wrist", "wrist")):
            v = obs.get(k)
            if isinstance(v, torch.Tensor):
                img = (v.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                ui.put_image(name, img, scale=3)

    try:
        while episode_idx < total:
            # ---------------- wait for the human start signal (no frames recorded, env not stepped)
            ui.start_event.clear()
            where = f"물체를 {pos}번 자리에 놓고 " if pos else "물체를 놓고 "
            mtxt = MODES[mode] if mode else None
            ui.set(phase="waiting", episode=episode_idx + 1, position=pos, elapsed=0.0,
                   mode=(f"{mtxt[0]}: {mtxt[1]}" if mtxt else None), rule=END_RULE,
                   message=f"대기: {where}손을 화면 밖으로 뺀 뒤 [녹화 시작] (Enter / 게임패드 B)")
            print(f"\n[{episode_idx + 1}/{total}] 대기: {where}" + (f"[{mtxt[0]}] " if mtxt else "")
                  + "Enter / 게임패드 B / 웹 버튼으로 시작")
            b_prev = True  # require a fresh press
            last_preview = 0.0
            while not ui.start_event.is_set():
                if teleop is not None:
                    teleop.get_teleop_events()  # pumps pygame and discards Y/A/X pressed while waiting
                    js = getattr(getattr(teleop, "gamepad", None), "joystick", None)
                    b_now = bool(js.get_button(B_BUTTON)) if js is not None else False
                    if b_now and not b_prev:
                        ui.start_event.set()
                    b_prev = b_now
                if time.monotonic() - last_preview > 0.2:  # live raw preview while waiting
                    last_preview = time.monotonic()
                    try:
                        raw = env.robot.get_observation()
                        if "front" in raw:
                            ui.put_image("front", np.asarray(raw["front"]), crop=crop)
                        if "wrist" in raw:
                            ui.put_image("wrist", np.asarray(raw["wrist"]))
                    except Exception as exc:  # preview only
                        logging.debug("preview failed: %s", exc)
                time.sleep(0.03)

            # ---------------- record one episode (same as control_loop)
            ui.set(phase="resetting", message="시작...")
            transition = gm.reset_and_build_transition(env, env_processor, action_processor)  # fresh first frame
            t0 = time.perf_counter()
            ui.set(phase="recording", message=f"녹화 중 {episode_idx + 1}번" + (f" [{mtxt[0]}]" if mtxt else "")
                   + ": RB 조종, RT 닫기, LT 열기")
            print(f"[{episode_idx + 1}/{total}] 녹화 중 (Y 성공 / A 실패 / X 다시)")
            while True:
                step_start = time.perf_counter()
                neutral = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
                if use_gripper:
                    neutral = torch.cat([neutral, torch.tensor([1.0])])
                observation = {k: v.squeeze(0).cpu() for k, v in transition[TransitionKey.OBSERVATION].items()
                               if isinstance(v, torch.Tensor)}
                transition = gm.step_env_and_process_transition(env=env, transition=transition, action=neutral,
                                                                 env_processor=env_processor,
                                                                 action_processor=action_processor)
                terminated = transition.get(TransitionKey.DONE, False)
                truncated = transition.get(TransitionKey.TRUNCATED, False)
                action_to_record = transition[TransitionKey.COMPLEMENTARY_DATA].get("teleop_action",
                                                                                    transition[TransitionKey.ACTION])
                frame = {**observation, ACTION: action_to_record.cpu(),
                         REWARD: np.array([transition[TransitionKey.REWARD]], dtype=np.float32),
                         DONE: np.array([terminated or truncated], dtype=bool)}
                if use_gripper:
                    frame["complementary_info.discrete_penalty"] = np.array(
                        [transition[TransitionKey.COMPLEMENTARY_DATA].get("discrete_penalty", 0.0)], dtype=np.float32)
                frame["task"] = cfg.dataset.task
                dataset.add_frame(frame)
                show_processed(transition[TransitionKey.OBSERVATION])
                ui.set(elapsed=time.perf_counter() - t0)
                if terminated or truncated:
                    break
                precise_sleep(max(dt - (time.perf_counter() - step_start), 0.0))

            # ---------------- end of episode
            secs = time.perf_counter() - t0
            reward = float(transition[TransitionKey.REWARD])
            rerecord = transition[TransitionKey.INFO].get(TeleopEvents.RERECORD_EPISODE, False)
            mismatch, warn = False, None
            if rerecord:
                dataset.clear_episode_buffer()
                how = "다시(X)"
            else:
                ui.set(phase="saving", message="저장 중...")
                dataset.save_episode()
                how = "성공(Y)" if reward > 0 else ("시간 초과" if truncated and not terminated else "실패(A)")
                # button vs intended collection mode (the Y reward is never used as a label, but keep it consistent)
                mismatch = bool(mode) and ((mode == "success_attempt") != (how == "성공(Y)")) and how != "시간 초과"
                warn = (f"주의: 직전 에피소드는 '{MODES[mode][0]}'인데 {how}로 끝났습니다. "
                        + ("실패 장면은 A로 끝내 주세요." if mode != "success_attempt" else "성공 장면은 Y로 끝내 주세요.")
                        ) if mismatch else None
                if mismatch:
                    print("  " + warn)
                pos_log.append({"episode_index": episode_idx, "session_id": extra.session, "collection_mode": mode,
                                "position": pos, "result": how, "seconds": round(secs, 1),
                                "button_mismatch": mismatch})
                pos_log_path.write_text(json.dumps({"dataset_root": str(cfg.dataset.root), "seed": extra.seed,
                                                    "positions_spec": extra.positions, "modes_spec": extra.modes,
                                                    "episodes": pos_log}, indent=2, ensure_ascii=False))
                episode_idx += 1
                pos = next(positions)
                mode = next(modes)
            history.append(("⚠ " if (not rerecord and mismatch) else "") + f"{len(history) + 1}: {how} {secs:.0f}s" + (f" @{pos_log[-1]['position']}번"
                                                                         if (not rerecord and pos_log[-1]['position']) else ""))
            print(f"  -> {how}, {secs:.1f}초 (저장 {episode_idx}/{total})")
            ui.set(saved=episode_idx, history=history[-30:], phase="resetting", message="시작 자세로 이동 중...",
                   warning=(None if rerecord else warn))
            if episode_idx < total:
                transition = gm.reset_and_build_transition(env, env_processor, action_processor)
        ui.set(phase="done", message=f"끝: {episode_idx}개 저장. 데이터 정리 중...")
    finally:
        dataset.finalize()
        ui.set(phase="done", message=f"끝: {episode_idx}개 저장 완료. 창을 닫아도 됩니다.")
        print(f"\n저장 완료: {cfg.dataset.root} ({episode_idx}개)" + (f", 자리 기록 {pos_log_path}" if pos_log else ""))
        try:
            env.close()  # disconnects the robot (torque off) when the env supports it
        except Exception as exc:
            logging.warning("env.close failed: %s", exc)
        time.sleep(1.0)


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--positions", default=None, help="예: 1-8 (물체 자리 번호 범위, 시드로 섞어 순서대로 안내)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", default=None, help="수집 방식 비율 success:near_miss:clear_failure, 예: 5:3:2 (D-32)")
    ap.add_argument("--session", default=None, help="session_id (PROTOCOL 3절)")
    extra, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0], *rest]

    @parser.wrap()
    def _main(cfg: gm.GymManipulatorConfig) -> None:
        if cfg.mode != "record":
            raise SystemExit("record 모드 설정 파일이 필요합니다 (hilreview hilserl-config --kind record)")
        run(cfg, extra)

    _main()


if __name__ == "__main__":
    # LeRobot encodes each camera's video in a ProcessPoolExecutor at save_episode. With the default "fork" start
    # method the children copy this multi-threaded process (web server, cameras, pygame) and deadlocked on an
    # inherited lock (2026-12-14: stuck at "저장 중" with 2 children in futex wait). "spawn" starts clean children.
    multiprocessing.set_start_method("spawn", force=True)
    logging.basicConfig(level=logging.INFO)
    main()
