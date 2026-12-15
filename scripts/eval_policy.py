#!/usr/bin/env python
"""학습이 끝난 정책 평가: 학습 없이(가중치 고정) 정해 둔 물체 자리 20곳에서 돌리고, 사람이 성공/실패를 판정.

PROTOCOL 6절·D-40: 실행마다 8곳 × 2회 + 시드로 고른 4곳 1회 = 20개, 무작위 순서, 개입 없음, 성공 판단은 사람.
LeRobot은 고치지 않음: actor(`lerobot.rl.actor.act_with_policy`)와 같은 환경·처리 단계·정책 호출(preprocessor →
select_action → postprocessor)을 쓰되, learner와 연결하지 않고 학습 transition도 보내지 않음. 가중치는 learner
체크포인트(`<learner 출력>/checkpoints/last/pretrained_model/model.safetensors`)에서 읽음.

  ~/miniforge3/envs/lerobot/bin/python scripts/eval_policy.py --run run-35e0a710
  (--checkpoint 로 다른 체크포인트 지정 가능. 기본: 이 실행의 가장 최근 learner 출력의 last)
웹 화면 http://127.0.0.1:8765 : 다음 자리 → 시작(Enter / 게임패드 B / 버튼) → 정책 실행 → 사람 판정(S 성공 / F 실패).
결과: runs/<run>/eval_<시각>.json (이어서 하기: 같은 명령을 다시 실행하면 끝낸 에피소드는 건너뜀)
장면 저장(D-52): 에피소드마다 runs/<run>/eval_media/epNN_posP.{mp4,npz,png} — 분류기 입력(128×128 정면·손목) 그대로와
스텝마다 분류기 성공 확률 p(같은 분류기를 따로 불러 같은 입력으로 계산, 평가 동작에는 영향 없음). JSON에 p_max·p_last·first_p_over 추가.
"""

import argparse
import glob
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402  (UI, make_server, stdin watcher)

import lerobot.rl.gym_manipulator as gm  # noqa: E402
import lerobot.cameras.opencv  # noqa: E402,F401
import lerobot.robots.so_follower  # noqa: E402,F401
import lerobot.teleoperators.gamepad  # noqa: E402,F401
from lerobot.configs import parser  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.processor import TransitionKey  # noqa: E402
from lerobot.rl.train_rl import TrainRLServerPipelineConfig  # noqa: E402
from lerobot.teleoperators.utils import TeleopEvents  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/home/jin/research/runs")

PAGE = record_ui.PAGE.replace("<title>hil-review 녹화</title>", "<title>hil-review 평가</title>").replace(
    '<button id="go" onclick="fetch(\'/start\',{method:\'POST\'})">녹화 시작 (Enter / 게임패드 B)</button>',
    '<button id="go" onclick="fetch(\'/start\',{method:\'POST\'})">시작 (Enter / 게임패드 B)</button> &nbsp;'
    '<button id="ok" style="background:#1e8c6e" onclick="fetch(\'/judge/s\',{method:\'POST\'})">성공 (S)</button> '
    '<button id="ng" style="background:#c0392b" onclick="fetch(\'/judge/f\',{method:\'POST\'})">실패 (F)</button>'
).replace(
    "document.addEventListener('keydown',e=>{if(e.key==='Enter')fetch('/start',{method:'POST'})});",
    "document.addEventListener('keydown',e=>{if(e.key==='Enter')fetch('/start',{method:'POST'});"
    "if(e.key==='s'||e.key==='S')fetch('/judge/s',{method:'POST'});if(e.key==='f'||e.key==='F')fetch('/judge/f',{method:'POST'})});")


def eval_order(run_id: str) -> list[int]:
    sys.path.insert(0, str(REPO / "src"))
    from hilreview.utils.rng import make_rng

    f = json.loads((REPO / "configs/workspace/eval_positions_final.json").read_text())
    slots = [int(pid) for pid, k in sorted(f["reps"].items(), key=lambda kv: int(kv[0])) for _ in range(int(k))]
    assert len(slots) == f["episodes_per_run"] == 20, slots
    perm = make_rng("hil-review", "eval-order", run_id).permutation(len(slots))
    return [slots[i] for i in perm]


def latest_checkpoint(run_id: str) -> Path:
    cands = sorted(glob.glob(str(RUNS / run_id / "learner_*" / "checkpoints" / "last" / "pretrained_model")))
    if not cands:
        raise SystemExit(f"체크포인트 없음: {RUNS / run_id}/learner_*/checkpoints/last (learner가 체크포인트를 저장했는지 확인)")
    return Path(cands[-1])


def load_policy(cfg, ckpt: Path):
    from safetensors.torch import load_file

    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env)
    state = load_file(str(ckpt / "model.safetensors"))
    missing, unexpected = policy.load_state_dict(state, strict=False)
    # LeRobot does not store the frozen pretrained image backbone (freeze_vision_encoder=True): those weights come
    # from the pretrained resnet that make_policy already loaded, exactly as in the learner/actor. Anything else
    # missing or unexpected means the checkpoint does not belong to this policy.
    # With shared_encoder=True the critic encoder is the same module as the actor encoder: safetensors keeps one name
    # per shared tensor, so the alias names show up as "missing" but are filled through the shared storage.
    frozen_ok = cfg.policy.freeze_vision_encoder
    sd = policy.state_dict()
    loaded_ptrs = {sd[k].data_ptr() for k in state if k in sd}
    real_missing = [k for k in missing
                    if not (frozen_ok and "image_enc_layers" in k) and sd[k].data_ptr() not in loaded_ptrs]
    if real_missing or unexpected:
        raise SystemExit(f"체크포인트 가중치가 정책과 맞지 않음: missing {real_missing[:5]}, unexpected {unexpected[:5]}")
    logging.info("loaded %d tensors from %s (%d frozen backbone tensors from the pretrained encoder)",
                 len(state), ckpt, len(missing))
    return policy.to(cfg.policy.device).eval()


class EpisodeMedia:
    """D-52: 평가 에피소드의 분류기 입력 장면과 스텝별 성공 확률 기록 (정책·환경 동작은 바꾸지 않음)."""

    def __init__(self, cfg, run_id: str):
        from lerobot.rewards.classifier.modeling_classifier import Classifier

        rc = cfg.env.processor.reward_classifier
        self.clf = Classifier.from_pretrained(rc.pretrained_path)
        self.clf.to("cpu").eval()
        self.keys = [k for k in self.clf.config.input_features if k.startswith("observation.image")]
        self.thr = float(rc.success_threshold)
        self.dir = RUNS / run_id / "eval_media"
        self.dir.mkdir(exist_ok=True)
        self.reset()

    def reset(self) -> None:
        self.frames: dict[str, list[np.ndarray]] = {k: [] for k in self.keys}
        self.ps: list[float] = []

    def add(self, obs: dict) -> None:
        try:
            ims = [obs[k].detach().to("cpu", torch.float32).reshape(1, *obs[k].shape[-3:]) for k in self.keys]
            with torch.inference_mode():
                p = float(self.clf.predict(ims).probabilities.reshape(-1)[0])
            for k, im in zip(self.keys, ims):
                self.frames[k].append((im[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))
            self.ps.append(round(p, 4))
        except Exception as exc:  # 기록 실패가 평가를 멈추지 않게
            logging.warning("eval media: %s", exc)

    def save(self, i: int, pos: int) -> dict:
        import cv2

        if not self.ps:
            return {}
        stem = self.dir / f"ep{i + 1:02d}_pos{pos}"
        np.savez_compressed(f"{stem}.npz", p=np.array(self.ps, np.float32),
                            **{k.split(".")[-1]: np.stack(v) for k, v in self.frames.items()})
        tiles = []
        for t in range(len(self.ps)):
            row = np.hstack([cv2.resize(self.frames[k][t], (256, 256), interpolation=cv2.INTER_NEAREST) for k in self.keys])
            row = cv2.cvtColor(row, cv2.COLOR_RGB2BGR)
            hit = self.ps[t] > self.thr
            cv2.rectangle(row, (0, 0), (row.shape[1], 28), (255, 255, 255), -1)
            cv2.putText(row, f"t={t + 1} p={self.ps[t]:.3f}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255) if hit else (0, 140, 0), 2)
            tiles.append(row)
        h, w = tiles[0].shape[:2]
        vw = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        for f in tiles:
            vw.write(f)
        vw.release()
        cv2.imwrite(f"{stem}_last.png", tiles[-1])
        over = next((t + 1 for t, p in enumerate(self.ps) if p > self.thr), None)
        return {"p_max": max(self.ps), "p_last": self.ps[-1], "first_p_over": over, "media": stem.name}


def run(cfg, a) -> None:
    run_id = a.run
    ckpt = Path(a.checkpoint) if a.checkpoint else latest_checkpoint(run_id)
    step_file = ckpt.parent / "training_state" / "training_step.json"
    ckpt_info = json.loads(step_file.read_text()) if step_file.exists() else {}
    order = eval_order(run_id)
    out = Path(a.out) if a.out else RUNS / run_id / f"eval_{time.strftime('%m%d_%H%M%S')}.json"
    prev = sorted((RUNS / run_id).glob("eval_*.json"))
    done: list[dict] = []
    if not a.out and prev:  # resume the latest evaluation of this run
        out = prev[-1]
        done = json.loads(out.read_text())["episodes"]
    print(f"\n평가: {run_id} | 체크포인트 {ckpt} {ckpt_info} | 결과 {out}\n자리 순서: {order}")

    ui = record_ui.UI()
    judge = {"v": None}

    def extra_post(path: str) -> bool:
        if path.startswith("/judge/") and ui.get()["phase"] == "judging":
            judge["v"] = path.rsplit("/", 1)[-1]
            return True
        return False

    record_ui.make_server(ui, a.port, PAGE, extra_post)
    print(f"웹 화면: http://127.0.0.1:{a.port}\n")
    def stdin_loop():  # Enter = start (waiting), y/s or n/f + Enter = judgment (judging)
        for line in sys.stdin:
            c = line.strip().lower()
            ph = ui.get()["phase"]
            if ph == "waiting" and c == "":
                ui.start_event.set()
            elif ph == "judging" and c in ("y", "s", "n", "f"):
                judge["v"] = c

    threading.Thread(target=stdin_loop, daemon=True).start()
    gm.log_say = lambda text, play_sounds=True, blocking=False: logging.info(text)

    env, teleop = gm.make_robot_env(cfg.env)
    env_processor, action_processor = gm.make_processors(env, teleop, cfg.env, cfg.policy.device)
    if hasattr(env, "reset_time_s"):
        env.reset_time_s = 0.0
    policy = load_policy(cfg, ckpt)
    media = EpisodeMedia(cfg, run_id)
    pre, post = make_pre_post_processors(policy_cfg=cfg.policy, dataset_stats=cfg.policy.dataset_stats)
    dt = 1.0 / cfg.env.fps
    limit = float(cfg.env.processor.reset.control_time_s)
    ui.set(total=len(order), limit=limit, rule="개입하지 않음 (위험할 때만 RB 또는 12V 차단). 끝나면 사람이 판정: S 성공 / F 실패",
           phase="resetting", message="시작 자세로 이동 중...")
    transition = gm.reset_and_build_transition(env, env_processor, action_processor)
    history = [f"{d['i'] + 1}: {'성공' if d['human_success'] else '실패'} @{d['position']}번" for d in done]

    def save():
        out.write_text(json.dumps({"run_id": run_id, "checkpoint": str(ckpt), "checkpoint_step": ckpt_info,
                                   "order": order, "episodes": done}, indent=2, ensure_ascii=False))

    try:
        i = len(done)
        while i < len(order):
            pos = order[i]
            ui.start_event.clear()
            ui.set(phase="waiting", episode=i + 1, position=pos, elapsed=0.0, saved=len(done), history=history[-30:],
                   mode=f"평가 {i + 1}/{len(order)}", warning=None,
                   message=f"대기: 물체를 {pos}번 자리에 놓고 손을 뺀 뒤 [시작] (Enter / 게임패드 B)")
            print(f"[{i + 1}/{len(order)}] 물체를 {pos}번 자리에 놓고 Enter")
            b_prev, last_prev = True, 0.0
            while not ui.start_event.is_set():
                if teleop is not None:
                    teleop.get_teleop_events()
                    js = getattr(getattr(teleop, "gamepad", None), "joystick", None)
                    b_now = bool(js.get_button(record_ui.B_BUTTON)) if js is not None else False
                    if b_now and not b_prev:
                        ui.start_event.set()
                    b_prev = b_now
                if time.monotonic() - last_prev > 0.2:
                    last_prev = time.monotonic()
                    try:
                        raw = env.robot.get_observation()
                        if "front" in raw:
                            ui.put_image("front", np.asarray(raw["front"]))
                        if "wrist" in raw:
                            ui.put_image("wrist", np.asarray(raw["wrist"]))
                    except Exception:  # preview only
                        pass
                time.sleep(0.03)

            transition = gm.reset_and_build_transition(env, env_processor, action_processor)
            ui.set(phase="recording", message=f"정책 실행 중 ({i + 1}번째, {pos}번 자리). 개입하지 마세요")
            t0, steps, intervened = time.perf_counter(), 0, False
            media.reset()
            with torch.no_grad():
                while True:
                    st = time.perf_counter()
                    obs = {k: v for k, v in transition[TransitionKey.OBSERVATION].items()
                           if k in cfg.policy.input_features}
                    action = policy.select_action(batch=pre.process_observation(obs))
                    if cfg.policy.num_discrete_actions is not None:
                        cont = post.process_action(action[..., :-1])
                        action = torch.cat([cont, action[..., -1:].to(device=cont.device, dtype=cont.dtype)], dim=-1)
                    else:
                        action = post.process_action(action)
                    transition = gm.step_env_and_process_transition(
                        env=env, transition=transition, action=action, env_processor=env_processor,
                        action_processor=action_processor)
                    steps += 1
                    intervened |= bool(transition[TransitionKey.INFO].get(TeleopEvents.IS_INTERVENTION, False))
                    record_ui_show(ui, transition)
                    media.add(transition[TransitionKey.OBSERVATION])
                    ui.set(elapsed=time.perf_counter() - t0)
                    if transition.get(TransitionKey.DONE, False) or transition.get(TransitionKey.TRUNCATED, False):
                        break
                    precise_sleep(max(dt - (time.perf_counter() - st), 0.0))
            reward = float(transition[TransitionKey.REWARD])
            info = transition[TransitionKey.INFO]
            if info.get(TeleopEvents.RERECORD_EPISODE, False):
                history.append(f"다시(X) @{pos}번")
                ui.set(history=history[-30:], phase="resetting", message="다시 하기: 시작 자세로...")
                transition = gm.reset_and_build_transition(env, env_processor, action_processor)
                continue
            end = ("classifier_success" if reward > 0 else
                   ("timeout" if transition.get(TransitionKey.TRUNCATED, False) else "human_end"))
            # human judgment (S/F on the web page or y/n in the terminal)
            ui.start_event.clear()
            judge["v"] = None
            ui.set(phase="judging", message=f"판정: 물체가 용기 안에 놓였나요? 성공 S / 실패 F  (분류기 종료: {end})")
            print(f"  끝 ({end}, {steps}스텝). 판정: 웹에서 S/F (또는 여기서 y/n + Enter)")
            while judge["v"] is None:
                time.sleep(0.05)
            ok = judge["v"] in ("s", "y")
            done.append({"i": i, "position": pos, "steps": steps, "seconds": round(time.perf_counter() - t0, 1),
                         "end": end, "classifier_reward": reward, "intervened": intervened, "human_success": ok,
                         **media.save(i, pos)})
            save()
            history.append(f"{i + 1}: {'성공' if ok else '실패'} @{pos}번" + (" (개입)" if intervened else ""))
            i += 1
            ui.set(saved=len(done), history=history[-30:], phase="resetting", message="시작 자세로 이동 중...")
            if i < len(order):
                transition = gm.reset_and_build_transition(env, env_processor, action_processor)
        n_ok = sum(d["human_success"] for d in done)
        ui.set(phase="done", message=f"평가 끝: 성공 {n_ok}/{len(done)}")
        print(f"\n평가 끝: 성공 {n_ok}/{len(done)} -> {out}")
    finally:
        save() if done else None
        try:
            env.close()
        except Exception as exc:
            logging.warning("env.close failed: %s", exc)
        time.sleep(1.0)


def record_ui_show(ui, transition):
    obs = transition[TransitionKey.OBSERVATION]
    for k, name in (("observation.images.front", "front"), ("observation.images.wrist", "wrist")):
        v = obs.get(k)
        if isinstance(v, torch.Tensor):
            img = (v.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            ui.put_image(name, img, scale=3)


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=8765)
    a, rest = ap.parse_known_args()
    cfg_path = REPO / "configs/main/online" / f"{a.run}.json"
    sys.argv = [sys.argv[0], "--config_path", str(cfg_path), "--policy.device", "cpu",
                "--output_dir", str(RUNS / a.run / f"evalcfg_{time.strftime('%m%d_%H%M%S')}"), *rest]

    @parser.wrap()
    def _main(cfg: TrainRLServerPipelineConfig) -> None:
        run(cfg, a)

    _main()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    logging.basicConfig(level=logging.INFO)
    main()
