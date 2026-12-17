#!/usr/bin/env python
"""6개 온라인 run의 기록을 online-summary 입력(episodes.jsonl, runs.jsonl)으로 합침. 블라인드 key는 읽지 않음.

입력 (runs/<run>/):
  train_judgments.jsonl        사람 판정(기록 화면): 에피소드마다 log, step(끝 전역 스텝), reward, human, pos
  actor_episodes_from_wandb.json  learner wandb에서 복원한 개입 스텝(D-36); segment = actor 재시작 구간
  eval_*.json (마지막)          평가 20개
학습 end_reason: reward>0 → classifier_success, 299스텝 → timeout(TimeLimit: 리셋 때 1을 세므로 299에서 끝남),
  그 밖 → human_failure_key (게임패드 A로 끝낸 것으로 추정, 길이로만 판단).
total_steps: 같은 actor 기록 안의 연속 판정 step 차이(첫 에피소드 step+1). wandb에 없는 에피소드는 개입 스텝 None.
"""

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

RUNS = Path("/home/jin/research/runs")
FPS = 10.0
EVAL_END = {"classifier_success": "classifier_success", "timeout": "timeout", "human_end": "human_failure_key"}


def actor_log_times(rd: Path, log: str) -> tuple[datetime | None, datetime | None]:
    f = next(iter(sorted((rd / log / "logs").glob("*.log"))), None)
    if f is None:
        return None, None
    first = last = None
    with open(f, errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) > 2 and parts[1].startswith("20"):
                try:
                    t = datetime.strptime(parts[1] + " " + parts[2], "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    continue
                first = first or t
                if "Policy loop finished" in line or "Global step" in line:
                    last = t
    return first, last


def eval_intervened(e: dict) -> bool:
    """평가 개입 여부: RB 기록이 있어도 운영자가 '실수로 스침'이라 확인한 것은 False, 12V 안전 차단은 True."""
    note = e.get("note", "")
    if "실수로" in note:
        return False
    if "12V" in note:
        return True
    return bool(e["intervened"])


def build(run: str) -> tuple[list[dict], dict, dict]:
    rd = RUNS / run
    J = [json.loads(l) for l in open(rd / "train_judgments.jsonl")]
    W = json.load(open(rd / "actor_episodes_from_wandb.json"))
    logs = list(dict.fromkeys(j["log"] for j in J))
    widx = {(e.get("segment", 0), e["end_interaction_step"]): e for e in W}
    eps, prev, check = [], {}, {"train": len(J), "wandb_matched": 0, "wandb_missing": [], "steps_mismatch": []}
    for k, j in enumerate(J):
        seg = logs.index(j["log"])
        total = j["step"] - prev.get(j["log"], -1)
        prev[j["log"]] = j["step"]
        w = widx.get((seg, j["step"]))
        if w is None:
            check["wandb_missing"].append(j["n"])
        else:
            check["wandb_matched"] += 1
            if w["total_steps"] != total:
                check["steps_mismatch"].append((j["n"], total, w["total_steps"]))
            if float(w["episodic_reward"] or 0) != float(j["reward"]):
                raise ValueError(f"{run} ep {j['n']}: reward mismatch")
        end = "classifier_success" if float(j["reward"]) > 0 else ("timeout" if total == 299 else "human_failure_key")
        eps.append(dict(run_id=run, phase="train", episode_index=k, end_reason=end,
                        human_judged_success=bool(j["human"]), duration_s=None,
                        intervention_steps=None if w is None else w["intervention_steps"], total_steps=total,
                        fps=FPS, started_at=None, notes=f"pos={j['pos']} log={j['log']}", logged_at=j.get("t"),
                        human_intervened=None))
    ef = sorted(rd.glob("eval_*.json"))[-1]
    ev = json.load(open(ef))
    for e in ev["episodes"]:
        note = f"pos={e['position']}" + (f"; {e['note']}" if e.get("note") else "")
        eps.append(dict(run_id=run, phase="eval", episode_index=e["i"], end_reason=EVAL_END[e["end"]],
                        human_judged_success=bool(e["human_success"]), duration_s=e.get("seconds"),
                        intervention_steps=None, total_steps=e["steps"], fps=FPS, started_at=None,
                        notes=note, logged_at=None,
                        human_intervened=eval_intervened(e)))
    check["eval"] = len(ev["episodes"])
    check["eval_file"] = ef.name
    check["checkpoint_step"] = ev.get("checkpoint_step")
    # wall clock: 에피소드가 있는 actor들의 첫 기록 ~ 마지막 기록 합(중단 사이 공백 제외)
    wall = 0.0
    for log in logs:
        a, b = actor_log_times(rd, log)
        if a and b:
            wall += (b - a).total_seconds()
    steps = sum(e["total_steps"] for e in eps if e["phase"] == "train")
    rr = dict(run_id=run, status="completed", wall_clock_s=wall, online_steps=steps,
              notes=f"actors={logs}")
    return eps, rr, check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_eps, all_runs, checks = [], [], {}
    for r in a.runs:
        e, rr, c = build(r)
        all_eps += e
        all_runs.append(rr)
        checks[r] = c
    (out / "episodes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_eps))
    (out / "runs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_runs))
    (out / "build_checks.json").write_text(json.dumps(checks, indent=1, ensure_ascii=False, default=str))
    for r, c in checks.items():
        print(r, {k: (v if not isinstance(v, list) else len(v)) for k, v in c.items()})


if __name__ == "__main__":
    main()
