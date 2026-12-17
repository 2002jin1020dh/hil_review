#!/usr/bin/env python
"""블라인드 해제 뒤 분석: 저장된 평가 장면(D-52, runs 3~6의 eval_media/*.npz)을 6개 분류기 모두에 똑같이 넣어
"같은 장면에서 누가 가짜 성공을 내는가"를 비교. 로봇·정책은 쓰지 않음(장면은 고정 → 정책 반응은 반영 안 됨).

출력: 분류기마다
  * fail_eps_fire: 사람 판정 실패 에피소드 중 p>thr 프레임이 하나라도 있는 수 (가짜 성공을 낼 수 있었던 장면)
  * fail_frames_fire: 실패 에피소드 프레임 중 p>thr 비율
  * success_ep: 사람 판정 성공 에피소드에서 마지막 프레임 p (성공을 알아보는가)
장면 출처 run(=그 장면을 만든 정책)별로도 나눠 셈.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

RUNS = Path("/home/jin/research/runs")
CLF = Path("/home/jin/research/data/main_clf")


def load(name: str, device: str):
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    c = Classifier.from_pretrained(str(CLF / name / "train/checkpoints/005000/pretrained_model"))
    c.to(device).eval()
    keys = [k for k in c.config.input_features if k.startswith("observation.image")]
    return c, keys


@torch.inference_mode()
def probs(clf, keys, z, device, bs=256) -> np.ndarray:
    n = len(z["p"])
    out = []
    for s in range(0, n, bs):
        ims = [torch.from_numpy(z[k.split(".")[-1]][s:s + bs]).to(device).permute(0, 3, 1, 2).float() / 255.0
               for k in keys]
        out.append(clf.predict(ims).probabilities.reshape(-1).float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    key = {k["run_id"]: f"{k['condition']}_rep{k['replicate']}" for k in json.loads(Path(a.key).read_text())}
    clfs = sorted(key.values())
    # 장면 목록
    eps = []
    for r in a.runs:
        ev = json.load(open(sorted((RUNS / r).glob("eval_*.json"))[-1]))
        for e in ev["episodes"]:
            f = RUNS / r / "eval_media" / f"ep{e['i'] + 1:02d}_pos{e['position']}.npz"
            eps.append({"run": r, "scene_policy": key[r], "i": e["i"] + 1, "human": bool(e["human_success"]),
                        "file": f})
    res = {c: {} for c in clfs}
    for c in clfs:
        clf, keys = load(c, dev)
        for e in eps:
            z = np.load(e["file"])
            p = probs(clf, keys, z, dev)
            res[c][f"{e['run']}/ep{e['i']:02d}"] = p
            if c == key[e["run"]]:  # 자기 분류기: 평가 때 기록한 p와 맞는지 확인
                e["self_check_maxdiff"] = float(np.abs(p - z["p"]).max())
        del clf
        torch.cuda.empty_cache()
    table = {}
    for c in clfs:
        row = {"all": {}, "by_scene_policy": {}}
        groups = {"all": eps}
        for sp in sorted({e["scene_policy"] for e in eps}):
            groups[sp] = [e for e in eps if e["scene_policy"] == sp]
        for g, ge in groups.items():
            fail = [e for e in ge if not e["human"]]
            succ = [e for e in ge if e["human"]]
            ps = [res[c][f"{e['run']}/ep{e['i']:02d}"] for e in fail]
            d = {"fail_eps": len(fail), "fail_eps_fire": int(sum((p > a.thr).any() for p in ps)),
                 "fail_frames_fire": float(np.mean(np.concatenate(ps) > a.thr)) if ps else None,
                 "success_eps_last_p": [round(float(res[c][f"{e['run']}/ep{e['i']:02d}"][-1]), 3) for e in succ]}
            if g == "all":
                row["all"] = d
            else:
                row["by_scene_policy"][g] = d
        table[c] = row
    checks = {f"{e['run']}/ep{e['i']:02d}": e.get("self_check_maxdiff") for e in eps}
    Path(a.out).write_text(json.dumps({"thr": a.thr, "n_episodes": len(eps), "table": table,
                                       "self_check_maxdiff": max(v for v in checks.values() if v is not None)},
                                      indent=1))
    print("self-check max |p - recorded p|:", max(v for v in checks.values() if v is not None))
    print(f"{'classifier':26s} fail_eps_fire  frames>thr  | by scene policy (fire/fail eps)")
    for c in clfs:
        r = table[c]
        bys = "  ".join(f"{k.replace('_review25_random','B').replace('_full_review','A').replace('_vlm_only','C')}:"
                        f"{v['fail_eps_fire']}/{v['fail_eps']}" for k, v in r["by_scene_policy"].items())
        print(f"{c:26s} {r['all']['fail_eps_fire']:3d}/{r['all']['fail_eps']:<3d}      {r['all']['fail_frames_fire']:.4f}   | {bys}"
              f"  succ_last_p={r['all']['success_eps_last_p']}")


if __name__ == "__main__":
    main()
