# hil-review: VLM 보조 라벨링에서 사람 검토를 얼마나 줄일 수 있을까?

> 2인 팀 연구 프로젝트 (2026.10–2026.12, **실험 완료**) · 정진환: 시스템 구축, 코드, 실험 진행 · 김광빈: 실험 설계, 검수

**연구 질문:** 로봇이 과제에 성공했는지를 판단하는 **보상 분류기(reward classifier)** 를 학습시키려면 "성공/실패" 라벨이 필요합니다.
이 라벨을 **로컬 VLM(이미지를 이해하는 AI 모델)** 이 먼저 달고 사람은 **일부만 검토**하면, 사람의 라벨링 시간을 얼마나 줄일 수 있을까요?
그리고 그렇게 해도 실제 로봇의 온라인 강화학습(HIL-SERL) 성공률이 유지될까요?
- 로봇: SO-101 + 카메라 2대(앞·손목) + 게임패드, RTX 5070 8GB 노트북
- 소프트웨어: LeRobot 커밋 `8c920c42` (수정 없이 사용), VLM Qwen3.5-4B (AWQ 4-bit)
- 과제: 물체를 집어서 용기에 넣기 (pick-and-place)

## 실제 로봇 데모 영상
썸네일을 누르면 영상(mp4)이 열립니다. 파일은 `media/demo/`에 있습니다.

| 영상 | 내용 |
|---|---|
| [![HIL-SERL 온라인 학습](media/demo/01_train.jpg)](media/demo/01_train.mp4) | **HIL-SERL 온라인 학습 (실시간, 91초).** 리셋 후 대기 → B로 시작 → 정책이 움직이다 막히면 사람이 RB로 개입. 오른쪽은 기록 화면, 게임패드 입력, actor 로그 |
| [![학습된 정책 평가](media/demo/02_eval.jpg)](media/demo/02_eval.mp4) | **학습된 정책 평가 (개입 없음, 36초).** 정책만 움직이고, 끝나면 사람이 실제 성공 여부를 S/F로 판정 |
| [![정책 혼자 성공](media/demo/03_success.jpg)](media/demo/03_success.mp4) | **정책이 스스로 성공한 유일한 장면 (17초).** 6 run, 평가 120번 중 1번 (run 4, 평가 9번). 큐브를 놓는 순간 분류기 p = 0.85 |
| [![보상 해킹](media/demo/04_reward_hacking.jpg)](media/demo/04_reward_hacking.mp4) | **보상 해킹 (0.5배속, 38초).** 큐브는 그대로 두고 빈 그리퍼를 상자 가장자리로 → 분류기가 성공으로 판정(가짜 성공) |
| [![시드 비교](media/demo/05_hacking_seeds.jpg)](media/demo/05_hacking_seeds.mp4) | **같은 장면, 다른 분류기 시드 (38초).** 시드 1001 분류기는 속고 시드 1000은 속지 않음 |
| [![VLM 라벨링](media/demo/06_vlm_labeling.jpg)](media/demo/06_vlm_labeling.mp4) | **VLM 보조 라벨링 (42초).** 키프레임마다 VLM 답의 확률 P(yes) ≥ 0.1이면 성공 라벨, 사람 검토에서 수정되는 예 |

## 최종 결과 (실제 로봇, 2026-12)
실제 SO-101에서 3조건 × 2반복 = **6 run**을 블라인드로 실행했습니다. run마다 HIL-SERL 온라인 학습 30,000 스텝(약 1.5시간), 마지막 체크포인트로 사람 개입 없이 20번 평가했습니다.
자세한 내용은 [`results/real/FINAL_REPORT.md`](results/real/FINAL_REPORT.md)에 있습니다.

| 항목 | 결과 |
|---|---|
| 사람 라벨링 시간 (시연 100개) | A 10.0분 · **B 3.1분 (A의 31%)** · C 0분 |
| 라벨 정확도 (A 대비) | B·C 모두 0.996–0.997, 분류기 검증 정확도 0.95–0.96 |
| 전체 에피소드 | 1,408 (학습 1,288 + 평가 120), 학습 환경 스텝의 59%를 사람이 조종 |
| 사람 개입 비율 변화 | 6 run 모두 감소 (학습 처음 1/5 → 마지막 1/5: 예 84% → 45%) |
| 평가 성공 (사람 판정) | A 0/40 · B 0/40 · C 1/40 → **6 run, 120번 중 정책 혼자 성공 1번** |
| 평가 가짜 성공 (보상 해킹) | A 26/40 · B 0/40 · C 2/40 |
| 교차 검사 (run 5 해킹 장면 20개) | 시드 1001 분류기는 A 18 · B 9 · C 10개에 속음, 시드 1000 분류기는 모두 0개 |

**결론**
1. VLM 보조 라벨링으로 사람 라벨링 시간을 **69–100% 줄였고**, 라벨 품질은 거의 같았습니다. (연구 질문 ① 달성)
2. 이 학습량에서는 모든 조건의 평가 성공률이 바닥(0–5%)이라, 강화학습이 똑같이 잘 되는지(연구 질문 ②)는 **판단할 수 없었습니다.**
3. 가장 큰 문제는 **보상 해킹**이었고, 해킹 취약성은 라벨 조건이 아니라 **분류기 시드**를 따라갔습니다. 가장 많이 속은 분류기가 오프라인 정확도는 가장 높았습니다(0.964).
4. 원인 분석: 학습량 부족, 희소 보상과 긴 과제, 보상 해킹, 사람 의존(개입 59%), 실시간 제어 지연(actor CPU 3–9 Hz).

## 비교하는 세 가지 조건
| 조건 | 사람이 검토하는 양 | 최종 라벨 |
|---|---|---|
| A | 전체의 100% | 사람 라벨 |
| B | 25% (무작위로 고른 에피소드) | 검토한 것은 사람 라벨, 나머지는 VLM 라벨 |
| C | 0% (VLM만 사용) | VLM 라벨 |

25%는 기본적으로 **에피소드 수** 기준이고, **사람 시간** 기준(`budget_unit: seconds`)으로도 비교할 수 있습니다.

## 무엇을 할 수 있나
| 단계 | 명령 | 어디서 |
|---|---|---|
| 합성 데이터로 실험 전체 실행 | `hilreview run --config configs/synthetic_base.yaml` | 어디서나 |
| 검토 도구 연습 | `hilreview make-demo-data` 후 `hilreview review ...` | 맥/노트북 |
| 에피소드 단위 데이터 나누기를 고정 | `hilreview split` | 어디서나 |
| VLM 라벨 제안 받기 (로컬 서버) | `hilreview vlm-label` | 노트북 |
| 사람 검토 / 블라인드 평가 라벨링 | `hilreview review --purpose pool_review / audit` | 맥/노트북 |
| A/B/C 조건 계산, 사람 시간, 라벨 품질, 라벨 파일 내보내기 | `hilreview run --config configs/files_template.yaml --export-labels` | 어디서나 |
| LeRobot 데이터 변환 / 보상 데이터셋 / 점수 계산 | `hilreview export-keyframes / build-reward-dataset / score` | 노트북 |
| 블라인드 실행 순서표 만들기 | `hilreview schedule` | 어디서나 |
| 실제 로봇 실행 중 에피소드 결과 기록 (글자 2개) | `hilreview log-episodes` | 노트북 |
| 로컬 VLM 서버 점검 (연결, 응답, 확신 점수, 속도) | `hilreview vlm-check` | 노트북 |
| 실제 로봇 결과 요약 | `hilreview online-summary` | 어디서나 |

`hilreview` 명령 중에 로봇을 움직이는 것은 없습니다. 로봇은 다음으로만 움직입니다: HIL-SERL 학습은 LeRobot의 `lerobot.rl.learner`와, 리셋 후 대기 기능을 붙인 `scripts/actor_wait.py`(LeRobot actor를 감싼 것)로 실행하고, 평가는 `scripts/eval_policy.py`로 실행합니다.

## 설치와 테스트
테스트만 직접 돌려 보려면:
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,review]"
pytest -q                                          # 테스트 175개
hilreview run --config configs/synthetic_base.yaml # 결과: results/synthetic/synthetic_base/report.md
```

## 먼저 읽을 문서 (모두 한국어)
- `results/real/FINAL_REPORT.md`: **최종 보고서 (실제 로봇 결과)**
- `START_HERE_KO.md`: 설치 3단계
- `docs/용어집.md`: 어려운 용어 풀이 (먼저 보시는 것을 추천합니다)
- `PROJECT_STATUS.md`: 지금 어디까지 했는지, 다음에 할 일
- `docs/LAPTOP_CHECKS.md`: 노트북에서 할 일 (단계별)
- `docs/PROTOCOL.md`: 실험 계획서 v0.2, 2026-10-20 사용자 승인 (조건, 순서, 지표, 통계, 예비 실험)
- `docs/PROTOCOL_결정_초안.md`: 계획서 빈칸에 대해 승인된 값과 그때 함께 바뀐 것 (기록용)
- `docs/LABEL_DEFINITION.md`: "성공/실패/애매함/무효"의 정확한 뜻
- `docs/RESOURCE_ESTIMATES.md`: 필요한 시간·표본 수 **추정치**. 요점: 비용 대부분은 라벨링이 아니라 로봇 실험입니다.
- `docs/VLM_SERVER_GUIDE.md`: 12GB GPU + 빠듯한 RAM에서 Qwen3-VL을 띄우는 방법 (미검증)
- `DECISIONS.md`(설계 결정과 이유), `LIMITATIONS.md`(한계와 미검증 사항), `docs/RELATED_WORK.md`(관련 연구)
- `docs/COMMIT_MAP.md`: 2026-10-20 작성자 변경(→ gawbi) 전후의 커밋 번호 대응표

## 폴더 구조
```
src/hilreview/
  data/        데이터 형식(에피소드, 키프레임, VLM 제안, 검토 기록), 파일 읽기/쓰기, 데이터 나누기, 합성 데이터 생성
  labeling/    VLM 질문문/응답 해석, 가짜 VLM, 로컬 VLM 서버 연결, 조건별 최종 라벨 만들기
  review/      검토 대상 고르기 규칙, 가짜 검토자, 사람용 검토 도구, 연습 데이터
  evaluation/  지표 계산(신뢰구간, 부트스트랩, 일치도), 가짜 성공 종료 재현, 사람 시간, 실제 로봇 결과
  models/      합성 실험용 대체 분류기(로지스틱 회귀), 임계값 고르기
  experiments/ 설정 파일, 실험 실행기, 리포트, 블라인드 실행 순서표
  robot/       가짜 로봇 환경, 하드웨어 승인 장치, LeRobot 연결 코드(미검증)
configs/       synthetic_base.yaml, synthetic_strategies.yaml, files_template.yaml (실제 데이터용 틀)
scripts/       setup_on_laptop.sh(설치), check_env_laptop.sh / check_env_mac.sh(읽기 전용 점검), sample_size.py(표본 수 계산), power_seeds.py(시드 수준 검정력 추정)
tests/         테스트 175개
results/real/  실제 로봇 결과 (FINAL_REPORT.md, run별 리포트, online/ 요약)
results/synthetic/  합성 데이터 결과 (프로그램 점검용)
media/demo/    실제 로봇 데모 영상
```

## 언어 안내
문서는 한국어입니다. 코드, 명령어, 파일 이름은 실행에 필요하므로 영어로 둡니다.
예전 영어 문서는 git 기록(커밋 `72b872c`)에 남아 있습니다.
