# FirstAnt — Ant 보상 설계 실험 (PPO)

MuJoCo `Ant-v5`에서 PPO로 보행을 학습시키면서, **보상 항을 바꿔 걸음걸이를 자연스럽게 만들 수 있는지** 확인한 실험 기록입니다.

## 결론

보상 항을 하나 고치면 다른 부자연스러움이 나타났습니다. 제어 비용을 올리자 튕김이 늘고 뒷다리를 거의 쓰지 않게 되었고, 튕김 페널티로 튕김을 줄이자 움직임이 빨라졌지만 여전히 자연스럽지 않았으며, 여기에 속도 상한을 더하자 튕김과 뒷다리 미사용이 다시 나타났습니다.
→ **페널티 조합만으로는 "자연스러운 보행"을 정의하기 어렵다**고 판단했고, 다음 단계로 레퍼런스 모션 기반 방법(DeepMimic, AMP)을 공부하고 있습니다.

## 공통 설정

모든 실험에서 아래 설정은 고정했습니다.

| 항목 | 값 |
|---|---|
| 환경 | Gymnasium `Ant-v5` (MuJoCo) |
| 알고리즘 | Stable-Baselines3 PPO, MlpPolicy (pi/vf 256×256, ReLU) |
| 병렬 환경 | 8 (SubprocVecEnv) + VecNormalize (obs, reward) |
| 학습량 | 3M steps |
| 하이퍼파라미터 | n_steps 2048, batch 64, epochs 10, γ 0.99, λ 0.95, clip 0.2, lr 3e-4 |

## 실험

| # | 바꾼 것 | 폴더 | 평균 x속도 (m/s) | 관찰 |
|---|---|---|---|---|
| 1 | 기본 보상 (baseline) | [`01_baseline`](experiments/01_baseline) | 1.39 ± 0.12 | 점차 위로 통통 튀면서 나아간다. |
| 2 | `ctrl_cost_weight` 0.5 → 0.7 (추정, 학습 설정 기록 누락) | [`02_ctrl_cost`](experiments/02_ctrl_cost) | 1.97 ± 0.05 | 위로 통통 튀는 횟수가 늘어나고 뒷다리를 거의 사용하지 않는다. |
| 3 | 몸통 튕김 페널티 추가 (매 스텝 `0.5 × abs(Δz)`) | [`03_zpenalty`](experiments/03_zpenalty) | 2.13 ± 0.14 | 튕김이 줄어들었다. 빠르지만 네 다리의 움직임이 여전히 조화롭지 않다. |
| 4 | 튕김 페널티 0.5 → 1.2 + x속도 상한 페널티 추가 (2.0 m/s 초과분 × 1.0) | [`04_zpen_xvel`](experiments/04_zpen_xvel) | 1.30 ± 0.47 | 속도는 느려졌지만 다시 통통 튀고 뒷다리도 거의 사용하지 않는다. |

- 2번은 1번 대비 `ctrl_cost_weight`만 변경, 3번은 1번 대비 튕김 페널티만 추가, 4번은 3번에서 이어짐 (4번은 두 가지를 동시에 변경)
- 2번의 설정은 기록이 남아 있지 않으나, 1번 대비 토크 사용량(행동 제곱합)이 약 40% 적은 것으로 보아 ctrl_cost_weight를 높인 실험으로 추정함
- 페널티 구현: [`wrappers.py`](wrappers.py)의 `AntBouncePenalty`
- 평균 x속도: [`eval_speed.py`](eval_speed.py)로 시드 5개 × 1000 스텝 평가 (deterministic), 평균 ± 표준편차

## 실행

```bash
pip install -r requirements.txt
python ant1.py         # 학습 (파일 위쪽 EXP에 저장할 폴더 이름 지정)
python test_ant1.py    # 영상 저장 (파일 위쪽 EXP에 평가할 실험 폴더 지정)
python eval_speed.py   # 전체 실험 속도 평가
```

## 다음 단계

직접 설계한 사족 캐릭터(MJCF)로 넘어가 PD 제어 기반 목표 추종 → Unreal Engine 이식 → 적대적 모방 학습(AMP) 순서로 진행할 계획입니다.
→ [Leaper](https://github.com/Sunwhi/Leaper)
