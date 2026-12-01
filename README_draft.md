# FirstAnt — Ant 보상 설계 실험 (PPO)

MuJoCo `Ant-v5`에서 PPO로 보행을 학습시키면서, **보상 항을 바꿔 걸음걸이를 자연스럽게 만들 수 있는지** 확인한 실험 기록입니다.

## 결론

보상 페널티(몸통 튕김, 속도 상한)를 추가·조정해도 [관찰한 내용: 예) 튕김은 줄었지만 다리를 끄는 등 다른 부자연스러운 동작이 나타남].
→ **보상 조정만으로는 "자연스러운 보행"을 정의하기 어렵다**고 판단했고, 다음 단계로 레퍼런스 모션 기반 방법(DeepMimic, AMP)을 공부하고 있습니다.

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

| # | 바꾼 것 | 체크포인트 | 평균 x속도 | 관찰 | 영상 |
|---|---|---|---|---|---|
| 1 | 기본 보상 (baseline) | `ppo_ant1.zip` | [0.82] | [점차 위로 통통 튀면서 나아간다. ] | ![](media/ant1.gif) |
| 2 | `ctrl_cost_weight` 0.5 → 0.7 | `ppo_ant2.zip` | [2.0] | [위로 통통 튀는 횟수가 늘어나고 뒷다리를 거의 사용하지 않는다.] | ![](media/ant2.gif) |
| 3 | 몸통 튕김 페널티 추가 (매 스텝 `0.5 × abs(Δz)`) | `ppo_ant_zpenalty.zip` | [2.12 ] | [튕김이 줄어들었다. 빠르고 움직임이 자연스럽지는 않다.] | ![](media/zpenalty.gif) |
| 4 | 튕김 페널티 1.2 + x속도 상한 페널티 (2.0 m/s 초과분 × 1.0) | `ppo_ant_zpen_x_velpen.zip` | [1.54 ] | [속도는 느려졌지만 다시 통통 튀고 뒷다리도 거의 사용하지 않는다.] | ![](media/zpen_xvel.gif) |

- 페널티 구현: [`wrappers.py`](wrappers.py)의 `AntBouncePenalty`
- 평균 x속도: `test_ant1.py`로 1000 스텝 평가 (deterministic)
- 2번은 1번 대비 ctrl_cost만 변경, 3번은 1번 대비 튕김 페널티만 추가, 4번은 3번에서 이어짐 (ctrl_cost는 모두 기본값 0.5, 2번 제외)

## 실행

```bash
pip install -r requirements.txt
python ant1.py        # 학습
python test_ant1.py   # 평가 + 영상 저장 (videos/)
```

## 다음 단계

직접 설계한 사족 캐릭터(MJCF)로 넘어가 PD 제어 기반 목표 추종 → Unreal Engine 이식 → 적대적 모방 학습(AMP) 순서로 진행할 계획입니다.
