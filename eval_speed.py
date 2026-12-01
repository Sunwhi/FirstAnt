"""실험별 평균 x속도를 여러 시드로 평가 (영상 없이).

사용법: python eval_speed.py experiments/01_baseline
       python eval_speed.py            # experiments/ 아래 전부
"""
import glob
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from wrappers import AntBouncePenalty

N_SEEDS = 5
N_STEPS = 1000


def make_env():
    # 페널티는 관측에 영향을 주지 않으므로 평가 결과(속도)와 무관
    return AntBouncePenalty(gym.make("Ant-v5"))


def evaluate(exp):
    env = DummyVecEnv([make_env])
    env = VecNormalize.load(f"{exp}/vec_normalize.pkl", env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(f"{exp}/model", env=env, device="cpu")

    means = []
    for seed in range(N_SEEDS):
        env.seed(seed)
        obs = env.reset()
        speeds = []
        for _ in range(N_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, info = env.step(action)
            speeds.append(info[0]["x_velocity"])
        means.append(np.mean(speeds))

    env.close()
    per_seed = " ".join(f"{m:.2f}" for m in means)
    print(f"{exp}: 평균 {np.mean(means):.2f} ± {np.std(means):.2f}  (시드별: {per_seed})")


if __name__ == "__main__":
    targets = sys.argv[1:] or sorted(glob.glob("experiments/*"))
    for exp in targets:
        evaluate(exp.replace("\\", "/").rstrip("/"))
