import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecVideoRecorder
from wrappers import AntBouncePenalty

EXP = "experiments/04_zpen_xvel"   # 평가할 실험만 바꾸면 됨

def make_env():
    e = gym.make("Ant-v5", render_mode="rgb_array")
    return AntBouncePenalty(e)

def main():
    env = DummyVecEnv([make_env])
    env = VecNormalize.load(f"{EXP}/vec_normalize.pkl", env)
    env.training = False
    env.norm_reward = False

    model = PPO.load(f"{EXP}/model", env=env)

    env = VecVideoRecorder(
        env, "videos/",
        record_video_trigger=lambda step: step == 0,
        video_length=1000,
        name_prefix=EXP.split("/")[-1],    
        )

    env.seed(0)
    obs = env.reset()

    speeds = []
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = env.step(action)
        speed = info[0]["x_velocity"]
        speeds.append(speed)

    speeds = np.array(speeds)
    print(f"평균: {np.mean(speeds):.2f}")
    print(f"최대: {np.max(speeds):.2f}")
    print(f"최소: {np.min(speeds):.2f}")
    print(f"상위 10%: {np.percentile(speeds, 90):.2f}")

    env.close()

if __name__ == "__main__":
    main()