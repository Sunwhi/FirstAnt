import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecVideoRecorder
from wrappers import AntBouncePenalty

def make_env():
    e = gym.make("Ant-v5", render_mode="rgb_array")
    return AntBouncePenalty(e)

def main():
    env = DummyVecEnv([make_env])
    env = VecNormalize.load("vec_normalize_zpenalty.pkl", env)
    env.training = False
    env.norm_reward = False

    model = PPO.load("ppo_ant_zpenalty", env=env)

    env = VecVideoRecorder(
        env, "videos/",
        record_video_trigger=lambda step: step == 0,
        video_length=1000,
        name_prefix="ant-eval-zpenalty",
    )

    obs = env.reset()
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

    env.close()

if __name__ == "__main__":
    main()