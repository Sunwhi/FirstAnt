import gymnasium as gym
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from wrappers import AntBouncePenalty

EXP = "experiments/05_새실험이름"   # 새로 학습할 때마다 바꾸기

def make_env():
    e = gym.make("Ant-v5")
    return AntBouncePenalty(e, bounce_penalty=1.2,  x_speed_penalty=1.0)

def main():
    env = make_vec_env(
        make_env,
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
        #env_kwargs=dict(ctrl_cost_weight = 0.7)
        )
    env = VecNormalize(env, norm_obs=True, norm_reward=True)

    policy_kwargs = dict(
        log_std_init=-2,
        ortho_init=False,
        activation_fn=nn.ReLU,
        net_arch=dict(pi=[256, 256], vf=[256, 256])
    )

    model = PPO(
        "MlpPolicy",
        env, 
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        learning_rate=3e-4,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log="./runs/ppo_ant_zpen_x_velpen"
    )
     
    model.learn(total_timesteps=3000000)

    model.save(f"{EXP}/model")
    env.save(f"{EXP}/vec_normalize.pkl")

if __name__ == "__main__":
    main()



