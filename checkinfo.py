import gymnasium as gym

env = gym.make("Ant-v5")
obs, info = env.reset()
obs, reward, terminated, trucated, info = env.step(env.action_space.sample())

print("info 키들")
for k, v in info.items():
    print(f"{k}: {v}")

print(obs[:5])
env.close()