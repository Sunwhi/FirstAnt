import gymnasium as gym

class AntBouncePenalty(gym.Wrapper):
    def __init__(self, env, bounce_penalty = 0.5):
        super().__init__(env)
        self.bounce_penalty = bounce_penalty
        self.prev_z = None

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 1) 이번 스텝 z 높이 꺼내기
        current_z = obs[0]
        # 2) 이전 높이랑의 변화량 계산
        delta_z = current_z - self.prev_z if self.prev_z is not None else 0.0
        # 3) 변화량 → 페널티로 변환
        penalty = self.bounce_penalty * abs(delta_z)
        # 4) reward에서 페널티 빼기
        reward -= penalty
        # 5) 이번 높이를 "이전 높이"로 저장 (다음 스텝 대비)
        self.prev_z = current_z
        # 6) info에 페널티 기록 (§6 로그 규율)
        info['bounce_penalty'] = penalty

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_z = obs[0]
        return obs, info