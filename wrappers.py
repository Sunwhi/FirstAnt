import gymnasium as gym

class AntBouncePenalty(gym.Wrapper):
    def __init__(self, env, bounce_penalty = 0.5, max_x_speed = 2.0, x_speed_penalty = 0.5):
        super().__init__(env)
        self.bounce_penalty = bounce_penalty
        self.prev_z = None

        self.x_speed_penalty = x_speed_penalty
        self.max_x_speed = max_x_speed

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 1) 이번 스텝 z 높이 꺼내기
        current_z = obs[0]
        # 2) 이전 높이랑의 변화량 계산
        delta_z = current_z - self.prev_z if self.prev_z is not None else 0.0
        # 3) 변화량 → 페널티로 변환
        bounce_penalty = self.bounce_penalty * abs(delta_z)

        # x 속도 페널티 계산
        x_vel_penalty = 0.0

        if(info["x_velocity"] > self.max_x_speed):
            x_vel_penalty = self.x_speed_penalty * (info["x_velocity"] - self.max_x_speed)

        # 4) reward에서 페널티 빼기
        reward -= bounce_penalty
        reward -= x_vel_penalty


        # 5) 이번 높이를 "이전 높이"로 저장 (다음 스텝 대비)
        self.prev_z = current_z


        # 6) info에 페널티 기록 (§6 로그 규율)
        info['bounce_penalty'] = bounce_penalty
        info['x_vel_penalty'] = x_vel_penalty

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_z = obs[0]
        return obs, info