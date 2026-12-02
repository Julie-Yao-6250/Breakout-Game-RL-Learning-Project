"""Breakout environment with standard DQN preprocessing."""
import ale_py
import gymnasium as gym

gym.register_envs(ale_py)

FIRE = 1


class FireOnNewLife(gym.Wrapper):
    """Serve the ball after a reset or a lost life, and report lost lives.

    The game is NOT reset on life loss; info["life_lost"] only tells the learner
    to stop bootstrapping there.
    """

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(FIRE)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        self.lives = info["lives"]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        life_lost = info["lives"] < self.lives
        if life_lost and not (terminated or truncated):
            obs, extra, terminated, truncated, info = self.env.step(FIRE)
            reward += extra
        self.lives = info["lives"]
        info["life_lost"] = life_lost
        return obs, reward, terminated, truncated, info


def make_env(render_mode=None, video_dir=None):
    env = gym.make(
        "ALE/Breakout-v5",
        frameskip=1,                      # AtariPreprocessing does the skipping
        repeat_action_probability=0.0,    # no sticky actions (classic DQN setup)
        render_mode="rgb_array" if video_dir else render_mode,
    )
    if video_dir:
        env = gym.wrappers.RecordVideo(env, video_dir, episode_trigger=lambda _: True)
    # Innermost statistics = real, unclipped score of a full 5-life game.
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.AtariPreprocessing(
        env, noop_max=30, frame_skip=4, screen_size=84, grayscale_obs=True
    )
    env = FireOnNewLife(env)
    return gym.wrappers.FrameStackObservation(env, stack_size=4)
