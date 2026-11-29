"""Small configuration objects shared by the Phase 0 components."""

from dataclasses import dataclass


@dataclass
class EnvConfig:
    """Atari environment settings measured in agent decision steps."""

    env_id: str = "ALE/Breakout-v5"
    sticky: float = 0.25
    frame_skip: int = 4
    screen_size: int = 84
    stack: int = 4
    noop_max: int = 30
    max_episode_steps: int = 27_000


@dataclass
class PenaltyConfig:
    """Optional reward-shaping penalties applied after reward clipping."""

    enabled: bool = False
    life_loss: float = -1.0
    game_over: float = -2.0
    time_step: float = -0.001
