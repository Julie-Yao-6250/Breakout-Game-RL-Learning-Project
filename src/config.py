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


@dataclass
class DQNConfig:
    """Hyperparameters for the Stage 1 DQN baseline."""

    # CleanRL dqn_atari.py defaults; the 100k buffer fits Colab memory.
    total_steps: int = 2_000_000
    lr: float = 1e-4
    gamma: float = 0.99
    buffer_size: int = 100_000
    batch_size: int = 32
    learning_starts: int = 80_000
    train_freq: int = 4
    target_update: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_fraction: float = 0.10
    double_dqn: bool = False
    max_grad_norm: float = 10.0
    checkpoint_every: int = 100_000


@dataclass
class PPOConfig:
    """Hyperparameters for the Stage 2 PPO baseline."""

    # CleanRL ppo_atari.py defaults; Lecture 13 slide 16.
    total_steps: int = 2_000_000
    num_envs: int = 8
    num_steps: int = 128
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    checkpoint_every: int = 100_000
