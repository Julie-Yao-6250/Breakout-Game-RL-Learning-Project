"""Shared deterministic evaluation for trained Breakout agents."""

import numpy as np
import pandas as pd
import torch

from .config import EnvConfig, PenaltyConfig
from .envs import make_env
from .logger import load_checkpoint
from .networks import ActorCritic, QNetwork


def evaluate(
    model_path,
    algo,
    env_cfg: EnvConfig,
    n_episodes: int = 30,
    seed: int = 10_000,
    epsilon: float = 0.05,
    device=None,
) -> pd.DataFrame:
    """Evaluate a DQN or PPO checkpoint using unshaped game scores."""

    device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if algo == "dqn":
        model = QNetwork(4)
    elif algo == "ppo":
        model = ActorCritic(4)
    else:
        raise ValueError("algo must be 'dqn' or 'ppo'")

    model.load_state_dict(load_checkpoint(model_path)["model"])
    model.to(device).eval()

    numpy_rng = np.random.default_rng(seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(seed)
    rows = []

    with torch.no_grad():
        for episode in range(n_episodes):
            episode_seed = seed + episode
            env = make_env(env_cfg, PenaltyConfig(enabled=False), seed=episode_seed)
            try:
                observation, info = env.reset(seed=episode_seed)
                initial_lives = int(info["lives"])
                steps = 0
                terminated = truncated = False

                while not (terminated or truncated):
                    if algo == "dqn" and numpy_rng.random() < epsilon:
                        action = int(numpy_rng.integers(env.action_space.n))
                    else:
                        obs_tensor = torch.as_tensor(
                            np.asarray(observation), device=device
                        ).unsqueeze(0)
                        output = model(obs_tensor)
                        if algo == "dqn":
                            action = int(output.argmax(dim=1).item())
                        else:
                            logits, _ = output
                            probabilities = torch.softmax(logits.cpu(), dim=-1)
                            action = int(
                                torch.multinomial(
                                    probabilities, 1, generator=torch_rng
                                ).item()
                            )

                    observation, _, terminated, truncated, info = env.step(action)
                    steps += 1

                raw_score = float(info["episode_raw_score"])
                rows.append(
                    {
                        "episode": episode,
                        "seed": episode_seed,
                        "raw_score": raw_score,
                        "steps": steps,
                        "lives_lost": initial_lives - int(info["lives"]),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "cleared_board": bool(raw_score >= 432),
                    }
                )
            finally:
                env.close()

    columns = [
        "episode",
        "seed",
        "raw_score",
        "steps",
        "lives_lost",
        "terminated",
        "truncated",
        "cleared_board",
    ]
    return pd.DataFrame(rows, columns=columns)
