"""Throughput benchmark used to compare runtimes (local machine vs Google Colab)."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import EnvConfig, PenaltyConfig
from .envs import make_env, make_vec_env
from .networks import ActorCritic, QNetwork


def _rate(count: int, start: float) -> float:
    return count / (time.perf_counter() - start)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run_benchmark(device: str = "cpu", env_steps: int = 2000, vec_envs: int = 8, updates: int = 200) -> dict:
    """Measure environment and network throughput on `device`.

    Returns steps or updates per second for: a single environment, a synchronous vector of
    `vec_envs` environments, single-observation action selection, DQN minibatch updates
    (batch 32), and PPO minibatch updates (batch 256).
    """
    rng = np.random.default_rng(0)
    results = {"device": device}

    env = make_env(EnvConfig(), PenaltyConfig(), seed=0)
    env.reset(seed=0)
    start = time.perf_counter()
    for _ in range(env_steps):
        _, _, terminated, truncated, _ = env.step(int(rng.integers(4)))
        if terminated or truncated:
            env.reset()
    results["env_steps_per_s"] = _rate(env_steps, start)
    env.close()

    venv = make_vec_env(EnvConfig(), PenaltyConfig(), seed=0, num_envs=vec_envs)
    venv.reset(seed=0)
    n = max(1, env_steps // vec_envs)
    start = time.perf_counter()
    for _ in range(n):
        venv.step(rng.integers(4, size=vec_envs))      # vector envs auto-reset finished episodes
    results["vec_env_steps_per_s"] = _rate(n * vec_envs, start)
    venv.close()

    qnet, target = QNetwork(4).to(device), QNetwork(4).to(device)
    optimizer = torch.optim.Adam(qnet.parameters(), lr=1e-4)

    single = torch.randint(0, 256, (1, 4, 84, 84), dtype=torch.uint8, device=device)
    with torch.no_grad():
        for _ in range(10):                              # warm-up: exclude CUDA/cuDNN initialisation
            qnet(single).argmax(1).item()
    _sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(updates):
            qnet(single).argmax(1).item()                # .item() forces a device sync, as in real acting
    results["act_forward_per_s"] = _rate(updates, start)

    obs = torch.randint(0, 256, (32, 4, 84, 84), dtype=torch.uint8, device=device)
    actions = torch.randint(0, 4, (32,), device=device)
    qnet(obs).sum().backward(); target(obs)              # warm-up for the batch-32 kernels
    optimizer.zero_grad()
    _sync(device)
    start = time.perf_counter()
    for _ in range(updates):
        with torch.no_grad():
            y = 0.99 * target(obs).max(1).values
        q = qnet(obs).gather(1, actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    _sync(device)
    results["dqn_updates_per_s"] = _rate(updates, start)

    ac = ActorCritic(4).to(device)
    optimizer = torch.optim.Adam(ac.parameters(), lr=2.5e-4)
    obs = torch.randint(0, 256, (256, 4, 84, 84), dtype=torch.uint8, device=device)
    sum(t.sum() for t in ac(obs)).backward()             # warm-up for the batch-256 kernels
    optimizer.zero_grad()
    _sync(device)
    start = time.perf_counter()
    for _ in range(max(1, updates // 4)):
        logits, value = ac(obs)
        loss = logits.logsumexp(-1).mean() + value.pow(2).mean()   # stand-in loss with PPO's compute cost
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    _sync(device)
    results["ppo_minibatch_updates_per_s"] = _rate(max(1, updates // 4), start)
    return results


def estimate_dqn_hours(rates: dict, total_steps: int, train_freq: int = 4) -> float:
    """Estimated wall-clock hours for DQN: one env step and one action forward per agent step,
    plus one minibatch update every `train_freq` steps."""
    per_step = (1 / rates["env_steps_per_s"] + 1 / rates["act_forward_per_s"]
                + (1 / train_freq) / rates["dqn_updates_per_s"])
    return total_steps * per_step / 3600
