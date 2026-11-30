"""A readable single-environment DQN baseline for Atari Breakout."""

from dataclasses import asdict
from pathlib import Path
import random
import time
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

from .config import DQNConfig, EnvConfig, PenaltyConfig
from .envs import make_env
from .logger import CSVLogger, load_checkpoint, save_checkpoint
from .networks import QNetwork
from .replay_buffer import ReplayBuffer


@torch.no_grad()
def compute_td_target(
    rewards: torch.Tensor,
    next_q_target: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
    next_q_online: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the one-step DQN target, optionally using Double DQN."""

    if next_q_online is None:
        next_values = next_q_target.max(dim=1).values
    else:
        next_actions = next_q_online.argmax(dim=1, keepdim=True)
        next_values = next_q_target.gather(1, next_actions).squeeze(1)
    return rewards + gamma * (1.0 - terminated) * next_values


def linear_epsilon(step: int, cfg: DQNConfig) -> float:
    """Linearly anneal epsilon, then hold it at ``eps_end``."""

    decay_steps = cfg.eps_fraction * cfg.total_steps
    if decay_steps <= 0:
        return float(cfg.eps_end)
    progress = min(max(step / decay_steps, 0.0), 1.0)
    return float(cfg.eps_start + progress * (cfg.eps_end - cfg.eps_start))


def train_dqn(
    env_cfg: EnvConfig,
    penalty: PenaltyConfig,
    cfg: DQNConfig,
    seed: int,
    out_dir,
    device=None,
    on_episode: Callable[[dict], None] | None = None,
) -> Path:
    """Train or resume DQN and return the final ``latest.pt`` path."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "latest.pt"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    env = make_env(env_cfg, penalty, seed)
    observation, reset_info = env.reset(seed=seed)
    observation = np.asarray(observation)

    online = QNetwork(env.action_space.n).to(device)
    target = QNetwork(env.action_space.n).to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    replay = ReplayBuffer(cfg.buffer_size, observation.shape, device)
    logger = CSVLogger(out_dir / "train_log.csv")

    step = 0
    episode = 0
    restored_wall_time = 0.0
    if checkpoint_path.exists():
        state = load_checkpoint(checkpoint_path)
        online.load_state_dict(state["model"])
        target.load_state_dict(state["target"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        episode = int(state["episode"])
        restored_wall_time = float(state.get("wall_time_s", 0.0))

    if step >= cfg.total_steps:
        env.close()
        return checkpoint_path

    start_step = step
    call_started = time.perf_counter()
    # Replay is not checkpointed, so resumed runs refill it before updating.
    learning_starts_at = start_step + cfg.learning_starts
    initial_lives = int(reset_info["lives"])
    episode_len = 0
    recent_losses: list[float] = []
    recent_mean_q: list[float] = []

    def elapsed_wall_time() -> float:
        return restored_wall_time + (time.perf_counter() - call_started)

    def checkpoint(current_step: int) -> None:
        save_checkpoint(
            checkpoint_path,
            model=online.state_dict(),
            target=target.state_dict(),
            optimizer=optimizer.state_dict(),
            step=current_step,
            episode=episode,
            wall_time_s=elapsed_wall_time(),
            config=asdict(cfg),
        )

    try:
        for step in range(start_step + 1, cfg.total_steps + 1):
            epsilon = linear_epsilon(step, cfg)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                obs_tensor = torch.as_tensor(observation[None], device=device)
                with torch.no_grad():
                    action = online(obs_tensor).argmax(dim=1).item()

            next_observation, reward, terminated, truncated, info = env.step(action)
            next_observation = np.asarray(next_observation)
            replay.add(observation, action, reward, next_observation, terminated)
            observation = next_observation
            episode_len += 1

            ready = step > learning_starts_at and len(replay) >= cfg.batch_size
            if ready and step % cfg.train_freq == 0:
                batch = replay.sample(cfg.batch_size)
                q_values = online(batch["obs"])
                chosen_q = q_values.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_target = target(batch["next_obs"])
                    next_q_online = (
                        online(batch["next_obs"]) if cfg.double_dqn else None
                    )
                    td_target = compute_td_target(
                        batch["rewards"],
                        next_q_target,
                        batch["terminated"],
                        cfg.gamma,
                        next_q_online,
                    )

                loss = F.smooth_l1_loss(chosen_q, td_target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
                optimizer.step()
                recent_losses.append(loss.item())
                recent_mean_q.append(q_values.detach().max(dim=1).values.mean().item())

            if step % cfg.target_update == 0:
                target.load_state_dict(online.state_dict())

            if terminated or truncated:
                episode += 1
                call_elapsed = time.perf_counter() - call_started
                row = {
                    "step": step,
                    "episode": episode,
                    "episode_raw_score": info["episode_raw_score"],
                    "episode_len": episode_len,
                    "lives_lost": initial_lives - int(info["lives"]),
                    "terminated": bool(terminated),
                    "epsilon": epsilon,
                    "loss": (
                        float(np.mean(recent_losses)) if recent_losses else ""
                    ),
                    "mean_q": (
                        float(np.mean(recent_mean_q)) if recent_mean_q else ""
                    ),
                    "wall_time_s": restored_wall_time + call_elapsed,
                    "steps_per_s": (step - start_step) / max(call_elapsed, 1e-12),
                }
                logger.log(row)
                if on_episode is not None:
                    on_episode(row)

                observation, reset_info = env.reset()
                observation = np.asarray(observation)
                initial_lives = int(reset_info["lives"])
                episode_len = 0
                recent_losses.clear()
                recent_mean_q.clear()

            if cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0:
                checkpoint(step)

        checkpoint(cfg.total_steps)
    finally:
        env.close()

    return checkpoint_path
