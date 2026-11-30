"""A readable vectorized PPO-Clip baseline for Atari Breakout."""

from dataclasses import asdict
from pathlib import Path
import random
import time
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

from .config import EnvConfig, PenaltyConfig, PPOConfig
from .envs import make_vec_env
from .logger import CSVLogger, load_checkpoint, save_checkpoint
from .networks import ActorCritic


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE independently for each environment in a rollout."""

    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(next_value)
    for step in reversed(range(rewards.shape[0])):
        following_value = next_value if step == rewards.shape[0] - 1 else values[step + 1]
        nonterminal = 1.0 - dones[step]
        delta = rewards[step] + gamma * following_value * nonterminal - values[step]
        next_advantage = delta + gamma * gae_lambda * nonterminal * next_advantage
        advantages[step] = next_advantage
    return advantages, advantages + values


def bootstrap_truncated_rewards(
    rewards: torch.Tensor,
    truncated: torch.Tensor,
    final_values: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Add the final-state value for time-limit truncated transitions."""

    return rewards + gamma * final_values * truncated


def clipped_surrogate(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    clip_coef: float,
) -> torch.Tensor:
    """Return PPO's clipped policy objective for each sample."""

    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef) * advantage
    return torch.min(unclipped, clipped)


def _vector_info_item(infos: dict, key: str, index: int):
    """Read one item from Gymnasium's dict-of-arrays vector info format."""

    if key not in infos:
        return None
    mask = infos.get(f"_{key}")
    if mask is not None and not bool(mask[index]):
        return None
    value = infos[key]
    if isinstance(value, dict):
        result = {}
        for child_key, child_value in value.items():
            if child_key.startswith("_"):
                continue
            child_mask = value.get(f"_{child_key}")
            if child_mask is None or bool(child_mask[index]):
                result[child_key] = child_value[index]
        return result
    return value[index]


def train_ppo(
    env_cfg: EnvConfig,
    penalty: PenaltyConfig,
    cfg: PPOConfig,
    seed: int,
    out_dir,
    device=None,
    on_episode: Callable[[dict], None] | None = None,
) -> Path:
    """Train or resume PPO and return the final ``latest.pt`` path."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "latest.pt"
    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = cfg.total_steps // batch_size
    final_step = num_updates * batch_size

    envs = make_vec_env(
        env_cfg,
        penalty,
        seed,
        cfg.num_envs,
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    model = ActorCritic(envs.single_action_space.n).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    logger = CSVLogger(out_dir / "train_log.csv")

    step = 0
    episode = 0
    completed_updates = 0
    restored_wall_time = 0.0
    if checkpoint_path.exists():
        state = load_checkpoint(checkpoint_path)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        episode = int(state["episode"])
        completed_updates = int(state["update"])
        restored_wall_time = float(state.get("wall_time_s", 0.0))

    call_started = time.perf_counter()
    start_step = step

    def elapsed_wall_time() -> float:
        return restored_wall_time + (time.perf_counter() - call_started)

    def checkpoint() -> None:
        save_checkpoint(
            checkpoint_path,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            step=step,
            episode=episode,
            update=completed_updates,
            wall_time_s=elapsed_wall_time(),
            config=asdict(cfg),
        )

    if step >= final_step:
        if not checkpoint_path.exists():
            checkpoint()
        envs.close()
        return checkpoint_path

    observation, _ = envs.reset(seed=seed)
    next_observation = torch.as_tensor(observation, device=device)
    episode_lengths = np.zeros(cfg.num_envs, dtype=np.int64)
    diagnostics = {
        "approx_kl": "",
        "clip_frac": "",
        "entropy": "",
        "explained_var": "",
        "lr": "",
    }

    observations = torch.empty(
        (cfg.num_steps,) + tuple(next_observation.shape), dtype=torch.uint8, device=device
    )
    actions = torch.empty((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
    log_probs = torch.empty((cfg.num_steps, cfg.num_envs), device=device)
    rewards = torch.empty((cfg.num_steps, cfg.num_envs), device=device)
    dones = torch.empty((cfg.num_steps, cfg.num_envs), device=device)
    values = torch.empty((cfg.num_steps, cfg.num_envs), device=device)

    try:
        for update in range(completed_updates + 1, num_updates + 1):
            if cfg.anneal_lr:
                fraction = 1.0 - (update - 1.0) / num_updates
                optimizer.param_groups[0]["lr"] = fraction * cfg.lr

            previous_step = step
            for rollout_step in range(cfg.num_steps):
                observations[rollout_step] = next_observation
                with torch.no_grad():
                    logits, value = model(next_observation)
                    distribution = Categorical(logits=logits)
                    action = distribution.sample()

                actions[rollout_step] = action
                log_probs[rollout_step] = distribution.log_prob(action)
                values[rollout_step] = value

                next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
                step += cfg.num_envs
                episode_lengths += 1
                done = np.logical_or(terminated, truncated)

                reward_tensor = torch.as_tensor(reward, dtype=torch.float32, device=device)
                bootstrap_mask = np.logical_and(truncated, np.logical_not(terminated))
                if bootstrap_mask.any():
                    indices = np.flatnonzero(bootstrap_mask)
                    final_observations = []
                    for index in indices:
                        final_obs = _vector_info_item(infos, "final_obs", int(index))
                        if final_obs is None:
                            final_obs = _vector_info_item(infos, "final_observation", int(index))
                        if final_obs is None:
                            raise RuntimeError("Gymnasium did not provide a truncated final observation")
                        final_observations.append(np.asarray(final_obs))
                    final_batch = torch.as_tensor(np.stack(final_observations), device=device)
                    with torch.no_grad():
                        _, truncated_values = model(final_batch)
                    all_final_values = torch.zeros(cfg.num_envs, device=device)
                    all_final_values[torch.as_tensor(indices, device=device)] = truncated_values
                    reward_tensor = bootstrap_truncated_rewards(
                        reward_tensor,
                        torch.as_tensor(bootstrap_mask, dtype=torch.float32, device=device),
                        all_final_values,
                        cfg.gamma,
                    )

                rewards[rollout_step] = reward_tensor
                dones[rollout_step] = torch.as_tensor(done, dtype=torch.float32, device=device)
                next_observation = torch.as_tensor(next_obs, device=device)

                for index in np.flatnonzero(done):
                    final_info = _vector_info_item(infos, "final_info", int(index))
                    if final_info is None:
                        raise RuntimeError("Gymnasium did not provide final_info for a finished episode")
                    episode += 1
                    call_elapsed = time.perf_counter() - call_started
                    row = {
                        "step": step,
                        "episode": episode,
                        "episode_raw_score": final_info["episode_raw_score"],
                        "episode_len": int(episode_lengths[index]),
                        "lives_lost": 5 - int(final_info["lives"]),
                        "terminated": bool(terminated[index]),
                        **diagnostics,
                        "wall_time_s": elapsed_wall_time(),
                        "steps_per_s": (step - start_step) / max(call_elapsed, 1e-12),
                    }
                    logger.log(row)
                    if on_episode is not None:
                        on_episode(row)
                    episode_lengths[index] = 0

            with torch.no_grad():
                _, next_value = model(next_observation)
                advantages, returns = compute_gae(
                    rewards, values, dones, next_value, cfg.gamma, cfg.gae_lambda
                )

            flat_observations = observations.reshape((-1,) + observations.shape[2:])
            flat_actions = actions.reshape(-1)
            flat_log_probs = log_probs.reshape(-1)
            flat_advantages = advantages.reshape(-1)
            flat_returns = returns.reshape(-1)
            flat_values = values.reshape(-1)
            indices = np.arange(batch_size)
            minibatch_size = batch_size // cfg.num_minibatches
            update_kls = []
            update_clip_fracs = []
            update_entropies = []

            for _ in range(cfg.update_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    minibatch = indices[start : start + minibatch_size]
                    logits, new_values = model(flat_observations[minibatch])
                    distribution = Categorical(logits=logits)
                    new_log_prob = distribution.log_prob(flat_actions[minibatch])
                    entropy = distribution.entropy()
                    log_ratio = new_log_prob - flat_log_probs[minibatch]
                    ratio = log_ratio.exp()
                    minibatch_advantages = flat_advantages[minibatch]
                    if cfg.norm_adv:
                        minibatch_advantages = (
                            minibatch_advantages - minibatch_advantages.mean()
                        ) / (minibatch_advantages.std(unbiased=False) + 1e-8)

                    policy_loss = -clipped_surrogate(
                        ratio, minibatch_advantages, cfg.clip_coef
                    ).mean()
                    value_loss = 0.5 * (
                        (new_values - flat_returns[minibatch]) ** 2
                    ).mean()
                    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy.mean()

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        update_kls.append(((ratio - 1.0) - log_ratio).mean().item())
                        update_clip_fracs.append(
                            ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
                        )
                        update_entropies.append(entropy.mean().item())

            return_variance = torch.var(flat_returns, unbiased=False)
            if return_variance.item() == 0.0:
                explained_variance = float("nan")
            else:
                residual_variance = torch.var(flat_returns - flat_values, unbiased=False)
                explained_variance = (1.0 - residual_variance / return_variance).item()
            diagnostics = {
                "approx_kl": float(np.mean(update_kls)),
                "clip_frac": float(np.mean(update_clip_fracs)),
                "entropy": float(np.mean(update_entropies)),
                "explained_var": explained_variance,
                "lr": optimizer.param_groups[0]["lr"],
            }

            completed_updates = update
            if cfg.checkpoint_every > 0 and (
                step // cfg.checkpoint_every > previous_step // cfg.checkpoint_every
            ):
                checkpoint()

        checkpoint()
        return checkpoint_path
    finally:
        envs.close()
