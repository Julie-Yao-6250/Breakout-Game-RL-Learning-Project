"""Train and watch a PPO agent on Atari Breakout (Gymnasium + Stable-Baselines3).

Install:
    pip install "stable-baselines3[extra]" "gymnasium" "ale-py>=0.9"

Usage:
    python ppo_breakout.py train
    python ppo_breakout.py train --timesteps 100000                  # quick smoke test
    python ppo_breakout.py train --resume runs/breakout/checkpoints/ppo_2000000_steps.zip
    python ppo_breakout.py train --brick-values --outdir runs/bricks  # higher rows worth more
    python ppo_breakout.py train --time-penalty 0.001 --outdir runs/fast  # incentivize scoring sooner please!!
    python ppo_breakout.py eval  --model runs/breakout/best/best_model.zip
    python ppo_breakout.py play  --model runs/breakout/best/best_model.zip
"""
import argparse
import csv
from pathlib import Path

import ale_py
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecEnvWrapper,
    VecFrameStack,
    VecTransposeImage,
)

# Registers the Atari environments. Kept at module level so that
# subprocess workers register them too.
gym.register_envs(ale_py)

# NoFrameskip because SB3's AtariWrapper does the frame skipping itself.
ENV_ID = "BreakoutNoFrameskip-v4"


class ScaleReward(VecEnvWrapper):
    """Shrinks rewards while keeping their ratios (7-point brick -> 1.0)."""

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        return obs, rewards / 7.0, dones, infos


class TimePenalty(VecEnvWrapper):
    """Subtracts a small cost from every agent step, so slow scoring pays less."""

    def __init__(self, venv, penalty):
        super().__init__(venv)
        self.penalty = penalty

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        return obs, rewards - self.penalty, dones, infos


def make_env(n_envs, seed, subprocess=False, render=False, brick_values=False,
             time_penalty=0.0):
    """Standard Atari preprocessing: no-op starts, frame skip 4, 84x84 grayscale,
    life loss ends a training episode, FIRE on reset, reward clipping, 4-frame stack.

    The Monitor wrapper sits *underneath* these, so logged scores are real,
    unclipped, full-game scores.
    """
    env = make_atari_env(
        ENV_ID,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=SubprocVecEnv if subprocess else None,
        env_kwargs={"render_mode": "human"} if render else None,
        wrapper_kwargs={"clip_reward": not brick_values},
    )
    if brick_values:
        env = ScaleReward(env)
    if time_penalty:
        # Applied after clipping/scaling so the small value is preserved.
        env = TimePenalty(env, time_penalty)
    env = VecFrameStack(env, n_stack=4)
    return VecTransposeImage(env)  # HWC -> CHW for PyTorch


def linear_schedule(initial):
    """Anneal from `initial` to 0 over the course of training."""
    def schedule(progress_remaining):
        return progress_remaining * initial
    return schedule


def train(args):
    out = Path(args.outdir)
    env = make_env(
        args.n_envs, args.seed, subprocess=True, brick_values=args.brick_values,
        time_penalty=args.time_penalty,
    )
    eval_env = make_env(1, args.seed + 1000)

    try:
        import tensorboard  # noqa: F401
        tb_dir = str(out / "tensorboard")
    except ImportError:
        tb_dir = None

    if args.resume:
        model = PPO.load(args.resume, env=env, device=args.device, tensorboard_log=tb_dir)
        # --timesteps is the overall target, so the schedules stay consistent.
        steps = args.timesteps - model.num_timesteps
        if steps <= 0:
            raise SystemExit(
                f"Model already has {model.num_timesteps} steps; raise --timesteps."
            )
    else:
        model = PPO(
            "CnnPolicy",
            env,
            learning_rate=linear_schedule(2.5e-4),
            n_steps=128,          # per environment, per update
            batch_size=256,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=linear_schedule(0.1),
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            seed=args.seed,
            device=args.device,
            tensorboard_log=tb_dir,
            verbose=1,
        )
        steps = args.timesteps

    # Callback frequencies count vectorized steps, hence the division by n_envs.
    callbacks = [
        CheckpointCallback(
            save_freq=max(500_000 // args.n_envs, 1),
            save_path=str(out / "checkpoints"),
            name_prefix="ppo",
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=str(out / "best"),
            log_path=str(out / "eval"),
            eval_freq=max(250_000 // args.n_envs, 1),
            n_eval_episodes=10,
            deterministic=False,  # Breakout policies can stall when greedy
        ),
    ]

    try:
        model.learn(
            total_timesteps=steps,
            callback=callbacks,
            reset_num_timesteps=not args.resume,
        )
    except KeyboardInterrupt:
        print("Interrupted; saving current model.")
    finally:
        model.save(out / "final_model")
        print(f"Saved {out / 'final_model.zip'}")
        env.close()
        eval_env.close()


def evaluate(args, render=False):
    if not Path(args.model).is_file():
        found = sorted(str(f) for f in Path(args.outdir).rglob("*.zip"))
        raise SystemExit(
            f"No model file at {args.model}\n"
            "Pass one with --model. Found: " + (", ".join(found) or "none")
        )
    print(f"Loading {args.model}")
    env = make_env(1, args.seed, render=render)
    model = PPO.load(args.model, device=args.device)
    # Uses the Monitor statistics, so each episode is a full game (all lives).
    scores, lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=args.episodes,
        deterministic=False,
        return_episode_rewards=True,
    )
    env.close()
    print("Scores:", scores)
    print(f"Mean: {sum(scores) / len(scores):.1f}  Max: {max(scores):.0f}")
    # Lengths are raw emulator frames; the game runs at 60 frames per second.
    minutes = sum(lengths) / 60 / 60
    print(f"Points per game-minute: {sum(scores) / minutes:.1f}")


def plot(args): # plot the evaluation (didn't end up using this in the presentation bc i liked google sheets more)
    import matplotlib.pyplot as plt
    import numpy as np

    runs = args.runs or [args.outdir]
    plotted = False
    rows = []
    for run in runs:
        f = Path(run) / "eval" / "evaluations.npz"
        if not f.is_file():
            print(f"No evaluation data at {f}")
            continue
        d = np.load(f)
        steps, res = d["timesteps"], d["results"]  # res: (evals, episodes)
        mean, std = res.mean(axis=1), res.std(axis=1)
        rows += [
            (str(run), int(t), round(float(m), 2), round(float(sd), 2),
             float(r.min()), float(r.max()))
            for t, m, sd, r in zip(steps, mean, std, res)
        ]
        plt.plot(steps, mean, label=str(run))
        plt.fill_between(steps, mean - std, mean + std, alpha=0.2)
        print(f"{run}: best mean {mean.max():.1f} at {steps[mean.argmax()]:,} steps, "
              f"latest {mean[-1]:.1f}")
        plotted = True
    if not plotted:
        raise SystemExit("Nothing to plot.")
    with open("scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "timesteps", "mean_score", "std", "min_score", "max_score"])
        w.writerows(rows)
    print("Saved scores.csv")
    plt.xlabel("Training timesteps")
    plt.ylabel("Mean game score (10 games per point)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("scores.png", dpi=150, bbox_inches="tight")
    print("Saved scores.png")
    plt.show()


def main():
    p = argparse.ArgumentParser(description="PPO for Atari Breakout")
    p.add_argument("mode", choices=["train", "eval", "play", "plot"])
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--outdir", default="runs/breakout")
    p.add_argument("--brick-values", action="store_true",
                   help="train on real brick points instead of clipped rewards")
    p.add_argument("--time-penalty", type=float, default=0.0,
                   help="training cost per agent step, e.g. 0.001 (0 = off)")
    p.add_argument("--runs", nargs="+", help="plot: run folders to draw together")
    p.add_argument("--resume", help="checkpoint to continue training from")
    p.add_argument("--model", default="runs/breakout/best/best_model.zip")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = p.parse_args()

    if args.mode == "plot":
        plot(args)
    elif args.mode == "train":
        train(args)
    else:
        evaluate(args, render=args.mode == "play")


if __name__ == "__main__":
    main()