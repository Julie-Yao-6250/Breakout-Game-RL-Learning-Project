"""Record a trained agent playing Breakout to an .mp4 or .gif file (same idea as the CS 175 homework replays).

Usage (from the repository root):
    python tools/record_gameplay.py --checkpoint runs/dqn_penaltyx2_2M_seed2/latest.pt --algo dqn --out videos/dqn.mp4
    python tools/record_gameplay.py --checkpoint runs/ppo_baseline_2M_seed2/latest.pt --algo ppo --out videos/ppo.gif

The agent sees the usual preprocessed 84x84x4 observation; the video shows the full-colour 210x160 game screen,
one frame per agent step (= 4 game frames), so 15 fps plays at real game speed. The baseline reward is used and the
raw game score is reported.
"""

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import EnvConfig, PenaltyConfig  # noqa: E402
from src.envs import make_env  # noqa: E402
from src.logger import load_checkpoint  # noqa: E402
from src.networks import ActorCritic, QNetwork  # noqa: E402


def load_agent(checkpoint, algo, device):
    net = QNetwork(4) if algo == "dqn" else ActorCritic(4)
    state = load_checkpoint(checkpoint)
    weights = state["model"] if "model" in state else state            # training checkpoint or weights-only file
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()})
    return net.to(device).eval()


@torch.no_grad()
def record_episode(checkpoint, algo, out_path, env_cfg=None, seed=2026, epsilon=0.01, max_steps=27_000,
                   fps=15, device=None) -> dict:
    """Play one episode with a trained agent and save the game screen to `out_path` (.mp4 or .gif)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = load_agent(checkpoint, algo, device)
    env = make_env(env_cfg or EnvConfig(), PenaltyConfig(enabled=False), seed=seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    obs, info = env.reset(seed=seed)
    frames = [env.unwrapped.ale.getScreenRGB()]
    steps, terminated, truncated = 0, False, False
    try:
        while not (terminated or truncated) and steps < max_steps:
            x = torch.as_tensor(np.asarray(obs)[None], device=device)
            if algo == "dqn":
                action = int(rng.integers(4)) if rng.random() < epsilon else net(x).argmax(1).item()
            else:
                logits, _ = net(x)
                action = Categorical(logits=logits).sample().item()
            obs, _, terminated, truncated, info = env.step(action)
            frames.append(env.unwrapped.ale.getScreenRGB())
            steps += 1
    finally:
        env.close()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".gif":
        imageio.mimsave(out_path, frames, duration=1000 / fps, loop=0)
    else:
        # macro_block_size=1 keeps the native 160x210 size (not a multiple of 16) without resizing.
        imageio.mimsave(out_path, frames, fps=fps, macro_block_size=1)
    return {"raw_score": float(info["episode_raw_score"]), "steps": steps, "lives_left": int(info["lives"]),
            "terminated": bool(terminated), "truncated": bool(truncated)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="training checkpoint (latest.pt) or weights-only file")
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--out", default="videos/replay.mp4", help="output .mp4 or .gif")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epsilon", type=float, default=0.01, help="DQN random-action probability (ignored for PPO)")
    p.add_argument("--max-steps", type=int, default=27_000)
    p.add_argument("--fps", type=int, default=15)
    a = p.parse_args()
    info = record_episode(a.checkpoint, a.algo, a.out, seed=a.seed, epsilon=a.epsilon, max_steps=a.max_steps, fps=a.fps)
    print(f"saved {a.out}: raw score {info['raw_score']:.0f}, {info['steps']} agent steps, "
          f"lives left {info['lives_left']}, {'game over' if info['terminated'] else 'stopped early'}")


if __name__ == "__main__":
    main()
