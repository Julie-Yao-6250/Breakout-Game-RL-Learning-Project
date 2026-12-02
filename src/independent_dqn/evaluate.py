"""Watch or score a trained agent.  python evaluate.py runs/breakout/best.pt --render"""
import argparse
import random

import numpy as np
import torch

from env import make_env
from model import QNetwork, greedy_action, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--render", action="store_true", help="show a game window")
    p.add_argument("--video", metavar="DIR", help="save MP4s here")
    p.add_argument("--seed", type=int, default=100)
    args = p.parse_args()

    random.seed(args.seed)
    device = pick_device()
    env = make_env(render_mode="human" if args.render else None, video_dir=args.video)
    env.action_space.seed(args.seed)
    q_net = QNetwork(env.action_space.n).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    q_net.load_state_dict(ckpt["model"])
    q_net.eval()

    scores = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            if random.random() < args.epsilon:
                action = env.action_space.sample()
            else:
                action = greedy_action(q_net, obs, device)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        scores.append(float(info["episode"]["r"]))
        print(f"episode {episode + 1}: {scores[-1]:.0f}")
    print(f"mean {np.mean(scores):.1f} | min {min(scores):.0f} | max {max(scores):.0f}")
    env.close()


if __name__ == "__main__":
    main()
