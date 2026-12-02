"""Train (Double) DQN on Atari Breakout.  Example: python train.py"""
import argparse
import csv
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from env import make_env
from model import QNetwork, greedy_action, pick_device
from replay_buffer import ReplayBuffer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=10_000_000,
                   help="agent steps (1 step = 4 game frames)")
    p.add_argument("--buffer-size", type=int, default=400_000,
                   help="about 7 KB of RAM per transition")
    p.add_argument("--learning-starts", type=int, default=80_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--train-freq", type=int, default=4)
    p.add_argument("--target-update", type=int, default=1_000, help="in agent steps")
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay-steps", type=int, default=1_000_000)
    p.add_argument("--vanilla", action="store_true", help="plain DQN instead of Double DQN")
    p.add_argument("--save-every", type=int, default=100_000)
    p.add_argument("--log-every", type=int, default=10_000)
    p.add_argument("--out", default="runs/breakout")
    p.add_argument("--resume", help="checkpoint to continue from")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def save(path, q_net, target_net, optimizer, step):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": q_net.state_dict(), "target": target_net.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step}, tmp)
    tmp.replace(path)   # an interrupted save cannot corrupt the old checkpoint


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device: {device}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env()
    env.action_space.seed(args.seed)
    n_actions = env.action_space.n

    q_net = QNetwork(n_actions).to(device)
    target_net = QNetwork(n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=args.lr, eps=1.5e-4)

    start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        q_net.load_state_dict(ckpt["model"])
        target_net.load_state_dict(ckpt["target"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = ckpt["step"]

    buffer = ReplayBuffer(args.buffer_size, seed=args.seed)

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(out / "tb")
    except ImportError:
        writer = None

    log_path = out / "episodes.csv"
    new_log = not log_path.exists()
    log_file = log_path.open("a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "score", "epsilon"])

    scores = deque(maxlen=100)
    best = -float("inf")
    obs, _ = env.reset(seed=args.seed)
    first = True
    loss = None
    last_time, last_step = time.time(), start
    step = start

    try:
        for step in range(start + 1, args.total_steps + 1):
            eps = max(args.eps_end,
                      1.0 + (args.eps_end - 1.0) * step / args.eps_decay_steps)
            # On resume the buffer is empty, so wait for it to refill
            warming_up = step - start <= args.learning_starts

            if random.random() < eps:
                action = env.action_space.sample()
            else:
                action = greedy_action(q_net, obs, device)

            next_obs, reward, terminated, truncated, info = env.step(action)
            buffer.add(obs[-1], action, np.sign(reward) - 0.001,        # THIS PENALIZES EACH TIME STEP!! NEW THING!
                       done=terminated or info["life_lost"], first=first)
            obs, first = next_obs, False

            if terminated or truncated:
                buffer.add(obs[-1], valid=False)
                score = float(info["episode"]["r"])
                scores.append(score)
                log.writerow([step, score, round(eps, 4)])
                log_file.flush()
                if writer:
                    writer.add_scalar("episode/score", score, step)
                # Keep the best model by 100-game training average
                if len(scores) == 100 and np.mean(scores) > best:
                    best = np.mean(scores)
                    save(out / "best.pt", q_net, target_net, optimizer, step)
                obs, _ = env.reset()
                first = True

            if not warming_up and step % args.train_freq == 0:
                s, a, r, s2, d = (torch.as_tensor(x, device=device)
                                  for x in buffer.sample(args.batch_size))
                with torch.no_grad():
                    if args.vanilla:
                        next_q = target_net(s2).max(dim=1).values
                    else:  # Double DQN: online net chooses, target net evaluates
                        best_a = q_net(s2).argmax(dim=1, keepdim=True)
                        next_q = target_net(s2).gather(1, best_a).squeeze(1)
                    target = r + args.gamma * next_q * (1.0 - d)
                q = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
                optimizer.step()

            if step % args.target_update == 0:
                target_net.load_state_dict(q_net.state_dict())

            if step % args.log_every == 0:
                now = time.time()   # speed since the previous log line
                sps = (step - last_step) / (now - last_time)
                last_time, last_step = now, step
                avg = np.mean(scores) if scores else float("nan")
                eta = (args.total_steps - step) / sps / 3600
                print(f"step {step:>9,} | avg score {avg:6.1f} | eps {eps:.3f} | "
                      f"{sps:5.0f} steps/s | ETA {eta:5.1f} h", flush=True)
                if writer:
                    writer.add_scalar("train/steps_per_second", sps, step)
                    if loss is not None:
                        writer.add_scalar("train/loss", loss.item(), step)

            if step % args.save_every == 0:
                save(out / "latest.pt", q_net, target_net, optimizer, step)
    except KeyboardInterrupt:
        print("\ninterrupted, saving checkpoint")
    finally:
        save(out / "latest.pt", q_net, target_net, optimizer, step)
        log_file.close()
        if writer:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
