"""Build the Canvas submission bundle `project/` (and `project.zip`) from the trained runs.

Usage (from the repository root):  python tools/make_submission.py

The bundle follows the CS 175 final-report instructions: a README with one line per file, a notebook
`project.ipynb` that runs in under a minute from pre-trained models, its executed `project.html`,
data files of at most 5 MB in total, and all project code in `src/`.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.logger import load_checkpoint  # noqa: E402
from src.networks import ActorCritic, QNetwork  # noqa: E402

BUNDLE = ROOT / "project"
RESULTS = ROOT / "results" / "main_runs"
DATA_FILES = ["summary.csv", "eval_per_run.csv", "eval_episodes.csv", "penalty_strength.csv", "eval_epsilon_sensitivity.csv",
              "learning_curves.png", "rq1_dqn_vs_ppo.png", "rq2_penalty.png",
              "rq3_penalty_strength.png", "rq3_strength_curves.png", "rq4_penalty_dqn_vs_ppo.png", "penalty_strength_dqn_vs_ppo.csv"]
SIZE_LIMIT_MB = 5.0


def export_model_fp16(checkpoint_path, out_path) -> Path:
    """Save only the network weights of a training checkpoint, in half precision (about 3.4 MB)."""
    state = load_checkpoint(checkpoint_path)["model"]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, out_path)
    return out_path


def load_model_fp16(path, algo):
    """Load a half-precision export back into a float32 QNetwork ("dqn") or ActorCritic ("ppo")."""
    net = QNetwork(4) if algo == "dqn" else ActorCritic(4)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.eval()


def folder_size_mb(folder) -> float:
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6


def best_run(condition_prefix: str) -> Path:
    """Run directory of the seed with the highest mean evaluation score for one condition."""
    import pandas as pd
    per_run = pd.read_csv(RESULTS / "eval_per_run.csv")
    names = {"dqn_penalty_2M": "DQN penalty", "dqn_baseline_2M": "DQN baseline", "ppo_baseline_2M": "PPO baseline"}
    rows = per_run[per_run.condition == names[condition_prefix]]
    seed = int(rows.sort_values("raw_score").iloc[-1]["seed_run"])
    return ROOT / "runs" / f"{condition_prefix}_seed{seed}"


def notebook_cells():
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": s.strip("\n").splitlines(True)})
    md(r"""
# CS 175 Final Project — DQN vs PPO and Reward Penalties on Atari Breakout

Julie Yao, Nathan Lyum. This notebook demonstrates the project in under a minute on a CPU: it loads the
results of the offline training runs, shows the main figures, and plays Breakout with a trained agent.
Training code is in `src/`; full experiments are in the project repository's `notebooks/`.
""")
    code(r"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from IPython.display import Image, display
from src.config import EnvConfig, PenaltyConfig
from src.envs import make_env
from tools_min import load_model_fp16
T0 = time.time()
""")
    md("## 1. Results summary (evaluation on unseen episodes, raw game score)")
    code(r"""
summary = pd.read_csv("data/summary.csv", index_col=0)
display(summary.round(2))
""")
    md("## 2. Learning curves and comparisons")
    code(r"""
for name in ["learning_curves.png", "rq1_dqn_vs_ppo.png", "rq4_penalty_dqn_vs_ppo.png"]:
    if Path("data", name).exists():
        display(Image(filename=str(Path("data", name)), width=850))
""")
    md(r"""
## 3. Where the agents do well and poorly

The best and worst evaluation episodes of each condition (30 unseen episodes per trained run).
""")
    code(r"""
ep = pd.read_csv("data/eval_episodes.csv")
cols = ["condition", "seed_run", "episode", "raw_score", "steps"]
display(ep.sort_values("raw_score").groupby("condition").head(1)[cols].rename(columns={"raw_score": "worst score"}))
display(ep.sort_values("raw_score").groupby("condition").tail(1)[cols].rename(columns={"raw_score": "best score"}))
""")
    md(r"""
## 4. A trained DQN agent (with penalties) playing Breakout

Loads the half-precision weights of the best DQN-penalty run and plays one episode (ε = 0.05) with the
standard game reward, capped at 1,500 agent steps to keep the notebook fast.
""")
    code(r"""
net = load_model_fp16("models/dqn_penalty_best.pt", "dqn")
env = make_env(EnvConfig(), PenaltyConfig(enabled=False), seed=12_345)
obs, info = env.reset(seed=12_345)
rng, frames, done, steps = np.random.default_rng(0), [], False, 0
while not done and steps < 1500:
    if rng.random() < 0.05:
        action = int(rng.integers(4))
    else:
        with torch.no_grad():
            action = net(torch.as_tensor(np.asarray(obs)[None])).argmax(1).item()
    obs, _, terminated, truncated, info = env.step(action)
    done, steps = terminated or truncated, steps + 1
    if steps % 250 == 0:
        frames.append(env.unwrapped.ale.getScreenRGB())
env.close()
print(f"raw score {info['episode_raw_score']:.0f} after {steps} agent steps; lives left {info['lives']}")
fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 3.4))
for ax, f, i in zip(np.atleast_1d(axes), frames, range(1, len(frames) + 1)):
    ax.imshow(f); ax.set_title(f"step {250 * i}"); ax.axis("off")
plt.tight_layout(); plt.show()
print(f"notebook run time: {time.time() - T0:.1f} s")
""")
    return cells


TOOLS_MIN = '''"""Minimal loader for the half-precision models shipped with the submission."""
import torch
from src.networks import ActorCritic, QNetwork


def load_model_fp16(path, algo):
    net = QNetwork(4) if algo == "dqn" else ActorCritic(4)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.eval()
'''

README = """CS 175 Final Project: DQN vs PPO and reward penalties on Atari Breakout (Julie Yao, Nathan Lyum)

project.ipynb                 Demo notebook (runs in under 1 minute on CPU): results, figures, a trained agent playing
project.html                  Executed copy of project.ipynb with all outputs
tools_min.py                  Loader for the half-precision model weights used by project.ipynb
requirements.txt              Python packages needed to run the notebook and the code in src/
models/dqn_penalty_best.pt    Half-precision weights of the best DQN agent trained with reward penalties
data/summary.csv              Evaluation summary per condition (raw score, episode length, points per step, training time)
data/eval_per_run.csv         Evaluation metrics per trained run (30 unseen episodes each)
data/eval_episodes.csv        Every evaluation episode of every trained run
data/penalty_strength.csv     Evaluation and training scores as a function of penalty strength
data/eval_epsilon_sensitivity.csv  DQN evaluation at epsilon 0.01 vs 0.05 and final training score per run
data/learning_curves.png      Training curves (mean and range over seeds) for DQN, DQN with penalties, and PPO
data/rq1_dqn_vs_ppo.png       DQN vs PPO: evaluation scores and training time
data/rq2_penalty.png          DQN baseline vs DQN with penalties: score, episode length, scoring rate
data/rq3_penalty_strength.png Evaluation score and scoring rate versus penalty strength
data/rq3_strength_curves.png  DQN training curves for each penalty strength
data/rq4_penalty_dqn_vs_ppo.png  Training and evaluation score versus penalty strength, DQN and PPO
data/penalty_strength_dqn_vs_ppo.csv  The numbers behind rq4_penalty_dqn_vs_ppo.png
src/config.py                 Configuration dataclasses (environment, penalties, DQN, PPO)
src/envs.py                   Shared ALE/Breakout-v5 environment factory and preprocessing
src/reward_wrappers.py        Reward clipping and life-loss, game-over and time penalties; raw-score logging
src/networks.py               Nature-DQN encoder, Q-network and actor-critic network
src/replay_buffer.py          uint8 experience replay buffer for DQN
src/dqn.py                    DQN training loop (replay, target network, Huber loss, epsilon-greedy)
src/ppo.py                    PPO-Clip training loop with GAE and parallel environments
src/evaluate.py               Evaluation of trained agents on unseen episodes with the raw game score
src/logger.py                 CSV logging and checkpoint save/load
src/benchmark.py              Runtime throughput benchmark (local machine vs Google Colab)
"""


def main():
    t0 = time.time()
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "src").mkdir(parents=True)
    for f in sorted((ROOT / "src").glob("*.py")):
        shutil.copy2(f, BUNDLE / "src" / f.name)
    shutil.copy2(ROOT / "requirements.txt", BUNDLE / "requirements.txt")
    (BUNDLE / "tools_min.py").write_text(TOOLS_MIN, encoding="utf-8")
    (BUNDLE / "data").mkdir()
    for name in DATA_FILES:
        if (RESULTS / name).exists():
            shutil.copy2(RESULTS / name, BUNDLE / "data" / name)
    export_model_fp16(best_run("dqn_penalty_2M") / "latest.pt", BUNDLE / "models" / "dqn_penalty_best.pt")

    nb = {"cells": notebook_cells(), "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)",
          "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    (BUNDLE / "project.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=120", "project.ipynb"], cwd=BUNDLE, check=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "project.ipynb"], cwd=BUNDLE, check=True)
    (BUNDLE / "README.txt").write_text(README, encoding="utf-8")

    data_mb = folder_size_mb(BUNDLE / "data") + folder_size_mb(BUNDLE / "models")
    print(f"data + models: {data_mb:.2f} MB (limit {SIZE_LIMIT_MB} MB)")
    if data_mb > SIZE_LIMIT_MB:
        print("WARNING: data files exceed the 5 MB limit; drop eval_episodes.csv or figures")
    archive = shutil.make_archive(str(ROOT / "project"), "zip", root_dir=ROOT, base_dir="project")
    print(f"wrote {Path(archive).name} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
