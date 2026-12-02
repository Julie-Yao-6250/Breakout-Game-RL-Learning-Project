# Breakout-Game-RL-Learning-Project

Comparing **Deep Q-Networks (DQN)** and **Proximal Policy Optimization (PPO)** on Atari Breakout, and measuring how **reward penalties** (life loss, game over, time) change agent behavior compared with the standard clipped game reward.

CS 175 (Reinforcement Learning), UC Irvine, Fall 2026 — Julie Yao, Nathan Lyum.

## Research questions

1. **Algorithm comparison:** Under the same environment and the same number of environment interactions, how do DQN and PPO compare in raw game score, learning efficiency, stability across seeds, and compute cost?
2. **Reward shaping:** Does adding life-loss, game-over, and time penalties to the standard reward improve real gameplay (raw ALE score, lives lost, episode length), or only the shaped training return?

## Environment

| Setting | Value |
|---|---|
| Environment | `ALE/Breakout-v5` (Gymnasium + ale-py) |
| Actions | 4: `NOOP`, `FIRE`, `RIGHT`, `LEFT` |
| Sticky actions | `repeat_action_probability = 0.25` |
| Preprocessing | Frame skip 4 (max-pooled), 84×84 grayscale, stack of 4 frames, up to 30 no-op starts |
| Episode end | All lives lost (`terminated`) or 27,000 agent steps / 108,000 frames (`truncated`) |
| Training reward (baseline) | Game reward clipped to {−1, 0, +1} |
| Training reward (penalty) | Clipped reward + time penalty per step + life-loss penalty + game-over penalty |
| Evaluation metric | Raw, unclipped ALE game score |

## Repository structure

| Path | Description |
|---|---|
| `src/config.py` | Configuration dataclasses for the environment and reward penalties |
| `src/envs.py` | Shared environment factory used by both DQN and PPO |
| `src/reward_wrappers.py` | Reward clipping and configurable penalties; logs the raw game score |
| `src/networks.py` | Nature-DQN convolutional encoder, Q-network, and actor-critic network |
| `src/replay_buffer.py` | Memory-efficient (uint8) experience replay buffer for DQN |
| `src/logger.py` | CSV training logs and atomic checkpoint save/load |
| `src/dqn.py` | DQN training loop (experience replay, target network, Huber loss, ε-greedy; optional Double DQN) with checkpoint/resume |
| `src/ppo.py` | PPO-Clip training loop with GAE, 8 parallel environments, truncation bootstrapping and checkpoint/resume |
| `src/evaluate.py` | Shared evaluation of DQN and PPO checkpoints on unseen episodes with the raw game score |
| `src/benchmark.py` | Environment and network throughput benchmark for comparing runtimes |
| `tools/record_gameplay.py` | Records a trained agent playing Breakout to an .mp4 or .gif file |
| `tools/make_submission.py` | Builds the Canvas submission bundle `project/` and `project.zip` from the trained runs |
| `tests/stage_0/` – `tests/stage_4/` | Unit tests grouped by project stage (see [Tests](#tests)) |
| `notebooks/00_Foundation_Walkthrough.ipynb` | Step-by-step verification of the shared components on real gameplay |
| `notebooks/01_DQN_Training.ipynb` | DQN baseline: 500k-step pilot training, learning curves, ε = 0.05 evaluation |
| `notebooks/02_PPO_Training.ipynb` | PPO baseline: 500k-step pilot, PPO diagnostics, evaluation, comparison with the DQN pilot |
| `notebooks/03_Main_Results.ipynb` | Main experiment: learning curves over seeds, evaluation, DQN vs PPO, and the reward-penalty comparison |
| `notebooks/99_Runtime_Benchmark.ipynb` | Runtime comparison (local machine vs Google Colab) and training-time estimates |
| `results/dqn_pilot/train_log_seed0.csv` | Per-episode training log of the DQN pilot run |
| `results/ppo_pilot/train_log_seed0.csv` | Per-episode training log of the PPO pilot run |
| `results/main_runs/` | Main-run training logs, evaluation episodes, per-run and summary tables, and figures |
| `results/runtime_benchmark/runtime_benchmark.csv` | Throughput of the local machine and Google Colab (CPU and GPU) |

## Setup

```bash
pip install -r requirements.txt
pytest -q tests
```

`requirements.txt` installs the CUDA 12.8 build of PyTorch for local NVIDIA GPUs. All notebooks also run on Google Colab (GPU runtime recommended); on Colab they locate the project through Google Drive or, if not found there, clone this repository.

| Runtime | Environment steps/s | DQN updates/s | Estimated DQN time, 2M steps |
|---|---|---|---|
| Local, RTX 4060 Laptop GPU | 1,786 | 384 | 0.9 h |
| Google Colab, T4 GPU | 994 | 210 | 1.5 h |
| Google Colab, CPU only | 272 | 17 | 11.0 h |

## Record gameplay

```bash
python tools/record_gameplay.py --checkpoint runs/dqn_baseline_2M_seed1/latest.pt --algo dqn --out videos/dqn.mp4
```

Use `--algo ppo` for PPO checkpoints and a `.gif` extension for an animated GIF. Videos play at real game speed (15 agent steps per second).

## Tests

Tests are grouped by project stage. Run everything with `pytest -q tests`, or one stage with `pytest -q tests/stage_0`. All tests run on CPU in under 15 seconds.

**Stage 0 — shared foundation (`tests/stage_0/`, 30 tests)**

| File | What it verifies |
|---|---|
| `test_envs.py` | Environment contract: 4 actions, `(4, 84, 84)` uint8 observations, sticky actions 0.25, a single 4-frame skip, episode step cap, vectorized environments |
| `test_reward_wrappers.py` | Reward clipping to {−1, 0, +1}; time, life-loss and game-over penalties added after clipping; no game-over penalty on truncation; raw score kept in `info` |
| `test_networks.py` | Nature-DQN layer sizes, Q-network and actor-critic output shapes, near-uniform initial PPO policy |
| `test_replay_buffer.py` | uint8 storage, FIFO overwrite, aligned minibatch sampling, CSV logging, checkpoint save/load |
| `test_benchmark.py` | Throughput benchmark output and the DQN training-time estimate formula |

**Stage 1 — DQN baseline (`tests/stage_1/`, 10 tests)**

| File | What it verifies |
|---|---|
| `test_dqn.py` | TD targets reproduce the worked examples of CS 175 Lecture 10 (DQN 4.465, Double DQN 2.98); no bootstrapping from terminal states; linear ε schedule; default hyper-parameters; training writes logs and checkpoints, reports truncated episodes separately, and resumes without restarting the step count |

**Stage 2 — PPO baseline (`tests/stage_2/`, 13 tests)**

| File | What it verifies |
|---|---|
| `test_ppo.py` | Default hyper-parameters; same-step autoreset of vectorized environments; GAE against a hand computation, bootstrapping at the rollout end and no credit across episode ends; value bootstrapping for truncated episodes; the clipped objective reproduces the worked table of CS 175 Lecture 13 with zero gradient on clipped samples; training logs, checkpoints and resume |

**Stage 3 — evaluation (`tests/stage_3/`, 5 tests)**

| File | What it verifies |
|---|---|
| `test_evaluate.py` | DQN and PPO checkpoints evaluate with the expected columns; a policy that never fires ends by truncation and is never counted as a game over; evaluation is reproducible for a fixed seed; board-clear flag |

**Stage 4 — submission bundle and recording tools (`tests/stage_4/`, 6 tests)**

| File | What it verifies |
|---|---|
| `test_submission.py` | Half-precision model export reproduces the network outputs, keeps only the weights, and the bundle size check |
| `test_record.py` | Gameplay recording to .gif and .mp4 for DQN and PPO agents: one video frame per agent step, native 210×160 screen, step cap |

## Results

**Main experiment:** every run trains for 2M agent steps (8M frames). Evaluation uses 30 unseen episodes per trained run and the raw game score (DQN ε = 0.05; PPO samples its policy). Penalty strength ×1 = life loss −1.0, game over −2.0, time −0.001 per step.

| Condition | Seeds | Final training score, last 100 episodes (std) | Evaluation raw score (std over seeds) | Evaluation, DQN ε = 0.01 | Episode length (steps) | Training time per run |
|---|---|---|---|---|---|---|
| DQN, baseline reward | 5 | 32.5 (2.1) | 30.6 (5.7) | 34.9 | 920 | 1.4 h |
| DQN, penalties ×0.5 | 3 | 34.3 (4.4) | 29.8 (6.7) | 33.8 | 884 | 1.3 h |
| DQN, penalties ×1 | 5 | 37.6 (2.9) | 31.7 (6.7) | 36.4 | 910 | 1.2 h |
| DQN, penalties ×2 | 3 | **38.0** (1.2) | 30.1 (1.6) | **42.6** | 910 | 1.3 h |
| PPO, baseline reward | 3 | 25.0 (1.0) | 26.5 (1.9) | – | 818 | **0.7 h** |
| PPO, penalties ×0.5 | 3 | 31.4 (3.3) | 30.8 (1.5) | – | 923 | 0.8 h |
| PPO, penalties ×1 | 3 | 27.3 (10.2) | 27.0 (10.9) | – | 859 | 0.7 h |
| PPO, penalties ×2 | 3 | 28.4 (0.8) | 28.9 (2.7) | – | 969 | 0.7 h |

- **DQN vs PPO:** at equal environment steps DQN scores higher (final training score p = 0.001; evaluation p = 0.19) by keeping the ball in play longer; both score at the same rate per step. PPO trains in about half the time and varies least across seeds.
- **Reward penalties (DQN):** the penalties raise the training score (×1 vs baseline p = 0.013; strength trend ANOVA p = 0.034) without lowering the raw score, but the gain does not carry over to evaluation of the final weights (×1 vs baseline p = 0.79; ×2 at ε = 0.01 p = 0.20).
- **Penalties on PPO:** no significant overall effect of strength (ANOVA p = 0.56 training, p = 0.79 evaluation), but every ×0.5 and ×2 seed trains above the best baseline seed and ×0.5 improves evaluation (p = 0.036, uncorrected); one ×1 seed failed to learn.
- Welch t-tests on per-seed means; no correction for multiple comparisons. Details in `notebooks/03_Main_Results.ipynb`.

![Training curves](results/main_runs/learning_curves.png)

![Penalty strength, DQN vs PPO](results/main_runs/rq4_penalty_dqn_vs_ppo.png)


**Pilot runs** (baseline reward, seed 0, 500k agent steps each, RTX 4060):

| | DQN | PPO |
|---|---|---|
| Mean raw score, first episodes (untrained) | 1.3 | 1.4 |
| Mean raw score, last 100 training episodes | 15.6 | 8.4 |
| Evaluation raw score (10 unseen episodes) | 16.5 ± 7.6 | 10.2 ± 3.2 |
| Training speed (agent steps/s) | 425 | 829 |
| Wall-clock time | 20 min | 10 min |

DQN uses ε = 0.05-greedy actions for evaluation; PPO samples from its stochastic policy.

## Project status

- [x] Environment audit
- [x] Shared foundation: environment factory, reward shaping, networks, replay buffer, logging
- [x] DQN baseline implementation and 500k-step pilot
- [x] DQN main runs (baseline and penalty ×1, 5 seeds; penalty ×0.5 and ×2, 3 seeds; 2M steps each)
- [x] PPO baseline implementation and 500k-step pilot
- [x] PPO main runs (3 seeds × 2M steps)
- [x] Reward penalty experiments (DQN)
- [x] Evaluation and analysis
- [x] Penalty-strength sweep and extra seeds
- [x] Penalty-strength sweep on PPO
- [ ] Submission bundle, final report and presentation

## References

- V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature* 518, 529–533 (2015).
- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347 (2017).
- M. C. Machado et al., "Revisiting the Arcade Learning Environment," *JAIR* 61 (2018).
- S. Huang et al., "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms," *JMLR* 23 (2022).
- Arcade Learning Environment documentation: https://ale.farama.org/
