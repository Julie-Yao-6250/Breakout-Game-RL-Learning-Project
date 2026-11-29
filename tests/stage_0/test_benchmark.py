"""Tests for src/benchmark.py (runtime throughput measurements)."""
from src.benchmark import estimate_dqn_hours, run_benchmark


def test_run_benchmark_reports_positive_rates():
    r = run_benchmark(device="cpu", env_steps=50, vec_envs=2, updates=3)
    for key in ["env_steps_per_s", "vec_env_steps_per_s", "act_forward_per_s",
                "dqn_updates_per_s", "ppo_minibatch_updates_per_s"]:
        assert r[key] > 0, key
    assert r["device"] == "cpu"


def test_estimate_dqn_hours_formula():
    # 1000 env steps/s, 1000 act forwards/s, 100 updates/s, train every 4 steps:
    # per step = 1/1000 + 1/1000 + 0.25/100 = 0.0045 s -> 1e6 steps = 4500 s = 1.25 h
    rates = {"env_steps_per_s": 1000, "act_forward_per_s": 1000, "dqn_updates_per_s": 100}
    assert abs(estimate_dqn_hours(rates, total_steps=1_000_000, train_freq=4) - 1.25) < 1e-9
