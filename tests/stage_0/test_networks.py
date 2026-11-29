"""Tests for src/networks.py (Nature DQN CNN, Q-network, actor-critic)."""
import torch

from src.networks import ActorCritic, NatureCNN, QNetwork


def batch(b=3):
    return torch.randint(0, 256, (b, 4, 84, 84), dtype=torch.uint8)


def test_nature_cnn_feature_size():
    assert NatureCNN()(batch()).shape == (3, 512)


def test_nature_cnn_layer_spec():
    convs = [m for m in NatureCNN().modules() if isinstance(m, torch.nn.Conv2d)]
    spec = [(c.out_channels, c.kernel_size[0], c.stride[0]) for c in convs]
    assert spec == [(32, 8, 4), (64, 4, 2), (64, 3, 1)]  # Lecture 10, slide 6


def test_input_is_scaled_inside_network():
    net = NatureCNN()
    zeros = torch.zeros(1, 4, 84, 84, dtype=torch.uint8)
    full = torch.full((1, 4, 84, 84), 255, dtype=torch.uint8)
    # uint8 must be accepted directly (scaling /255 happens in forward).
    assert torch.isfinite(net(zeros)).all() and torch.isfinite(net(full)).all()


def test_qnet_output_shape():
    assert QNetwork(n_actions=4)(batch()).shape == (3, 4)


def test_actor_critic_shapes():
    logits, value = ActorCritic(n_actions=4)(batch())
    assert logits.shape == (3, 4)
    assert value.shape == (3,)


def test_actor_policy_starts_near_uniform():
    # Small-gain (0.01) orthogonal init on the policy head -> near-uniform start (Lecture 13, slide 18).
    torch.manual_seed(0)
    logits, _ = ActorCritic(n_actions=4)(batch(8))
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs, torch.full_like(probs, 0.25), atol=0.02)
