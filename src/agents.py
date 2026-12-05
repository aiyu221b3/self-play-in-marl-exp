"""
actors and critics for the three agents, stored as stacked weights.
m -> models, b -> batch. agent order follows the env: t1, t2, mm
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import CFG, Config


Tensor = torch.Tensor


class BatchedLinear(nn.Module):
    """m independent linear layers applied in one bmm. x: (m, b, in)."""

    def __init__(
        self,
        models: int,
        in_features: int,
        out_features: int,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(models, in_features, out_features)
        )
        self.bias = nn.Parameter(torch.zeros(models, 1, out_features))

        with torch.no_grad():
            for m in range(models):
                w = torch.empty(out_features, in_features)
                nn.init.orthogonal_(w, gain)
                self.weight[m] = w.t()

    def forward(self, x: Tensor) -> Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


def make_mlp(
    models: int,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    out_gain: float,
) -> nn.Sequential:
    gain = math.sqrt(2.0)
    return nn.Sequential(
        BatchedLinear(models, in_dim, hidden_dim, gain),
        nn.Tanh(),
        BatchedLinear(models, hidden_dim, hidden_dim, gain),
        nn.Tanh(),
        BatchedLinear(models, hidden_dim, out_dim, out_gain),
    )


class Actors(nn.Module):
    """three decentralised policies. obs: (3, b, d) -> logits: (3, b, a)."""

    def __init__(self, cfg: Config = CFG) -> None:
        super().__init__()
        # small output gain starts the policy near uniform, entropy ~ ln(5)
        self.net = make_mlp(
            cfg.num_agents,
            cfg.obs_dim,
            cfg.hidden_dim,
            cfg.num_actions,
            out_gain=0.01,
        )

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs)

    def distribution(self, obs: Tensor) -> Categorical:
        return Categorical(logits=self.net(obs), validate_args=False)

    @torch.no_grad()
    def act(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """sample actions and their log-probs, both (3, b)."""
        dist = self.distribution(obs)
        actions = dist.sample()
        return actions, dist.log_prob(actions)

    @torch.no_grad()
    def greedy(self, obs: Tensor) -> Tensor:
        return self.net(obs).argmax(dim=-1)

    def evaluate(
        self,
        obs: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """log-prob of given actions and policy entropy, both (3, b)."""
        dist = self.distribution(obs)
        return dist.log_prob(actions), dist.entropy()


class LocalCritics(nn.Module):
    """ippo critics, each sees only its own observation. -> (3, b)."""

    def __init__(self, cfg: Config = CFG) -> None:
        super().__init__()
        self.net = make_mlp(
            cfg.num_agents,
            cfg.obs_dim,
            cfg.hidden_dim,
            1,
            out_gain=1.0,
        )

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs).squeeze(-1)


class CentralCritic(nn.Module):
    """mappo critic on the privileged state. state: (b, s) -> (3, b)."""

    def __init__(self, cfg: Config = CFG) -> None:
        super().__init__()
        self.net = make_mlp(
            1,
            cfg.state_dim,
            cfg.hidden_dim,
            cfg.num_agents,
            out_gain=1.0,
        )

    def forward(self, state: Tensor) -> Tensor:
        return self.net(state.unsqueeze(0)).squeeze(0).t()


@torch.no_grad()
def clip_grad_per_model_(
    params: Iterable[nn.Parameter],
    max_norm: float,
) -> Tensor:
    """clip the gradient norm of each stacked model separately. returns (m,) norms."""
    grads = [p.grad for p in params if p.grad is not None]
    squared = sum(g.square().sum(dim=tuple(range(1, g.ndim))) for g in grads)
    norms = squared.sqrt()
    scale = (max_norm / (norms + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale.view(-1, *([1] * (g.ndim - 1))))
    return norms