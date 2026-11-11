import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

try:
    from .config import CFG, DEV
except ImportError:
    from config import CFG, DEV


def ortho_init(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    # orthogonal init keeps gradients alive in deep rl 
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Net(nn.Module):
    """decoupled actor-critic mlp so mappo has zero dead critic params"""

    def __init__(
        self,
        obs_dim: int = CFG.obs_dim,
        hidden_dim: int = CFG.hidden_dim,
        num_actions: int = CFG.num_actions,
    ):
        super().__init__()
        g = np.sqrt(2.0)
        # actor trunk + policy head (small 0.01 gain -> high initial entropy)
        self.pi_net = nn.Sequential(
            ortho_init(nn.Linear(obs_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, num_actions), 0.01),
        )
        # local critic trunk (used in ippo, ignored cleanly in mappo)
        self.v_net = nn.Sequential(
            ortho_init(nn.Linear(obs_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, 1), 1.0),
        )

    def forward(self, x: torch.Tensor):
        return self.pi_net(x), self.v_net(x).squeeze(-1)

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.pi_net(x)


class Agent:
    """single agent wrapper w/ stochastic & greedy action selection"""

    def __init__(
        self,
        obs_dim: int = CFG.obs_dim,
        hidden_dim: int = CFG.hidden_dim,
        lr: float = CFG.lr,
    ):
        self.net = Net(obs_dim, hidden_dim).to(DEV)
        self.opt = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def act(self, x: torch.Tensor):
        lg, v = self.net(x)
        dist = Categorical(logits=lg)
        a = dist.sample()
        return a, dist.log_prob(a), v

    @torch.no_grad()
    def greedy_act(self, x: torch.Tensor) -> torch.Tensor:
        # deterministic argmax for eval rollouts :)
        return self.net.policy_logits(x).argmax(dim=-1)


class C3(nn.Module):
    """centralized critic taking 57d global state -> 3 agent values"""

    def __init__(
        self,
        state_dim: int = CFG.crit_state_dim,
        hidden_dim: int = CFG.hidden_dim,
        num_agents: int = CFG.num_agents,
    ):
        super().__init__()
        g = np.sqrt(2.0)
        self.f = nn.Sequential(
            ortho_init(nn.Linear(state_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim), g),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, num_agents), 1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)