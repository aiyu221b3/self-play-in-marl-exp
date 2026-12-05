from __future__ import annotations
import random
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen = True)
class Config:
    seed: int = 63
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # world
    grid_size: int = 16 # N x N
    num_envs:int = 512 # B
    terrain_dist: float = 0.15 # uniform random noise
    bank_size: int = 12384 # pre-generated maps
    # perception
    patch_rad: int = 1 # 3x3
    sight_rad: int = 3 # 7x7
    belief_decay: float = 0.85 # beta
    tau_eps: float = 1e-4
    # dynamics
    step_cost: float = 0.05
    depletion_rate: float = 0.35
    regen_rate: float = 0.08
    capture_rew: float = 10.0
    swap_capture: bool = True # head on swaps count
    # networks / optimisation
    hidden_dim: int = 64
    num_actions: int = 5
    num_agents: int = 3
    lr: float = 3e-4
    rollout_len: int = 64
    ppo_epochs: int = 4
    minibatch_size: int = 8192
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02


    @property
    def torch_device(self) -> torch.device:
        device = torch.device(self.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return device
    
    @property
    def patch_dim(self) -> int:
        return (2 * self.patch_rad + 1)**2
    
    @property
    def obs_dim(self) -> int:
        return 4 + self.patch_dim + 3 # = 16

    @property
    def state_dim(self) -> int:
        return 3 * self.obs_dim + 9


CFG = Config()

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)







