import os
import sys
from dataclasses import dataclass
import numpy as np
import torch
import random

@dataclass(frozen = True)
class Config:
    seed: int = 63
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # env geometry
    grid_size: int = 16 # N x N
    num_envs:int = 512 # B
    rollout_steps: int = 64
    num_agents: int = 3 # td1, td2, mm
    num_actions: int = 5 # u, d, l, r, stay
    patch_rad: int = 1 
    sight_rad: int = 3
    # dyn terrain and pomdp memory
    terrain_dist: float = 0.15 # uniform random noise
    depletion_rate: float = 0.35
    regen_rate: float = 0.08 # terrain regeneration rate
    belief_decay: float = 0.85 
    step_cost: float = 0.05
    capture_rew: float = 10.0
    # ppo/mappo optimization
    num_updates: int = 300
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    lr: float = 3e-4 # adam learning rate
    ppo_epochs: int = 4
    minbatch_sz: int = 8192
    hidden_dim: int = 128 # mlp hidden layer
    value_coeff: float = 0.50 # critic loss wt
    entropy_coeff: float = 0.01 # entropy loss wt
    max_grad_norm: float = 0.50
    target_kl: float = 0.03

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)
    
    @property
    def patch_dim(self) -> int:
        side = 2 * self.patch_rad + 1
        return side * side
    
    @property
    def obs_dim(self) -> int:
        return 2 + 2 + self.patch_dim + 2 + 1 # = 16

    @property
    def crit_state_dim(self) -> int:
        return (self.num_agents * self.obs_dim) + 9

def set_seed(seed: int = 63) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


CFG = Config()
DEV = CFG.torch_device







