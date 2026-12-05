"""evaluation on held-out maps. b -> envs, t -> steps. a policy maps obs (3,b,d) to actions (3,b)."""

import dataclasses
from typing import Callable

import numpy as np
import torch

from .agents import Actors
from .config import CFG, Config, set_seed
from .environment import Tensor, VectorizedMarketEnv

Policy = Callable[[Tensor], Tensor]
EVAL_SEED = 10_000


def load_actors(path: str, cfg: Config = CFG) -> Actors:
    actors = Actors(cfg).to(cfg.torch_device)
    actors.load_state_dict(torch.load(path, map_location=cfg.torch_device)["actors"])
    return actors.eval()


def sampled(actors: Actors) -> Policy:
    def policy(obs: Tensor) -> Tensor:
        return actors.act(obs)[0]
    return policy


def greedy(actors: Actors) -> Policy:
    return actors.greedy


def uniform(cfg: Config = CFG) -> Policy:
    def policy(obs: Tensor) -> Tensor:
        return torch.randint(cfg.num_actions, obs.shape[:2], device=obs.device)
    return policy


def compose(traders: Policy, mm: Policy) -> Policy:
    def policy(obs: Tensor) -> Tensor:
        return torch.cat([traders(obs)[:2], mm(obs)[2:]])
    return policy


@torch.no_grad()
def simulate(policy: Policy, cfg: Config = CFG, num_envs: int = 512, steps: int = 100,
             seed: int = EVAL_SEED, maps: Tensor | None = None) -> dict[str, Tensor]:
    """one episode per env, no auto-reset. positions[t] is the state before step t,
    alive[t] is true if the env has not been captured before step t. seeds the global rng."""
    cfg = dataclasses.replace(cfg, seed=seed)
    set_seed(seed)
    env = VectorizedMarketEnv(cfg, num_envs)
    obs, _ = env.reset(maps)
    b, dev = env.num_envs, env.device
    log = {
        "positions": torch.empty(steps, 3, b, 2, dtype=torch.long, device=dev),
        "rewards": torch.empty(steps, 3, b, device=dev),
        "hits": torch.empty(steps, 2, b, dtype=torch.bool, device=dev),
        "done": torch.empty(steps, b, dtype=torch.bool, device=dev),
        "alive": torch.empty(steps, b, dtype=torch.bool, device=dev),
    }
    alive = torch.ones(b, dtype=torch.bool, device=dev)
    for t in range(steps):
        log["positions"][t], log["alive"][t] = env.positions, alive
        out = env.step(policy(obs), auto_reset=False)
        log["rewards"][t], log["hits"][t], log["done"][t] = out.rewards, out.info["hit"], out.done
        obs = out.obs
        alive = alive & ~out.done
    return log


def summarize(log: dict[str, Tensor]) -> dict:
    alive = log["alive"].float()
    caught = (log["done"] & log["alive"]).any(0)
    total, length, n = alive.sum(), alive.sum(0), int(caught.sum())
    masked = log["rewards"] * alive[:, None]
    hits = (log["hits"] & log["alive"][:, None]).sum((0, 2)).float()
    return {
        "capture_rate": caught.float().mean().item(),
        "hazard": n / total.item(),
        "length": length.mean().item(),
        "time_to_capture": length[caught].mean().item() if n else float("nan"),
        "episode_return": masked.sum(0).mean(1).tolist(),
        "step_reward": (masked.sum((0, 2)) / total).tolist(),
        "caught_by": (hits / max(n, 1)).tolist(),
    }


def evaluate(policy: Policy, cfg: Config = CFG, num_envs: int = 512, steps: int = 100,
             seed: int = EVAL_SEED, maps: Tensor | None = None) -> dict:
    return summarize(simulate(policy, cfg, num_envs, steps, seed, maps))


def visit_density(log: dict[str, Tensor], grid_size: int) -> Tensor:
    """(3,n,n) fraction of alive steps each agent spends in each cell."""
    pos = log["positions"]
    flat = (pos[..., 0] * grid_size + pos[..., 1]).permute(1, 0, 2).flatten(1)
    weight = log["alive"].float().flatten().expand(3, -1).contiguous()
    counts = torch.zeros(3, grid_size ** 2, device=pos.device).scatter_add_(1, flat, weight)
    return (counts / counts.sum(1, keepdim=True)).view(3, grid_size, grid_size)


@torch.no_grad()
def trace(policy: Policy, cfg: Config = CFG, steps: int = 100, seed: int = EVAL_SEED,
          maps: Tensor | None = None) -> dict:
    """single episode on one map, stops at capture. state arrays include the start at index 0."""
    cfg = dataclasses.replace(cfg, seed=seed)
    set_seed(seed)
    env = VectorizedMarketEnv(cfg, 1)
    obs, _ = env.reset(maps)
    n = env.grid_size
    positions, grids, confidence, rewards, hits = [], [], [], [], []

    def record():
        positions.append(env.positions[:, 0].clone())
        grids.append(env.current_maps[0].reshape(n, n).clone())
        confidence.append(env.confidence[:, 0].clone())

    record()
    captured = False
    for _ in range(steps):
        out = env.step(policy(obs), auto_reset=False)
        obs = out.obs
        record()
        rewards.append(out.rewards[:, 0])
        hits.append(out.info["hit"][:, 0])
        if out.done[0]:
            captured = True
            break
    stack = lambda xs: torch.stack(xs).cpu().numpy()
    return {
        "positions": stack(positions), "maps": stack(grids), "confidence": stack(confidence),
        "rewards": stack(rewards), "hits": stack(hits), "captured": captured,
    }