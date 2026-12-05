"""zero-shot distortion sweep and trader ablations on saved checkpoints."""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch

from .config import CFG, Config
from .environment import MOVES
from .evaluation import (EVAL_SEED, Policy, compose, evaluate, load_actors, sampled,
                         simulate, summarize, uniform, visit_density)
from .visualization import ALGOS, COLUMNS, ROOT, plot_ablation, plot_sweep, write_table

DELTAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)
ABLATION_COLUMNS = ("hazard", "ring_share")


def blind(policy: Policy) -> Policy:
    """zeroes the last-seen vector and confidence (last 3 features) before the policy sees them."""
    def wrapped(obs):
        obs = obs.clone()
        obs[..., -3:] = 0
        return policy(obs)
    return wrapped


def stay_put() -> Policy:
    stay = int((MOVES == 0).all(1).nonzero()[0])

    def policy(obs):
        return torch.full(obs.shape[:2], stay, dtype=torch.long, device=obs.device)
    return policy


def ring_mask(n: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(n, n, dtype=torch.bool, device=device)
    mask[1:-1, 1:-1] = False
    return mask


def distortion_sweep(checkpoints, updates: int, seeds: int, deltas=DELTAS, cfg: Config = CFG,
                     num_envs: int = 4096) -> dict:
    """name -> (deltas, seeds, 4) array of COLUMNS. agents are trained at cfg.terrain_dist, never retrained."""
    policies = {"random": [uniform(cfg)] * seeds}
    for algo in ALGOS:
        policies[algo] = [sampled(load_actors(f"{checkpoints}/{algo}_u{updates}_s{s}.pt", cfg))
                          for s in range(seeds)]
    table = {name: np.zeros((len(deltas), seeds, len(COLUMNS))) for name in policies}
    for i, delta in enumerate(deltas):
        shifted = dataclasses.replace(cfg, terrain_dist=delta)
        for name, per_seed in policies.items():
            for seed, policy in enumerate(per_seed):
                s = evaluate(policy, shifted, num_envs, 100, seed=EVAL_SEED + seed)
                table[name][i, seed] = [s["hazard"], s["capture_rate"],
                                        np.mean(s["step_reward"][:2]), s["step_reward"][2]]
    return table


def ablation(checkpoints, updates: int, seeds: int, cfg: Config = CFG, num_envs: int = 4096) -> dict:
    """name -> (seeds, 2) array of ABLATION_COLUMNS. ring share is the fraction of trader steps on the border."""
    rand, still = uniform(cfg), stay_put()
    ring = ring_mask(cfg.grid_size, cfg.torch_device)
    table = {}
    for seed in range(seeds):
        cases = {"random traders": compose(rand, rand), "stay-put traders": compose(still, rand)}
        for algo in ALGOS:
            trained = sampled(load_actors(f"{checkpoints}/{algo}_u{updates}_s{seed}.pt", cfg))
            cases[f"{algo} traders"] = compose(trained, rand)
            cases[f"{algo} traders blind"] = compose(blind(trained), rand)
            cases[f"{algo} self-play"] = compose(trained, trained)
            cases[f"{algo} traders vs blind mm"] = compose(trained, blind(trained))
        for name, policy in cases.items():
            log = simulate(policy, cfg, num_envs, 100, seed=EVAL_SEED + seed)
            share = visit_density(log, cfg.grid_size)[:2][:, ring].sum(1).mean().item()
            table.setdefault(name, []).append([summarize(log)["hazard"], share])
    return {name: np.array(rows) for name, rows in table.items()}


def run(updates: int = 400, out: Path = ROOT / "results", cfg: Config = CFG) -> None:
    checkpoints = ROOT / "checkpoints"
    seeds = min(len(list(checkpoints.glob(f"{a}_u{updates}_s*.pt"))) for a in ALGOS)
    if not seeds:
        raise SystemExit(f"no checkpoints for {updates} updates in {checkpoints}")

    sweep = distortion_sweep(checkpoints, updates, seeds, cfg=cfg)
    flat = {f"{name} delta={d}": values[i] for name, values in sweep.items() for i, d in enumerate(DELTAS)}
    write_table(flat, out / "distortion.csv", label="policy")
    plot_sweep(sweep, DELTAS, out / "distortion.png", cfg.terrain_dist)

    table = ablation(checkpoints, updates, seeds, cfg)
    write_table(table, out / "ablation.csv", ABLATION_COLUMNS, label="case")
    ring = ring_mask(cfg.grid_size, torch.device("cpu"))
    plot_ablation(table, out / "ablation.png", ring.float().mean().item())
    for name, rows in table.items():
        hazard, share = rows.mean(0)
        print(f"{name:28s} hazard {hazard:.4f} | ring share {share:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=400)
    run(parser.parse_args().updates)


if __name__ == "__main__":
    main()