"""trains ippo and mappo over several seeds. usage: python train_long.py --updates 400 --seeds 5"""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np

from src.config import CFG, set_seed
from src.training import Trainer

ROOT = Path(__file__).resolve().parent
FIELDS = ("reward", "entropy", "kl", "clipfrac", "value_loss", "capture")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--algos", nargs="+", default=["ippo", "mappo"])
    args = parser.parse_args()

    runs, ckpts = ROOT / "results" / "runs", ROOT / "checkpoints"
    runs.mkdir(parents=True, exist_ok=True)
    ckpts.mkdir(exist_ok=True)

    for seed in range(args.seeds):
        for algo in args.algos:
            name = f"{algo}_u{args.updates}_s{seed}"
            if (runs / f"{name}.npz").exists():
                print(f"{name}: done, skipping")
                continue
            set_seed(seed)
            trainer = Trainer(dataclasses.replace(CFG, seed=seed), algo)
            start = time.perf_counter()
            history = trainer.train(args.updates, log_every=100)
            trainer.save(str(ckpts / f"{name}.pt"))
            data = {k: np.array([m[k] for m in history], dtype=np.float32) for k in FIELDS}
            np.savez(runs / f"{name}.npz", **data)
            tail = slice(-20, None)
            reward = data["reward"][tail].mean(0).astype(float).round(3).tolist()
            print(f"{name}: {time.perf_counter() - start:.0f}s | final reward {reward} | "
                  f"capture {data['capture'][tail].mean():.4f}\n")
            del trainer


if __name__ == "__main__":
    main()