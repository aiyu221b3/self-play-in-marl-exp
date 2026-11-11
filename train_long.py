import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import time
from pathlib import Path
import torch

from config import CFG, set_seed, DEV
from training import train_ppo, train_mappo
from visualization import run


def main(updates: int = 400):
    t0 = time.time()
    set_seed(CFG.seed)
    total_epochs = updates * CFG.ppo_epochs
    total_steps = updates * CFG.num_envs * CFG.rollout_steps
    print(f"=== long training on {DEV}: {updates} updates | {total_epochs} ppo epochs | {total_steps:,} env steps ===")

    # 1. train independent ppo
    a3p, h3p = train_ppo(n=updates, b=CFG.num_envs, t=CFG.rollout_steps, d=CFG.terrain_dist)

    # 2. train centralized-critic mappo
    a3m, c3m, h3m, l3m = train_mappo(n=updates, b=CFG.num_envs, t=CFG.rollout_steps, d=CFG.terrain_dist)

    # 3. save model checkpoints so we never have to retrain 
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    torch.save([ag.net.state_dict() for ag in a3p], ckpt_dir / "ippo_agents.pt")
    torch.save(
        {
            "actors": [ag.net.state_dict() for ag in a3m],
            "critic": c3m.state_dict(),
        },
        ckpt_dir / "mappo_agents_critic.pt",
    )

    # 4. render all 14 plots, 6 csvs, & 6 npys into results/
    out = run(a3p, h3p, a3m, h3m, l3m, o="results")
    mins = (time.time() - t0) / 60.0
    print(f"\n=== finished in {mins:.2f} min! checkpoints in 'checkpoints/' & artifacts in '{out}/' :D ===")


if __name__ == "__main__":
    main(updates=400)