import time
import numpy as np
import torch

from config import CFG, set_seed, DEV
from environment import (
    generate_maps,
    sample_distinct_positions,
    extract_patch,
    VectorizedMarketEnv,
)
from agents import Agent, C3
from training import gae, train_ppo, train_mappo
from evaluation import trace, trace_detailed, evaluate, density
from visualization import run


def main():
    t0 = time.time()
    set_seed(CFG.seed)
    print(f"=== starting full pipeline check on device: {DEV} ===")

    # 1. check config & env math
    assert CFG.patch_dim == 9 and CFG.obs_dim == 16 and CFG.crit_state_dim == 57
    z = generate_maps(32)
    assert z.shape == (32, 16, 16) and not torch.isnan(z).any()
    p1, p2, pm = sample_distinct_positions(1024)
    assert not ((p1 == p2).all(1) | (p1 == pm).all(1) | (p2 == pm).all(1)).any()

    env = VectorizedMarketEnv(num_envs=16)
    (o1, o2, om), s_crit = env.reset()
    assert o1.shape == (16, 16) and s_crit.shape == (16, 57)
    a_rand = torch.randint(0, 5, (16,), device=DEV)
    (o1, o2, om), s_crit, (r1, r2, rm), dn, info = env.step(a_rand, a_rand, a_rand)
    assert not torch.isnan(o1).any() and not torch.isnan(s_crit).any()
    print("[ok] 1/5: config & environment physics passed ")

    # 2. check agents & gae
    ag = Agent()
    c3 = C3().to(DEV)
    act, lp, val = ag.act(o1)
    c_val = c3(s_crit)
    assert act.shape == (16,) and lp.shape == (16,) and val.shape == (16,)
    assert c_val.shape == (16, 3)

    r_test = torch.tensor([[1.0], [2.0]], device=DEV)
    v_test = torch.tensor([[0.5], [0.5]], device=DEV)
    dn_test = torch.tensor([[0.0], [1.0]], device=DEV)
    nv_test = torch.tensor([99.0], device=DEV)
    ad, ret = gae(r_test, v_test, dn_test, nv_test, gamma=0.95, lam=0.95)
    assert torch.isclose(ad[1, 0], torch.tensor(1.5, device=DEV), atol=1e-5)
    assert torch.isclose(ad[0, 0], torch.tensor(2.32875, device=DEV), atol=1e-5)
    print("[ok] 2/5: agent networks & gae recursion passed ")

    # 3. check ippo & mappo training loops
    a3p, h3p = train_ppo(n=4, b=64, t=16, show_progress=False)
    a3m, c3m, h3m, l3m = train_mappo(n=4, b=64, t=16, show_progress=False)
    assert h3p.shape == (4, 3) and h3m.shape == (4, 3) and l3m.shape == (4, 5)
    assert not np.isnan(h3p).any() and not np.isnan(h3m).any() and not np.isnan(l3m).any()
    for agent in a3m:
        for param in agent.net.v_net.parameters():
            assert param.grad is None, "mappo leaked grad to local v_net :<"
    print("[ok] 3/5: ippo & mappo training + grad isolation passed ")

    # 4. check evaluation functions
    q1, q2, qm = trace(z[:1], a3m, t=30)
    det = trace_detailed(z[:1], a3m, t=30)
    rews, cap = evaluate(a3m, n=64, t=30)
    den = density(a3m, z[:4].cpu().numpy(), e=32, t=20)
    assert len(q1) >= 2 and det["taus"].shape[1] == 3
    assert rews.shape == (3,) and 0.0 <= cap <= 1.0 and len(den) == 3
    print(f"[ok] 4/5: evaluation passed (mean rews={rews.round(3)}, cap_rate={cap:.2f}) ")

    # 5. check visualization & verify all 26 files on disk
    out_dir = run(a3p, h3p, a3m, h3m, l3m, o="results_check")
    expected_artifacts = [
        # 14 png plots
        "reward_landscapes.png",
        "voxel_arena.png",
        "voxel_depletion.png",
        "terrain_trajectory.png",
        "agent_trajectories.png",
        "depletion_dynamics.png",
        "belief_confidence_trace.png",
        "trader_1_density.png",
        "trader_2_density.png",
        "market_maker_density.png",
        "ppo_vs_mappo.png",
        "ppo_training.png",
        "mappo_training.png",
        "mappo_diagnostics.png",
        "distortion_robustness.png",
        # 6 csv tables
        "ppo_distortion.csv",
        "mappo_distortion.csv",
        "ppo_history.csv",
        "mappo_history.csv",
        "ppo_mappo_final.csv",
        "observation_spec.csv",
        # 6 npy arrays
        "ppo_history.npy",
        "mappo_history.npy",
        "mappo_losses.npy",
        "trader1_density.npy",
        "trader2_density.npy",
        "market_maker_density.npy",
    ]
    for fname in expected_artifacts:
        fpath = out_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"missing or empty: {fname} :<"

    elapsed = time.time() - t0
    print(f"[ok] 5/5: all {len(expected_artifacts)} plots, csvs, & npys verified in '{out_dir}/' ({elapsed:.1f}s) :D")


if __name__ == "__main__":
    main()