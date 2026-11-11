import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dataclasses import FrozenInstanceError
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.distributions import Categorical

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


def test_1_config_immutability_and_dims():
    # check exact dims: 3x3=9 patch, 16d obs, 57d critic state 
    assert CFG.patch_dim == 9
    assert CFG.obs_dim == 16
    assert CFG.crit_state_dim == 57
    assert isinstance(CFG.torch_device, torch.device)

    # frozen dataclass must reject accidental mutation 
    with pytest.raises(FrozenInstanceError):
        CFG.lr = 1e-2

    # deterministic seed check
    set_seed(CFG.seed)
    a = torch.rand(8, device=DEV)
    set_seed(CFG.seed)
    b = torch.rand(8, device=DEV)
    assert torch.equal(a, b)


def test_2_maps_spawns_and_patches():
    set_seed(CFG.seed)
    z = generate_maps(batch_size=64)
    assert z.shape == (64, CFG.grid_size, CFG.grid_size)
    assert not torch.isnan(z).any()

    # min-max norm must put every board in [0, 1] :)
    assert torch.allclose(z.amin(dim=(1, 2)), torch.zeros(64, device=DEV), atol=1e-5)
    assert torch.allclose(z.amax(dim=(1, 2)), torch.ones(64, device=DEV), atol=1e-5)

    # o(1) topk spawn must have zero collisions across 2048 boards 
    p1, p2, pm = sample_distinct_positions(2048)
    assert not (p1 == p2).all(dim=1).any()
    assert not (p1 == pm).all(dim=1).any()
    assert not (p2 == pm).all(dim=1).any()

    # center of 3x3 patch (idx 4) must match exact cell height
    grid = torch.arange(256, dtype=torch.float32, device=DEV).reshape(1, 16, 16)
    pos = torch.tensor([[6, 9]], dtype=torch.long, device=DEV)
    p = extract_patch(grid, pos, radius=1)
    assert p.shape == (1, 9) and p[0, 4].item() == grid[0, 6, 9].item()


def test_3_env_depletion_regen_and_belief_decay():
    env = VectorizedMarketEnv(num_envs=2)
    env.reset()

    # place agents far apart in env 0 & env 1
    env.p1 = torch.tensor([[2, 2], [2, 2]], device=DEV)
    env.p2 = torch.tensor([[8, 8], [8, 8]], device=DEV)
    env.pm = torch.tensor([[14, 14], [14, 14]], device=DEV)
    env.base_z.fill_(1.0)
    env.curr_z.fill_(1.0)
    env.tau1.fill_(1.0)

    stay = torch.full((2,), 4, dtype=torch.long, device=DEV)
    (o1, o2, om), s_crit, (r1, r2, rm), dn, _ = env.step(stay, stay, stay, auto_reset=True)

    assert not dn.any()
    assert o1.shape == (2, 16) and s_crit.shape == (2, 57)
    assert torch.allclose(r1, torch.full_like(r1, 1.0 - CFG.step_cost), atol=1e-5)

    # check exact depletion (35%) + regen (8% of gap) math 
    after_dep = 1.0 * (1.0 - CFG.depletion_rate)
    expected_z = after_dep + CFG.regen_rate * (1.0 - after_dep)
    assert torch.allclose(env.curr_z[:, 2, 2], torch.full((2,), expected_z, device=DEV), atol=1e-5)

    # verify no double-decay when auto_reset=True (tau must be 0.85^1, not 0.85^2!) :D
    assert torch.allclose(env.tau1, torch.full_like(env.tau1, CFG.belief_decay), atol=1e-5)


def test_4_capture_and_autoreset():
    env = VectorizedMarketEnv(num_envs=2)
    env.reset()
    # force capture in env 0, safe in env 1
    env.p1 = torch.tensor([[4, 4], [1, 1]], device=DEV)
    env.p2 = torch.tensor([[10, 10], [10, 10]], device=DEV)
    env.pm = torch.tensor([[4, 4], [14, 14]], device=DEV)

    stay = torch.full((2,), 4, dtype=torch.long, device=DEV)
    _, _, (r1, r2, rm), dn, info = env.step(stay, stay, stay, auto_reset=True)

    assert dn[0].item() is True and dn[1].item() is False
    assert info["hit_1"][0].item() is True
    assert r1[0].item() == -CFG.capture_rew and rm[0].item() == CFG.capture_rew
    # env 0 must auto-reset to non-overlapping positions
    assert not (env.p1[0] == env.pm[0]).all()


def test_5_agents_ortho_init_and_entropy():
    set_seed(CFG.seed)
    ag = Agent()
    c3 = C3().to(DEV)
    x = torch.randn(32, CFG.obs_dim, device=DEV)
    s = torch.randn(32, CFG.crit_state_dim, device=DEV)

    lg, v = ag.net(x)
    ent = Categorical(logits=lg).entropy().mean().item()
    # 0.01 gain init on policy head must give near-uniform entropy ln(5) ~ 1.6094 
    assert np.isclose(ent, np.log(CFG.num_actions), atol=1e-2)

    a, lp, val = ag.act(x)
    ga = ag.greedy_act(x)
    cv = c3(s)
    assert a.shape == (32,) and lp.shape == (32,) and val.shape == (32,)
    assert ga.shape == (32,) and cv.shape == (32, 3)


def test_6_gae_exact_recursion():
    r = torch.tensor([[1.0], [2.0]], device=DEV)
    v = torch.tensor([[0.5], [0.5]], device=DEV)
    dn = torch.tensor([[0.0], [1.0]], device=DEV)  # t=1 is terminal
    nv = torch.tensor([50.0], device=DEV)          # must be masked out by dn[1]=1!

    ad, ret = gae(r, v, dn, nv, gamma=0.95, lam=0.95)
    assert torch.isclose(ad[1, 0], torch.tensor(1.5, device=DEV), atol=1e-5)
    assert torch.isclose(ad[0, 0], torch.tensor(2.32875, device=DEV), atol=1e-5)
    assert torch.allclose(ret, ad + v)


def test_7_ippo_mappo_training_and_grad_isolation():
    a3p, h3p = train_ppo(n=3, b=32, t=16, show_progress=False)
    a3m, c3m, h3m, l3m = train_mappo(n=3, b=32, t=16, show_progress=False)

    assert h3p.shape == (3, 3) and h3m.shape == (3, 3) and l3m.shape == (3, 5)
    assert not np.isnan(h3p).any() and not np.isnan(h3m).any() and not np.isnan(l3m).any()

    # check linear lr decay actually updated optimizer param_groups inside loop 
    expected_final_lr = CFG.lr * max(1.0 - (2 / 3.0), 0.05)
    for ag in a3p:
        assert np.isclose(ag.opt.param_groups[0]["lr"], expected_final_lr, atol=1e-7)

    # verify mappo never leaked gradients into unused local v_net trunks 
    for ag in a3m:
        for p in ag.net.v_net.parameters():
            assert p.grad is None


def test_8_evaluation_and_visualization_pipeline(tmp_path: Path):
    a3p, h3p = train_ppo(n=2, b=16, t=8, show_progress=False)
    a3m, c3m, h3m, l3m = train_mappo(n=2, b=16, t=8, show_progress=False)

    z = generate_maps(4)
    q1, q2, qm = trace(z[:1], a3m, t=15)
    det = trace_detailed(z[:1], a3m, t=15)
    rews, cap = evaluate(a3m, n=16, t=15)
    den = density(a3m, z.cpu().numpy(), e=16, t=15)

    assert len(q1) >= 2 and det["taus"].shape[1] == 3
    assert rews.shape == (3,) and 0.0 <= cap <= 1.0 and len(den) == 3

    out_dir = run(a3p, h3p, a3m, h3m, l3m, o=str(tmp_path / "results_pytest"))
    expected = [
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
        "ppo_mappo_final.csv",
        "mappo_losses.npy",
    ]
    for fname in expected:
        f = out_dir / fname
        assert f.exists() and f.stat().st_size > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))