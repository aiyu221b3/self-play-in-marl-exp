import dataclasses
from src.evaluation import EVAL_SEED, compose, evaluate, load_actors, sampled, simulate, summarize, trace, uniform, visit_density
from src import experiments as exp
from src.training import Trainer, compute_gae
import pytest
import torch
import math
from src.agents import (
    Actors,
    BatchedLinear,
    CentralCritic,
    LocalCritics,
    clip_grad_per_model_,
)
from src import visualization as viz
from src.config import CFG
import numpy as np
from src.environment import MOVES
from src.evaluation import compose, load_actors, simulate, summarize, trace, uniform, visit_density
from src.environment import (
    MM,
    T1,
    T2,
    VectorizedMarketEnv,
    chebyshev_distance,
    generate_maps,
    normalize_maps,
    sample_distinct_cells,
)


DEVICE = CFG.torch_device


def make_generator(seed: int = 0) -> torch.Generator:
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    return generator


def small_config(**changes):
    params = {"num_envs": 64, "bank_size": 256, **changes}
    return dataclasses.replace(CFG, **params)


def test_config_dimensions():
    assert CFG.patch_dim == 9
    assert CFG.obs_dim == 16
    assert CFG.state_dim == 57

    cfg = dataclasses.replace(CFG, patch_rad=2)
    assert cfg.patch_dim == 25
    assert cfg.obs_dim == 32
    assert cfg.state_dim == 105


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CFG.seed = 1


def test_normalize_maps():
    z = torch.randn(64, 16, 16, device=DEVICE)
    z = normalize_maps(z)

    assert torch.allclose(
        z.amin(dim=(1, 2)),
        torch.zeros(64, device=DEVICE),
    )
    assert torch.allclose(
        z.amax(dim=(1, 2)),
        torch.ones(64, device=DEVICE),
    )


def test_normalize_constant_maps():
    z = torch.full(
        (4, 16, 16),
        7.0,
        device=DEVICE,
    )
    z = normalize_maps(z)

    assert torch.isfinite(z).all()
    assert torch.count_nonzero(z) == 0


@pytest.mark.parametrize(
    "distortion",
    [0.0, 0.15, 0.8, 1.0],
)
def test_generated_maps(distortion):
    z = generate_maps(
        count=256,
        distortion=distortion,
        grid_size=16,
        device=DEVICE,
        generator=make_generator(1),
    )

    assert z.shape == (256, 16, 16)
    assert torch.isfinite(z).all()
    assert z.min() >= 0.0
    assert z.max() <= 1.0


def test_generated_maps_are_reproducible():
    first = generate_maps(
        64,
        0.15,
        16,
        DEVICE,
        make_generator(7),
    )
    second = generate_maps(
        64,
        0.15,
        16,
        DEVICE,
        make_generator(7),
    )
    different = generate_maps(
        64,
        0.15,
        16,
        DEVICE,
        make_generator(8),
    )

    assert torch.equal(first, second)
    assert not torch.equal(first, different)


def test_distinct_cell_sampler():
    count = 100_000
    positions = sample_distinct_cells(
        count,
        16,
        DEVICE,
        make_generator(2),
    )

    assert positions.shape == (3, count, 2)
    assert positions.dtype == torch.long
    assert positions.min() >= 0
    assert positions.max() < 16

    flat = positions[..., 0] * 16 + positions[..., 1]
    assert (flat[T1] != flat[T2]).all()
    assert (flat[T1] != flat[MM]).all()
    assert (flat[T2] != flat[MM]).all()


def test_cell_sampler_is_approximately_uniform():
    count = 200_000
    positions = sample_distinct_cells(
        count,
        16,
        DEVICE,
        make_generator(3),
    )

    flat = (
        positions[T1, :, 0] * 16
        + positions[T1, :, 1]
    )
    frequencies = torch.bincount(
        flat,
        minlength=256,
    ).float()

    expected = count / 256
    relative_error = (
        frequencies - expected
    ).abs().max() / expected

    assert relative_error < 0.15


def test_chebyshev_distance():
    first = torch.tensor(
        [[0, 0], [5, 7], [10, 10]],
        device=DEVICE,
    )
    second = torch.tensor(
        [[3, 2], [1, 9], [10, 10]],
        device=DEVICE,
    )

    distance = chebyshev_distance(first, second)

    assert torch.equal(
        distance,
        torch.tensor([3, 4, 0], device=DEVICE),
    )


def test_environment_shapes():
    cfg = small_config()
    env = VectorizedMarketEnv(cfg)
    obs, state = env.reset()

    assert obs.shape == (
        3,
        cfg.num_envs,
        cfg.obs_dim,
    )
    assert state.shape == (
        cfg.num_envs,
        cfg.state_dim,
    )
    assert obs.dtype == torch.float32
    assert state.dtype == torch.float32


def test_observation_ranges():
    cfg = small_config()
    env = VectorizedMarketEnv(cfg)
    obs, _ = env.reset()

    positions = obs[..., :2]
    velocities = obs[..., 2:4]
    patches = obs[..., 4 : 4 + cfg.patch_dim]
    confidence = obs[..., -1]

    assert positions.min() >= 0.0
    assert positions.max() <= 1.0

    assert velocities.min() >= -1.0
    assert velocities.max() <= 1.0

    assert patches.min() >= 0.0
    assert patches.max() <= 1.0

    assert confidence.min() >= 0.0
    assert confidence.max() <= 1.0


def test_step_shapes_and_map_bounds():
    cfg = small_config()
    env = VectorizedMarketEnv(cfg)
    env.reset()

    for _ in range(100):
        actions = torch.randint(
            0,
            5,
            (3, cfg.num_envs),
            device=DEVICE,
        )
        output = env.step(actions)

        assert output.obs.shape == (
            3,
            cfg.num_envs,
            cfg.obs_dim,
        )
        assert output.state.shape == (
            cfg.num_envs,
            cfg.state_dim,
        )
        assert output.rewards.shape == (
            3,
            cfg.num_envs,
        )
        assert output.done.shape == (
            cfg.num_envs,
        )
        assert output.info["hit"].shape == (
            2,
            cfg.num_envs,
        )

        assert torch.isfinite(output.obs).all()
        assert torch.isfinite(output.state).all()
        assert torch.isfinite(output.rewards).all()
        assert env.current_maps.min() >= 0.0
        assert env.current_maps.max() <= 1.0


def test_realized_velocity_at_wall():
    cfg = small_config(num_envs=1, bank_size=16)
    env = VectorizedMarketEnv(cfg)
    env.reset()

    env.positions[T1, 0] = torch.tensor(
        [0, 0],
        device=DEVICE,
    )

    actions = torch.full(
        (3, 1),
        4,
        dtype=torch.long,
        device=DEVICE,
    )
    actions[T1, 0] = 0

    env.step(
        actions,
        auto_reset=False,
    )

    assert torch.equal(
        env.positions[T1, 0],
        torch.tensor([0, 0], device=DEVICE),
    )
    assert torch.equal(
        env.velocities[T1, 0],
        torch.tensor([0, 0], device=DEVICE),
    )


def test_same_cell_capture():
    cfg = small_config(
        num_envs=1,
        bank_size=16,
    )
    env = VectorizedMarketEnv(cfg)
    env.reset()

    env.positions[T1, 0] = torch.tensor(
        [5, 5],
        device=DEVICE,
    )
    env.positions[T2, 0] = torch.tensor(
        [10, 10],
        device=DEVICE,
    )
    env.positions[MM, 0] = torch.tensor(
        [5, 6],
        device=DEVICE,
    )

    actions = torch.tensor(
        [[4], [4], [2]],
        dtype=torch.long,
        device=DEVICE,
    )
    output = env.step(
        actions,
        auto_reset=False,
    )

    assert output.done.item()
    assert output.info["hit"][T1].item()
    assert not output.info["hit"][T2].item()
    assert output.rewards[T1].item() == -cfg.capture_rew
    assert output.rewards[MM].item() == cfg.capture_rew


def test_swap_capture():
    cfg = small_config(
        num_envs=1,
        bank_size=16,
        swap_capture=True,
    )
    env = VectorizedMarketEnv(cfg)
    env.reset()

    env.positions[T1, 0] = torch.tensor(
        [5, 5],
        device=DEVICE,
    )
    env.positions[T2, 0] = torch.tensor(
        [10, 10],
        device=DEVICE,
    )
    env.positions[MM, 0] = torch.tensor(
        [5, 6],
        device=DEVICE,
    )

    actions = torch.tensor(
        [[3], [4], [2]],
        dtype=torch.long,
        device=DEVICE,
    )
    output = env.step(
        actions,
        auto_reset=False,
    )

    assert output.done.item()
    assert output.info["hit"][T1].item()


def test_belief_decay():
    cfg = small_config(
        num_envs=1,
        bank_size=16,
    )
    env = VectorizedMarketEnv(cfg)
    env.reset()

    env.positions[T1, 0] = torch.tensor(
        [0, 0],
        device=DEVICE,
    )
    env.positions[T2, 0] = torch.tensor(
        [15, 15],
        device=DEVICE,
    )
    env.positions[MM, 0] = torch.tensor(
        [0, 1],
        device=DEVICE,
    )
    env.last_seen, env.confidence = env._new_beliefs(
        env.positions
    )

    assert env.confidence[T1, 0].item() == 1.0

    env.positions[MM, 0] = torch.tensor(
        [10, 10],
        device=DEVICE,
    )
    env._update_beliefs()

    assert env.confidence[T1, 0].item() == pytest.approx(
        cfg.belief_decay
    )


def test_custom_maps():
    cfg = small_config()
    env = VectorizedMarketEnv(cfg)

    custom = torch.rand(
        17,
        16,
        16,
        device=DEVICE,
    )
    obs, state = env.reset(custom)

    assert env.num_envs == 17
    assert obs.shape == (3, 17, cfg.obs_dim)
    assert state.shape == (17, cfg.state_dim)
    assert torch.equal(
        env.base_maps,
        custom,
    )


def test_step_before_reset_fails():
    env = VectorizedMarketEnv(small_config())

    actions = torch.zeros(
        3,
        env.num_envs,
        dtype=torch.long,
        device=DEVICE,
    )

    with pytest.raises(RuntimeError):
        env.step(actions)


def test_invalid_actions_fail():
    env = VectorizedMarketEnv(small_config())
    env.reset()

    wrong_shape = torch.zeros(
        env.num_envs,
        3,
        dtype=torch.long,
        device=DEVICE,
    )
    with pytest.raises(ValueError):
        env.step(wrong_shape)

    wrong_dtype = torch.zeros(
        3,
        env.num_envs,
        dtype=torch.float32,
        device=DEVICE,
    )
    with pytest.raises(TypeError):
        env.step(wrong_dtype)


def place(env, t1, t2, mm):
    for agent, cell in ((T1, t1), (T2, t2), (MM, mm)):
        env.positions[agent, 0] = torch.tensor(cell, device=DEVICE)


def stay_actions():
    return torch.full((3, 1), 4, dtype=torch.long, device=DEVICE)


def test_depletion_and_regeneration():
    cfg = small_config(num_envs=1, bank_size=16)
    env = VectorizedMarketEnv(cfg)
    env.reset(torch.full((1, 16, 16), 0.5, device=DEVICE))
    place(env, [3, 3], [12, 12], [8, 8])

    out = env.step(stay_actions(), auto_reset=False)

    assert out.rewards[T1].item() == pytest.approx(0.5 - cfg.step_cost)
    assert out.rewards[MM].item() == pytest.approx(-cfg.step_cost)

    depleted = 0.5 * (1 - cfg.depletion_rate)
    expected = depleted + cfg.regen_rate * (0.5 - depleted)
    assert env.current_maps[0, 3, 3].item() == pytest.approx(expected)
    assert env.current_maps[0, 0, 0].item() == pytest.approx(0.5)


def test_shared_cell_depletes_twice_and_both_harvest():
    cfg = small_config(num_envs=1, bank_size=16)
    env = VectorizedMarketEnv(cfg)
    env.reset(torch.full((1, 16, 16), 0.5, device=DEVICE))
    place(env, [3, 3], [3, 3], [12, 12])

    out = env.step(stay_actions(), auto_reset=False)

    assert out.rewards[T1].item() == pytest.approx(0.5 - cfg.step_cost)
    assert out.rewards[T2].item() == pytest.approx(0.5 - cfg.step_cost)

    depleted = 0.5 * (1 - cfg.depletion_rate) ** 2
    expected = depleted + cfg.regen_rate * (0.5 - depleted)
    assert env.current_maps[0, 3, 3].item() == pytest.approx(expected)


def test_auto_reset_after_capture():
    cfg = small_config(num_envs=1, bank_size=16)
    env = VectorizedMarketEnv(cfg)
    env.reset()
    place(env, [5, 5], [10, 10], [5, 6])

    actions = torch.tensor([[4], [4], [2]], dtype=torch.long, device=DEVICE)
    out = env.step(actions)

    assert out.done.item()
    assert out.rewards[T1].item() == -cfg.capture_rew
    assert out.rewards[MM].item() == cfg.capture_rew
    assert (env.velocities == 0).all()
    assert torch.equal(env.current_maps, env.base_maps)

    cells = env.positions[..., 0] * 16 + env.positions[..., 1]
    assert len({c.item() for c in cells[:, 0]}) == 3

def linear_layers(module):
    return [m for m in module.net if isinstance(m, BatchedLinear)]


def test_actor_parameter_shapes():
    actors = Actors().to(DEVICE)
    layers = linear_layers(actors)

    assert [tuple(l.weight.shape) for l in layers] == [
        (3, CFG.obs_dim, CFG.hidden_dim),
        (3, CFG.hidden_dim, CFG.hidden_dim),
        (3, CFG.hidden_dim, CFG.num_actions),
    ]


def test_orthogonal_initialisation():
    actors = Actors()
    hidden = linear_layers(actors)[1]
    eye = torch.eye(CFG.hidden_dim)

    for m in range(3):
        w = hidden.weight[m].detach()
        assert torch.allclose(w @ w.t(), 2.0 * eye, atol=1e-4)
        assert (linear_layers(actors)[0].bias[m] == 0).all()


def test_agents_start_with_different_weights():
    layer = linear_layers(Actors())[0]
    assert not torch.equal(layer.weight[0], layer.weight[1])
    assert not torch.equal(layer.weight[1], layer.weight[2])


def test_initial_policy_is_nearly_uniform():
    actors = Actors().to(DEVICE)
    obs = torch.rand(3, 512, CFG.obs_dim, device=DEVICE)

    entropy = actors.distribution(obs).entropy()

    assert entropy.shape == (3, 512)
    assert (entropy - math.log(CFG.num_actions)).abs().max() < 1e-3


def test_batched_forward_matches_manual_per_agent():
    actors = Actors().to(DEVICE)
    obs = torch.randn(3, 8, CFG.obs_dim, device=DEVICE)
    layers = linear_layers(actors)
    logits = actors(obs)

    for m in range(3):
        h = obs[m]
        for i, layer in enumerate(layers):
            h = h @ layer.weight[m] + layer.bias[m]
            if i < len(layers) - 1:
                h = torch.tanh(h)
        assert torch.allclose(h, logits[m], atol=1e-5)


def test_agents_receive_independent_gradients():
    actors = Actors().to(DEVICE)
    obs = torch.randn(3, 8, CFG.obs_dim, device=DEVICE)

    actors(obs)[0].square().sum().backward()

    for p in actors.parameters():
        assert p.grad[0].abs().max() > 0
        assert p.grad[1:].abs().max() == 0


def test_act_and_evaluate_agree():
    actors = Actors().to(DEVICE)
    obs = torch.randn(3, 64, CFG.obs_dim, device=DEVICE)

    actions, logp = actors.act(obs)
    logp2, entropy = actors.evaluate(obs, actions)

    assert actions.shape == (3, 64) and actions.dtype == torch.long
    assert actions.min() >= 0 and actions.max() < CFG.num_actions
    assert (logp <= 0).all()
    assert torch.allclose(logp, logp2, atol=1e-6)
    assert (entropy > 0).all()
    assert not actions.requires_grad and not logp.requires_grad


def test_sampling_covers_all_actions():
    actors = Actors().to(DEVICE)
    obs = torch.randn(3, 4096, CFG.obs_dim, device=DEVICE)
    actions, _ = actors.act(obs)

    freq = torch.bincount(actions.flatten(), minlength=5).float() / actions.numel()
    assert (freq - 0.2).abs().max() < 0.03


def test_greedy_matches_argmax():
    actors = Actors().to(DEVICE)
    obs = torch.randn(3, 32, CFG.obs_dim, device=DEVICE)

    assert torch.equal(actors.greedy(obs), actors(obs).argmax(-1))


def test_critic_shapes():
    obs = torch.randn(3, 32, CFG.obs_dim, device=DEVICE)
    state = torch.randn(32, CFG.state_dim, device=DEVICE)

    assert LocalCritics().to(DEVICE)(obs).shape == (3, 32)
    assert CentralCritic().to(DEVICE)(state).shape == (3, 32)


def test_actors_and_critics_share_no_parameters():
    actors, local, central = Actors(), LocalCritics(), CentralCritic()
    ids = [{id(p) for p in m.parameters()} for m in (actors, local, central)]

    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_per_model_gradient_clipping():
    actors = Actors().to(DEVICE)
    for p in actors.parameters():
        p.grad = torch.randn_like(p)
        p.grad[0] *= 1000.0
        p.grad[2] *= 1e-6
    untouched = [p.grad[2].clone() for p in actors.parameters()]

    clip_grad_per_model_(actors.parameters(), 0.5)

    def norms():
        sq = sum(p.grad.square().sum(dim=(1, 2)) for p in actors.parameters())
        return sq.sqrt().cpu()

    n = norms()
    assert n[0] == pytest.approx(0.5, abs=1e-3)
    assert n[1] == pytest.approx(0.5, abs=1e-3)
    assert n[2] < 0.5
    for p, ref in zip(actors.parameters(), untouched):
        assert torch.equal(p.grad[2], ref)


def test_agents_run_inside_environment():
    cfg = small_config()
    env = VectorizedMarketEnv(cfg)
    actors = Actors(cfg).to(DEVICE)
    critic = CentralCritic(cfg).to(DEVICE)
    obs, state = env.reset()

    for _ in range(20):
        actions, _ = actors.act(obs)
        out = env.step(actions)
        obs = out.obs

    assert critic(out.state).shape == (3, cfg.num_envs)

def make_trainer(algo, **changes):
    params = {"rollout_len": 16, "minibatch_size": 256, **changes}
    return Trainer(small_config(**params), algo)


def test_gae_matches_reference():
    g = torch.Generator().manual_seed(0)
    t, b, gamma, lam = 12, 5, 0.95, 0.9
    rewards = torch.randn(t, 3, b, generator=g)
    values = torch.randn(t, 3, b, generator=g)
    last = torch.randn(3, b, generator=g)
    dones = torch.rand(t, b, generator=g) < 0.2
    adv, ret = compute_gae(rewards, values, last, dones, gamma, lam)

    ref = torch.zeros(t, 3, b)
    for a in range(3):
        for e in range(b):
            gae = 0.0
            for s in reversed(range(t)):
                nxt = last[a, e] if s == t - 1 else values[s + 1, a, e]
                alive = 0.0 if dones[s, e] else 1.0
                delta = rewards[s, a, e] + gamma * nxt * alive - values[s, a, e]
                gae = delta + gamma * lam * alive * gae
                ref[s, a, e] = gae
    assert torch.allclose(adv, ref, atol=1e-5)
    assert torch.allclose(ret, ref + values, atol=1e-5)


def test_gae_all_done_ignores_future():
    rewards, values = torch.randn(6, 3, 4), torch.randn(6, 3, 4)
    adv, _ = compute_gae(rewards, values, torch.randn(3, 4) * 100, torch.ones(6, 4, dtype=torch.bool), 0.95, 0.95)
    assert torch.allclose(adv, rewards - values, atol=1e-6)


@pytest.mark.parametrize("algo", ["ippo", "mappo"])
def test_collect_shapes_and_carry(algo):
    tr = make_trainer(algo)
    last = tr.collect()
    assert last.shape == (3, 64)
    assert tr.buf["obs"].shape == (16, 3, 64, 16)
    assert tr.buf["state"].shape == (16, 64, 57)
    assert tr.buf["dones"].dtype == torch.bool
    assert all(torch.isfinite(v.float()).all() for v in tr.buf.values())
    carried = tr.obs.clone()
    tr.collect()
    assert torch.equal(tr.buf["obs"][0], carried)


@pytest.mark.parametrize("algo", ["ippo", "mappo"])
def test_update_changes_params_and_is_finite(algo):
    tr = make_trainer(algo)
    params = list(tr.actors.parameters()) + list(tr.critics.parameters())
    before = [p.detach().clone() for p in params]
    metrics = tr.update()
    assert all(not torch.equal(b, p) for b, p in zip(before, params))
    for v in metrics.values():
        assert torch.isfinite(torch.tensor(v, dtype=torch.float32)).all()
    assert metrics["env_steps"] == 16 * 64


def test_kl_early_stop_counts_steps():
    steps = {}
    for target in (-1.0, float("inf")):
        tr = make_trainer("mappo", target_kl=target)
        tr.update()
        p = next(iter(tr.actors.parameters()))
        steps[target] = int(tr.actor_opt.state[p]["step"])
    assert steps[-1.0] == 4
    assert steps[float("inf")] == 16


def test_lr_scale_applies_to_both_optimizers():
    tr = make_trainer("ippo")
    tr.update(lr_scale=0.5)
    for opt in (tr.actor_opt, tr.critic_opt):
        assert opt.param_groups[0]["lr"] == pytest.approx(tr.cfg.lr * 0.5)


def test_save_load_roundtrip(tmp_path):
    tr = make_trainer("mappo")
    tr.update()
    path = str(tmp_path / "ckpt.pt")
    tr.save(path)
    other = make_trainer("mappo")
    other.load(path)
    obs = torch.randn(3, 8, 16, device=DEVICE)
    assert torch.equal(tr.actors(obs), other.actors(obs))
    assert other.updates == 1
    with pytest.raises(ValueError):
        make_trainer("ippo").load(path)


def test_trainer_rejects_bad_arguments():
    with pytest.raises(ValueError):
        Trainer(small_config(), "sarsa")
    with pytest.raises(ValueError):
        make_trainer("ippo", minibatch_size=300)

def constant(value):
    return lambda obs: torch.full(obs.shape[:2], value, dtype=torch.long, device=obs.device)


def stay_index():
    return int((MOVES == 0).all(1).nonzero()[0])


def test_simulate_shapes_and_alive_mask():
    cfg = small_config()
    log = simulate(uniform(cfg), cfg, num_envs=256, steps=60)
    assert log["positions"].shape == (60, 3, 256, 2)
    assert log["rewards"].shape == (60, 3, 256)
    assert log["hits"].shape == (60, 2, 256)
    assert log["alive"][0].all()
    assert torch.equal(log["alive"][1:], log["alive"][:-1] & ~log["done"][:-1])
    assert log["done"].any()


def test_summary_is_consistent():
    cfg = small_config()
    log = simulate(uniform(cfg), cfg, num_envs=256, steps=60)
    s = summarize(log)
    caught = (log["done"] & log["alive"]).any(0)
    lengths = log["alive"].sum(0)
    assert (lengths[~caught] == 60).all()
    assert s["capture_rate"] == pytest.approx(caught.float().mean().item())
    assert s["hazard"] * log["alive"].sum().item() == pytest.approx(caught.sum().item(), rel=1e-5)
    assert 0 < s["capture_rate"] < 1
    assert s["time_to_capture"] <= 60


def test_stay_policy_never_captured_and_density_matches_spawns():
    cfg = small_config()
    log = simulate(constant(stay_index()), cfg, num_envs=64, steps=20)
    s = summarize(log)
    assert s["capture_rate"] == 0 and s["length"] == 20
    assert s["step_reward"][2] == pytest.approx(-cfg.step_cost, abs=1e-5)

    n = cfg.grid_size
    density = visit_density(log, n).cpu().numpy()
    spawn = log["positions"][0].cpu().numpy()
    for a in range(3):
        ref = np.zeros((n, n))
        for r, c in spawn[a]:
            ref[r, c] += 1
        assert np.allclose(density[a], ref / ref.sum(), atol=1e-6)


def test_visit_density_is_a_distribution():
    cfg = small_config()
    log = simulate(uniform(cfg), cfg, num_envs=64, steps=20)
    d = visit_density(log, cfg.grid_size)
    assert d.shape == (3, cfg.grid_size, cfg.grid_size)
    assert (d >= 0).all()
    assert torch.allclose(d.sum((1, 2)), torch.ones(3, device=d.device), atol=1e-5)


def test_simulation_is_reproducible():
    cfg = small_config()
    run = lambda seed: summarize(simulate(uniform(cfg), cfg, num_envs=256, steps=60, seed=seed))
    assert run(1) == run(1)
    assert run(1) != run(2)


def test_compose_routes_agents():
    policy = compose(constant(1), constant(3))
    actions = policy(torch.zeros(3, 7, 16, device=DEVICE))
    assert actions.shape == (3, 7)
    assert (actions[:2] == 1).all() and (actions[2] == 3).all()


def test_trace_stops_at_capture():
    cfg = small_config(swap_capture=False)
    for seed in range(20):
        tr = trace(uniform(cfg), cfg, steps=300, seed=seed)
        if tr["captured"]:
            break
    else:
        pytest.fail("no capture in 20 traces")
    length, n = len(tr["rewards"]), cfg.grid_size
    assert tr["positions"].shape == (length + 1, 3, 2)
    assert tr["maps"].shape == (length + 1, n, n)
    assert tr["confidence"].shape == (length + 1, 3)
    assert tr["hits"][-1].any()
    last = tr["positions"][-1]
    assert (last[:2] == last[2]).all(1).any()


def test_load_actors_matches_trainer(tmp_path):
    tr = make_trainer("mappo")
    tr.update()
    path = str(tmp_path / "ckpt.pt")
    tr.save(path)
    actors = load_actors(path, tr.cfg)
    obs = torch.randn(3, 8, 16, device=DEVICE)
    assert torch.equal(actors(obs), tr.actors(obs))


def reference_hazard(cfg, num_envs, steps, seed):
    rng = np.random.default_rng(seed)
    n = cfg.grid_size
    moves = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    cells = np.argsort(rng.random((num_envs, n * n)), axis=1)[:, :3]
    pos = np.stack([cells // n, cells % n], axis=-1)
    alive = np.ones(num_envs, bool)
    captures = alive_steps = 0
    for _ in range(steps):
        new = np.clip(pos + moves[rng.integers(5, size=(num_envs, 3))], 0, n - 1)
        same = (new[:, :2] == new[:, 2:3]).all(-1).any(1)
        swap = ((new[:, :2] == pos[:, 2:3]).all(-1) & (new[:, 2:3] == pos[:, :2]).all(-1)).any(1)
        hit = (same | swap) & alive
        alive_steps += alive.sum()
        captures += hit.sum()
        alive &= ~hit
        pos = new
    return captures / alive_steps


def test_uniform_baseline_matches_independent_reference():
    cfg = small_config()
    s = summarize(simulate(uniform(cfg), cfg, num_envs=4096, steps=100))
    assert s["hazard"] == pytest.approx(reference_hazard(cfg, 4096, 100, seed=0), rel=0.12)
    assert all(0.35 < share < 0.65 for share in s["caught_by"])

def fake_runs(seeds=3, updates=30):
    rng = np.random.default_rng(0)
    return {a: {"reward": rng.normal(size=(seeds, updates, 3)),
                "entropy": rng.random((seeds, updates, 3)),
                "capture": rng.random((seeds, updates))} for a in ("ippo", "mappo")}


def test_smooth_values():
    out = viz.smooth(np.arange(10.0)[None], 3)
    assert out.shape == (1, 8) and np.allclose(out[0], np.arange(1, 9))


def test_load_runs_stacks_seeds(tmp_path):
    for s in range(3):
        np.savez(tmp_path / f"ippo_u30_s{s}.npz", capture=np.zeros(30), reward=np.zeros((30, 3)))
    runs = viz.load_runs(tmp_path, 30)
    assert list(runs) == ["ippo"]
    assert runs["ippo"]["capture"].shape == (3, 30)
    assert runs["ippo"]["reward"].shape == (3, 30, 3)


def test_figures_and_tables_are_written(tmp_path):
    cfg = small_config()
    runs = fake_runs()
    density = visit_density(simulate(uniform(cfg), cfg, num_envs=32, steps=20), cfg.grid_size).cpu().numpy()
    table = {"a": np.random.rand(3, 4), "b": np.random.rand(3, 4)}
    viz.plot_curves(runs, tmp_path / "c.png", window=5)
    viz.plot_density(density, tmp_path / "d.png", "x")
    viz.plot_trace(trace(uniform(cfg), cfg, steps=20), tmp_path / "t.png")
    viz.plot_matchups(table, tmp_path / "m.png")
    viz.write_table(table, tmp_path / "m.csv")
    for name in ("c.png", "d.png", "t.png", "m.png", "m.csv"):
        assert (tmp_path / name).stat().st_size > 0
    assert viz.paired_report(runs, tail=5)["n"] == 3

def save_pair(tmp_path, seeds):
    for seed in range(seeds):
        for algo in ("ippo", "mappo"):
            make_trainer(algo).save(str(tmp_path / f"{algo}_u1_s{seed}.pt"))


def test_ring_mask_counts_border_cells():
    mask = exp.ring_mask(16, torch.device("cpu"))
    assert int(mask.sum()) == 60
    assert mask[0].all() and mask[-1].all() and mask[:, 0].all() and mask[:, -1].all()
    assert not mask[1:-1, 1:-1].any()


def test_blind_zeroes_sighting_features_without_mutating_input():
    seen = []

    def probe(obs):
        seen.append(obs.clone())
        return torch.zeros(obs.shape[:2], dtype=torch.long, device=obs.device)

    obs = torch.rand(3, 5, 16, device=DEVICE) + 1
    exp.blind(probe)(obs)
    assert (seen[0][..., -3:] == 0).all()
    assert torch.equal(seen[0][..., :-3], obs[..., :-3])
    assert (obs[..., -3:] > 0).all()


def test_stay_put_always_picks_the_stay_action():
    actions = exp.stay_put()(torch.zeros(3, 9, 16, device=DEVICE))
    assert (actions == stay_index()).all()


def test_distortion_sweep_shapes_and_consistency(tmp_path):
    save_pair(tmp_path, seeds=2)
    cfg = small_config()
    table = exp.distortion_sweep(str(tmp_path), 1, 2, deltas=(0.15, 0.8), cfg=cfg, num_envs=64)
    assert set(table) == {"random", "ippo", "mappo"}
    assert all(v.shape == (2, 2, 4) for v in table.values())
    actors = load_actors(str(tmp_path / "ippo_u1_s1.pt"), cfg)
    direct = evaluate(sampled(actors), cfg, 64, 100, seed=EVAL_SEED + 1)
    assert table["ippo"][0, 1, 0] == pytest.approx(direct["hazard"])
    assert not np.allclose(table["random"][0], table["random"][1])


def test_ablation_rows_and_ranges(tmp_path):
    save_pair(tmp_path, seeds=1)
    table = exp.ablation(str(tmp_path), 1, 1, small_config(), num_envs=64)
    assert len(table) == 10
    assert "stay-put traders" in table and "mappo traders vs blind mm" in table
    for rows in table.values():
        assert rows.shape == (1, 2)
        assert rows[0, 0] >= 0 and 0 <= rows[0, 1] <= 1


def test_sweep_outputs_are_written(tmp_path):
    table = {name: np.random.rand(2, 3, 4) for name in ("random", "ippo", "mappo")}
    viz.plot_sweep(table, (0.0, 0.5), tmp_path / "s.png")
    viz.write_table({"a": np.random.rand(3, 2)}, tmp_path / "a.csv", exp.ABLATION_COLUMNS, label="case")
    assert (tmp_path / "s.png").stat().st_size > 0
    header = (tmp_path / "a.csv").read_text().splitlines()[0]
    assert header == "case,hazard_mean,hazard_std,ring_share_mean,ring_share_std"

def test_ci95_matches_manual():
    x = np.array([[1.0, 3.0], [2.0, 6.0], [3.0, 9.0]])
    assert np.allclose(viz.ci95(x), 1.96 * np.array([1.0, 3.0]) / np.sqrt(3))


def test_figures_write_png_only(tmp_path):
    table = {"ippo traders": np.random.rand(3, 2) + 0.1, "stay-put traders": np.random.rand(3, 2) + 0.1}
    viz.plot_ablation(table, tmp_path / "a.png", 0.234)
    viz.plot_paired(fake_runs(), tmp_path / "p.png", tail=5)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png", "p.png"]
    assert all(f.stat().st_size > 0 for f in tmp_path.iterdir())


def test_policy_names_and_colors():
    assert viz.policy_names("ippo traders blind") == ("IPPO, sightings zeroed", "random")
    assert viz.policy_names("mappo traders vs ippo mm") == ("MAPPO", "IPPO")
    assert viz.algo_color("ippo traders vs mappo mm") == viz.MIXED_COLOR
    assert viz.algo_color("stay-put traders") == viz.NEUTRAL_COLOR
    assert viz.algo_color("mappo greedy") == viz.ALGO_COLORS["mappo"]