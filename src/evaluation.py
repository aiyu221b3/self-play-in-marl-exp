import numpy as np
import torch

try:
    from .config import CFG, DEV
    from .environment import VectorizedMarketEnv
except ImportError:
    from config import CFG, DEV
    from environment import VectorizedMarketEnv


@torch.no_grad()
def trace_detailed(z: torch.Tensor, agents: list, t: int = 80):
    """single-env greedy rollout recording coords, belief tau, & depleted map """
    env = VectorizedMarketEnv(num_envs=1)
    env.reset(custom_maps=z[:1])

    q1 = [env.p1[0].cpu().numpy()]
    q2 = [env.p2[0].cpu().numpy()]
    qm = [env.pm[0].cpu().numpy()]
    taus = [[env.tau1[0, 0].item(), env.tau2[0, 0].item(), env.taum[0, 0].item()]]
    rews = []

    for _ in range(t):
        x1, x2, xm = env.get_obs()
        a1 = agents[0].greedy_act(x1)
        a2 = agents[1].greedy_act(x2)
        am = agents[2].greedy_act(xm)

        _, _, (r1, r2, rm), dn, _ = env.step(a1, a2, am, auto_reset=False)
        q1.append(env.p1[0].cpu().numpy())
        q2.append(env.p2[0].cpu().numpy())
        qm.append(env.pm[0].cpu().numpy())
        taus.append([env.tau1[0, 0].item(), env.tau2[0, 0].item(), env.taum[0, 0].item()])
        rews.append([r1[0].item(), r2[0].item(), rm[0].item()])
        if dn[0]:
            break

    return {
        "q1": np.asarray(q1),
        "q2": np.asarray(q2),
        "qm": np.asarray(qm),
        "taus": np.asarray(taus),
        "rews": np.asarray(rews),
        "base_z": env.base_z[0].cpu().numpy(),
        "final_z": env.curr_z[0].cpu().numpy(),
    }


@torch.no_grad()
def trace(z: torch.Tensor, agents: list, t: int = 80):
    """compat wrapper returning (q1, q2, qm) trajectory arrays"""
    res = trace_detailed(z, agents, t=t)
    return res["q1"], res["q2"], res["qm"]


@torch.no_grad()
def evaluate(
    agents: list,
    n: int = CFG.num_envs,
    t: int = 100,
    d: float = CFG.terrain_dist,
):
    """batched eval w/ auto_reset=True so mm can't farm captured traders :<"""
    env = VectorizedMarketEnv(num_envs=n, distortion=d)
    env.reset()
    rr = [[], [], []]
    hh = []

    for _ in range(t):
        x1, x2, xm = env.get_obs()
        a1 = agents[0].greedy_act(x1)
        a2 = agents[1].greedy_act(x2)
        am = agents[2].greedy_act(xm)
        _, _, (r1, r2, rm), dn, _ = env.step(a1, a2, am, auto_reset=True)
        rr[0].append(r1)
        rr[1].append(r2)
        rr[2].append(rm)
        hh.append(dn)

    mean_rews = np.array([torch.stack(rr[j]).mean().item() for j in range(3)])
    cap_rate = torch.stack(hh).any(dim=0).float().mean().item()
    return mean_rews, cap_rate


@torch.no_grad()
def density(agents: list, zs: np.ndarray, e: int = 200, t: int = 80):
    """batched gpu visitation heatmap across e parallel episodes """
    z_tensor = torch.as_tensor(zs, dtype=torch.float32, device=DEV)
    idx = torch.randint(0, z_tensor.shape[0], (e,), device=DEV)
    batch_maps = z_tensor[idx]

    env = VectorizedMarketEnv(num_envs=e)
    env.reset(custom_maps=batch_maps)
    n = env.grid_size
    d = [np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))]

    for _ in range(t):
        for j, p in enumerate([env.p1, env.p2, env.pm]):
            coords = p.cpu().numpy()
            np.add.at(d[j], (coords[:, 0], coords[:, 1]), 1)

        x1, x2, xm = env.get_obs()
        a1 = agents[0].greedy_act(x1)
        a2 = agents[1].greedy_act(x2)
        am = agents[2].greedy_act(xm)
        env.step(a1, a2, am, auto_reset=True, regen_maps_on_reset=False)

    return d