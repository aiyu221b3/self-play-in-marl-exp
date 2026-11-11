import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from tqdm.auto import tqdm

try:
    from .config import CFG, DEV
    from .environment import VectorizedMarketEnv
    from .agents import Agent, C3
except ImportError:
    from config import CFG, DEV
    from environment import VectorizedMarketEnv
    from agents import Agent, C3


def gae(
    r: torch.Tensor,
    v: torch.Tensor,
    dn: torch.Tensor,
    nv: torch.Tensor,
    gamma: float = CFG.gamma,
    lam: float = CFG.gae_lambda,
):
    """backward gae recursion -> returns (advantages, value_targets)"""
    T, B = r.shape
    ad = torch.zeros_like(r)
    last_gae = torch.zeros(B, device=r.device)
    for t in range(T - 1, -1, -1):
        next_val = nv if t == T - 1 else v[t + 1]
        non_term = 1.0 - dn[t].float()
        delta = r[t] + gamma * next_val * non_term - v[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        ad[t] = last_gae
    return ad, ad + v


def upd(
    ag: Agent,
    ob: torch.Tensor,
    ac: torch.Tensor,
    old_lp: torch.Tensor,
    old_v: torch.Tensor,
    ad: torch.Tensor,
    ret: torch.Tensor,
    ep: int = CFG.ppo_epochs,
    bs: int = CFG.minbatch_sz,
):
    """ippo minibatch update w/ clipped value loss & kl check """
    x = ob.flatten(0, 1)
    a = ac.flatten()
    old_l = old_lp.flatten()
    v_old = old_v.flatten()
    ad_f = ad.flatten()
    ret_f = ret.flatten()
    n = x.shape[0]

    tot_l, pol_l, val_l, ent_l, kl_l = 0.0, 0.0, 0.0, 0.0, 0.0
    num_mb = 0

    for _ in range(ep):
        ix = torch.randperm(n, device=DEV)
        for j in range(0, n, bs):
            k = ix[j : j + bs]
            lg, v = ag.net(x[k])
            dist = Categorical(logits=lg)
            lp = dist.log_prob(a[k])

            log_rat = lp - old_l[k]
            rat = log_rat.exp()
            # approx kl estimator: (r - 1) - log(r) >= 0 
            approx_kl = ((rat - 1.0) - log_rat).mean().item()

            # clipped policy surrogate loss
            surr1 = rat * ad_f[k]
            surr2 = rat.clamp(1.0 - CFG.clip_eps, 1.0 + CFG.clip_eps) * ad_f[k]
            pl = -torch.min(surr1, surr2).mean()

            # clipped value loss prevents critic from overfitting one batch :/
            v_clip = v_old[k] + (v - v_old[k]).clamp(-CFG.clip_eps, CFG.clip_eps)
            vl = 0.5 * torch.max((ret_f[k] - v).pow(2), (ret_f[k] - v_clip).pow(2)).mean()

            ent = dist.entropy().mean()
            loss = pl + CFG.value_coeff * vl - CFG.entropy_coeff * ent

            ag.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ag.net.parameters(), CFG.max_grad_norm)
            ag.opt.step()

            tot_l += loss.item()
            pol_l += pl.item()
            val_l += vl.item()
            ent_l += ent.item()
            kl_l += approx_kl
            num_mb += 1

        if (kl_l / max(num_mb, 1)) > CFG.target_kl * 1.5:
            break  # stop early if policy diverges too fast :<

    d = max(num_mb, 1)
    return tot_l / d, pol_l / d, val_l / d, ent_l / d, kl_l / d


def rollout_ippo(env: VectorizedMarketEnv, agents: list[Agent], steps: int = CFG.rollout_steps):
    """collects T steps for ippo & grabs true post-step bootstrap value nv """
    b = env.num_envs
    d_obs = CFG.obs_dim
    O = [torch.empty(steps, b, d_obs, device=DEV) for _ in range(3)]
    A = [torch.empty(steps, b, dtype=torch.long, device=DEV) for _ in range(3)]
    R = [torch.empty(steps, b, device=DEV) for _ in range(3)]
    V = [torch.empty(steps, b, device=DEV) for _ in range(3)]
    L = [torch.empty(steps, b, device=DEV) for _ in range(3)]
    DN = torch.empty(steps, b, device=DEV)

    x1, x2, xm = env.get_obs()
    for k in range(steps):
        a1, l1, v1 = agents[0].act(x1)
        a2, l2, v2 = agents[1].act(x2)
        am, lm, vm = agents[2].act(xm)

        O[0][k], O[1][k], O[2][k] = x1, x2, xm
        A[0][k], A[1][k], A[2][k] = a1, a2, am
        V[0][k], V[1][k], V[2][k] = v1, v2, vm
        L[0][k], L[1][k], L[2][k] = l1, l2, lm

        (x1, x2, xm), _, (r1, r2, rm), dn, _ = env.step(a1, a2, am, auto_reset=True)
        R[0][k], R[1][k], R[2][k] = r1, r2, rm
        DN[k] = dn

    with torch.no_grad():
        nv = [agents[0].net(x1)[1], agents[1].net(x2)[1], agents[2].net(xm)[1]]
    return O, A, R, V, L, DN, nv


def train_ppo(
    n: int = CFG.num_updates,
    b: int = CFG.num_envs,
    t: int = CFG.rollout_steps,
    d: float = CFG.terrain_dist,
    show_progress: bool = True,
):
    """trains 3 independent ppo agents"""
    agents = [Agent(), Agent(), Agent()]
    env = VectorizedMarketEnv(num_envs=b, distortion=d)
    env.reset()

    h = []
    iterator = tqdm(range(n), desc="ippo") if show_progress else range(n)
    for step_idx in iterator:
        # linear lr decay applied before each update 
        frac = 1.0 - (step_idx / float(max(n, 1)))
        cur_lr = CFG.lr * max(frac, 0.05)
        for ag in agents:
            ag.opt.param_groups[0]["lr"] = cur_lr

        O, A, R, V, L, DN, nv = rollout_ippo(env, agents, t)
        for j in range(3):
            with torch.no_grad():
                ad, ret = gae(R[j], V[j], DN, nv[j])
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            upd(agents[j], O[j], A[j], L[j], V[j], ad, ret)
        h.append([r.mean().item() for r in R])
    return agents, np.asarray(h)


def rollout_mappo(
    env: VectorizedMarketEnv,
    agents: list[Agent],
    critic: C3,
    steps: int = CFG.rollout_steps,
):
    """collects T steps w/ centralized critic evaluating 57d global state """
    b = env.num_envs
    d_obs = CFG.obs_dim
    d_crit = CFG.crit_state_dim

    O = [torch.empty(steps, b, d_obs, device=DEV) for _ in range(3)]
    S = torch.empty(steps, b, d_crit, device=DEV)
    A = [torch.empty(steps, b, dtype=torch.long, device=DEV) for _ in range(3)]
    R = [torch.empty(steps, b, device=DEV) for _ in range(3)]
    V = torch.empty(steps, b, 3, device=DEV)
    L = [torch.empty(steps, b, device=DEV) for _ in range(3)]
    DN = torch.empty(steps, b, device=DEV)

    (x1, x2, xm), s_crit = env.get_obs(), env.get_critic_state()
    with torch.no_grad():
        for k in range(steps):
            a1, l1, _ = agents[0].act(x1)
            a2, l2, _ = agents[1].act(x2)
            am, lm, _ = agents[2].act(xm)

            O[0][k], O[1][k], O[2][k] = x1, x2, xm
            S[k] = s_crit
            A[0][k], A[1][k], A[2][k] = a1, a2, am
            V[k] = critic(s_crit)
            L[0][k], L[1][k], L[2][k] = l1, l2, lm

            (x1, x2, xm), s_crit, (r1, r2, rm), dn, _ = env.step(a1, a2, am, auto_reset=True)
            R[0][k], R[1][k], R[2][k] = r1, r2, rm
            DN[k] = dn

        nv = critic(s_crit)
    return O, S, A, R, V, L, DN, nv


def update_mappo(
    agents: list[Agent],
    critic: C3,
    actor_opt: optim.Optimizer,
    critic_opt: optim.Optimizer,
    rollout_data,
    ep: int = CFG.ppo_epochs,
    bs: int = CFG.minbatch_sz,
):
    """decoupled actor & centralized critic update w/ separate grad clipping"""
    O, S, A, R, V, L, DN, nv = rollout_data
    with torch.no_grad():
        AD, RT = [], []
        for j in range(3):
            ad, ret = gae(R[j], V[:, :, j], DN, nv[:, j])
            AD.append(((ad - ad.mean()) / (ad.std() + 1e-8)).detach())
            RT.append(ret.detach())

        X = [O[j].detach().flatten(0, 1) for j in range(3)]
        S_flat = S.detach().flatten(0, 1)
        AC = [A[j].detach().flatten() for j in range(3)]
        OL = [L[j].detach().flatten() for j in range(3)]
        V_old = V.detach().flatten(0, 1)
        AF = [AD[j].flatten() for j in range(3)]
        RR = [RT[j].flatten() for j in range(3)]

    n = X[0].shape[0]
    actor_params = (
        list(agents[0].net.pi_net.parameters())
        + list(agents[1].net.pi_net.parameters())
        + list(agents[2].net.pi_net.parameters())
    )

    tot_l, pol_l, val_l, ent_l, kl_l = 0.0, 0.0, 0.0, 0.0, 0.0
    num_mb = 0

    for _ in range(ep):
        ix = torch.randperm(n, device=DEV)
        for j in range(0, n, bs):
            k = ix[j : j + bs]
            lg = [agents[i].net.policy_logits(X[i][k]) for i in range(3)]
            ds = [Categorical(logits=x) for x in lg]
            lp = [ds[i].log_prob(AC[i][k]) for i in range(3)]
            log_rat = [lp[i] - OL[i][k] for i in range(3)]
            rat = [lr_i.exp() for lr_i in log_rat]

            approx_kl = sum(((rat[i] - 1.0) - log_rat[i]).mean().item() for i in range(3)) / 3.0

            pl = (
                sum(
                    -torch.min(
                        rat[i] * AF[i][k],
                        rat[i].clamp(1.0 - CFG.clip_eps, 1.0 + CFG.clip_eps) * AF[i][k],
                    ).mean()
                    for i in range(3)
                )
                / 3.0
            )
            ent = sum(d.entropy().mean() for d in ds) / 3.0
            actor_loss = pl - CFG.entropy_coeff * ent

            actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor_params, CFG.max_grad_norm)
            actor_opt.step()

            # centralized critic update w/ clipped value loss
            v_pred = critic(S_flat[k])
            v_clip = V_old[k] + (v_pred - V_old[k]).clamp(-CFG.clip_eps, CFG.clip_eps)
            vl = (
                sum(
                    0.5
                    * torch.max(
                        (RR[i][k] - v_pred[:, i]).pow(2),
                        (RR[i][k] - v_clip[:, i]).pow(2),
                    ).mean()
                    for i in range(3)
                )
                / 3.0
            )
            critic_loss = CFG.value_coeff * vl

            critic_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), CFG.max_grad_norm)
            critic_opt.step()

            tot_l += (actor_loss + critic_loss).item()
            pol_l += pl.item()
            val_l += vl.item()
            ent_l += ent.item()
            kl_l += approx_kl
            num_mb += 1

        if (kl_l / max(num_mb, 1)) > CFG.target_kl * 1.5:
            break

    d = max(num_mb, 1)
    return tot_l / d, pol_l / d, val_l / d, ent_l / d, kl_l / d


def train_mappo(
    n: int = CFG.num_updates,
    b: int = CFG.num_envs,
    t: int = CFG.rollout_steps,
    d: float = CFG.terrain_dist,
    show_progress: bool = True,
):
    """trains 3 mappo agents w/ 57d centralized critic """
    agents = [Agent(), Agent(), Agent()]
    critic = C3().to(DEV)

    # only register pi_net params so local v_net isn't dead weight in optimizer!
    actor_params = (
        list(agents[0].net.pi_net.parameters())
        + list(agents[1].net.pi_net.parameters())
        + list(agents[2].net.pi_net.parameters())
    )
    actor_opt = optim.Adam(actor_params, lr=CFG.lr, eps=1e-5)
    critic_opt = optim.Adam(critic.parameters(), lr=CFG.lr, eps=1e-5)

    env = VectorizedMarketEnv(num_envs=b, distortion=d)
    env.reset()

    h, l = [], []
    iterator = tqdm(range(n), desc="mappo") if show_progress else range(n)
    for step_idx in iterator:
        # linear lr decay for both actor & critic optimizers inside the loop 
        frac = 1.0 - (step_idx / float(max(n, 1)))
        cur_lr = CFG.lr * max(frac, 0.05)
        actor_opt.param_groups[0]["lr"] = cur_lr
        critic_opt.param_groups[0]["lr"] = cur_lr

        q = rollout_mappo(env, agents, critic, t)
        l.append(update_mappo(agents, critic, actor_opt, critic_opt, q))
        h.append([r.mean().item() for r in q[3]])
    return agents, critic, np.asarray(h), np.asarray(l)