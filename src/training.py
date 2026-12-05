"""ippo and mappo trainer. b -> envs, t -> rollout steps, a -> agents, n -> t*b samples."""

import torch

from .agents import Actors, CentralCritic, LocalCritics, clip_grad_per_model_
from .config import CFG, Config
from .environment import Tensor, VectorizedMarketEnv


def compute_gae(rewards: Tensor, values: Tensor, last_value: Tensor, dones: Tensor,
                gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """rewards, values (t,a,b); last_value (a,b); dones (t,b). returns advantages, returns."""
    advantages = torch.empty_like(rewards)
    alive = (~dones).to(rewards.dtype)
    next_value, gae = last_value, torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * alive[t] * next_value - values[t]
        gae = delta + gamma * lam * alive[t] * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages, advantages + values


def flatten(x: Tensor) -> Tensor:
    """(t,a,b,...) -> (a,t*b,...)"""
    return x.transpose(0, 1).flatten(1, 2)


class Trainer:
    def __init__(self, cfg: Config = CFG, algo: str = "mappo"):
        if algo not in ("ippo", "mappo"):
            raise ValueError(f"unknown algo {algo!r}")
        self.cfg, self.algo = cfg, algo
        self.device = cfg.torch_device
        self.env = VectorizedMarketEnv(cfg)
        t, b, a = cfg.rollout_len, self.env.num_envs, cfg.num_agents
        if (t * b) % cfg.minibatch_size:
            raise ValueError("rollout_len * num_envs must be divisible by minibatch_size")

        self.actors = Actors(cfg).to(self.device)
        critic_cls = LocalCritics if algo == "ippo" else CentralCritic
        self.critics = critic_cls(cfg).to(self.device)
        fused = self.device.type == "cuda"
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg.lr, eps=1e-5, fused=fused)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr, eps=1e-5, fused=fused)
        self.generator = torch.Generator(self.device).manual_seed(cfg.seed + 1)
        self.updates = 0

        self.obs, self.state = self.env.reset()
        dev = self.device
        self.buf = {
            "obs": torch.empty(t, a, b, cfg.obs_dim, device=dev),
            "state": torch.empty(t, b, cfg.state_dim, device=dev),
            "actions": torch.empty(t, a, b, dtype=torch.long, device=dev),
            "logp": torch.empty(t, a, b, device=dev),
            "values": torch.empty(t, a, b, device=dev),
            "rewards": torch.empty(t, a, b, device=dev),
            "dones": torch.empty(t, b, dtype=torch.bool, device=dev),
        }

    def critic_values(self, obs: Tensor, state: Tensor) -> Tensor:
        return self.critics(obs if self.algo == "ippo" else state)

    @torch.no_grad()
    def collect(self) -> Tensor:
        """fills the buffer, returns v(s_t) on the post-step obs for bootstrapping.
        auto-reset only replaces obs of finished envs, which (1 - done) masks."""
        buf = self.buf
        for t in range(self.cfg.rollout_len):
            actions, logp = self.actors.act(self.obs)
            buf["obs"][t], buf["state"][t] = self.obs, self.state
            buf["actions"][t], buf["logp"][t] = actions, logp
            buf["values"][t] = self.critic_values(self.obs, self.state)
            out = self.env.step(actions)
            buf["rewards"][t], buf["dones"][t] = out.rewards, out.done
            self.obs, self.state = out.obs, out.state
        return self.critic_values(self.obs, self.state)

    def optimize(self, data: tuple[Tensor, ...]) -> Tensor:
        """ppo epochs over shuffled minibatches. returns mean (kl, clipfrac, entropy, value_loss), each (a,)."""
        cfg, eps = self.cfg, self.cfg.clip_eps
        obs, state, actions, old_logp, old_values, adv, ret = data
        local = self.algo == "ippo"
        history = []
        for _ in range(cfg.ppo_epochs):
            epoch = []
            order = torch.randperm(obs.shape[1], device=self.device, generator=self.generator)
            for idx in order.split(cfg.minibatch_size):
                mb_obs, advantage = obs[:, idx], adv[:, idx]
                logp, entropy = self.actors.evaluate(mb_obs, actions[:, idx])
                log_ratio = logp - old_logp[:, idx]
                ratio = log_ratio.exp()
                policy_loss = torch.max(-advantage * ratio,
                                        -advantage * ratio.clamp(1 - eps, 1 + eps)).mean(1)

                value = self.critics(mb_obs if local else state[idx])
                old_v, target = old_values[:, idx], ret[:, idx]
                clipped = old_v + (value - old_v).clamp(-eps, eps)
                value_loss = torch.max((value - target).square(), (clipped - target).square()).mean(1)

                actor_loss = (policy_loss - cfg.entropy_coef * entropy.mean(1)).sum()
                critic_loss = cfg.value_coef * value_loss.sum()
                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (actor_loss + critic_loss).backward()
                clip_grad_per_model_(self.actors.parameters(), cfg.max_grad_norm)
                clip_grad_per_model_(self.critics.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()
                self.critic_opt.step()

                with torch.no_grad():
                    epoch.append(torch.stack([
                        ((ratio - 1) - log_ratio).mean(1),
                        ((ratio - 1).abs() > eps).float().mean(1),
                        entropy.mean(1),
                        value_loss,
                    ]))
            epoch = torch.stack(epoch).mean(0)
            history.append(epoch)
            if epoch[0].mean().item() > cfg.target_kl:
                break
        return torch.stack(history).mean(0)

    def update(self, lr_scale: float = 1.0) -> dict:
        cfg, buf = self.cfg, self.buf
        for opt in (self.actor_opt, self.critic_opt):
            for group in opt.param_groups:
                group["lr"] = cfg.lr * lr_scale

        self.env.refresh_map_bank()
        last_value = self.collect()
        adv, ret = compute_gae(buf["rewards"], buf["values"], last_value, buf["dones"],
                               cfg.gamma, cfg.gae_lambda)
        adv = flatten(adv)
        adv = (adv - adv.mean(1, keepdim=True)) / adv.std(1, keepdim=True).clamp_min(1e-8)
        data = (flatten(buf["obs"]), buf["state"].flatten(0, 1), flatten(buf["actions"]),
                flatten(buf["logp"]), flatten(buf["values"]), adv, flatten(ret))
        stats = self.optimize(data)

        a = cfg.num_agents
        head = torch.cat([buf["rewards"].mean((0, 2)), buf["dones"].float().mean().reshape(1)])
        packed = torch.cat([head, stats.flatten()]).tolist()
        kl, clipfrac, entropy, value_loss = (packed[a + 1 + a * i: a + 1 + a * (i + 1)] for i in range(4))
        self.updates += 1
        return {
            "update": self.updates,
            "env_steps": self.updates * cfg.rollout_len * self.env.num_envs,
            "reward": packed[:a],
            "capture": packed[a],
            "kl": kl,
            "clipfrac": clipfrac,
            "entropy": entropy,
            "value_loss": value_loss,
        }

    def train(self, num_updates: int, log_every: int = 10) -> list[dict]:
        history = []
        for i in range(num_updates):
            m = self.update(1.0 - i / num_updates)
            history.append(m)
            if log_every and (i + 1) % log_every == 0:
                r = m["reward"]
                print(f"update {m['update']:4d} | steps {m['env_steps'] / 1e6:6.2f}M | "
                      f"r t1 {r[0]:+.3f} t2 {r[1]:+.3f} mm {r[2]:+.3f} | catch {m['capture']:.4f} | "
                      f"ent {sum(m['entropy']) / len(r):.3f} | kl {sum(m['kl']) / len(r):.4f}")
        return history

    def save(self, path: str) -> None:
        torch.save({
            "algo": self.algo,
            "updates": self.updates,
            "actors": self.actors.state_dict(),
            "critics": self.critics.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        if ckpt["algo"] != self.algo:
            raise ValueError(f"checkpoint is {ckpt['algo']}, trainer is {self.algo}")
        self.actors.load_state_dict(ckpt["actors"])
        self.critics.load_state_dict(ckpt["critics"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.updates = ckpt["updates"]