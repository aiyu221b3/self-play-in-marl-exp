from typing import Tuple, Dict
import torch

try:
    from .config import CFG, Config, DEV
except ImportError:
    from config import CFG, Config, DEV


# action delta lookup (0: up, 1: down, 2: left, 3: right, 4: stay)
MOVES = torch.tensor(
    [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]],
    dtype=torch.long,
    device=DEV,
)


def normalize_maps(z: torch.Tensor) -> torch.Tensor:
    """batch of 2d grids (B, N, N) into [0,1]"""
    z_min = z.amin(dim=(1, 2), keepdim=True)
    z_shifted = z - z_min
    z_max = z_shifted.amax(dim=(1, 2), keepdim=True)
    return z_shifted / (z_max + 1e-8)


def generate_maps(
    batch_size: int = CFG.num_envs,
    distortion: float = CFG.terrain_dist,
    grid_size: int = CFG.grid_size,
    device: torch.device = DEV,
) -> torch.Tensor:
    """2d reward landscapes :)"""
    u = torch.linspace(0.0, 1.0, grid_size, device=device)
    X, Y = torch.meshgrid(u, u, indexing="ij")  # (N, N)

    family = torch.randint(0, 5, (batch_size,), device=device)
    z = torch.zeros(batch_size, grid_size, grid_size, device=device)

    # fam 0: single gaussian peak
    c = torch.rand(batch_size, 2, device=device)
    s = torch.rand(batch_size, device=device) * 0.18 + 0.07
    g0 = torch.exp(
        -((X[None] - c[:, 0, None, None]) ** 2 + (Y[None] - c[:, 1, None, None]) ** 2)
        / (2.0 * s[:, None, None] ** 2)
    )
    z = torch.where((family == 0)[:, None, None], g0, z)

    # fam 1: linear directional gradient plane
    ax = torch.rand(batch_size, device=device) * 1.5 + 0.5
    ay = torch.rand(batch_size, device=device) * 1.5 + 0.5
    g1 = ax[:, None, None] * X[None] + ay[:, None, None] * Y[None]
    z = torch.where((family == 1)[:, None, None], g1, z)

    # fam 2: sinusoidal ridges
    sx = torch.rand(batch_size, device=device) * 8.0 + 6.0
    sy = torch.rand(batch_size, device=device) * 8.0 + 6.0
    g2 = (torch.sin(X[None] * sx[:, None, None]) + torch.cos(Y[None] * sy[:, None, None]) + 2.0) / 4.0
    z = torch.where((family == 2)[:, None, None], g2, z)

    # fam 3: bimodal double gaussian peaks
    c1 = torch.rand(batch_size, 2, device=device)
    c2 = torch.rand(batch_size, 2, device=device)
    s1 = torch.rand(batch_size, device=device) * 0.12 + 0.05
    s2 = torch.rand(batch_size, device=device) * 0.12 + 0.05
    peak1 = torch.exp(
        -((X[None] - c1[:, 0, None, None]) ** 2 + (Y[None] - c1[:, 1, None, None]) ** 2)
        / (2.0 * s1[:, None, None] ** 2)
    )
    peak2 = torch.exp(
        -((X[None] - c2[:, 0, None, None]) ** 2 + (Y[None] - c2[:, 1, None, None]) ** 2)
        / (2.0 * s2[:, None, None] ** 2)
    )
    g3 = peak1 + 0.8 * peak2
    z = torch.where((family == 3)[:, None, None], g3, z)

    # fam 4: high-freq rectified sine-cosine grid
    g4 = torch.abs(torch.sin(X * 10.0) * torch.cos(Y * 10.0)).expand(batch_size, -1, -1)
    z = torch.where((family == 4)[:, None, None], g4, z)

    noisy_z = (1.0 - distortion) * z + distortion * torch.rand_like(z)
    return normalize_maps(noisy_z)


def sample_distinct_positions(
    batch_size: int, grid_size: int = CFG.grid_size, device: torch.device = DEV
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """o(1) gpu samp of 3 non-overlapping (x,y) coords per env"""
    num_cells = grid_size * grid_size
    rand_scores = torch.rand(batch_size, num_cells, device=device)
    flat_indices = rand_scores.topk(k=3, dim=1).indices  # (B, 3)
    rows = flat_indices // grid_size
    cols = flat_indices % grid_size
    coords = torch.stack([rows, cols], dim=-1)  # (B, 3, 2)
    return coords[:, 0, :], coords[:, 1, :], coords[:, 2, :]


def extract_patch(
    z: torch.Tensor, pos: torch.Tensor, radius: int = CFG.patch_rad
) -> torch.Tensor:
    """gather (2r+1)x(2r+1) local terrain patch -> (B, 9)"""
    b, n, _ = z.shape
    d = torch.arange(-radius, radius + 1, device=z.device)
    dx, dy = torch.meshgrid(d, d, indexing="ij")
    # clamp so edge lookouts don't crash out of bounds :<
    ix = (pos[:, 0, None, None] + dx).clamp(0, n - 1)
    iy = (pos[:, 1, None, None] + dy).clamp(0, n - 1)
    b_idx = torch.arange(b, device=z.device)[:, None, None]
    return z[b_idx, ix, iy].reshape(b, -1)


def chebyshev_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """l_inf dist: max(|dx|, |dy|)"""
    return (a - b).abs().amax(dim=1)


def build_agent_obs(
    z: torch.Tensor,
    pos: torch.Tensor,
    vel: torch.Tensor,
    last_seen: torch.Tensor,
    belief_tau: torch.Tensor,
    radius: int = CFG.patch_rad,
) -> torch.Tensor:
    """16d local obs: 2 pos + 2 vel + 9 patch + 2 rel_target + 1 tau"""
    scale = float(z.shape[1] - 1)
    norm_pos = pos.float() / scale
    norm_vel = vel.float()
    patch = extract_patch(z, pos, radius=radius)

    # zero out rel_target when unseen (tau ~ 0) so no -1 sentinel aliasing 
    seen_mask = (belief_tau > 1e-4).float()
    rel_target = ((last_seen.float() - pos.float()) / scale) * seen_mask
    return torch.cat([norm_pos, norm_vel, patch, rel_target, belief_tau], dim=1)


def build_critic_state(
    o1: torch.Tensor,
    o2: torch.Tensor,
    om: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    pm: torch.Tensor,
    grid_size: int = CFG.grid_size,
) -> torch.Tensor:
    """57d global state for centralized critic: 48d joint obs + 9d pairwise geom"""
    scale = float(grid_size - 1)
    pairs = []
    for a, b in [(p1, pm), (p2, pm), (p1, p2)]:
        rel = (b.float() - a.float()) / scale
        dist = chebyshev_dist(a, b).float().unsqueeze(1) / scale
        pairs.extend([rel, dist])
    return torch.cat([o1, o2, om, *pairs], dim=1)


class VectorizedMarketEnv:
    """gpu-vectorized 3-agent pomdp w/ liquidity depletion & belief decay"""

    def __init__(
        self,
        num_envs: int = CFG.num_envs,
        distortion: float = CFG.terrain_dist,
        cfg: Config = CFG,
    ):
        self.cfg = cfg
        self.num_envs = num_envs
        self.grid_size = cfg.grid_size
        self.distortion = distortion
        self.device = cfg.torch_device
        self.moves = MOVES.to(self.device)

        self.base_z = torch.empty(0, device=self.device)
        self.curr_z = torch.empty(0, device=self.device)
        self.p1 = torch.empty(0, device=self.device)
        self.p2 = torch.empty(0, device=self.device)
        self.pm = torch.empty(0, device=self.device)
        self.v1 = torch.empty(0, device=self.device)
        self.v2 = torch.empty(0, device=self.device)
        self.vm = torch.empty(0, device=self.device)
        self.s1 = torch.empty(0, device=self.device)
        self.s2 = torch.empty(0, device=self.device)
        self.sm = torch.empty(0, device=self.device)
        self.tau1 = torch.empty(0, device=self.device)
        self.tau2 = torch.empty(0, device=self.device)
        self.taum = torch.empty(0, device=self.device)

    def _update_sightings(self, mask: torch.Tensor | None = None) -> None:
        # check 7x7 radar box & decay old memories :/
        d1 = chebyshev_dist(self.p1, self.pm)
        d2 = chebyshev_dist(self.p2, self.pm)
        n1 = d1 <= self.cfg.sight_rad
        n2 = d2 <= self.cfg.sight_rad
        nm = torch.minimum(d1, d2) <= self.cfg.sight_rad

        new_s1 = torch.where(n1[:, None], self.pm, self.s1)
        new_s2 = torch.where(n2[:, None], self.pm, self.s2)
        new_tau1 = torch.where(n1[:, None], torch.ones_like(self.tau1), self.tau1 * self.cfg.belief_decay)
        new_tau2 = torch.where(n2[:, None], torch.ones_like(self.tau2), self.tau2 * self.cfg.belief_decay)

        # mm locks onto whichever trader is closer
        closest_td = torch.where((d1 <= d2)[:, None], self.p1, self.p2)
        new_sm = torch.where(nm[:, None], closest_td, self.sm)
        new_taum = torch.where(nm[:, None], torch.ones_like(self.taum), self.taum * self.cfg.belief_decay)

        if mask is None:
            self.s1, self.s2, self.sm = new_s1, new_s2, new_sm
            self.tau1, self.tau2, self.taum = new_tau1, new_tau2, new_taum
        else:
            # only update newly reset envs so continuing envs don't double-decay 
            m2 = mask[:, None]
            self.s1 = torch.where(m2, new_s1, self.s1)
            self.s2 = torch.where(m2, new_s2, self.s2)
            self.sm = torch.where(m2, new_sm, self.sm)
            self.tau1 = torch.where(m2, new_tau1, self.tau1)
            self.tau2 = torch.where(m2, new_tau2, self.tau2)
            self.taum = torch.where(m2, new_taum, self.taum)

    def reset(
        self, custom_maps: torch.Tensor | None = None
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        if custom_maps is not None:
            self.base_z = custom_maps.clone().to(self.device)
            self.num_envs = self.base_z.shape[0]
        else:
            self.base_z = generate_maps(self.num_envs, self.distortion, self.grid_size, self.device)
        self.curr_z = self.base_z.clone()

        self.p1, self.p2, self.pm = sample_distinct_positions(self.num_envs, self.grid_size, self.device)
        self.v1 = torch.zeros_like(self.p1)
        self.v2 = torch.zeros_like(self.p2)
        self.vm = torch.zeros_like(self.pm)

        self.s1 = self.p1.clone()
        self.s2 = self.p2.clone()
        self.sm = self.pm.clone()
        self.tau1 = torch.zeros(self.num_envs, 1, device=self.device)
        self.tau2 = torch.zeros(self.num_envs, 1, device=self.device)
        self.taum = torch.zeros(self.num_envs, 1, device=self.device)

        self._update_sightings()
        return self.get_obs(), self.get_critic_state()

    def get_obs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o1 = build_agent_obs(self.curr_z, self.p1, self.v1, self.s1, self.tau1, self.cfg.patch_rad)
        o2 = build_agent_obs(self.curr_z, self.p2, self.v2, self.s2, self.tau2, self.cfg.patch_rad)
        om = build_agent_obs(self.curr_z, self.pm, self.vm, self.sm, self.taum, self.cfg.patch_rad)
        return o1, o2, om

    def get_critic_state(self) -> torch.Tensor:
        o1, o2, om = self.get_obs()
        return build_critic_state(o1, o2, om, self.p1, self.p2, self.pm, self.grid_size)

    def reset_done_envs(self, done: torch.Tensor, regen_maps: bool = True) -> None:
        # pure gpu masked reset, zero cpu-gpu syncs :)
        m2 = done[:, None]
        m3 = done[:, None, None]

        if regen_maps:
            fresh_z = generate_maps(self.num_envs, self.distortion, self.grid_size, self.device)
            self.base_z = torch.where(m3, fresh_z, self.base_z)
        self.curr_z = torch.where(m3, self.base_z, self.curr_z)

        np1, np2, npm = sample_distinct_positions(self.num_envs, self.grid_size, self.device)
        self.p1 = torch.where(m2, np1, self.p1)
        self.p2 = torch.where(m2, np2, self.p2)
        self.pm = torch.where(m2, npm, self.pm)

        z_vel = torch.zeros_like(self.v1)
        self.v1 = torch.where(m2, z_vel, self.v1)
        self.v2 = torch.where(m2, z_vel, self.v2)
        self.vm = torch.where(m2, z_vel, self.vm)

        self.s1 = torch.where(m2, self.p1, self.s1)
        self.s2 = torch.where(m2, self.p2, self.s2)
        self.sm = torch.where(m2, self.pm, self.sm)

        z_tau = torch.zeros_like(self.tau1)
        self.tau1 = torch.where(m2, z_tau, self.tau1)
        self.tau2 = torch.where(m2, z_tau, self.tau2)
        self.taum = torch.where(m2, z_tau, self.taum)

        # pass mask=done so non-terminated envs don't decay twice! 
        self._update_sightings(mask=done)

    def step(
        self,
        a1: torch.Tensor,
        a2: torch.Tensor,
        am: torch.Tensor,
        auto_reset: bool = True,
        regen_maps_on_reset: bool = True,
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        b = self.num_envs
        b_idx = torch.arange(b, device=self.device)

        # move & calc realized vel after wall clamp
        old_p1, old_p2, old_pm = self.p1, self.p2, self.pm
        self.p1 = (self.p1 + self.moves[a1]).clamp(0, self.grid_size - 1)
        self.p2 = (self.p2 + self.moves[a2]).clamp(0, self.grid_size - 1)
        self.pm = (self.pm + self.moves[am]).clamp(0, self.grid_size - 1)

        self.v1 = self.p1 - old_p1
        self.v2 = self.p2 - old_p2
        self.vm = self.pm - old_pm

        # harvest liquidity before depleting cell
        r1 = self.curr_z[b_idx, self.p1[:, 0], self.p1[:, 1]] - self.cfg.step_cost
        r2 = self.curr_z[b_idx, self.p2[:, 0], self.p2[:, 1]] - self.cfg.step_cost
        rm = torch.full((b,), -self.cfg.step_cost, device=self.device)

        # deplete harvested cells & regen board toward base_z 
        dep = 1.0 - self.cfg.depletion_rate
        self.curr_z[b_idx, self.p1[:, 0], self.p1[:, 1]] *= dep
        self.curr_z[b_idx, self.p2[:, 0], self.p2[:, 1]] *= dep
        self.curr_z = (self.curr_z + self.cfg.regen_rate * (self.base_z - self.curr_z)).clamp(0.0, 1.0)

        # check mm capture collisions :<
        hit_1 = (self.p1 == self.pm).all(dim=1)
        hit_2 = (self.p2 == self.pm).all(dim=1)
        done = hit_1 | hit_2

        cap = self.cfg.capture_rew
        r1 = torch.where(hit_1, torch.full_like(r1, -cap), r1)
        r2 = torch.where(hit_2, torch.full_like(r2, -cap), r2)
        rm = torch.where(done, torch.full_like(rm, cap), rm)

        self._update_sightings()
        info = {"hit_1": hit_1, "hit_2": hit_2}

        if auto_reset:
            self.reset_done_envs(done, regen_maps=regen_maps_on_reset)

        return self.get_obs(), self.get_critic_state(), (r1, r2, rm), done, info