"""
0 -> t1, 1 -> t2, 2 -> mm
b -> envs, n -> grid size, d -> observation dimension
positions use (row, column)
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .config import CFG, Config


Tensor = torch.Tensor

T1, T2, MM = 0, 1, 2
TAU = 2.0 * math.pi

# action lookup table
MOVES = torch.tensor(
    [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]],
    dtype=torch.long,
)


def normalize_maps(z: Tensor) -> Tensor:
    """min-max normalize each map into [0, 1]."""
    z = z - z.amin(dim=(1, 2), keepdim=True)
    scale = z.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return z / scale


def generate_maps(
    count: int,
    distortion: float,
    grid_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """generate count terrain maps with shape (count, n, n)."""

    if count < 1:
        raise ValueError("count must be positive")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    if not 0.0 <= distortion <= 1.0:
        raise ValueError("distortion must be in [0, 1]")

    def uniform(low: float = 0.0, high: float = 1.0) -> Tensor:
        return low + (high - low) * torch.rand(
            count,
            1,
            1,
            device=device,
            generator=generator,
        )

    u = torch.linspace(0.0, 1.0, grid_size, device=device)
    x, y = torch.meshgrid(u, u, indexing="ij")
    x = x.unsqueeze(0)
    y = y.unsqueeze(0)

    def gaussian(sigma: Tensor) -> Tensor:
        center_x = uniform()
        center_y = uniform()
        distance_sq = (x - center_x).square() + (y - center_y).square()
        return torch.exp(-distance_sq / (2.0 * sigma.square()))

    single_peak = gaussian(uniform(0.07, 0.25))

    # random gradient direction removes the fixed bottom-right bias
    angle = uniform(0.0, TAU)
    plane = torch.cos(angle) * x + torch.sin(angle) * y

    ridge_x = uniform(6.0, 14.0)
    ridge_y = uniform(6.0, 14.0)
    phase_x = uniform(0.0, TAU)
    phase_y = uniform(0.0, TAU)
    ridges = (
        torch.sin(ridge_x * x + phase_x)
        + torch.cos(ridge_y * y + phase_y)
        + 2.0
    ) / 4.0

    double_peak = gaussian(uniform(0.08, 0.20))
    double_peak = double_peak + 0.8 * gaussian(uniform(0.08, 0.20))

    egg_phase_x = uniform(0.0, TAU)
    egg_phase_y = uniform(0.0, TAU)
    egg_crate = (
        torch.sin(10.0 * x + egg_phase_x)
        * torch.cos(10.0 * y + egg_phase_y)
    ).abs()

    surfaces = torch.stack(
        [single_peak, plane, ridges, double_peak, egg_crate],
        dim=0,
    )

    families = torch.randint(
        0,
        len(surfaces),
        (count,),
        device=device,
        generator=generator,
    )
    batch_indices = torch.arange(count, device=device)
    z = surfaces[families, batch_indices]

    # normalize first so distortion has comparable meaning across families
    z = normalize_maps(z)
    noise = torch.rand(
        count,
        grid_size,
        grid_size,
        device=device,
        generator=generator,
    )
    z = (1.0 - distortion) * z + distortion * noise
    return normalize_maps(z)


def sample_distinct_cells(
    count: int,
    grid_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """sample three distinct cells per env with shape (3, b, 2)."""

    cell_count = grid_size * grid_size
    if cell_count < 3:
        raise ValueError("the grid must contain at least three cells")

    first = torch.randint(
        0,
        cell_count,
        (count,),
        device=device,
        generator=generator,
    )
    second = torch.randint(
        0,
        cell_count - 1,
        (count,),
        device=device,
        generator=generator,
    )
    third = torch.randint(
        0,
        cell_count - 2,
        (count,),
        device=device,
        generator=generator,
    )

    # map the second sample around the occupied first cell
    second = second + (second >= first)

    lower = torch.minimum(first, second)
    upper = torch.maximum(first, second)

    # map the third sample around both occupied cells
    third = third + (third >= lower)
    third = third + (third >= upper)

    flat = torch.stack([first, second, third], dim=0)
    rows = flat // grid_size
    columns = flat % grid_size
    return torch.stack([rows, columns], dim=-1)


def chebyshev_distance(a: Tensor, b: Tensor) -> Tensor:
    """calculate l-infinity distance over the final dimension."""
    return (a - b).abs().amax(dim=-1)


class StepOutput(NamedTuple):
    obs: Tensor
    state: Tensor
    rewards: Tensor
    done: Tensor
    info: dict[str, Tensor]


class VectorizedMarketEnv:
    def __init__(
        self,
        cfg: Config = CFG,
        num_envs: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.num_envs = num_envs if num_envs is not None else cfg.num_envs
        self.grid_size = cfg.grid_size

        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(cfg.seed)

        self.moves = MOVES.to(self.device)

        offsets = torch.arange(
            -cfg.patch_rad,
            cfg.patch_rad + 1,
            device=self.device,
        )
        row_offsets, column_offsets = torch.meshgrid(
            offsets,
            offsets,
            indexing="ij",
        )
        self.patch_row_offsets = row_offsets.flatten()
        self.patch_column_offsets = column_offsets.flatten()

        self.pair_first = torch.tensor(
            [T1, T2, T1],
            dtype=torch.long,
            device=self.device,
        )
        self.pair_second = torch.tensor(
            [MM, MM, T2],
            dtype=torch.long,
            device=self.device,
        )

        self.map_bank = generate_maps(
            cfg.bank_size,
            cfg.terrain_dist,
            cfg.grid_size,
            self.device,
            self.generator,
        )

        self._allocate_batch_helpers()
        self._ready = False

    def _allocate_batch_helpers(self) -> None:
        self.batch_indices = torch.arange(
            self.num_envs,
            device=self.device,
        )

    def _resize(self, num_envs: int) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")

        self.num_envs = num_envs
        self._allocate_batch_helpers()

    def _draw_maps(self) -> Tensor:
        indices = torch.randint(
            0,
            self.map_bank.shape[0],
            (self.num_envs,),
            device=self.device,
            generator=self.generator,
        )
        return self.map_bank[indices]

    @torch.no_grad()
    def refresh_map_bank(self, fraction: float = 0.125) -> None:
        """regenerate part of the map bank."""

        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1]")

        refresh_count = max(
            1,
            int(self.map_bank.shape[0] * fraction),
        )
        indices = torch.randperm(
            self.map_bank.shape[0],
            device=self.device,
            generator=self.generator,
        )[:refresh_count]

        self.map_bank[indices] = generate_maps(
            refresh_count,
            self.cfg.terrain_dist,
            self.grid_size,
            self.device,
            self.generator,
        )

    def _sight_targets(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        distances = chebyshev_distance(
            positions[:2],
            positions[MM],
        )
        trader_visible = distances <= self.cfg.sight_rad

        closest_trader = torch.where(
            (distances[0] <= distances[1]).unsqueeze(-1),
            positions[T1],
            positions[T2],
        )

        targets = torch.stack(
            [
                positions[MM],
                positions[MM],
                closest_trader,
            ],
            dim=0,
        )
        visible = torch.cat(
            [
                trader_visible,
                trader_visible.any(dim=0, keepdim=True),
            ],
            dim=0,
        )
        return targets, visible

    def _new_beliefs(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        targets, visible = self._sight_targets(positions)

        last_seen = torch.where(
            visible.unsqueeze(-1),
            targets,
            positions,
        )
        confidence = visible.to(torch.float32)
        return last_seen, confidence

    def _update_beliefs(self) -> None:
        targets, visible = self._sight_targets(self.positions)

        self.last_seen = torch.where(
            visible.unsqueeze(-1),
            targets,
            self.last_seen,
        )
        self.confidence.mul_(self.cfg.belief_decay)
        self.confidence.masked_fill_(visible, 1.0)

    def _extract_patches(self) -> Tensor:
        rows = (
            self.positions[..., 0:1]
            + self.patch_row_offsets
        ).clamp(0, self.grid_size - 1)

        columns = (
            self.positions[..., 1:2]
            + self.patch_column_offsets
        ).clamp(0, self.grid_size - 1)

        flat_indices = rows * self.grid_size + columns

        flat_maps = self.current_maps.reshape(
            self.num_envs,
            -1,
        )
        flat_maps = flat_maps.unsqueeze(0).expand(3, -1, -1)

        return flat_maps.gather(2, flat_indices)

    def observations(self) -> Tensor:
        """build observations with shape (3, b, d)."""

        scale = float(self.grid_size - 1)

        visible_memory = (
            self.confidence > self.cfg.tau_eps
        ).unsqueeze(-1)

        relative_target = (
            self.last_seen - self.positions
        ).to(torch.float32) / scale
        relative_target = relative_target * visible_memory

        return torch.cat(
            [
                self.positions.to(torch.float32) / scale,
                self.velocities.to(torch.float32),
                self._extract_patches(),
                relative_target,
                self.confidence.unsqueeze(-1),
            ],
            dim=-1,
        )

    def critic_state(self, observations: Tensor) -> Tensor:
        """build the privileged critic state."""

        scale = float(self.grid_size - 1)

        differences = (
            self.positions[self.pair_second]
            - self.positions[self.pair_first]
        )
        distances = differences.abs().amax(
            dim=-1,
            keepdim=True,
        )

        pairwise = torch.cat(
            [
                differences.to(torch.float32) / scale,
                distances.to(torch.float32) / scale,
            ],
            dim=-1,
        )

        joint_observations = observations.permute(
            1,
            0,
            2,
        ).reshape(self.num_envs, -1)

        pairwise = pairwise.permute(
            1,
            0,
            2,
        ).reshape(self.num_envs, -1)

        return torch.cat(
            [joint_observations, pairwise],
            dim=-1,
        )

    @torch.no_grad()
    def reset(
        self,
        custom_maps: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if custom_maps is None:
            self.base_maps = self._draw_maps()
        else:
            expected = (
                custom_maps.ndim == 3
                and custom_maps.shape[1] == self.grid_size
                and custom_maps.shape[2] == self.grid_size
            )
            if not expected:
                raise ValueError(
                    "custom_maps must have shape "
                    f"(b, {self.grid_size}, {self.grid_size})"
                )

            self._resize(custom_maps.shape[0])
            self.base_maps = custom_maps.to(
                device=self.device,
                dtype=torch.float32,
            ).clone()

            if not torch.isfinite(self.base_maps).all():
                raise ValueError("custom_maps must contain finite values")
            if self.base_maps.min() < 0.0 or self.base_maps.max() > 1.0:
                raise ValueError("custom_maps must be in [0, 1]")

        self.current_maps = self.base_maps.clone()

        self.positions = sample_distinct_cells(
            self.num_envs,
            self.grid_size,
            self.device,
            self.generator,
        )
        self.velocities = torch.zeros_like(self.positions)
        self.last_seen, self.confidence = self._new_beliefs(
            self.positions
        )

        self._ready = True

        obs = self.observations()
        state = self.critic_state(obs)
        return obs, state

    def _reset_finished(
        self,
        done: Tensor,
        regenerate_maps: bool,
    ) -> None:
        map_mask = done[:, None, None]
        vector_mask = done[None, :, None]
        scalar_mask = done[None, :]

        if regenerate_maps:
            new_maps = self._draw_maps()
            self.base_maps = torch.where(
                map_mask,
                new_maps,
                self.base_maps,
            )

        self.current_maps = torch.where(
            map_mask,
            self.base_maps,
            self.current_maps,
        )

        new_positions = sample_distinct_cells(
            self.num_envs,
            self.grid_size,
            self.device,
            self.generator,
        )
        new_last_seen, new_confidence = self._new_beliefs(
            new_positions
        )

        self.positions = torch.where(
            vector_mask,
            new_positions,
            self.positions,
        )
        self.velocities.masked_fill_(vector_mask, 0)
        self.last_seen = torch.where(
            vector_mask,
            new_last_seen,
            self.last_seen,
        )
        self.confidence = torch.where(
            scalar_mask,
            new_confidence,
            self.confidence,
        )

    @torch.no_grad()
    def step(
        self,
        actions: Tensor,
        auto_reset: bool = True,
        regenerate_maps: bool = True,
    ) -> StepOutput:
        if not self._ready:
            raise RuntimeError("call reset before step")

        expected_shape = (3, self.num_envs)
        if actions.shape != expected_shape:
            raise ValueError(
                f"actions must have shape {expected_shape}, "
                f"got {tuple(actions.shape)}"
            )
        if actions.dtype != torch.long:
            raise TypeError("actions must use torch.long")
        if actions.device != self.device:
            raise ValueError(
                f"actions must be on {self.device}, "
                f"got {actions.device}"
            )

        old_positions = self.positions
        self.positions = (
            old_positions + self.moves[actions]
        ).clamp(0, self.grid_size - 1)
        self.velocities = self.positions - old_positions

        flat_cells = (
            self.positions[..., 0] * self.grid_size
            + self.positions[..., 1]
        )

        flat_maps = self.current_maps.view(
            self.num_envs,
            -1,
        )
        trader_cells = flat_cells[:2].transpose(0, 1)

        harvest = flat_maps.gather(
            1,
            trader_cells,
        ).transpose(0, 1)

        rewards = torch.cat(
            [
                harvest,
                harvest.new_zeros(1, self.num_envs),
            ],
            dim=0,
        )
        rewards.sub_(self.cfg.step_cost)

        remaining = 1.0 - self.cfg.depletion_rate

        flat_maps[
            self.batch_indices,
            flat_cells[T1],
        ] *= remaining
        flat_maps[
            self.batch_indices,
            flat_cells[T2],
        ] *= remaining

        self.current_maps.lerp_(
            self.base_maps,
            self.cfg.regen_rate,
        )

        hit = (
            self.positions[:2]
            == self.positions[MM]
        ).all(dim=-1)

        if self.cfg.swap_capture:
            swapped = (
                self.positions[:2]
                == old_positions[MM]
            ).all(dim=-1)
            swapped &= (
                self.positions[MM]
                == old_positions[:2]
            ).all(dim=-1)
            hit |= swapped

        done = hit.any(dim=0)

        rewards[:2].masked_fill_(
            hit,
            -self.cfg.capture_rew,
        )
        rewards[MM].masked_fill_(
            done,
            self.cfg.capture_rew,
        )

        self._update_beliefs()

        if auto_reset:
            self._reset_finished(
                done,
                regenerate_maps,
            )

        obs = self.observations()
        state = self.critic_state(obs)

        return StepOutput(
            obs=obs,
            state=state,
            rewards=rewards,
            done=done,
            info={"hit": hit},
        )