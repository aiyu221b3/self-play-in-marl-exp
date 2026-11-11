from pathlib import Path
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless safe so wsl/terminal never hangs 
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

try:
    from .config import CFG, DEV
    from .environment import generate_maps
    from .evaluation import trace_detailed, evaluate, density
except ImportError:
    from config import CFG, DEV
    from environment import generate_maps
    from evaluation import trace_detailed, evaluate, density


T1 = "#5B9BD5"   # td1 blue
T2 = "#9B7EDE"   # td2 purple
MM = "#E06C75"   # mm coral red
TEXT = "#3A3A45"

terrain = LinearSegmentedColormap.from_list(
    "terrain", ["#F8D7DA", "#D9EAF7", "#D8F3DC", "#FFF1C7", "#E4D7F5"]
)
t1cm = LinearSegmentedColormap.from_list("t1", ["#F2F6FB", "#DDEAF5", "#9ECAE1", "#3182BD"])
t2cm = LinearSegmentedColormap.from_list("t2", ["#F5F0FB", "#E8DEF4", "#BCBDDC", "#756BB1"])
mmcm = LinearSegmentedColormap.from_list("mm", ["#F9EFF1", "#F1D6DA", "#FCAE91", "#DE2D26"])


def save(fig, out: Path, name: str) -> None:
    # mkdir & dump high-dpi png cleanly 
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_voxel_arena(detail: dict, out: Path) -> None:
    """3d voxel terrain + translucent trail blocks + glowing agent pillars """
    z = detail["final_z"]
    q1, q2, qm = detail["q1"], detail["q2"], detail["qm"]
    N = z.shape[0]
    H = 12  # max z-voxel height

    filled = np.zeros((N, N, H), dtype=bool)
    facecolors = np.zeros((N, N, H, 4), dtype=float)

    # 1. quantize continuous z in [0,1] into 1..8 voxel columns
    heights = np.clip((z * 7).astype(int) + 1, 1, 8)
    for x in range(N):
        for y in range(N):
            h = heights[y, x]
            filled[x, y, :h] = True
            rgba = list(terrain(z[y, x]))
            rgba[3] = 0.70  # slightly see-through terrain
            facecolors[x, y, :h] = rgba

    # 2. float trail voxels 1 block above surface :/
    for path, hex_c in [(q1, T1), (q2, T2), (qm, MM)]:
        rgb = matplotlib.colors.to_rgb(hex_c)
        for y, x in path[:-1]:
            h = heights[y, x]
            if h < H:
                filled[x, y, h] = True
                facecolors[x, y, h] = [*rgb, 0.50]

    # 3. stack 3-block tall solid agent pillars at final coords 
    for path, hex_c in [(q1, T1), (q2, T2), (qm, MM)]:
        y, x = path[-1]
        h = heights[y, x]
        top = min(h + 3, H)
        rgb = matplotlib.colors.to_rgb(hex_c)
        filled[x, y, h:top] = True
        facecolors[x, y, h:top] = [*rgb, 1.0]

    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(filled, facecolors=facecolors, edgecolor="#ffffff30", linewidth=0.35)

    for hex_c, lbl in [(T1, "Trader 1 Pillar"), (T2, "Trader 2 Pillar"), (MM, "Market Maker Pillar")]:
        ax.scatter([], [], [], color=hex_c, s=90, marker="s", label=lbl)

    ax.view_init(elev=32, azim=-48)
    ax.set_title("3D Voxel Arena: Liquidity Terrain & Agent Pillars", color=TEXT, fontsize=13)
    ax.set_xlabel("X", color=TEXT)
    ax.set_ylabel("Y", color=TEXT)
    ax.set_zlabel("Voxel Z", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "voxel_arena.png")


def plot_voxel_depletion(detail: dict, out: Path) -> None:
    """3d voxel view of remaining terrain + red eaten liquidity caps :<"""
    b_z = detail["base_z"]
    f_z = detail["final_z"]
    N = b_z.shape[0]
    H = 10

    h_base = np.clip((b_z * 8).astype(int) + 1, 1, 9)
    h_final = np.clip((f_z * 8).astype(int) + 1, 1, 9)

    filled = np.zeros((N, N, H), dtype=bool)
    facecolors = np.zeros((N, N, H, 4), dtype=float)
    dep_cm = plt.get_cmap("YlOrRd")

    for x in range(N):
        for y in range(N):
            hf = h_final[y, x]
            hb = max(h_base[y, x], hf)
            # remaining liquidity blocks
            filled[x, y, :hf] = True
            rgba = list(terrain(f_z[y, x]))
            rgba[3] = 0.65
            facecolors[x, y, :hf] = rgba

            # depleted top blocks in glowing orange/red 
            if hb > hf:
                filled[x, y, hf:hb] = True
                d_rgba = list(dep_cm(min((b_z[y, x] - f_z[y, x]) * 2.5, 1.0)))
                d_rgba[3] = 0.92
                facecolors[x, y, hf:hb] = d_rgba

    fig = plt.figure(figsize=(10.5, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(filled, facecolors=facecolors, edgecolor="#ffffff28", linewidth=0.3)
    ax.scatter([], [], [], color="#E31A1C", s=90, marker="s", label="Harvested / Depleted Voxels")
    ax.scatter([], [], [], color="#A8DDB5", s=90, marker="s", label="Remaining Liquidity Voxels")
    ax.view_init(elev=30, azim=-55)
    ax.set_title("3D Voxel Depletion: Harvested Liquidity Blocks", color=TEXT, fontsize=13)
    ax.set_xlabel("X", color=TEXT)
    ax.set_ylabel("Y", color=TEXT)
    ax.set_zlabel("Liquidity Height", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "voxel_depletion.png")


def run(a3p, h3p, a3m, h3m, l3m, o: str = "results") -> Path:
    out = Path(o)
    out.mkdir(parents=True, exist_ok=True)
    N = CFG.grid_size
    zs = generate_maps(4, CFG.terrain_dist).detach().cpu().numpy()

    # 1. 2x2 procedural reward landscapes
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    for i, a0 in enumerate(ax.flat):
        a0.imshow(zs[i], cmap=terrain, origin="lower", interpolation="bicubic")
        a0.set_title(f"Landscape {i+1}", color=TEXT)
        a0.set_xticks([])
        a0.set_yticks([])
    save(fig, out, "reward_landscapes.png")

    # trace single episode on landscape 0
    z0 = torch.as_tensor(zs[0], dtype=torch.float32, device=DEV).unsqueeze(0)
    detail = trace_detailed(z0, a3m)
    q1, q2, qm = detail["q1"], detail["q2"], detail["qm"]

    # 2 & 3. 3d voxel arena + 3d voxel depletion plots :D
    plot_voxel_arena(detail, out)
    plot_voxel_depletion(detail, out)

    # 4. 3d continuous surface trajectory
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    xx, yy = np.meshgrid(np.arange(N), np.arange(N))
    ax.plot_surface(xx, yy, zs[0], cmap=terrain, alpha=0.68, linewidth=0)
    for q, c, n in [(q1, T1, "Trader 1"), (q2, T2, "Trader 2"), (qm, MM, "Market Maker")]:
        ax.plot(q[:, 1], q[:, 0], zs[0][q[:, 0], q[:, 1]] + 0.03, color=c, linewidth=2.2, label=n)
        ax.scatter(q[0, 1], q[0, 0], zs[0][q[0, 0], q[0, 1]] + 0.05, color=c, s=75)
    ax.set_title("Three-Agent Play on a Hidden Reward Landscape", color=TEXT)
    ax.set_xlabel("X", color=TEXT)
    ax.set_ylabel("Y", color=TEXT)
    ax.set_zlabel("Reward", color=TEXT)
    ax.legend(frameon=False)
    save(fig, out, "terrain_trajectory.png")

    # 5. 2d trajectories + 7x7 l_inf sight radar boxes
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(detail["final_z"], cmap=terrain, origin="lower", interpolation="bicubic")
    r_s = CFG.sight_rad
    for q, c, n in [(q1, T1, "Trader 1"), (q2, T2, "Trader 2"), (qm, MM, "Market Maker")]:
        ax.plot(q[:, 1], q[:, 0], color=c, linewidth=2.2, label=n)
        ax.scatter(q[0, 1], q[0, 0], color=c, s=80, edgecolor="white", zorder=4)
        ax.scatter(q[-1, 1], q[-1, 0], color=c, s=95, marker="X", edgecolor="black", zorder=5)
        # 7x7 radar box around final pos 
        rect = Rectangle(
            (q[-1, 1] - r_s - 0.5, q[-1, 0] - r_s - 0.5),
            2 * r_s + 1,
            2 * r_s + 1,
            linewidth=1.2,
            edgecolor=c,
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
    ax.set_xlim(-0.5, N - 0.5)
    ax.set_ylim(-0.5, N - 0.5)
    ax.set_title("Learned Three-Agent Trajectories & 7x7 Radar Boxes", color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False)
    save(fig, out, "agent_trajectories.png")

    # 6. 2d liquidity depletion & regen heatmaps
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].imshow(detail["base_z"], cmap=terrain, origin="lower", vmin=0, vmax=1)
    ax[0].set_title("Initial Liquidity $Z_0$", color=TEXT)
    ax[1].imshow(detail["final_z"], cmap=terrain, origin="lower", vmin=0, vmax=1)
    ax[1].set_title("Post-Rollout Liquidity $Z_T$", color=TEXT)
    diff = np.clip(detail["base_z"] - detail["final_z"], 0.0, None)
    im2 = ax[2].imshow(diff, cmap="YlOrRd", origin="lower")
    ax[2].set_title("Net Depleted Liquidity ($Z_0 - Z_T$)", color=TEXT)
    for a0 in ax:
        a0.set_xticks([])
        a0.set_yticks([])
    fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)
    save(fig, out, "depletion_dynamics.png")

    # 7. pomdp belief confidence tau & step rewards over episode
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    taus, rews = detail["taus"], detail["rews"]
    for j, (c, n) in enumerate([(T1, "Trader 1"), (T2, "Trader 2"), (MM, "Market Maker")]):
        ax[0].plot(taus[:, j], color=c, linewidth=2.2, label=n)
        if len(rews) > 0:
            ax[1].plot(rews[:, j], color=c, linewidth=1.8, label=n)
    ax[0].set_ylim(-0.05, 1.08)
    ax[0].set_xlabel("Episode Step $t$")
    ax[0].set_ylabel("Belief Confidence $\\tau_t$")
    ax[0].set_title("POMDP Sighting Memory Decay", color=TEXT)
    ax[0].legend(frameon=False)

    ax[1].set_xlabel("Episode Step $t$")
    ax[1].set_ylabel("Step Reward $r_t$")
    ax[1].set_title("Single-Episode Instantaneous Rewards", color=TEXT)
    ax[1].legend(frameon=False)
    save(fig, out, "belief_confidence_trace.png")

    # 8. 200-episode visitation density heatmaps
    den = density(a3m, zs)
    for d_map, nm, cm in zip(den, ["Trader 1", "Trader 2", "Market Maker"], [t1cm, t2cm, mmcm]):
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(np.sqrt(d_map), origin="lower", cmap=cm, interpolation="bicubic")
        ax.set_title(f"{nm} Trajectory Density (200 episodes)", color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, label="√Visits")
        save(fig, out, f"{nm.lower().replace(' ', '_')}_density.png")

    # 9. ippo vs mappo bar chart
    w = min(20, len(h3p))
    pmean, pstd = h3p[-w:].mean(0), h3p[-w:].std(0)
    mmean, mstd = h3m[-w:].mean(0), h3m[-w:].std(0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for j, (name, c) in enumerate([("Trader 1", T1), ("Trader 2", T2), ("Market Maker", MM)]):
        ax[j].bar(["PPO", "MAPPO"], [pmean[j], mmean[j]], yerr=[pstd[j], mstd[j]], capsize=6, color=c, edgecolor="white")
        ax[j].set_title(name, color=TEXT)
        ax[j].set_ylabel("Mean reward", color=TEXT)
    fig.suptitle("PPO vs MAPPO", fontsize=17, color=TEXT)
    save(fig, out, "ppo_vs_mappo.png")

    # 10. ippo & mappo training curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for j, (c, n) in enumerate([(T1, "Trader 1"), (T2, "Trader 2"), (MM, "Market Maker")]):
        ax.plot(h3p[:, j], color=c, alpha=0.35)
        ax.plot(pd.Series(h3p[:, j]).rolling(10, min_periods=1).mean(), color=c, linewidth=2, label=n)
    ax.set_xlabel("Training update")
    ax.set_ylabel("Mean reward")
    ax.set_title("Independent PPO Training", color=TEXT)
    ax.legend(frameon=False)
    save(fig, out, "ppo_training.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for j, (c, n) in enumerate([(T1, "Trader 1"), (T2, "Trader 2"), (MM, "Market Maker")]):
        ax.plot(h3m[:, j], color=c, alpha=0.3)
        ax.plot(pd.Series(h3m[:, j]).rolling(10, min_periods=1).mean(), color=c, linewidth=2, label=n)
    ax.set_xlabel("Training update")
    ax.set_ylabel("Mean reward")
    ax.set_title("MAPPO Training Dynamics", color=TEXT)
    ax.legend(frameon=False)
    save(fig, out, "mappo_training.png")

    # 11. mappo loss, entropy, & kl diagnostics (handles both 3-col and 5-col l3m)
    if l3m is not None and len(l3m) > 0:
        cols = l3m.shape[1]
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        specs = [
            (0, "Total Loss", "#4F4F5A"),
            (1, "Policy Surrogate Loss", T1),
            (2, "Centralized Critic Value Loss", T2),
            (4 if cols >= 5 else 0, "Approx KL Divergence" if cols >= 5 else "Total Loss", MM),
        ]
        for a0, (c_idx, title, col_c) in zip(ax.flat, specs):
            a0.plot(l3m[:, c_idx], color=col_c, linewidth=1.8)
            a0.set_title(title, color=TEXT)
            a0.set_xlabel("Update")
        save(fig, out, "mappo_diagnostics.png")

    # 12. distortion sweep & csv / npy exports
    ds = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    pe, me = [], []
    for d_val in ds:
        r_p, h_p = evaluate(a3p, d=d_val)
        pe.append([d_val, *r_p, h_p])
        r_m, h_m = evaluate(a3m, d=d_val)
        me.append([d_val, *r_m, h_m])

    df_pe = pd.DataFrame(pe, columns=["dist", "trader1", "trader2", "mm", "capture"])
    df_me = pd.DataFrame(me, columns=["dist", "trader1", "trader2", "mm", "capture"])
    df_pe.to_csv(out / "ppo_distortion.csv", index=False)
    df_me.to_csv(out / "mappo_distortion.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(df_pe["dist"], df_pe["trader1"], "--o", color=T1, label="IPPO Trader 1")
    ax[0].plot(df_me["dist"], df_me["trader1"], "-s", color=T1, label="MAPPO Trader 1")
    ax[0].plot(df_pe["dist"], df_pe["mm"], "--o", color=MM, label="IPPO Market Maker")
    ax[0].plot(df_me["dist"], df_me["mm"], "-s", color=MM, label="MAPPO Market Maker")
    ax[0].set_xlabel("Terrain Distortion $d$")
    ax[0].set_ylabel("Mean Step Reward")
    ax[0].set_title("Reward Robustness vs Distortion", color=TEXT)
    ax[0].legend(frameon=False)

    ax[1].plot(df_pe["dist"], df_pe["capture"], "--o", color=T2, label="IPPO Capture Rate")
    ax[1].plot(df_me["dist"], df_me["capture"], "-s", color=MM, label="MAPPO Capture Rate")
    ax[1].set_xlabel("Terrain Distortion $d$")
    ax[1].set_ylabel("Capture Rate")
    ax[1].set_title("Capture Rate vs Terrain Noise", color=TEXT)
    ax[1].legend(frameon=False)
    save(fig, out, "distortion_robustness.png")

    for fname, arr in [
        ("ppo_history.npy", h3p),
        ("mappo_history.npy", h3m),
        ("mappo_losses.npy", l3m),
        ("trader1_density.npy", den[0]),
        ("trader2_density.npy", den[1]),
        ("market_maker_density.npy", den[2]),
    ]:
        np.save(out / fname, arr)

    pd.DataFrame(h3p, columns=["trader1", "trader2", "market_maker"]).to_csv(out / "ppo_history.csv", index=False)
    pd.DataFrame(h3m, columns=["trader1", "trader2", "market_maker"]).to_csv(out / "mappo_history.csv", index=False)
    pd.DataFrame(
        {"agent": ["trader1", "trader2", "market_maker"], "ppo": pmean, "mappo": mmean}
    ).to_csv(out / "ppo_mappo_final.csv", index=False)
    pd.DataFrame(
        {
            "agent": ["trader1", "trader2", "market_maker"],
            "observation_dim": [CFG.obs_dim] * 3,
            "critic_state_dim": [CFG.crit_state_dim] * 3,
            "observation": [
                "pos(2)+vel(2)+patch(9)+rel_mm(2)+tau(1)",
                "pos(2)+vel(2)+patch(9)+rel_mm(2)+tau(1)",
                "pos(2)+vel(2)+patch(9)+rel_td(2)+tau(1)",
            ],
        }
    ).to_csv(out / "observation_spec.csv", index=False)
    return out