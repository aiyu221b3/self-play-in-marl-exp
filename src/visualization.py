"""figures and report tables. runs have shape (seeds, updates, ...). png only, nothing is shown."""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .config import CFG, Config
from .evaluation import (EVAL_SEED, compose, evaluate, greedy, load_actors, sampled,
                         simulate, trace, uniform, visit_density)

ROOT = Path(__file__).resolve().parent.parent
ALGOS = ("ippo", "mappo")
ALGO_COLORS = {"ippo": "#35618F", "mappo": "#C8553D"}
MIXED_COLOR, NEUTRAL_COLOR = "#8A6BB1", "#7A7A7A"
AGENT_NAMES = ("Trader 1", "Trader 2", "Market Maker")
AGENT_COLORS = ("#1F7A5C", "#D9A21B", "#7A3E9D")
COLUMNS = ("hazard", "capture_rate", "trader_reward", "mm_reward")
WIDTH = 7.0

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "center",
    "axes.titlepad": 6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "axes.edgecolor": "0.2", "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.fontsize": 7.5, "legend.frameon": False, "lines.linewidth": 1.4,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def note(fig, text: str) -> None:
    """small wrapped caption under the figure that defines every quantity shown."""
    width, height = fig.get_size_inches()
    text = textwrap.fill(text, width=int(width * 20))
    margin = (0.12 * (text.count("\n") + 1) + 0.12) / height
    fig.text(0.01, 0.06 / height, text, fontsize=6.5, ha="left", va="bottom", color="0.3")
    fig.get_layout_engine().set(rect=(0, margin, 1, 1 - margin))


def ci95(x, axis: int = 0):
    """half-width of the normal-approximation 95% confidence interval of the mean."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    if n < 2:
        return np.zeros_like(x.take(0, axis=axis))
    return 1.96 * x.std(axis=axis, ddof=1) / np.sqrt(n)


def policy_names(name: str) -> tuple[str, str]:
    """(traders, market maker) description of a matchup or ablation key."""
    names = {
        "random": ("random", "random"), "random traders": ("random", "random"),
        "stay-put traders": ("stay-put", "random"),
        "ippo traders vs mappo mm": ("IPPO", "MAPPO"), "mappo traders vs ippo mm": ("MAPPO", "IPPO"),
    }
    for a in ALGOS:
        A = a.upper()
        names.update({
            a: (A, A), f"{a} self-play": (A, A), f"{a} greedy": (f"{A}, greedy", f"{A}, greedy"),
            f"{a} traders": (A, "random"), f"{a} traders vs random mm": (A, "random"),
            f"random traders vs {a} mm": ("random", A),
            f"{a} traders blind": (f"{A}, sightings zeroed", "random"),
            f"{a} traders vs blind mm": (A, f"{A}, sightings zeroed"),
        })
    return names.get(name, (name, ""))


def row_label(name: str) -> str:
    traders, mm = policy_names(name)
    return f"Traders: {traders}\nMarket Maker: {mm}" if mm else traders


def display(name: str) -> str:
    return "random policy" if name == "random" else name.upper()


def algo_color(name: str) -> str:
    used = {a for part in policy_names(name) for a in ALGOS if part.lower().startswith(a)}
    if not used:
        return NEUTRAL_COLOR
    return ALGO_COLORS[next(iter(used))] if len(used) == 1 else MIXED_COLOR


def color_key() -> list:
    entries = (("IPPO policies", ALGO_COLORS["ippo"]), ("MAPPO policies", ALGO_COLORS["mappo"]),
               ("IPPO and MAPPO mixed", MIXED_COLOR), ("untrained baselines", NEUTRAL_COLOR))
    return [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in entries]


def image_axes(ax, n: int) -> None:
    """axes that hold a grid image: end-point ticks, full frame."""
    ax.set_xticks([0, n - 1])
    ax.set_yticks([0, n - 1])
    ax.tick_params(length=2, labelsize=6)
    for spine in ax.spines.values():
        spine.set_visible(True)


def load_runs(directory, updates: int) -> dict:
    runs = {}
    for algo in ALGOS:
        files = sorted(Path(directory).glob(f"{algo}_u{updates}_s*.npz"))
        if files:
            data = [np.load(f) for f in files]
            runs[algo] = {k: np.stack([d[k] for d in data]) for k in data[0].files}
    return runs


def smooth(x, window: int):
    """moving average along axis 1 of (seeds, updates), valid part only."""
    kernel = np.ones(window) / window
    return np.stack([np.convolve(row, kernel, mode="valid") for row in x])


def plot_curves(runs, path, window: int = 10) -> None:
    panels = [
        ("(a) Trader reward", "mean reward per step, both Traders", lambda d: d["reward"][..., :2].mean(-1)),
        ("(b) Market Maker reward", "reward per step", lambda d: d["reward"][..., 2]),
        ("(c) Capture hazard", "captures per environment step", lambda d: d["capture"]),
        ("(d) Policy entropy", "entropy in nats, mean over agents", lambda d: d["entropy"].mean(-1)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharex=True, layout="constrained")
    for ax, (title, ylabel, pick) in zip(axes.flat, panels):
        for algo, data in runs.items():
            y = smooth(pick(data), window)
            x = np.arange(y.shape[1]) + window
            mean, half = y.mean(0), ci95(y)
            ax.plot(x, mean, color=ALGO_COLORS[algo], label=f"{algo.upper()} ({y.shape[0]} seeds)")
            ax.fill_between(x, mean - half, mean + half, color=ALGO_COLORS[algo], alpha=0.2, lw=0)
        ax.set(title=title, ylabel=ylabel)
    axes[1, 1].axhline(np.log(CFG.num_actions), color="0.6", ls=":", lw=0.9)
    for ax in axes[1]:
        ax.set_xlabel("training update")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    note(fig, f"Lines: mean over seeds of a {window}-update moving average. Shading: 95% confidence interval "
              f"across seeds. One update is {CFG.rollout_len} steps in {CFG.num_envs} environments "
              f"({CFG.rollout_len * CFG.num_envs:,} transitions). Dotted line in (d): ln {CFG.num_actions} = "
              f"{np.log(CFG.num_actions):.3f}, the entropy of a uniform policy over the {CFG.num_actions} actions. "
              "Hazard is the probability per step that the Market Maker captures a Trader.")
    save(fig, path)


def final_values(runs, field: str = "capture", tail: int = 20):
    """(ippo, mappo) arrays of the mean over the last `tail` updates, one entry per seed."""
    ippo, mappo = (runs[a][field][:, -tail:].mean(1) for a in ALGOS)
    assert len(ippo) == len(mappo), "algos need the same seeds"
    return ippo, mappo


def paired_report(runs, field: str = "capture", tail: int = 20) -> dict:
    """mappo - ippo on the mean of the last `tail` updates, paired by seed."""
    ippo, mappo = final_values(runs, field, tail)
    diff = mappo - ippo
    sem = diff.std(ddof=1) / np.sqrt(len(diff))
    return {"n": len(diff), "mean_diff": diff.mean(), "sem": sem, "t": diff.mean() / sem}


def plot_paired(runs, path, field: str = "capture", tail: int = 20) -> None:
    ippo, mappo = final_values(runs, field, tail)
    report = paired_report(runs, field, tail)
    fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    for a, b in zip(ippo, mappo):
        ax.plot([0, 1], [a, b], color="0.8", lw=0.8, marker="o", ms=2.5, mec="none")
    for x, values, algo in ((0, ippo, "ippo"), (1, mappo, "mappo")):
        ax.errorbar(x, values.mean(), yerr=ci95(values), fmt="o", ms=6, capsize=4, lw=1.4,
                    color=ALGO_COLORS[algo], zorder=3)
    ax.set(title="Final hazard, paired by seed", xticks=[0, 1], xticklabels=[a.upper() for a in ALGOS],
           xlim=(-0.4, 1.4),
           ylabel="capture hazard (captures per step)" if field == "capture" else field)
    note(fig, f"Each grey line is one seed, where both algorithms start from identical actor weights and maps. "
              f"Coloured dot: mean over seeds, bar: 95% confidence interval. Values average the last {tail} updates. "
              f"MAPPO minus IPPO: {report['mean_diff']:+.5f} (paired t = {report['t']:.1f}, n = {report['n']}).")
    save(fig, path)


def matchups(pair: dict, rand) -> dict:
    table = {"random": rand}
    for algo, actors in pair.items():
        table[algo] = sampled(actors)
        table[f"{algo} greedy"] = greedy(actors)
        table[f"{algo} traders vs random mm"] = compose(sampled(actors), rand)
        table[f"random traders vs {algo} mm"] = compose(rand, sampled(actors))
    table["ippo traders vs mappo mm"] = compose(sampled(pair["ippo"]), sampled(pair["mappo"]))
    table["mappo traders vs ippo mm"] = compose(sampled(pair["mappo"]), sampled(pair["ippo"]))
    return table


def matchup_table(checkpoints, updates: int, seeds: int, cfg: Config = CFG, num_envs: int = 4096) -> dict:
    """name -> (seeds, 4) array of COLUMNS."""
    rand, table = uniform(cfg), {}
    for seed in range(seeds):
        pair = {a: load_actors(f"{checkpoints}/{a}_u{updates}_s{seed}.pt", cfg) for a in ALGOS}
        for name, policy in matchups(pair, rand).items():
            s = evaluate(policy, cfg, num_envs, 100, seed=EVAL_SEED + seed)
            table.setdefault(name, []).append(
                [s["hazard"], s["capture_rate"], np.mean(s["step_reward"][:2]), s["step_reward"][2]])
    return {name: np.array(rows) for name, rows in table.items()}


def write_table(table, path, columns=COLUMNS, label: str = "matchup") -> None:
    lines = [f"{label}," + ",".join(f"{c}_mean,{c}_std" for c in columns)]
    for name, rows in table.items():
        cells = [f"{f(rows[:, i]):.5f}" for i in range(len(columns)) for f in (np.mean, np.std)]
        lines.append(",".join([name, *cells]))
    Path(path).write_text("\n".join(lines) + "\n")


def dot_plot(ax, table, column: int) -> None:
    """one row per table entry: mean over seeds with a 95% confidence interval."""
    for y, (name, rows) in enumerate(table.items()):
        values = rows[:, column]
        ax.axhline(y, color="0.92", lw=0.7, zorder=0)
        ax.errorbar(values.mean(), y, xerr=ci95(values), fmt="o", ms=4.5, capsize=2.5, lw=1.2,
                    color=algo_color(name), zorder=3)
    ax.set_yticks(range(len(table)), [row_label(n) for n in table])
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, labelsize=7)


def plot_matchups(table, path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(table) + 1.5), layout="constrained")
    dot_plot(ax, table, 0)
    ax.set(title="Capture hazard by matchup", xscale="log",
           xlabel="capture hazard (captures per environment step, log scale)")
    fig.legend(handles=color_key(), loc="outside upper center", ncol=4)
    note(fig, "Dot: mean over seeds. Bar: 95% confidence interval across seeds. Each seed is evaluated on held-out "
              "maps that training never saw. Hazard is the probability per step that the Market Maker captures a "
              "Trader. Greedy rows take the most likely action instead of sampling.")
    save(fig, path)


def plot_ablation(table, path, uniform_share: float) -> None:
    """table: name -> (seeds, 2) of hazard and trader border share."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.42 * len(table) + 1.7), sharey=True, layout="constrained")
    dot_plot(axes[0], table, 0)
    axes[0].set(title="(a) Capture hazard", xscale="log",
                xlabel="captures per environment step (log scale)")
    dot_plot(axes[1], table, 1)
    axes[1].axvline(uniform_share, color="0.4", lw=0.9, ls=":")
    axes[1].set(title="(b) Where the Traders stand", xlabel="fraction of Trader steps on border cells")
    key = color_key() + [Line2D([], [], color="0.4", ls=":", label=f"uniform spread ({uniform_share:.3f})")]
    fig.legend(handles=key, loc="outside upper center", ncol=3)
    note(fig, "Dot: mean over seeds. Bar: 95% confidence interval across seeds. 'Sightings zeroed' sets the agent's "
              "last-seen vector and confidence inputs to zero, so it cannot use what it has seen of its opponent. "
              "Stay-put Traders never move. Border cells are the outermost ring of the grid.")
    save(fig, path)


def plot_sweep(table, deltas, path, trained_delta: float = CFG.terrain_dist) -> None:
    """table: name -> (deltas, seeds, len(COLUMNS)). dotted line marks the training distortion."""
    panels = (("hazard", "(a) Capture hazard", "captures per environment step"),
              ("trader_reward", "(b) Trader reward", "mean reward per step, both Traders"),
              ("mm_reward", "(c) Market Maker reward", "reward per step"))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), layout="constrained")
    for ax, (column, title, ylabel) in zip(axes, panels):
        j = COLUMNS.index(column)
        for name, values in table.items():
            if column == "hazard" and name == "random":
                continue
            y = values[..., j]
            mean, half = y.mean(1), ci95(y, axis=1)
            color = algo_color(name)
            ax.plot(deltas, mean, color=color, ls="--" if name == "random" else "-", marker="o", ms=2.5,
                    label=display(name))
            ax.fill_between(deltas, mean - half, mean + half, color=color, alpha=0.2, lw=0)
        ax.axvline(trained_delta, color="0.5", lw=0.9, ls=":", label=f"training distortion ({trained_delta})")
        ax.set(title=title, xlabel="terrain distortion δ", ylabel=ylabel)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    random_hazard = table["random"][..., 0].mean() if "random" in table else float("nan")
    note(fig, "Agents are trained at one distortion and evaluated at each δ without retraining. δ is the weight of "
              "uniform noise in the landscape (0 is a smooth surface, 1 is pure noise). Lines: mean over seeds. "
              f"Shading: 95% confidence interval across seeds. Panel (a) shows trained policies only on a zoomed axis; "
              f"the random policy's hazard is {random_hazard:.4f} at every δ.")
    save(fig, path)


def plot_density(density, path, title: str = "") -> None:
    """density (3,n,n) from visit_density. one colour scale per figure."""
    n = density.shape[-1]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), layout="constrained")
    for ax, name, d in zip(axes, AGENT_NAMES, density):
        im = ax.imshow(d, cmap="YlGnBu", vmin=0, vmax=density.max())
        ax.set(title=name, xlabel="column")
        image_axes(ax, n)
    axes[0].set_ylabel("row")
    fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02, label="fraction of alive steps in cell")
    fig.suptitle(f"Visit density, {display(title)}", fontsize=9, fontweight="bold")
    note(fig, f"Fraction of steps each agent spends in each cell of the {n} x {n} grid over held-out episodes. "
              "Steps after a capture are excluded. Row 0 is the top of the grid. All three panels share one colour scale.")
    save(fig, path)


def plot_trace(tr, path) -> None:
    positions, maps, rewards = tr["positions"], tr["maps"], tr["rewards"]
    n = maps.shape[-1]
    picks = np.unique(np.linspace(0, len(rewards), 4).astype(int))
    fig, axes = plt.subplots(1, len(picks) + 1, figsize=(WIDTH, 3.0), layout="constrained")
    for ax, i in zip(axes[:-1], picks):
        im = ax.imshow(maps[i], cmap="Greys", vmin=0, vmax=1)
        for a, color in enumerate(AGENT_COLORS):
            trail = positions[: i + 1, a]
            ax.plot(trail[:, 1], trail[:, 0], color=color, lw=1.0, alpha=0.9)
            ax.scatter(positions[i, a, 1], positions[i, a, 0], color=color, s=30, edgecolor="white",
                       linewidth=0.7, label=AGENT_NAMES[a], zorder=3)
        ax.set_title(f"step {i}")
        image_axes(ax, n)
    for a, color in enumerate(AGENT_COLORS):
        axes[-1].plot(rewards[:, a].cumsum(), color=color)
    axes[-1].set(title="Cumulative reward", xlabel="step", ylabel="reward summed over steps")
    fig.colorbar(im, ax=axes[:-1], location="bottom", shrink=0.5, aspect=30, pad=0.04, label="cell liquidity")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    ending = "The episode ends with a capture." if tr["captured"] else "No capture happened in this episode."
    note(fig, f"One held-out episode on a {n} x {n} grid. Cell shade is the current liquidity (white is depleted, "
              f"black is full). Lines are agent trails and dots are positions at that step. {ending}")
    save(fig, path)


def run(updates: int = 400, out: Path = ROOT / "results", cfg: Config = CFG) -> None:
    runs = load_runs(out / "runs", updates)
    if not runs:
        raise SystemExit(f"no runs for {updates} updates in {out / 'runs'}")
    plot_curves(runs, out / "learning_curves.png")
    if len(runs) == 2:
        print("mappo - ippo final capture:", paired_report(runs))
        plot_paired(runs, out / "paired_capture.png")

    checkpoints = ROOT / "checkpoints"
    seeds = min(len(r["capture"]) for r in runs.values())
    table = matchup_table(checkpoints, updates, seeds, cfg)
    write_table(table, out / "crossplay.csv")
    plot_matchups(table, out / "crossplay.png")

    policies = {"random": uniform(cfg)}
    for algo in ALGOS:
        policies[algo] = sampled(load_actors(f"{checkpoints}/{algo}_u{updates}_s0.pt", cfg))
    for name, policy in policies.items():
        density = visit_density(simulate(policy, cfg, 512, 100), cfg.grid_size).cpu().numpy()
        plot_density(density, out / f"density_{name}.png", name)
        if name != "random":
            plot_trace(trace(policy, cfg), out / f"trace_{name}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=400)
    run(parser.parse_args().updates)


if __name__ == "__main__":
    main()