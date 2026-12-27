"""Draws the paper figures from the saved results. Runs nothing on the GPU."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#cccccc", "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#e6e6e6", "lines.linewidth": 2, "lines.markersize": 7,
})  # fmt: skip


def save(fig, name: str) -> None:
    (RESULTS / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "figures" / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1() -> None:
    cells = [[c.strip() for c in x.split("|")[1:-1]] for x in (RESULTS / "theorem1_snr.md").read_text().splitlines()]
    rows = [(int(d), int(t), f, float(s[:-1]), float(p[:-1])) for d, t, f, s, p, *_ in cells[2:]]
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.4), sharex=True, sharey=True)
    for col, d in enumerate((64, 128, 256, 512)):
        for row, name in enumerate(("Symbols recovered (%)", "Full paths recovered (%)")):
            ax = axes[row, col]
            for mode, color, mark in (("even (default)", BLUE, "o"), ("θ=50", ORANGE, "s"), ("θ=10000", VIOLET, "^")):
                points = [(r[1], r[3 + row]) for r in rows if r[0] == d and r[2] == mode]
                label = mode.replace("even (default)", "exact (even frequencies)")
                ax.plot(*zip(*points), color=color, marker=mark, label=label, clip_on=False)
            ax.set(ylim=(0, 105), xticks=(8, 16, 32))
            if row == 0:
                ax.axhline(25, color=MUTED, lw=1, ls=":")
                ax.set_title(f"D = {d}", fontsize=9)
            else:
                ax.set_xlabel("Path length T")
            if col == 0:
                ax.set_ylabel(name)
    axes[0, 0].text(8, 17, "chance", color=MUTED, fontsize=8, va="center")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig1_theorem1_recovery.png")


def fig2() -> None:
    arms = json.loads((RESULTS / "reasoning_vs_baseline.json").read_text())["results"]
    style = {  # label, colour, marker, label offset in points, alignment
        "1": ("Direct answer", ORANGE, "s", (8, 0), "left"),
        "2": ("Text chain-of-thought", ORANGE, "s", (0, -16), "center"),
        "3": ("BitWalk: search + soft token", BLUE, "o", (10, -3), "left"),
        "4": ("BitWalk, true plan given", AQUA, "D", (6, 9), "left"),
        "A": ("Same search, no LLM", MUTED, "^", (0, -14), "center"),
        "B": ("Same search, plan as text", MUTED, "^", (0, -15), "center"),
        "C": ("Direct + rule checker, best of 64", MUTED, "^", (0, 9), "center"),
        "D": ("Plain BFS", MUTED, "^", (8, -3), "left"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, r in arms.items():
        label, color, mark, offset, align = style[name[0]]
        ax.plot(r["ms_batch1"], r["pass"] * 100, mark, color=color, mec="white", mew=1.2, ms=10, clip_on=False, zorder=3)
        ax.annotate(label, (r["ms_batch1"], r["pass"] * 100), offset, textcoords="offset points", ha=align, fontsize=8)
    ax.set(xscale="log", ylim=(0, 106), xlim=(0.05, 9000))
    ax.set(xlabel="End-to-end latency per puzzle, batch 1 (ms, log scale)", ylabel="Pass@1 (%)")
    save(fig, "fig2_grid_pareto.png")


def fig3() -> None:
    part = json.loads((RESULTS / "hypernet_and_context.json").read_text())["part2"]
    style = {"Recurrent": (BLUE, "o", "Recurrent sliders"), "Full KV cache, trained": (ORANGE, "s", "Full KV cache")}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    for key, (color, mark, label) in style.items():
        rows = [r for r in part["rows"] if r["arm"].startswith(key)]
        x = [r["length"] for r in rows]
        axes[0].plot(x, [r["vram_mb"] for r in rows], color=color, marker=mark, label=label)
        axes[1].plot(x, [r["accuracy"] * 100 for r in rows], color=color, marker=mark, label=label, clip_on=False)
        if key == "Recurrent":
            one = min(r["one_rule"] for r in rows)  # lies exactly under the cache line, so it is written, not drawn
            axes[1].annotate(f"4 rules (recurrent with 1 rule: {one:.0%})", (x[0], 100), (6, -15), textcoords="offset points", fontsize=8)
            axes[1].annotate("4 rules", (x[1], rows[1]["accuracy"] * 100), (0, 8), textcoords="offset points", fontsize=8)
    axes[0].axhline(part["model_mb"], color=MUTED, lw=1, ls=":")
    axes[0].annotate("model weights", (512, part["model_mb"]), (0, -10), textcoords="offset points", color=MUTED, fontsize=8)
    axes[1].axhline(10, color=MUTED, lw=1, ls=":")
    axes[1].annotate("chance", (512, 10), (0, -10), textcoords="offset points", color=MUTED, fontsize=8)
    axes[0].set(ylabel="Peak GPU memory (MB)", ylim=(0, None))
    axes[1].set(ylabel="Questions answered correctly (%)", ylim=(0, 105))
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 2048, 8192, 16384], ["512", "2,048", "8,192", "16,384"])
        ax.minorticks_off()
        ax.set_xlabel("Context length (tokens)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig3_context_vram.png")


def bars(ax, rows: list[tuple[str, float, str]], title: str) -> None:
    names, values, colors = zip(*rows[::-1])
    ax.barh(names, [v * 100 for v in values], color=colors, height=0.6)
    for y, v in enumerate(values):
        ax.annotate(f"{v:.1%}", (v * 100, y), (4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(xlim=(0, 112), xticks=range(0, 101, 25), title=title)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def fig4() -> None:
    """BitWalk arms are blue, language-model baselines orange and controls gray."""
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), height_ratios=(7, 5))
    paint = lambda name: MUTED if "Control" in name else BLUE if "BitWalk" in name else ORANGE  # noqa: E731
    long = json.loads((RESULTS / "hybrid_sketch_extension_long.json").read_text())["results"]
    bars(axes[0], [(k, r["pass"], paint(k)) for k, r in long.items()], "Python tasks with 36-48 moves: Pass@1 (%)")
    new = json.loads((RESULTS / "novelty_discovery.json").read_text())["results"]
    bars(axes[1], [(k, r["final"]["novel"], paint(k)) for k, r in new.items()], "Second route after a ban: Novel Pass@1 (%)")
    fig.tight_layout()
    save(fig, "fig4_unified_engine.png")


if __name__ == "__main__":
    fig1()
    fig2()
    if (RESULTS / "hypernet_and_context.json").exists():
        fig3()
    if (RESULTS / "hybrid_sketch_extension_long.json").exists():
        fig4()
