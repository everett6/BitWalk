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


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def newest() -> dict[str, dict]:
    """The runs that may not have finished yet: "task | arm" -> result, for whatever is there."""
    names = ("coconut_showdown_1_5b_deduction", "coconut_showdown_1_5b", "thinking_core_head2head_chain", "thinking_core_head2head_sums")
    return {k: r for n in names if (RESULTS / f"{n}.json").exists() for k, r in read(n)["results"].items()}


SHOWDOWN = {"BitWalk, learned bits": "BitWalk-Coconut, learned bits", "Coconut": "Vanilla Coconut",
            "Written steps": "Base + text chain of thought", "Direct answer": "Base, direct answer"}  # fmt: skip


def hero() -> None:
    """The strongest results next to their strongest rivals, small enough for the top of the README."""
    new, speed, panels = newest(), read("kernel_speedup")["rollouts"], []
    for task, column, title in (("deduction", "5-6", "1.5B model: deduction in 5-6 steps,\ntrained on 2-4 (% correct)"), ("gsm8k", "test", "1.5B model: GSM8K school maths\n(% correct)")):
        if f"{task} | {SHOWDOWN['BitWalk, learned bits']}" in new:
            panels.append((title, [(k, 100 * new[f"{task} | {arm}"]["right"][column]) for k, arm in SHOWDOWN.items()], "{:.1f}%"))
    rows = [(f"{task.title()}, {label}", 100 * new[f"{task} | {arm}"][kind]["64"]) for task in ("sums", "chain") if f"{task} | bitwalk_core_1path" in new
            for label, arm, kind in (("int64", "bitwalk_core_1path", "right"), ("free vectors", "coconut_continuous_loop", "right"), ("swapped int64", "bitwalk_core_1path", "swapped"))]  # fmt: skip
    if rows:
        panels.append(("Thinking core: 64 steps without the LLM,\ntrained on 2-8 (% correct)", rows, "{:.1f}%"))
    ways = {"Triton + CUDA Graph": "Triton + CUDA Graph", "Plain PyTorch": "PyTorch eager"}
    panels.append(("One step of the core\n(ms, lower is better)", [(k, speed[f"1 | 64 | {way}"]["forward"]) for k, way in ways.items()], "{:.2f}"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 2.5))
    for ax, (title, rows, form) in zip(axes, panels):
        names, values = zip(*rows[::-1])
        color = lambda n: MUTED if "swapped" in n else BLUE if "BitWalk" in n or "int64" in n or "Triton" in n else ORANGE  # noqa: E731
        ax.barh(names, values, color=[color(n) for n in names], height=0.6)
        for y, v in enumerate(values):
            ax.annotate(form.format(v), (v, y), (4, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set(xlim=(0, 122 if "%" in form else 1.25 * max(values)), xticks=[])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines["bottom"].set_visible(False)
        ax.grid(visible=False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in ((BLUE, "BitWalk"), (ORANGE, "Rival"), (MUTED, "Control: another problem's thoughts"))],
               loc="lower center", ncol=3, frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2)
    save(fig, "hero.png")


def fig5() -> None:
    """Every benchmark on one page: the LLM alone, BitWalk, and the strongest simple control."""
    abl, grid, ppnl, box, long, new, hanoi, math, kern, tree, hop, must = (
        read(n)["results"] for n in ("paper1_ablation", "reasoning_vs_baseline", "ppnl", "boxoban", "hybrid_sketch_extension_long",
        "novelty_discovery", "long_horizon", "math", "kernels", "latent_tree_search", "latent_reasoning", "latent_reasoning_must_use")
    )  # fmt: skip
    pick = lambda rows, start: next(r for k, r in rows.items() if k.startswith(start))  # noqa: E731
    twelve = read("long_horizon")["sizes"].index(12)
    ood = lambda name: sum(pick(tree, name)["cells"][f"deduction {h}"]["right"] for h in (5, 6)) / 2  # noqa: E731
    mean = lambda r: sum(r["right"][:8]) / 8  # 1 to 12 steps  # noqa: E731
    rows = [  # what, LLM alone, BitWalk, control, what the control is
        ("Follow a given 12-move plan", abl["1 base, no token"]["pass@1"], abl["4 true int64 token"]["pass@1"], abl["5 clue as text"]["pass@1"], "plan as text"),
        ("Grid puzzles, 16 moves", pick(grid, "2.")["pass"], pick(grid, "3.")["pass"], pick(grid, "A.")["pass"], "search without LLM"),
        *((f"PPNL, {label}", ppnl["Text chain of thought"][k]["success"], pick(ppnl, "BitWalk")[k]["success"], ppnl["Search, no LLM"][k]["success"], "search without LLM")
          for label, k in (("7x7 maps", "7x7"), ("more obstacles", "6x6, 6-11 obstacles"))),
        ("Sokoban, 1,000 levels", box["Text chain of thought"]["solved"], box["BitWalk: search + 1 soft token"]["solved"], box["Search, no LLM"]["solved"], "search without LLM"),
        ("Python, 36-48 moves", pick(long, "Base + text")["pass"], pick(long, "BitWalk-Hybrid")["pass"], pick(long, "Control: same search")["pass"], "plan as text"),
        ("Second route after a ban", pick(new, "LLM trained")["final"]["novel"], pick(new, "BitWalk + Sub")["final"]["novel"], pick(new, "Control")["final"]["novel"], "plain check"),
        ("Tower of Hanoi, 12 disks", pick(hanoi, "LLM plans alone, 8")["solved"][twelve], pick(hanoi, "BitWalk")["solved"][twelve], pick(hanoi, "Control: same planner, no")["solved"][twelve], "planner without LLM"),
        ("MATH-500", math["Normal model"]["accuracy"], math["BitWalk, guessed plan"]["accuracy"], math["Normal model, fine-tuned"]["accuracy"], "plain fine-tuning"),
        ("GPU kernels, KernelBook", pick(kern, "Normal model, one")["book"], kern["BitWalk, guessed plan"]["book"], kern["Normal model, fine-tuned"]["book"], "plain fine-tuning"),
        ("Hidden thoughts: deduction, 5-6 steps", ood("Text"), ood("BitWalk-Tree"), ood("Control"), "pause tokens"),
        ("Hidden thoughts: chain, 1-12 steps", mean(hop["Written thinking"]), mean(pick(must, "Hidden thoughts, one")), mean(pick(hop, "No thinking, written")), "no thinking"),
    ]  # fmt: skip
    new = newest()
    for label, task, column in (("1.5B model: deduction, 5-6 steps", "deduction", "5-6"), ("1.5B model: GSM8K", "gsm8k", "test")):
        if f"{task} | {SHOWDOWN['BitWalk, learned bits']}" in new:
            ours, rival, *alone = (new[f"{task} | {arm}"]["right"][column] for arm in SHOWDOWN.values())
            rows.append((label, max(alone), ours, rival, "Coconut"))
    for task in ("chain", "sums"):
        if f"{task} | bitwalk_core_1path" in new:  # the LLM alone was not run on these
            ours, rival = (new[f"{task} | {arm}"]["right"]["64"] for arm in ("bitwalk_core_1path", "coconut_continuous_loop"))
            rows.append((f"Thinking core: {task}, 64 steps", None, ours, rival, "free vectors"))
    fig, ax = plt.subplots(figsize=(8, 0.47 * len(rows)))
    for y, (_, alone, ours, control, kind) in enumerate(rows[::-1]):
        there = [100 * v for v in (alone, ours, control) if v is not None]
        ax.plot([min(there), max(there)], [y, y], color="#dddddd", lw=1.5, zorder=1)
        for value, color, mark, size, shift in ((control, MUTED, "^", 9, 0.16), (alone, ORANGE, "s", 8, -0.16), (ours, BLUE, "o", 9, 0)):
            if value is not None:
                ax.plot(100 * value, y + shift, mark, color=color, ms=size, mec="white", mew=1, clip_on=False, zorder=3)
        ax.annotate(kind, (107, y), va="center", fontsize=8, color=MUTED, annotation_clip=False)
    ax.annotate("Control used:", (107, len(rows) - 0.3), fontsize=8, color=INK, annotation_clip=False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.tick_params(axis="y", length=0, pad=10, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 103), xlabel="Solved or correct (%)")
    marks = [plt.Line2D([], [], color=c, marker=m, ls="", ms=8, label=t) for c, m, t in (
        (ORANGE, "s", "LLM alone, best of direct and text reasoning"), (BLUE, "o", "BitWalk"), (MUTED, "^", "Control without BitWalk"))]  # fmt: skip
    fig.legend(handles=marks, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig5_all_results.png")


def fig6() -> None:
    """Accuracy against the number of steps, before and after the training change."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for ax, name, title in zip(axes, ("latent_reasoning", "latent_reasoning_must_use"), ("First training: thoughts are ignored", "New training: thoughts are used")):
        data = read(name)
        hops, own = data["hops"], data["results"]["Hidden thoughts, one BitWalk int64 each"]
        for values, color, mark, label in (
            (data["results"]["No thinking, written steps taken away"]["right"], ORANGE, "s", "No thinking"),
            (own["right"], BLUE, "o", "int64 thoughts"),
            (own["swapped"], VIOLET, "^", "int64 thoughts of another question"),
        ):
            ax.plot(hops, [100 * v for v in values], color=color, marker=mark, label=label, clip_on=False)
        ax.axhline(5, color=MUTED, lw=1, ls=":")
        ax.axvspan(12.5, 16.5, color="#f3f3f3", zorder=0)
        ax.annotate("never\ntrained", (14.4, 50), ha="center", va="center", color=MUTED, fontsize=8)
        ax.set(title=title, xlabel="Steps in the chain", ylim=(0, 105), xlim=(0.5, 16.5), xticks=(1, 4, 8, 12, 16))
    axes[0].set_ylabel("Correct answers (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig6_hidden_thoughts.png")


def fig7() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    data = read("long_horizon")
    lines = (("BitWalk", BLUE, "o", "BitWalk"), ("LLM plans alone, 8", ORANGE, "s", "LLM alone, 8 tries"), ("LLM plans alone, one", VIOLET, "^", "LLM alone, one try"))
    for start, color, mark, label in lines:
        solved = next(r["solved"] for k, r in data["results"].items() if k.startswith(start))
        axes[0].plot(data["sizes"], [100 * v for v in solved], color=color, marker=mark, label=label, clip_on=False)
    axes[0].set(title="Tower of Hanoi", xlabel="Disks (n disks need 2^n - 1 moves)", ylabel="Starts solved (%)", ylim=(0, 105))
    axes[0].legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.55), handlelength=1.4)
    for name, color, mark, label in (("latent_reasoning_must_use_full_rate", ORANGE, "s", "full rate"), ("latent_reasoning_must_use", BLUE, "o", "a quarter of it")):
        log = read(name)["train_log"]["Hidden thoughts, one BitWalk int64 each"]
        axes[1].plot([r["step"] for r in log], [r["loss"] for r in log], color=color, marker=mark, label=label, clip_on=False)
    axes[1].set(title="int64 thoughts: learning rate", xlabel="Training step", ylabel="Training loss", ylim=(0, 3.2))
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    save(fig, "fig7_hanoi_and_rate.png")


if __name__ == "__main__":
    fig1()
    fig2()
    if (RESULTS / "hypernet_and_context.json").exists():
        fig3()
    if (RESULTS / "hybrid_sketch_extension_long.json").exists():
        fig4()
    if (RESULTS / "latent_reasoning_must_use.json").exists():
        hero()
        fig5()
        fig6()
        fig7()
