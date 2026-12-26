"""Theorem 1 benchmark: bit recovery, SNR and encoding throughput over D, T and theta. No downloads."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bitwalk import RoPEBitWalkCodec  # noqa: E402

DIMS, STEPS, THETAS = (64, 128, 256, 512), (8, 16, 32), (10.0, 50.0, 500.0, 10000.0)
N_PATHS, BATCH, SPEED_BATCHES = 200_000, 50_000, 40


@torch.no_grad()
def measure(codec: RoPEBitWalkCodec, device: str) -> dict[str, float]:
    """Symbol and whole-path accuracy, SNR in dB and encoded paths per second."""
    symbols_ok = paths_ok = noise = 0.0
    for _ in range(N_PATHS // BATCH):
        paths = codec.random_paths(BATCH)
        symbols, scores = codec.unpack_int64(paths), codec.scores(codec.encode(paths))
        ok = scores.argmax(-1) == symbols
        symbols_ok += ok.double().mean().item()
        paths_ok += ok.all(-1).double().mean().item()
        # A perfect decoder scores 1 on the true symbol and 0 on the others; the rest is cross-talk.
        ideal = torch.nn.functional.one_hot(symbols, 4)
        noise += (scores * codec.steps**0.5 - ideal).double().pow(2).mean().item()
    batches = N_PATHS // BATCH
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    codec.encode(paths)
    sync()
    start = time.perf_counter()
    for _ in range(SPEED_BATCHES):
        codec.encode(paths)
    sync()
    return {
        "symbol": symbols_ok / batches,
        "path": paths_ok / batches,
        "snr": -10 * torch.tensor(noise / batches).log10().item(),
        "speed": SPEED_BATCHES * BATCH / (time.perf_counter() - start),
    }


def plot(rows: list[dict], out: Path) -> None:
    """Accuracy (top) and SNR (bottom) against D, one column per walk length."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    colors = dict(zip(THETAS, ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e"))) | {None: "#f47230"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey="row")
    for col, steps in enumerate(STEPS):
        for theta, color in colors.items():
            sel = [r for r in rows if r["steps"] == steps and r["theta"] == theta]
            x = range(len(DIMS))
            name = "even spacing (default)" if theta is None else f"θ = {theta:g}"
            axes[0, col].plot(x, [100 * r["symbol"] for r in sel], "-o", color=color, lw=2, ms=6, label=name)
            if theta is not None:
                axes[1, col].plot(x, [r["snr"] for r in sel], "-o", color=color, lw=2, ms=6)
        axes[0, col].axhline(25, color=muted, lw=1, ls=":")
        axes[0, col].set_title(f"T = {steps} steps", color=ink, fontsize=11)
        axes[1, col].set_xticks(range(len(DIMS)), DIMS)
        axes[1, col].set_xlabel("Dimension D", color=muted)
    axes[0, 0].text(0, 26.5, "chance", color=muted, fontsize=9)
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].set_ylabel("Symbols recovered (%)", color=muted)
    axes[1, 0].set_ylabel("SNR (dB), θ modes only", color=muted)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=muted, length=0)
        ax.set_axisbelow(True)
    fig.suptitle("Evenly spaced RoPE recovers every symbol; no θ schedule does", color=ink, fontsize=13, y=0.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.96), labelcolor=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}\n")
    lines = [
        "| D | T | Frequencies | Symbol recovery | Path recovery | SNR (dB) | Encode (M paths/s) |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    print("\n".join(lines))
    rows = []
    for d in DIMS:
        for steps in STEPS:
            for theta in (*THETAS, None):
                torch.manual_seed(0)
                mode = {"mode": "exact"} if theta is None else {"mode": "theta", "theta": theta}
                r = measure(RoPEBitWalkCodec(d, steps, **mode).to(device), device)
                rows.append({"d": d, "steps": steps, "theta": theta, **r})
                name = "even (default)" if theta is None else f"θ={theta:g}"
                lines.append(
                    f"| {d} | {steps} | {name} | {r['symbol']:.2%} | {r['path']:.2%} | {r['snr']:.1f} "
                    f"| {r['speed'] / 1e6:.1f} |"
                )
                print(lines[-1], flush=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "theorem1_snr.md").write_text("\n".join(lines) + "\n")
    plot(rows, results / "theorem1_snr.png")
    print(f"\nSaved {results / 'theorem1_snr.png'}")


if __name__ == "__main__":
    main()
