"""How much time do the fused Triton kernels and CUDA Graph capture save in the thinking core?

Each is switched on alone and together, on random inputs: the speed does not depend on what the thoughts say.
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from common import out_path, save  # noqa: E402

from bitwalk import BitWalkThinkingCore  # noqa: E402
from bitwalk.triton_kernels import available, fused_int64_rope_embed, fused_ste_bitpack  # noqa: E402

ARMS = {"PyTorch eager": (False, False), "Triton kernels": (True, False), "CUDA Graph": (False, True), "Triton + CUDA Graph": (True, True)}
BF16 = {"device_type": "cuda", "dtype": torch.bfloat16}


def clock(run, repeats: int) -> float:
    """Median milliseconds of ``run``, after three runs to compile, record and warm up."""
    times = []
    for i in range(repeats + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times[3:])


def operations(core: BitWalkThinkingCore, thoughts: int, repeats: int) -> dict:
    """The two bit operations alone, 100 calls each, forward and backward."""
    codec, out = core.fsq.codec, {}
    z = torch.randn(thoughts, 64, device="cuda", requires_grad=True)
    bits = (z > 0).float().requires_grad_()
    codes, pull = core.fsq.pack(bits), torch.randn(thoughts, codec.d, device="cuda")

    def plain_pack():
        b = core.fsq.quantize(z)
        return core.fsq.pack(b), b

    pairs = {
        "Logits to int64 (`fused_ste_bitpack`)": (lambda: plain_pack()[1], lambda: fused_ste_bitpack(z)[1], z, torch.ones_like(z)),
        "Int64 to rotary vector (`fused_int64_rope_embed`)": (lambda: codec.encode_bits(bits), lambda: fused_int64_rope_embed(codes, codec, bits), bits, pull),
    }
    for name, (plain, fused, x, g) in pairs.items():
        for label, op in (("plain", plain), ("fused", fused)):
            with torch.no_grad():
                forward = clock(lambda: [op() for _ in range(100)], repeats) / 100
            both = clock(lambda: [torch.autograd.grad(op(), x, g) for _ in range(100)], repeats) / 100
            out[f"{name} | {label}"] = {"forward": forward, "both": both}
    return out


def limit(gb: float) -> None:
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))


def rollout(args, k: int, batch: int, fused: bool, graph: bool) -> dict | None:
    """ms per step and memory of ``k`` steps, for thinking alone and with the backward pass; None if it does not fit."""
    limit(args.memory_gb)
    try:
        return measure(args, k, batch, fused, graph)
    except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
        # Running out while recording ends in a second error about the unfinished recording.
        if isinstance(e.__context__ or e, torch.OutOfMemoryError):
            return None
        raise


def measure(args, k: int, batch: int, fused: bool, graph: bool) -> dict:
    row = {}
    for train in (False, True):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        core = BitWalkThinkingCore(torch.randn(8, 896, device="cuda"))
        core.fsq.fused = fused
        memory = torch.randn(batch, args.prompt, 256, device="cuda", requires_grad=train)
        mask, hidden = torch.ones(batch, args.prompt, device="cuda", dtype=torch.long), torch.randn(batch, 1, 2, 256, device="cuda")

        def run():
            with torch.set_grad_enabled(train), torch.autocast(**BF16):
                states = core.think(core.snapped(hidden), memory, mask, k, use_cuda_graph=graph)
            if train:
                torch.stack([s.v for s in states]).sum().backward()

        name = "both" if train else "forward"
        row[name] = clock(run, args.repeats) / k
        # Reserved, not allocated: a recorded graph keeps its memory between runs.
        row[f"{name}_mb"] = torch.cuda.max_memory_reserved() / 2**20
        core.graphs.clear()
        core = memory = None
    return row


def report(r: dict) -> str:
    a = r["args"]
    lines = ["| One operation, ms | PyTorch, forward | Fused, forward | PyTorch, forward + backward | Fused, forward + backward |", "|---|" + "---:|" * 4]
    for name in dict.fromkeys(k.split(" | ")[0] for k in r["operations"]):
        plain, fused = (r["operations"][f"{name} | {x}"] for x in ("plain", "fused"))
        lines.append(f"| {name} | {plain['forward']:.3f} | {fused['forward']:.3f} | {plain['both']:.3f} | {fused['both']:.3f} |")
    for batch in a["batch"]:
        lines += ["", f"## {batch} problem{'s' * (batch > 1)} at a time", "", "| ms per core step (reserved MB) | " + " | ".join(f"{k} steps, {w}" for w in ("thinking", "training") for k in a["k"]) + " |", "|---|" + "---:|" * 2 * len(a["k"])]  # fmt: skip
        for arm in ARMS:
            cells = [r["rollouts"][f"{batch} | {k} | {arm}"] for k in a["k"]]
            show = lambda c, w: f"{c[w]:.2f} ({c[w + '_mb']:,.0f})" if c else "out of memory"  # noqa: E731
            lines.append(f"| {arm} | " + " | ".join(show(c, w) for w in ("forward", "both") for c in cells) + " |")
    lines += ["", f"{torch.cuda.get_device_name()}; core with 4 layers, width 256, 2 registers, BF16; prompt of {a['prompt']} tokens; median of {a['repeats']} runs after 3 to compile and record. "
              "Thinking: no gradients. Training: forward and backward through all steps, without the LLM and the optimizer. "
              f"Single operations: {a['thoughts']} thoughts at once."]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--prompt", type=int, default=140)
    parser.add_argument("--thoughts", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--memory_gb", type=float, default=9.0, help="stop instead of taking more than this from the desktop")
    parser.add_argument("--out", default="results/kernel_speedup")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not available(torch.zeros(1, device="cuda")):
        sys.exit("This benchmark needs CUDA and Triton.")
    limit(args.memory_gb)
    record = {"args": vars(args), "rollouts": {}}
    record["operations"] = operations(BitWalkThinkingCore(torch.randn(8, 896, device="cuda")), args.thoughts, args.repeats)
    for batch in args.batch:
        for k in args.k:
            for arm, (fused, graph) in ARMS.items():
                # Own process each: a recording that runs out of memory leaves PyTorch unusable, and memory starts from zero.
                with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
                    cell = pool.submit(rollout, args, k, batch, fused, graph).result()
                record["rollouts"][f"{batch} | {k} | {arm}"] = cell
                print(f"  {batch} | {k} | {arm}: {cell or 'out of memory'}", flush=True)
    save(out_path(args.out), record, "# Fused kernels and CUDA Graph capture in the thinking core\n\n" + report(record))
    print("\n" + report(record))


if __name__ == "__main__":
    main()
