# GPU kernels

| Working kernels | 200 unseen KernelBook modules | 100 KernelBench level 1 tasks | KernelBench, also faster than PyTorch | Tokens | ms per task |
|---|---:|---:|---:|---:|---:|
| Normal model, one worked example | 1.0% | 0.0% | 0.0% | 451 | 729 |
| Normal model, fine-tuned | 10.0% | 0.0% | 0.0% | 702 | 683 |
| BitWalk, guessed plan | 11.5% | 0.0% | 0.0% | 686 | 678 |
| BitWalk, another module's plan | 7.0% | 0.0% | 0.0% | 690 | 682 |
| BitWalk, plan taken from the answer key | 10.0% | | | 685 | 688 |

On the KernelBook modules:

- BitWalk, guessed plan minus Normal model, one worked example: +10.5% (95% interval +6.0% to +15.0%)
- BitWalk, guessed plan minus Normal model, fine-tuned: +1.5% (95% interval -3.0% to +6.0%)
- BitWalk, guessed plan minus BitWalk, another module's plan: +4.5% (95% interval +0.5% to +8.5%)

Model Qwen/Qwen2.5-Coder-0.5B-Instruct; 700 steps x 16 on 2125 KernelBook modules; seed 0. All test modules have a published kernel that passes the same check here. The plan from the answer key uses that kernel, so it is a ceiling and not a score. Speed is a quick timing, not KernelBench's own protocol.
