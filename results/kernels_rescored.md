# GPU kernels, without near-copies of training modules

| Working kernels | All 200 modules | 163 modules without near-copies | The 37 near-copies |
|---|---:|---:|---:|
| Normal model, one worked example | 1.0% | 1.2% | 0.0% |
| Normal model, fine-tuned | 10.0% | 11.0% | 5.4% |
| BitWalk, guessed plan | 11.5% | 11.7% | 10.8% |
| BitWalk, another module's plan | 7.0% | 8.0% | 2.7% |
| BitWalk, plan taken from the answer key | 10.0% | 11.0% | 5.4% |

On the 163 modules:

- BitWalk, guessed plan minus Normal model, one worked example: +10.4% (95% interval +5.5% to +15.3%)
- BitWalk, guessed plan minus Normal model, fine-tuned: +0.6% (95% interval -4.3% to +5.5%)
- BitWalk, guessed plan minus BitWalk, another module's plan: +3.7% (95% interval -0.6% to +8.0%)

A rescoring of the run in kernels.md, without new training or new answers. A near-copy shares at least 80% of its groups of three words with a training module. The old run did not save which 200 of its 300 candidates it used, so they were found again by checking all 300 published kernels with the old judge (261 pass; the first 200 were used). If a kernel passed then and not now, or the other way round, some modules are matched wrongly.
