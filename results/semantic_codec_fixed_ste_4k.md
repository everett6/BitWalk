# English and maths through int64 codes

## New equations

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_ste_all | 0.2% | 2.2% | 0.0% | 0.0% | 0.0% | 0.0% | 4.6% / 49.2% | 6.2% | 12.0 |

## Unseen wordings

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_ste_all | 0.0% | 1.6% | 0.0% | 0.0% | 0.0% | 0.0% | 10.4% / 44.2% | 19.4% | 10.5 |

## 6 operations, trained on 1-5

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_ste_all | 0.0% | 1.8% | 0.0% | 0.0% | 0.0% | 0.0% | 5.1% / 32.6% | 7.1% | 13.4 |

## Validation

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_ste_all | 0.4% | 3.8% | 0.2% | 0.2% | 0.4% | 0.0% | 4.7% / 48.3% | 6.1% | 12.3 |

**Stop rule:** no number of codes kept 90% of the validation meanings, so reasoning on codes is not tested.

Paired differences, English to equation:


## Two wordings of 2*x + 5 = 17, never in training

- fixed_ste_all: "Twice a number plus five equals seventeen." → `[5564800795036298302, 5564800794767862974, -1424768234724807622, -1424768234724809670]` → `2*x + 1 = 13` and "The product of 2 and a number increased by 10 is 18."
- fixed_ste_all: "Five added to two times a number is seventeen." → `[4988340042732874942, 4988340042464439486, -1424768234724807618, 5492760792916272318]` → `2*x + 1 = 19` and "The product of 2 and a number plus 1 equals 21."

500 different equations per column, none of them in training; every score needs the whole output to be right. English output counts if meanings.py reads exactly the right equation from it. The sentences come from a fixed set of wordings, so this says nothing about free English. The free vectors hold 256 numbers each instead of 64 bits.
4000 steps x 32 per arm on the same meanings; Qwen/Qwen2.5-Coder-0.5B-Instruct, frozen when it reads, one LoRA per arm when it writes; codec 6.2 million weights; seed 0; 24 minutes of training.
