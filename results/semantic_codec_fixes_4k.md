# English and maths through int64 codes

## New equations

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.4% | 2.4% | 0.4% | 0.4% | 0.8% | 0.0% | 5.9% / 45.2% | 28.2% | 13.0 |
| +soft8_widelora | 0.0% | 2.2% | 0.0% | 0.0% | 0.0% | 0.0% | 20.7% / 49.9% | 30.2% | 74.9 |

## Unseen wordings

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.0% | 1.6% | 0.0% | 0.0% | 1.2% | 0.0% | 12.1% / 36.9% | 34.6% | 13.0 |
| +soft8_widelora | 0.0% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% | 21.5% / 43.6% | 43.3% | 48.0 |

## 6 operations, trained on 1-5

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.0% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 6.6% / 36.8% | 31.7% | 13.6 |
| +soft8_widelora | 0.0% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% | 19.6% / 43.5% | 29.8% | 46.1 |

## Validation

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits differ (same / other) | EN↔EQ flip | Eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1.6% | 2.8% | 0.8% | 0.6% | 1.0% | 0.0% | 6.0% / 43.9% | 29.0% | 13.6 |
| +soft8_widelora | 0.0% | 4.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.2% / 49.6% | 30.4% | 73.8 |

**Stop rule:** no number of codes kept 90% of the validation meanings, so reasoning on codes is not tested.

Paired differences, English to equation:

- New equations: +soft8_widelora minus base: -0.4% (95% interval -1.0% to +0.0%)
- Unseen wordings: +soft8_widelora minus base: +0.0% (95% interval +0.0% to +0.0%)
- 6 operations, trained on 1-5: +soft8_widelora minus base: +0.0% (95% interval +0.0% to +0.0%)

## Two wordings of 2*x + 5 = 17, never in training

- base: "Twice a number plus five equals seventeen." → `[-7454053412257553286, -6301131907650706310, -6301114311169694598, -6156999127351057326]` → `2*(x + 1) + 1 = 15` and "If you take the total of the product of 2 and a number and 1, you get 15."
- base: "Five added to two times a number is seventeen." → `[-5004095762844769158, -6301114865220475790, -6301114860925508262, -6156999127351058350]` → `2*x + 1 = 13` and "The total of triple a number and 10 is 15."
- +soft8_widelora: "Twice a number plus five equals seventeen." → `[-80795576024864491, 6224081958710732443, 7588809852653137299, -4573164192295161725]` → `2*(x + 40) = 100` and "The product of 4 and the result of 5 times the result of 43 minus x minus 27 equals 508."
- +soft8_widelora: "Five added to two times a number is seventeen." → `[-5542666240260249195, -3280835217459349877, 7572062778628630803, -5618099349578559124]` → `2*(x + 40) = 100` and "The product of 4 and the result of 4 times the result of 43 minus a number minus 13 gives 380."

500 different equations per column, none of them in training; every score needs the whole output to be right. English output counts if meanings.py reads exactly the right equation from it. The sentences come from a fixed set of wordings, so this says nothing about free English. The free vectors hold 256 numbers each instead of 64 bits.
4000 steps x 32 per arm on the same meanings; Qwen/Qwen2.5-Coder-0.5B-Instruct, frozen when it reads, one LoRA per arm when it writes; codec 6.2 million weights; seed 0; 36 minutes of training.
