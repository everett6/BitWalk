# English and maths through int64 codes

## New equations

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits that differ, same meaning / other meaning |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 int64 | 0.8% | 3.9% | 0.3% | 0.2% | 0.6% | 0.0% | 4.4% / 48.8% |
| 2 int64 | 40.9% | 41.0% | 37.1% | 35.3% | 35.8% | 0.0% | 5.0% / 47.6% |
| 4 int64 | 91.4% | 91.5% | 88.5% | 88.5% | 90.0% | 0.0% | 6.7% / 46.6% |
| 4 free vectors | 99.4% | 99.4% | 97.0% | 98.2% | 92.9% | 0.0% |  |
| 4 int64, never asked for another wording | 88.3% | 88.3% | 83.0% | 81.8% | 84.6% | 0.0% | 16.3% / 45.1% |
| Text: the LLM reads the input itself | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |  |  |

## Unseen wordings

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits that differ, same meaning / other meaning |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 int64 | 0.0% | 1.8% | 0.0% | 0.0% | 0.6% | 0.0% | 14.0% / 41.1% |
| 2 int64 | 6.3% | 6.8% | 6.0% | 3.2% | 37.3% | 0.0% | 12.0% / 44.4% |
| 4 int64 | 16.8% | 17.2% | 16.9% | 9.0% | 90.0% | 0.0% | 12.9% / 43.8% |
| 4 free vectors | 11.6% | 11.6% | 13.2% | 4.4% | 93.1% | 0.0% |  |
| 4 int64, never asked for another wording | 16.8% | 17.3% | 14.5% | 8.3% | 83.5% | 0.0% | 15.3% / 41.7% |
| Text: the LLM reads the input itself | 57.8% | 58.5% | 62.5% | 49.2% | 100.0% |  |  |

## 6 operations, trained on 1-5

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits that differ, same meaning / other meaning |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 int64 | 0.0% | 0.7% | 0.0% | 0.0% | 0.0% | 0.0% | 5.0% / 44.1% |
| 2 int64 | 0.0% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 6.4% / 45.1% |
| 4 int64 | 9.0% | 9.3% | 8.8% | 4.0% | 8.9% | 0.0% | 7.0% / 45.4% |
| 4 free vectors | 37.1% | 37.3% | 29.5% | 27.2% | 17.7% | 0.0% |  |
| 4 int64, never asked for another wording | 9.5% | 9.9% | 8.7% | 2.6% | 9.4% | 0.0% | 15.3% / 44.4% |
| Text: the LLM reads the input itself | 72.9% | 73.0% | 98.7% | 67.6% | 97.1% |  |  |

## Validation

| Arm | English to equation | English to an equation with the same x | English to other English | Two wordings, same right equation | Equation to English | Control: equation from another sentence's codes | Bits that differ, same meaning / other meaning |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 int64 | 1.2% | 4.2% | 0.6% | 0.5% | 0.4% | 0.0% | 4.3% / 48.7% |
| 2 int64 | 39.6% | 40.1% | 35.5% | 34.1% | 35.7% | 0.0% | 5.1% / 47.5% |
| 4 int64 | 92.9% | 93.0% | 87.3% | 88.9% | 89.2% | 0.0% | 6.8% / 46.6% |
| 4 free vectors | 98.6% | 98.6% | 97.4% | 97.9% | 93.8% | 0.0% |  |
| 4 int64, never asked for another wording | 87.8% | 87.9% | 83.5% | 82.1% | 85.2% | 0.0% | 16.1% / 45.2% |
| Text: the LLM reads the input itself | 100.0% | 100.0% | 99.9% | 100.0% | 100.0% |  |  |

**Stop rule:** no number of codes kept 90% of the validation meanings, so reasoning on codes is not tested.

Paired differences, English to equation:

- New equations: 4 int64 minus 4 free vectors: -8.0% (95% interval -9.8% to -6.3%)
- New equations: 4 int64 minus 4 int64, never asked for another wording: +3.1% (95% interval +1.0% to +5.3%)
- New equations: 4 int64 minus Text: the LLM reads the input itself: -8.6% (95% interval -10.4% to -6.9%)
- Unseen wordings: 4 int64 minus 4 free vectors: +5.2% (95% interval +2.8% to +7.6%)
- Unseen wordings: 4 int64 minus 4 int64, never asked for another wording: +0.0% (95% interval -2.4% to +2.3%)
- Unseen wordings: 4 int64 minus Text: the LLM reads the input itself: -41.0% (95% interval -44.4% to -37.6%)
- 6 operations, trained on 1-5: 4 int64 minus 4 free vectors: -28.1% (95% interval -31.2% to -25.0%)
- 6 operations, trained on 1-5: 4 int64 minus 4 int64, never asked for another wording: -0.5% (95% interval -2.8% to +1.8%)
- 6 operations, trained on 1-5: 4 int64 minus Text: the LLM reads the input itself: -63.9% (95% interval -66.9% to -60.9%)

## Two wordings of 2*x + 5 = 17, never in training

- 1 int64: "Twice a number plus five equals seventeen." → `[7078297376115761258]` → `2*x + 1 = 13` and "The sum of 2 times a number and 11 is 19."
- 1 int64: "Five added to two times a number is seventeen." → `[7114326173166183530]` → `2*x + 1 = 13` and "The product of 2 and a number increased by 10 gives 18."
- 2 int64: "Twice a number plus five equals seventeen." → `[-3650555498499652075, -4163859827569392782]` → `2*x + 5 = 17` and "The sum of the product of two and x and five gives seventeen."
- 2 int64: "Five added to two times a number is seventeen." → `[-3650564294592674283, -4163859863004970128]` → `2*x + 5 = 17` and "The sum of double a number and 5 is 17."
- 4 int64: "Twice a number plus five equals seventeen." → `[-12268374573995311, -2329415761566863727, -31410185624179984, -5426728084350128208]` → `2*x + 5 = 17` and "The product of 2 and a number plus 5 gives 17."
- 4 int64: "Five added to two times a number is seventeen." → `[-2322718335360701565, -2324911887061520765, -13448272688805136, -5426727807341523040]` → `2*x + 5 = 17` and "The product of 2 and a number plus 5 equals 17."
- 4 free vectors: "Twice a number plus five equals seventeen." → `free vectors` → `2*x + 5 = 17` and "The sum of double a number and five is seventeen."
- 4 free vectors: "Five added to two times a number is seventeen." → `free vectors` → `2*x + 5 = 17` and "The sum of double a number and 5 gives 17."
- 4 int64, never asked for another wording: "Twice a number plus five equals seventeen." → `[-2904520270600234179, -2928730958331403448, -2325738998771622019, -6951466516333852495]` → `2*x + 5 = 17` and "Twice a number plus five equals seventeen."
- 4 int64, never asked for another wording: "Five added to two times a number is seventeen." → `[-3480981014313772163, -2911292675997846776, -6936262292477518992, -6944719915133302607]` → `2*x + 5 = 17` and "Five added to two times a number is seventeen."

1000 different equations per column, none of them in training; every score needs the whole output to be right. English output counts if meanings.py reads exactly the right equation from it. The sentences come from a fixed set of wordings, so this says nothing about free English. The free vectors hold 256 numbers each instead of 64 bits.
10000 steps x 32 per arm on the same meanings; Qwen/Qwen2.5-Coder-0.5B-Instruct, frozen when it reads, one LoRA per arm when it writes; codec 6.2 million weights; seed 0; 212 minutes of training.
