# Results

**How to read the numbers.** R@3 is how often a motion's own prompt ranks in the top 3, scored by NVIDIA's TMR model. Tables show **points lost against the original encoder, with the 95% upper limit in brackets**. Lower is better. A negative number means a slightly higher score than the original, which at this size is noise.

## Text following

| Test | Original R@3 | Qwen3 | ModernBERT | Original in 4-bit | ubaada 0.6B | mizu1 0.5B |
|---|---|---|---|---|---|---|
| Kimodo benchmark, 2,623 cases, 5 seeds | 69.2 | -0.17 (0.35) | -0.18 (0.39) | -0.09 (0.50) | 9.17 (10.10) | 7.72 (8.74) |
| Validation, 1,500 prompts, 5 seeds | 83.7 | 0.05 (0.82) | 0.28 (0.91) | 0.32 (0.95) | 7.69 (9.44) | 10.32 (12.55) |
| Prompt switch mid-motion, 1,500, 3 seeds | 25.5 | -1.11 (-0.07) | -0.22 (0.87) | -0.42 (0.34) | 4.20 (5.40) | 5.80 (7.73) |
| Unseen wording, 1,570 prompts, 5 seeds | 52.9 | 0.38 (1.22) | 1.41 (2.28) | 1.63 (2.41) | 5.68 (6.92) | 12.11 (13.45) |
| With pose or path constraints, 3,328 cases, 3 seeds | 84.7 | 0.48 (0.99) | 0.24 (0.72) | 0.40 (0.90) | 3.56 (4.61) | not run |
| SOMA KimodoRep checkpoint, 900 prompts, 3 seeds | 69.9 | -0.19 (0.96) | 0.30 (1.48) | 0.85 (2.00) | 9.48 (11.30) | not run |

All rows except the last use `ARDY-SOMA-RP-30FPS-Horizon60`. ubaada's encoder was made for Kimodo, not ARDY. Prompt-switch scores are low for every encoder because only the four seconds after the switch count.

**Constraints:** every encoder, the original included, misses its targets by 1.7 cm on average, against 45 cm when the constraints are ignored.

**Left and right:** a check on joint positions found the correct arm, turn and walking direction in over 99% of tests for both models. The correct leg was used in 91-92% (original: 88%).

## Core and G1

NVIDIA's scorer only reads SOMA bodies. Here the score is how often an encoder's motion is recognised as the original's motion for the same prompt, among 900 prompts and 3 seeds. It is stricter than R@3, so compare with the 4-bit column. The SOMA row checks the method.

| Checkpoint | Qwen3 | ModernBERT | Original in 4-bit | ubaada 0.6B |
|---|---|---|---|---|
| SOMA Horizon60 | 2.63 (3.63) | 3.26 (4.22) | 2.48 (3.48) | 18.81 (20.74) |
| SOMA KimodoRep Horizon60 | 3.48 (4.44) | 3.15 (4.11) | 3.04 (3.93) | 20.96 (22.81) |
| Core Horizon40 | 1.81 (2.67) | 2.30 (3.19) | 2.89 (3.81) | 18.93 (20.81) |
| Core Horizon8 | 1.37 (2.44) | 1.52 (2.74) | 2.11 (3.19) | 14.48 (16.19) |
| G1 Horizon52 | 2.70 (3.56) | 2.85 (3.78) | 2.04 (2.85) | 19.59 (21.52) |
| G1 Horizon8 | 2.00 (2.96) | 2.56 (3.67) | 2.33 (3.37) | 14.07 (15.85) |

## Memory

| | Encoder | Encoder + ARDY, weights | Peak while generating | `nvidia-smi` |
|---|---|---|---|---|
| Original | 14.1 GiB | 14.9 GiB (sum) | not measured | ~15.6 GiB (estimate) |
| Original in 4-bit | 4.3 GiB | 5.2 GiB (sum) | not measured | ~5.8 GiB (estimate) |
| Qwen3 | 1.19 GiB | 2.04 GiB | 2.07 GiB | 2.69 GiB |
| ModernBERT | 0.35 GiB | 1.21 GiB | 1.24 GiB | 1.85 GiB |

One prompt at a time, up to 10 seconds of motion. Estimates are the weights plus the 0.65 GiB of overhead measured with the small encoders.

## Method

- Qwen3 was chosen as the default on validation, before any benchmark score was read. The Kimodo benchmark was run once per encoder.
- All 217 motion families in the benchmark's test split were kept out of training.
- Every encoder gets the same noise for the same prompt and seed. Limits come from a bootstrap, over motion families where they are known.
- All encoders were run here with the same code. mizu1 reports a loss of about 8 points on 300 benchmark cases, which matches the 7.72 above.

## Caveats

- **Unseen wording** also helped pick the training step, so it is not a fully clean test. The last ten saved steps differed by under 0.001. 30 of its prompts came from a private app and are not in this repo.
- **Constraint targets** come from motions made by the original ARDY. The official ones need the BONES-SEED dataset, which has a restrictive licence. Do not compare these numbers with published constraint results.
- **Same score is not same motion.** With equal noise, details still differ.
- Each model was trained once, with one seed.
