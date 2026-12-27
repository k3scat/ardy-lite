# Results

**How to read the numbers.** R@3 is how often a motion's own prompt ranks in the top 3, scored by NVIDIA's TMR model. Tables show **points lost against the original encoder, with the 95% upper limit in brackets**. Lower is better. A negative number means a slightly higher score than the original, which at this size is noise.

Per-prompt scores are in [scores/](scores). `python -m ardy_lite.scores` rebuilds the tables below from them, without a GPU. Only the named moves are not included. All numbers are for v0.2 unless they say v0.1.

## Text following

| Test | Original R@3 | Qwen3 | ModernBERT | Original in 4-bit | ubaada 0.6B | mizu1 0.5B |
|---|---|---|---|---|---|---|
| Kimodo benchmark, 2,623 cases, 5 seeds | 69.2 | 0.02 (0.59) | -0.07 (0.53) | -0.09 (0.54) | 9.17 (10.58) | 7.72 (9.01) |
| Validation, 1,500 prompts, 5 seeds | 83.7 | -0.03 (0.58) | 0.49 (1.11) | 0.32 (0.95) | 7.69 (9.44) | 10.32 (12.55) |
| Prompt switch mid-motion, 1,500, 3 seeds | 25.5 | -1.18 (-0.14) | -0.56 (0.73) | -0.42 (0.34) | 4.20 (5.40) | 5.80 (7.73) |
| **Outside prompts, 1,000, 5 seeds** | 37.5 | 1.18 (2.34) | 1.04 (2.22) | 0.50 (1.54) | 3.30 (4.63) | 9.56 (11.25) |
| Mixed prompts, 1,570, 5 seeds | 52.9 | 0.34 (1.22) | 0.85 (1.71) | 1.63 (2.41) | 5.68 (6.92) | 12.11 (13.45) |
| With pose or path constraints, 3,328 cases, 3 seeds | 84.7 | 0.33 (0.82) | 0.18 (0.60) | 0.40 (0.90) | 3.56 (4.61) | not run |
| SOMA KimodoRep checkpoint, 900 prompts, 3 seeds | 69.9 | 0.15 (1.10) | 0.78 (1.93) | 0.85 (2.04) | 9.48 (11.58) | not run |

All rows except the last use `ARDY-SOMA-RP-30FPS-Horizon60`. ubaada's encoder was made for Kimodo, not ARDY. Prompt-switch scores are low for every encoder because only the four seconds after the switch count.

**Against v0.1:** no difference in this table is larger than chance. The largest is Qwen3 on outside prompts, 0.64 points lower than v0.1 (95% range: 1.41 lower to 0.10 higher).

**Outside prompts** are the cleanest test of new wording. People who had no part in our training text wrote them, and sentences that also occur in training were dropped. v0.1 was finished before the set was made. v0.2 came later, and none of these sentences are in its extra text:

| Source | Original R@3 | Qwen3 | ModernBERT | Original in 4-bit |
|---|---|---|---|---|
| [KIT Motion-Language](https://motion-annotation.humanoids.kit.edu/dataset/), 500, typically 8 words | 41.0 | 0.88 (2.24) | 0.64 (2.12) | 0.48 (1.68) |
| [SnapMoGen](https://huggingface.co/datasets/Ericguo5513/SnapMoGen) test split, 500, typically 44 words | 34.0 | 1.48 (3.31) | 1.44 (3.29) | 0.52 (2.17) |

The original scores low here too, so ARDY and the scorer find these prompts hard. Some KIT recordings also appear in HumanML3D, described by other people.

**Mixed prompts** are new sentences, but most come from the same sources as the training text:

| Source | Original R@3 | Qwen3 | ModernBERT |
|---|---|---|---|
| HumanML3D test split, 500, written by people | 51.8 | 0.08 (1.72) | 1.00 (2.72) |
| Rewordings of validation prompts by Qwen3-VL, 500 | 77.4 | 0.96 (2.24) | 0.92 (2.32) |
| Prompts invented by Qwen3-VL, 500 | 24.0 | 0.00 (1.64) | 1.12 (2.76) |
| Our own, 40 | 89.0 | -1.50 (4.00) | -4.50 (0.00) |
| From a private app, 30 | 94.7 | 2.67 (5.33) | 0.00 (2.00) |

Only the last two come from elsewhere, and the training recipe asked Qwen3-VL to imitate that app's sentence style, though the sentences themselves were kept out.

**Constraints:** every encoder, the original included, misses its targets by 1.7 cm on average, against 45 cm when the constraints are ignored.

**Left and right:** a check on joint positions found the correct arm, turn and walking direction in 99-100% of tests for both models. The correct leg was used in 92-93% (original: 88%).

## Named moves

How often the name alone ("A person does wing chun.") gives the right move. A motion counts as right if NVIDIA's scorer ranks that move's description in the top 5% of the descriptions of all tested moves.

| Moves | Original | Qwen3 v0.1 | Qwen3 v0.2 | ModernBERT v0.1 | ModernBERT v0.2 |
|---|---|---|---|---|---|
| Rare, in v0.2's extra text, 428 | 79.0 | 67.8 | **76.2** | 67.8 | **74.1** |
| Rare, never trained on, 35 | 85.7 | 48.6 | 54.3 | 60.0 | 65.7 |
| Common, 187 | 87.7 | 87.2 | 88.8 | 85.0 | 84.5 |

- **The first row shows wider coverage, not better guessing.** v0.2 saw these names in training. The gains are 8.4 points (95% range 4.2 to 12.6) for Qwen3 and 6.3 (2.1 to 10.7) for ModernBERT.
- **Untaught names stay the weak spot.** The gains in the second row are too small to be sure of with 35 moves.
- Only moves the original can do are counted: it had to get them right in a separate run with another seed. One seed per encoder. The list of moves is not published.

## Core and G1

NVIDIA's scorer only reads SOMA bodies. Here the score is how often an encoder's motion is recognised as the original's motion for the same prompt, among 900 prompts and 3 seeds. It is stricter than R@3, so compare with the 4-bit column. The SOMA row checks the method.

| Checkpoint | Qwen3 | ModernBERT | Original in 4-bit | ubaada 0.6B |
|---|---|---|---|---|
| SOMA Horizon60 | 2.96 (3.83) | 3.41 (4.41) | 2.48 (3.48) | 18.81 (21.09) |
| SOMA KimodoRep Horizon60 | 3.44 (4.56) | 3.52 (4.69) | 3.04 (3.91) | 20.96 (23.26) |
| Core Horizon40 | 2.22 (3.22) | 2.44 (3.45) | 2.89 (3.76) | 18.93 (21.14) |
| Core Horizon8 | 0.85 (2.04) | 1.78 (2.98) | 2.11 (3.26) | 14.48 (16.44) |
| G1 Horizon52 | 2.67 (3.74) | 3.07 (4.06) | 2.04 (2.93) | 19.59 (21.86) |
| G1 Horizon8 | 2.30 (3.23) | 2.59 (3.67) | 2.33 (3.29) | 14.07 (16.03) |

## Memory

| | Encoder | Encoder + ARDY, weights | Peak while generating | `nvidia-smi` |
|---|---|---|---|---|
| Original | 14.06 GiB | 14.92 GiB | 14.95 GiB | 15.63 GiB |
| Original in 4-bit | 4.33 GiB | 5.19 GiB | 5.32 GiB | 5.97 GiB |
| Qwen3 | 1.19 GiB | 2.04 GiB | 2.07 GiB | 2.69 GiB |
| ModernBERT | 0.35 GiB | 1.21 GiB | 1.24 GiB | 1.85 GiB |

One prompt at a time, up to 10 seconds of motion. Measured with `python -m ardy_lite.memory <encoder>` on an RTX 5090 with v0.1. v0.2 has the same size and architecture.

**Speed on that GPU:** 27 ms per prompt for the original, 26 ms in 4-bit, 9 ms for Qwen3 and 5 ms for ModernBERT. Averages over the outside prompts, one at a time.

**Encoder on the CPU instead.** ARDY can also run its original encoder there (`TEXT_ENCODER_DEVICE=cpu`), which frees the same GPU memory. The cost is time and RAM. Median of 12 prompts, 8 threads of an Intel Core Ultra 7 265K that was busy with other work, so treat the times as rough:

| | Time per prompt | Peak RAM |
|---|---|---|
| Original | 1.4 s | 14.9 GiB |
| Qwen3 | 62 ms | 3.3 GiB |
| ModernBERT | 21 ms | 1.6 GiB |

## Method

- Qwen3 was chosen as the default on validation, before any benchmark score was read. The Kimodo benchmark was not used to choose anything. v0.1 and v0.2 were each scored on it after training.
- v0.2 continues v0.1's training with extra prompts for named moves and short commands. The saved step (6,000 for Qwen3, 10,000 for ModernBERT) was picked on validation prompts and new sentences from the extra text.
- All 217 motion families in the benchmark's test split were kept out of training.
- Every encoder gets the same noise for the same prompt and seed. Limits come from a bootstrap over motion families. Outside prompts are grouped by recording. Mixed prompts have no family and are resampled one by one.
- All encoders were run here with the same code. mizu1 reports a loss of about 8 points on 300 benchmark cases, which matches the 7.72 above.

## Caveats

- **Mixed prompts are not a clean test.** They supply five of the eight scores that picked v0.1's training step. It made no practical difference: the validation scores alone pick the same step for Qwen3, and one within 0.0001 for ModernBERT ([training logs](training)).
- The text of the 30 private prompts is not in this repo.
- **Constraint targets** come from motions made by the original ARDY. The official ones need the BONES-SEED dataset, which has a restrictive licence. Do not compare these numbers with published constraint results.
- **Same score is not same motion.** With equal noise, details still differ.
- **Not a pure copy.** For a small set of names, v0.2 aims for a fitting motion instead of copying the original. Everywhere else it copies the original.
- Each version was trained once, with one seed.
