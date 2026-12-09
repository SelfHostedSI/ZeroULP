# Full 64-layer model: Qwen3-32B-4bit, ZeroULP + SameText

Measured on 2026-12-01 on an Apple M5 Ultra (MLX 0.32.4, `mlx_lm 0.32.3.dev8+g0d4d3d04f`, Python 3.13). One run of
99.3 s, peak 18.14 GiB MLX memory (17.63 GiB max RSS). Raw numbers: [`full_model_qwen3_32b.json`](full_model_qwen3_32b.json)
(derived from the raw results file with SHA-256 `6247e94af2550cac12b2a23ce61275ef93d6a94db567a583b201904f21ca4d3f`).

The model is the real thing: 64 layers, hidden size 5120, 64 query / 8 KV heads, vocabulary 151,936, 4-bit weights
left untouched. Four real prompts (English technical text, German everyday text, Python code, a code refactor).

## 1. Stock MLX drifts with the batch size, ZeroULP does not

For every prompt the model scores 9 consecutive positions twice: one token at a time (`M = 1`) and as one block of
`M = 5` (blocks 5 + 4) or `M = 9`. Same weights, same inputs. The end logits (151,936 per position) are compared bit
for bit.

| Prompt | Stock MLX `M=5` | Stock MLX `M=9` | ZeroULP `M=5` | ZeroULP `M=9` | ZeroULP KV-cache diffs |
| --- | ---: | ---: | ---: | ---: | ---: |
| p1_en_technik | 1,193,184 / 1,367,424 | 1,215,798 / 1,367,424 | 0 | 0 | 0 |
| p2_de_alltag | 1,218,883 / 1,367,424 | 1,172,655 / 1,367,424 | 0 | 0 | 0 |
| p3_python_code | 1,250,004 / 1,367,424 | 1,240,183 / 1,367,424 | 0 | 0 | 0 |
| p4_code_refactor | 1,231,427 / 1,367,424 | 1,259,917 / 1,367,424 | 0 | 0 | 0 |
| **Total** | **9,782,051 / 10,939,392 (89.4 %)** | | **0 / 10,939,392 (0 ULP)** | | **0** |

Where stock MLX drifts (one-layer operator check on real layer-0 weights, differing values at `M = 9`): `lm_head` 279,
`scaled_dot_product_attention` 5,204, `quantized_matmul_gate_proj` 27, `quantized_matmul_down_proj` 13,
`quantized_matmul_q_proj` 7. `embedding`, `rms_norm`, `rope` and `swiglu` do not drift. ZeroULP: 0 everywhere.

Stock MLX changes no top-1 token in this sample (36 positions) and its largest logit distance is 2.44. The drift is
real but quiet; the point is that it is not reproducible. ZeroULP's fp32 activations are close to Apple's bf16 path:
the same top-1 token at 36 of 36 positions, largest logit distance 1.36. They are bit-identical to themselves, not to
Apple's output.

## 2. SameText: the same text with and without the turbo

Speculative decoding with a mixed drafter (50 % right, 50 % wrong on purpose, so there are real rejections) and, on the
code prompt, a real Prompt-Lookup drafter. 4 prompts x temperatures `T in {0.0, 0.7, 1.0}`, 48 generated tokens each,
`gamma` 4 to 8.

* **12 / 12** runs: token SHA-256 and text SHA-256 of the speculative run equal the one-token-at-a-time run.
* **0 / 576** differing logit rows, **267** real rollbacks along the way.
* **4 / 4** negative controls caught (batch-dependent noise, no rollback, wrong seed, stock MLX without determinism).

Honest note: the code-refactor prompt gives the same text at all three temperatures (the model is so sure when copying
code that the noise never overtakes the top token), so it counts as one text. Prompts 1 to 3 give a different text per
temperature.

## 3. Speed, measured honestly

Code-refactor prompt, `T = 0.7`, 64 generated tokens, median of 3 runs per setting, interleaved, wall clock for
generation only (after the prompt is read).

| Setting | tokens/s (3 runs) | Median | vs. stock MLX |
| --- | --- | ---: | ---: |
| Apple stock MLX, `M = 1` | 38.04 / 38.07 / 37.98 | **38.04** | 1.00x |
| ZeroULP, `M = 1` | 20.83 / 20.89 / 20.93 | **20.89** | 0.55x (**45 % slower**) |
| ZeroULP + SameText + Prompt-Lookup (`gamma = 8`) | 52.70 / 52.48 / 52.18 | **52.48** | **1.38x faster** (2.51x ZeroULP alone) |

All three settings produce the same text hash in 3 of 3 runs.

What this does and does not say:

* Determinism costs speed: ZeroULP alone is 45 % slower than stock MLX (fp32 activations, own kernels, attention in
  strict order). We report that number first.
* The turbo wins that speed back, and more, **on a repetition-heavy task** (rewriting code the prompt already contains:
  70 % of drafted tokens accepted, 5.33 tokens per verification round).
* On free text there is little for Prompt-Lookup to find. With the 50 % test drafter the turbo was slower than ZeroULP
  alone there (for example 15.2 instead of 22.9 tokens/s), because a 9-row verification round takes about 2.5x as long as
  one step. We did not measure a speed-up on free text and do not claim one.
* One prompt, one machine, short context (a few hundred tokens). Long contexts are not part of this measurement.

## Limits

Bit equality is measured for this procedure on this GPU and MLX version. It is not a proof about the Metal compiler or
other chips. The Lean proofs cover the reduction order in a model, not this run.

The model-level harness behind this table is not part of this repository yet; the table is a measurement report, not
a one-command reproduction. What you can re-run on your own Mac are the building blocks it rests on:
`python -B -m zeroulp.sametext --selftest` (speculative == one-token-at-a-time SHA-256 with real rollbacks) and
`python -B -m zeroulp.replay_proof --selftest` (pure C99 CPU == Metal GPU, 0 bit differences). A full 32B run needs
the model weights and about 20 GiB of free memory.
