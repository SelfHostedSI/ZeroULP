# AIR-Cert stage B (GPU back end), MLX 0.32.5, and live servers

Measured on 2026-12-01 on an Apple M5 Ultra (`applegpu_g17d`), C compiler Apple clang 21.0.0
(`-std=c99 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pedantic`). Raw numbers:
[`air_cert_stage_b_live_servers.json`](air_cert_stage_b_live_servers.json) (derived from the raw results file with
SHA-256 `40dd6f355cf49fd20c96ae3fcb312b00b6b91237c7741b9c3d47f725a46ab45e`).

## 1. Stage B: what Apple's closed GPU back end does with our kernels

Stage A (see the README) certifies the Metal 4.0 AIR / LLVM-IR. Stage B goes one step further down: it compiles tiny
Metal kernels with `mx.fast.metal_kernel`, runs them on the real GPU and compares the result bit for bit with a C99
reference. Synthetic witnesses only (fixed seeds, no real data), chosen so that the wrong behaviour **must** show up
as a different bit pattern:

* **65,536** fp32 triples `(a, b, c)` with `c` close to `-a*b`, where a fused multiply-add and a separate multiply and
  add give different bits on all 65,536.
* **4,096** vectors of 32 values with two large terms (`+B`, `-B`) at fixed positions, where the linear chain, the pair
  tree and the reversed chain give pairwise different bits on all 4,096.

| Kernel form (Metal, run on the GPU) | MLX 0.32.4 | MLX 0.32.5 |
| --- | ---: | ---: |
| ZeroULP protected kernel (`#pragma clang fp contract(off)`, separate statements): FMA contractions | **0 / 65,536** | **0 / 65,536** |
| ... bit differences vs. the C99 reference | 0 | 0 |
| Unprotected `a*b + c` (Metal default): FMA contractions | 65,536 / 65,536 | 65,536 / 65,536 |
| `#pragma clang fp contract(fast)`: FMA contractions | 65,536 / 65,536 | 65,536 / 65,536 |
| Explicit `fma()`: bit differences vs. C99 `fmaf` | 0 | 0 |
| Linear chain of 32: bit differences vs. the C99 chain | **0 / 4,096** | **0 / 4,096** |
| Pair tree (scalar, depth 5): vs. the C99 tree | **0 / 4,096** | **0 / 4,096** |
| Pair tree as a real SIMD butterfly (`simd_shuffle_xor`, 32 lanes): vs. the C99 tree | **0 / 4,096** | **0 / 4,096** |
| Negative control, reversed chain: bit differences vs. the linear chain | 4,096 / 4,096 | 4,096 / 4,096 |
| `#pragma clang fp reassociate(on)` on the chain: bit differences | 0 | 0 |

Every kernel ran twice with 0 repeat differences. In total that is **0 / 65,536** unwanted FMA contractions and
**0 / 4,096** reduction reorderings for each of the three reduction shapes, with the negative controls proving the
witnesses are sharp.

Reading: on this GPU the back end fuses a multiply and an add into an FMA only **inside one expression** (exactly what
ZeroULP avoids with separate statements) and does not reorder a chain or a tree, even when the source explicitly allows
reassociation.

**Limit:** this holds for the tested kernel forms, driver and MLX builds on one chip. It is measured, not proven, and
not a statement about other GPUs or compilers.

## 2. MLX 0.32.5 is 0-ULP compatible with MLX 0.32.4

`python -B -m zeroulp.replay_proof --selftest` in both environments:

| | MLX 0.32.4 | MLX 0.32.5 |
| --- | ---: | ---: |
| `exp` / `rsqrt` / `bf16` bit differences (1,048,576 values each) | 0 / 0 / 0 | 0 / 0 / 0 |
| Full layer, `L = 128`, `M = 5`: `y` / `a` / `yb` | 0 / 0 / 0 | 0 / 0 / 0 |
| GPU SHA-256 pinned from 0.32.4 | matched | **matched** |
| Negative controls caught | 2 / 2 | 2 / 2 |

The update did not change a single bit of the pinned output.

## 3. Live: `zeroulp.verify` against two real local servers

Servers: oMLX 0.8.4 and TensorFold 1.3.7, one after the other (never in parallel), `zeroulp.verify` unchanged with
5 repeats, seeds 0/1/42, 4 parallel distractor requests x 3 rounds, 32 tokens, temperature 0, 3 prompts.
tokens/s = 3 single requests of 128 tokens, not streamed, wall time including prompt processing (median).

| Server | Model | Loaded | repeat | seed | concurrency | Result | tokens/s |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| oMLX 0.8.4 | Qwen3.8-27B | yes | 3/3 | 3/3 | 3/3 | **PASS 9/9** | **71.5** |
| TensorFold 1.3.7 | Qwen3.8-27B | yes | 3/3 | 3/3 | 3/3 | **PASS 9/9** | **43.5** |
| oMLX 0.8.4 | Inkling 2 Mini | yes | 3/3 | 3/3 | **2/3** | **FAIL 8/9** | 120.5 |
| TensorFold 1.3.7 | Inkling 2 Mini | **no** | - | - | - | not measurable | - |

* **A real catch.** On oMLX 0.8.4 with Inkling 2 Mini, prompt 0 produced 2 different hashes in 4 probes when other
  requests ran at the same time (batch dependence under concurrent load). Repeat and seed checks were clean. This is
  exactly the failure `zeroulp.verify` exists to find. We have not isolated the cause (batch kernels or the drafter
  path); it is a finding, not a verdict on the server.
* Inkling 2 Mini is a reasoning model, so that run hashed the thinking text together with the answer (the visible answer
  was empty at 32 tokens). That is what the new `--hash-reasoning` flag does out of the box.
* TensorFold 1.3.7 could not load the Inkling checkpoint (quantisation format), so the pre-registered comparison on
  that model was not possible. We kept the shared fallback model separate and did not re-label the result.
* Across the two servers on Qwen3.8-27B, 2 of 3 prompts were bit-identical; prompt 1 differed in the last character
  (`"23, "` against `"23,"`).
* Speed ratio on this model: oMLX 0.8.4 is about 1.65x TensorFold 1.3.7 in this test (71.5 vs 43.5 tokens/s). The two
  servers were started with different settings (see the raw file); this is a measurement of these two configurations,
  not a ranking of the projects.
* Peak memory per server (footprint): TensorFold / Qwen3.8-27B 28 GiB, oMLX / Qwen3.8-27B 21 GiB, oMLX / Inkling 20 GiB.

A PASS means identical bytes in the tested requests, nothing more.
