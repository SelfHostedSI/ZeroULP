# ZeroULP

**Receipts, not vibes: an open verification, determinism and formal-proof toolkit for local LLM inference on Apple silicon.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean-4.36.0-informational.svg)](lean/DetLLM_v3.lean)
[![Theorems](https://img.shields.io/badge/machine--checked%20theorems-176-brightgreen.svg)](lean/verify_proofs.py)
[![sorry](https://img.shields.io/badge/sorry%20%2F%20custom%20axioms-0%20%2F%200-brightgreen.svg)](lean/verify_proofs.py)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon%20%C2%B7%20Metal%204%20NAX-lightgrey.svg)](nax_atlas/README.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

> **0 ULP across all 64 layers of Qwen3-32B-4bit.** On a real 32B model (151,936-token vocabulary, 18.14 GiB), Apple's
> stock MLX changes **9,782,051 of 10,939,392 (89.4 %)** end logits when the same tokens are scored as one block instead
> of one at a time. ZeroULP changes **0**. With SameText and Prompt-Lookup it writes the same text as the plain run
> (12/12 SHA-256, despite 267 real rollbacks) and, **on a repetition-heavy code-refactor prompt, runs at 52.48 tokens/s:
> 1.38x faster than stock MLX** (38.04 tokens/s). ZeroULP alone is 45 % slower than stock; the speed comes from the
> turbo.
>
> *Provenance:* Summarized in [`benchmarks/full_model_qwen3_32b.json`](benchmarks/full_model_qwen3_32b.json)
> (external raw source SHA-256 `6247e94af2550cac12b2a23ce61275ef93d6a94db567a583b201904f21ca4d3f`; full 64-layer
> driver script is not bundled). Details and limits: [Full model](#full-model-0-ulp-across-all-64-layers-of-qwen3-32b).

Same prompt, same weights, same seed - and your local model answers differently depending on how many other
requests share the batch. ZeroULP gives you seven things to deal with that:

1. **`zeroulp.verify`** - a one-file, standard-library verifier. Point it at any OpenAI-compatible local endpoint
   (`mlx_lm.server`, `llama-server`, oMLX (a local MLX inference server), TensorFold, ...) and it checks repeat,
   seed, concurrency (batch) and cross-endpoint bit-equality, then writes a JSON + Markdown report and, optionally,
   an RFC 3161 receipt (only the report's SHA-256 digest is sent in the time-stamp request body; the request still
   exposes ordinary network metadata such as your IP address to the time-stamp authority). For reasoning models,
   `--hash-reasoning` hashes the `reasoning_content` field separately next to `content`.
2. **`lean/DetLLM_v3.lean`** - 74 machine-checked theorems (Lean 4.36.0, core library only) about the reduction
   order of the deterministic layer, stated over Lean's `Float32` (see
   [How the Lean model treats `Float32`](#how-the-lean-model-treats-float32)).
3. **`zeroulp/nax_kernels.py`** - a standalone port of the deterministic Metal 4 NAX kernels (dense projection,
   split-K attention, hardware self-test), plus the **M5 NAX Atlas** (`nax_atlas/`): the observed
   `matmul2d` fragment layout, with a probe you can run on your own Mac.
4. **`zeroulp/rope_ring.py`** - a Metal RoPE that is 0-ULP batch-vs-sequential (batch invariance, not exactness
   against `float64`) and a 4096-slot ring buffer for sliding-window attention (`W = 2048`) whose
   speculative-decoding rollback is O(1): 0 KV-cache writes, a single integer pointer update.
5. **`zeroulp/air_cert.py`** (AIR-Cert, stage A) - the Lean model proves the reduction order in the IEEE `Float32`
   model; this module additionally certifies the **real compiled Apple Metal 4.0 AIR / LLVM-IR** of the kernels:
   **26/26 shipped Metal kernels across all 4 GPU modules**, **0 fast-math flags**, `0` `llvm.fmuladd.*`, `63` explicit
   `air.fma.f32`, a **3x bit-identical** AIR hash and `15/15` injected compiler faults rejected with an exact LLVM-IR
   line number, plus a **40-cell FMA contraction probe** read straight from the LLVM-IR. Its limit is stated up front:
   Apple's closed GPU back end (`MTLCompilerService`, AIR -> machine code) is **not** certified. Details in
   [AIR-Cert](#air-cert-certifying-the-compiled-metal-40-air-stage-a).
6. **`zeroulp/sametext.py`** + **`lean/SameText.lean`** (`SameText`) - drafter-invariant speculative sampling at
   `T > 0` past `2048` and `4096` tokens: with the turbo on, the sampled token stream has the same SHA-256 as plain
   one-token-at-a-time sampling, for any draft, and the order argument is machine-checked by `20` more Lean theorems
   (`74 + 20 = 94` in total). Details in [SameText](#sametext-drafter-invariant-speculative-sampling-at-t--0).
7. **`zeroulp/replay_proof.py`** + **`c_ref/`** (`ReplayProof`) - a pure C99 CPU replays a full attention layer of the
   Apple M5 Ultra Metal GPU **Bit for Bit (0 ULP)**: one shared fp32 core with its own `exp`, `rsqrt`, `bf16` rounding
   and summation tree, compiled by any C compiler and verbatim as the Metal kernel header. Measured on Apple ARM64 vs
   the M5 Ultra GPU; x86 Linux is not measured yet, and `--cpu-only` lets anyone check it against our GPU SHA-256.
   Details in [ReplayProof](#replayproof-pure-c99-cpu--metal-gpu-0-ulp).
8. **`zeroulp/kv_replay.py`** + **`c_ref/kv_replay_cpu.c`** (`KV-ReplayProof`) - certifies KV-cache maintenance
   (append, trim, rollback, checkpoint) with an integer-only Metal page hash that is bit-identical to C99 and a NEON
   logit ULP diff; it catches faults that a greedy-token check misses. Details in
   [KV-ReplayProof](#kv-replayproof-certifying-kv-cache-maintenance-d0d3).
9. **`lean/KVReplayMask.lean`** - **82** more Lean 4.36.0 theorems, every one of them with **0 axioms** (`#print axioms`
   reports `does not depend on any axioms`, not even `propext`, `Classical.choice` or `Quot.sound`): the integer KV page
   hash of KV-ReplayProof (XOR monoid, every threadgroup size and reduction tree equals the C loop, pinned C vectors,
   ULP distance) and an integer logit mask (bit-exact keep, canonical `-inf`, fused two-layer AND, fail-closed empty
   allow set, batch invariance). **176** theorems in total. Details in
   [Zero-axiom proofs](#zero-axiom-proofs-kv-page-hash-and-integer-logit-mask).

## Quickstart

Install the stdlib CLI (`zeroulp-verify`) or run directly from a clone (Python 3.10+, zero dependencies):

```bash
pip install -e .          # installs zeroulp-verify (add ".[gpu]" on Apple silicon for MLX/Metal modules)
python -B -m zeroulp.verify -e local=http://127.0.0.1:8080 --model YOUR_MODEL --runs 5
```

### ReplayProof on CPU

From the repository root, use Python 3.10 or later in a virtual environment with NumPy and a C99 compiler
(Clang or GCC). Keep the `c_ref/` directory in the checkout. This test needs no model server, MLX or GPU.

```bash
python3 -m pip install -e ".[cpu]"
python3 -B -m zeroulp.replay_proof --cpu-only
```

If NumPy is already available in the checkout environment, run just the second command.
Inspect the exit status directly. Code 0 means all five comparisons and the input checks passed,
1 means a mismatch, and 2 means the check was skipped or the command line was invalid.
The reference values are recorded GPU outputs. No GPU is tested by this command.

```text
 "matches": 5,
 "cells_total": 5,
 "ok": true
}
PASS: C99 on arm64 Darwin matches the Apple GPU SHA-256 in 5/5 cells
```

The second CPU check, `python3 -B -m zeroulp.kv_replay --cpu-only`, has the same requirements and exit codes.

To inspect all stdlib verifier options (`zeroulp-verify --help` / `python3 -B -m zeroulp.verify --help`):

```text
usage: python -m zeroulp.verify [-h] -e NAME=URL --model MODEL
                                [--prompt PROMPT] [--runs RUNS]
                                [--seeds SEEDS] [--concurrency CONCURRENCY]
                                [--rounds ROUNDS] [--max-tokens MAX_TOKENS]
                                [--temperature TEMPERATURE]
                                [--timeout TIMEOUT] [--hash-reasoning]
                                [--api-key-env API_KEY_ENV] [--out OUT]
                                [--timestamp [TSA_URL]]
```

Needs Python 3.10+ and nothing else. Add a second `-e name=url` for cross-endpoint checks and `--timestamp` for the
receipt. Serving a reasoning model that returns `reasoning_content` (or `reasoning`) next to `content`? Add
`--hash-reasoning`: the thinking text is hashed too, in its own digest, so drift that only shows up there is caught
(without the flag the hash covers `content` only, exactly as in earlier versions, and the report format is unchanged). Exit code `0` = every executed check passed. A PASS means identical bytes *in the requests you tested*, not
"deterministic in general" (see [limits](#what-is-proven-vs-what-is-not-proven)).

Everything else (needs an Apple-silicon Mac with MLX and a Metal 4 SDK for the GPU parts, and `lean` for the proofs):

```bash
python -B -W error scripts/release_gate.py     # hygiene, proofs, tests, NAX probe - all green or it fails
python -B lean/verify_proofs.py                # proofs only (Lean 4.36.0 via elan or PATH)
python -B nax_atlas/probe_nax_layout.py        # live fragment-layout probe
python -B -m zeroulp.nax_kernels                # NAX hardware self-test (prints JSON, exit 0 = ok)
python -B -m zeroulp.rope_ring --selftest       # RoPE + rollback ring self-test (about a second, exit 0 = ok)
python -B -m zeroulp.rope_ring --apple-repro    # reproduce the mlx_lm sliding-window rollback limit (needs mlx_lm)
python3 -B -m zeroulp.air_cert --selftest       # AIR-Cert: compile all 26 kernels with xcrun metal, certify the AIR, 15 negative controls, FMA matrix (about 1 s, exit 0 = ok)
python3 -B -m zeroulp.air_cert --fma-matrix     # AIR-Cert: only the 40-cell FMA contraction probe (what does Metal do with a*b+c?)
python3 -B -m zeroulp.sametext --selftest       # SameText: Philox GPU == CPU, speculative == autoregressive SHA-256 at T = 0.8 across 4096 (about a second, exit 0 = ok)
python3 -B -m zeroulp.replay_proof --selftest   # ReplayProof: C99 CPU == Metal GPU, 0 bit diffs on ops and a full layer (about a second, exit 0 = ok)
python3 -B -m zeroulp.replay_proof --cpu-only   # ReplayProof without a GPU (NumPy and a C99 compiler): C99 results vs the pinned Apple GPU SHA-256
python3 -B -m zeroulp.kv_replay --selftest      # KV-ReplayProof: integer Metal KV page hash == C99, 0 floating-point instructions, 13 negative controls (exit 0 = ok)
python3 -B -m zeroulp.kv_replay --cpu-only      # KV-ReplayProof without a GPU (NumPy and a C99 compiler): C99 digests vs the pinned Apple GPU digests, NEON == scalar
```

`zeroulp.air_cert` needs only the Metal compiler (`xcrun -sdk macosx metal`), no GPU and no MLX. On a machine without
it the command exits with code `2` and a clear message instead of failing silently; for CI on Linux run
`python -B -W error scripts/release_gate.py --skip-air`.

## Full model: 0 ULP across all 64 layers of Qwen3-32B

The tables further down measure a single layer. This section is the whole model: **Qwen3-32B-4bit**, all
**64 layers**, vocabulary **151,936**, 4-bit weights untouched, **18.14 GiB** peak MLX memory, 4 real prompts (English,
German, Python, a code refactor), one Apple M5 Ultra (MLX 0.32.4), one run of 99.3 s. Extracted metrics ship in
[`benchmarks/full_model_qwen3_32b.json`](benchmarks/full_model_qwen3_32b.json) and
[`benchmarks/full_model_qwen3_32b.md`](benchmarks/full_model_qwen3_32b.md) (derived from external raw results file
SHA-256 `6247e94af2550cac12b2a23ce61275ef93d6a94db567a583b201904f21ca4d3f`).

*Reported external benchmark: the 64-layer model harness and upstream raw log are external artifacts not shipped in this repository.*

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| Apple stock MLX drifts with the batch size | **9,782,051 / 10,939,392 (89.4 %)** end logits differ in at least one bit between scoring 9 positions one at a time (`M = 1`) and as a block of `M = 5` / `M = 9` | 4 prompts x `M` in {5, 9} x 9 positions x 151,936 logits |
| ZeroULP does not | **0 / 10,939,392** bit differences (**0 ULP**) over all 64 layers, **0** KV-cache differences | same setup; the drift in stock MLX comes from `lm_head`, `quantized_matmul` (q, gate, down projections) and `scaled_dot_product_attention` |
| Same text with and without the turbo | **12/12** identical token and text SHA-256 (`T` in {0.0, 0.7, 1.0}), **0 / 576** differing logit rows, **267** real rollbacks | speculative decoding with a mixed drafter and Prompt-Lookup, 48 tokens per run |
| Negative controls | **4/4** injected faults detected (batch-dependent noise, no rollback, wrong seed, stock MLX) | same run |
| Speed, honest | Apple stock **38.04** tokens/s; ZeroULP alone **20.89** tokens/s (**45 % slower**); **ZeroULP + SameText + Prompt-Lookup 52.48 tokens/s = 1.38x stock, 2.51x ZeroULP alone** | code-refactor prompt, `T = 0.7`, 64 tokens, median of 3 runs, text SHA-256 identical in 3/3 runs per setting |

Read the speed row carefully. Determinism costs speed: ZeroULP on its own is **45 % slower** than stock MLX (fp32
activations, its own kernels, attention in strict order). The **1.38x** comes from the turbo and is measured on a
**repetition-heavy task** (rewriting code that is already in the prompt: 70 % of drafted tokens accepted, 5.33 tokens
per verification round). On free text Prompt-Lookup finds little, and the 50 % test drafter was slower than ZeroULP
alone there; we did not measure a speed-up on free text and do not claim one. One prompt, one machine, short context.
ZeroULP's fp32 path is close to Apple's bf16 path (same top-1 token at 36 of 36 positions, largest logit distance 1.36)
but not bit-equal to it: it is bit-identical to itself.

## Live servers and the GPU back end (stage B)

**`zeroulp.verify` against two real servers** (oMLX 0.8.4 and TensorFold 1.3.7, one after the other, 5 repeats, 3 seeds,
4 parallel requests x 3 rounds). Details: [`benchmarks/air_cert_stage_b_live_servers.md`](benchmarks/air_cert_stage_b_live_servers.md).

| Server | Model | Result | tokens/s |
| :--- | :--- | :--- | ---: |
| oMLX 0.8.4 | Qwen3.8-27B | **PASS 9/9** | **71.5** |
| TensorFold 1.3.7 | Qwen3.8-27B | **PASS 9/9** | **43.5** |
| oMLX 0.8.4 | Inkling 2 Mini | **FAIL 8/9**: concurrency **2/3** | 120.5 |
| TensorFold 1.3.7 | Inkling 2 Mini | could not load the checkpoint (quantisation format) | - |

The verifier caught real drift: on oMLX 0.8.4 with Inkling 2 Mini, one prompt produced two different hashes while other
requests ran next to it (repeat and seed checks were clean). Cause not isolated yet. That run hashed the thinking text
together with the answer, which is what `--hash-reasoning` now does. Across the two servers on Qwen3.8-27B, 2 of 3
prompts were bit-identical. A PASS means identical bytes in the tested requests, nothing more.

**AIR-Cert stage B: the closed GPU back end, measured.** Stage A reads the compiler's IR; stage B compiles tiny Metal
kernels, runs them on the real GPU and compares them bit for bit with C99 on witnesses chosen so that the wrong
behaviour must show up. On the M5 Ultra, identical on MLX 0.32.4 and 0.32.5:

* **0 / 65,536** FMA contractions in the protected kernel form (separate statements, `contract(off)`) against
  **65,536 / 65,536** for the unprotected `a*b + c`: the back end fuses only inside one expression.
* **0 / 4,096** reduction reorderings for the linear chain, the pair tree and the 32-lane SIMD butterfly, against
  **4,096 / 4,096** for the reversed-chain negative control. Allowing reassociation by pragma changes nothing.
* **MLX 0.32.5** passes the ReplayProof self-test with 0 / 0 / 0 bit differences and hits the SHA-256 pinned from MLX
  0.32.4: the update stays 0-ULP compatible.

This is measured on the tested kernel forms, driver and MLX builds, not proven, and not a claim about other GPUs.

## Verified benchmark table

One full transformer + MoE layer (full NoPE attention plus a 256-expert 4-bit MoE) using all 24 real weight tensors of
layer 1 of an 816B-class MoE checkpoint, on **two Apple M5 Ultra Macs connected by Thunderbolt 5 RDMA (JACCL)**, in a
1-cable and a 2-cable topology. Activations and the prefix KV cache are deterministically generated random values,
not real text. Timings: DRAM-cold (512 MiB flush), n = 30, median. All numbers below are copied from the raw
measurement files of an external run; nothing was re-tuned after seeing the data.

*Provenance flag: unlike `benchmarks/full_model_qwen3_32b.json` and `benchmarks/air_cert_stage_b_live_servers.json`, no raw JSON file for this two-Mac MoE layer-1 table ships in `benchmarks/`; treat these rows as author-reported external measurements.*

What the two big counts are (all fp32 output words, each 32-bit pattern compared bit for bit):

* **8,912,896** = 2 topologies x 2 Macs x 272 output vectors x 8,192 fp32 values. The 272 vectors per Mac are
  34 token rows (M = 1 + 2 + 5 + 9 + 17) x 2 prefix lengths `L` x 2 seeds = 136, compared twice (the `TP=2` batch
  output and the `TP=1` batch output, each against the sequential `M = 1` rollout). Router IDs are counted separately
  (13,056 comparisons, 0 differences).
* **13,369,344** = 12 x 1,114,112: three comparisons (`TP=2` vs `TP=1` on the same Mac, `TP=2` vs `TP=1` on the other
  Mac, `TP=2` vs `TP=2` across the two Macs) x 2 Macs x 2 topologies, each over the 136 vectors (34 token rows x 2 `L`
  x 2 seeds) of 8,192 values.

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| Batch-size invariance | **0 / 8,912,896** fp32 bit differences, **0** router-ID differences | `M` in {1, 2, 5, 9, 17} vs a sequential `M = 1` KV rollout |
| Two Macs equal one Mac (`TP=2 == TP=1`) | **0 / 13,369,344** fp32 bit differences, 0 router-ID differences | 1-cable **and** 2-cable TB5 RDMA; live check **30/30** repeats identical in **12/12** cells |
| Negative controls | **6/6** counted injected faults detected in **both** topologies (**5/6** in the very first run, see below); the fault-free control shows exactly 0 differences | 1-bit flips in weights/scales on one Mac only, reversed split-K order, wrong NAX `K` step (32 instead of 16) |
| Speed vs the previous non-NAX deterministic kernel (DetLayer v2) | **1.20x** faster at `L=8192, M=17` (**3.93 ms -> 3.28 ms**); **1.29x** faster at `L=4096, M=17` (**4.25 ms -> 3.28 ms**) | 2-cable, `TP=2` |
| Speed vs Apple stock MLX layer | **1.08x** faster at `M=1` (**1.61 ms -> 1.48 ms**); **7.9 %** slower at `M=17` (**3.05 ms -> 3.28 ms**) | 2-cable, `TP=2`, `L=8192` |
| Dual-Mac scaling | **1.47x** (`TP=1 -> TP=2`: 4.82 ms -> 3.28 ms) | 2-cable, `L=8192, M=17` |
| Accuracy vs a `float64` reference | **0.584x** the relative L2 error of Apple stock (5.851e-03 vs 1.003e-02, i.e. about 42 % lower) | `L=1024, M=5`, one seed |
| Drift across `M` | Apple stock changes **217,093 / 270,336** values when only the batch size changes; ZeroULP changes **0** | same setup, `M` in {2, 5, 9, 17} |

Honest reading of the same table:

* ZeroULP is **not** the fastest option everywhere. Against Apple stock it wins at `M=1` and loses about 8 % at
  `M=17`; against DetLayer v2 it is *slower* at `M=1` (0.85x to 0.95x across the six `M=1` cells) and faster at `M=17`.
* The DetLayer v3 result is its own deterministic reference. It uses the accumulation order of the hardware NAX
  instruction, so it is **not** bit-identical to the scalar v2 kernel or to Apple stock.
* Only layer 1 was measured. A linear extrapolation to 62 layers gives at most about 83.5 tokens/s at `M=17`
  (Apple stock: 90.0). That is an estimate, not a measurement.
* Negative controls, with the unflattering part: the **first run caught 5 of 6**. Its 6th control (flipping the lowest
  bit of a weight of an active 4-bit expert) was **not** detected - 0 differences - because the flip is absorbed by
  the `fp32 -> bf16` rounding of the input of the next stage (bf16 LSB-0 absorption). That is a property of that fault,
  not a kernel error: a fault that vanishes under `bf16` rounding is invisible downstream, so this harness cannot see
  it. For the **6/6** that we count, the 6th control was replaced by a larger fault that survives rounding (flipping
  bit 6 of the `bf16` scale of an active 4-bit expert), and it was detected in both topologies. The original
  lowest-bit case is kept as a separate, labelled diagnostic that still shows 0 differences and is **not** part of
  the 6/6. So: 5/6 on the first attempt, 6/6 counted controls after replacing the one that rounding hides, and one
  documented blind spot.

## What is proven vs what is NOT proven

| Layer | Statement | Evidence | Status |
| :--- | :--- | :--- | :--- |
| Formal model | The reduction schedule (per-thread chains of 32, depth-6/7 trees, `AllSum`, vector-level layer, two NAX half chains) gives the same `Float32` result for `TP=2` and `TP=1` | **74** Lean theorems, `#print axioms` for every one; **0** errors, **0** warnings, **0** `sorryAx`, **0** custom axioms, **0** `Lean.ofReduceBool` | **Proven (in the Lean model, see below)** |
| Proof hygiene | The checker rejects broken proofs | **16/16** adversarial mutants rejected in the full verification suite (**9/9** of them rejected with a formal counterexample proof); the fast **8/8** mutant set in `lean/verify_proofs.py` (plus **4/4** for `SameText.lean` and **11/11** for `KVReplayMask.lean`, **23/23** in total) is re-run in every release gate, including a local `Add Float32` re-definition that compiles with standard axioms only and is caught by a **heuristic token scan** (it rejects `instance`, `local`, `notation`, `macro`, ... but is not a semantic proof of the absence of every re-definition) | **Checked** |
| Speculative sampling (SameText) | Batch-invariant verify + exact rollback + a sampler that sees only `(seed, absolute position, vocab index)` give the token stream of plain `M = 1` sampling for **every** draft oracle, also with the 4096-slot ring | **20** Lean theorems (`spec_loop_eq_autoreg`, `spec_drafter_invariant`, `ring4096_spec_loop_eq_autoreg`, and the formal counterexample `ring2048_rollback_breaks`); **0** errors, **0** warnings, **0** `sorryAx`, **0** custom axioms; **4/4** mutants rejected; **94** theorems in total with `DetLLM_v3.lean` | **Proven (in the Lean model; the batch invariance of the verify pass is a hypothesis there, measured on the GPU)** |
| KV page hash and integer logit mask (`KVReplayMask`) | XOR over any threadgroup size and any reduction tree equals the C loop; the model equals the compiled C99 library on pinned vectors; the mask keeps allowed logit bits exactly, writes the canonical `-inf`, fuses two layers exactly and fails closed on an empty allow set | **82** Lean theorems, **82/82** with **0 axioms** (empty `#print axioms`); **0** errors, **0** warnings; **11/11** mutants rejected (**176** theorems in total) | **Proven in the integer / bit model**; the C vectors pin the model to the C code on those inputs only; Metal compiler and GPU are covered by measurement, not by this proof |
| Hardware behaviour | Bit identity of the kernels on real M5 Ultra hardware | the measurements in the tables above and below | **Measured, not proven** |
| Sampling noise and token stream | Philox GPU == CPU, and speculative == autoregressive token SHA-256 at `T > 0` across 2048 and 4096 | the table in the SameText section, re-run by `python3 -m zeroulp.sametext --selftest` | **Measured, not proven** (1-layer target model, synthetic vocabulary of 1024) |
| CPU replay (ReplayProof) | A pure C99 CPU reproduces the GPU layer Bit for Bit | **0 / 1,048,576** bit diffs on `det_exp`, `det_rsqrt` and `bf16` each; **9/9** layer shapes with **0** bit diffs; **6/6** negative controls; re-run by `python3 -m zeroulp.replay_proof --selftest` | **Measured, not proven** (Apple ARM64 CPU vs M5 Ultra GPU only; x86 Linux **NOT measured**) |
| Sliding-window ring | Batch vs sequential bit identity across 2048 and the 4096 wrap-around, O(1) rollback | the table in the ring-buffer section, re-run by `python -m zeroulp.rope_ring --selftest` | **Measured, not proven** |
| RoPE values | Closeness of the fp32 table to exact RoPE | relative L2 vs `float64` below 1e-2 out to position 1,048,000 | **Deterministic, not exact** |
| Compiler front end (stage A) | The Metal 4.0 AIR / LLVM-IR that `xcrun metal` emits for the shipped kernels carries no fast-math relaxation, keeps NAX `relaxed_precision = false` and `K` step 16, and has the reduction-tree shape of the Lean `treeSum` | **`zeroulp.air_cert`**: **26/26 shipped Metal kernels across all 4 GPU modules** (`nax_kernels`, `rope_ring`, `sametext`, `replay_proof` + `c_ref/replay_core.h`) PASS, **0 fast-math flags**, `0` `air.fast_*`, `0` `llvm.fmuladd.*`, `63` explicit `air.fma.f32`, **3x bit-identical** AIR hash, `15/15` injected compiler faults rejected with exact LLVM-IR line numbers; the **40-cell Metal 4.0 FMA contraction IR proof** shows that `a*b+c` becomes `llvm.fmuladd.f32` under the default safe math | **Checked on the compiled AIR (one compiler build), not proven** |
| Closed GPU back end, GPU silicon | Apple's closed GPU back end (`MTLCompilerService`, AIR -> machine code) keeps the order of the AIR; the GPU executes it | stage B witnesses: **0 / 65,536** FMA contractions in the protected kernel form, **0 / 4,096** reorderings for chain, tree and SIMD butterfly, plus the bit-identity measurements above | **Measured for the tested kernel forms, NOT certified** |
| NaN payloads | Bit equality when NaNs occur | the Lean model has a single NaN value; hardware may propagate payloads depending on operand order | **NOT covered** |
| Network stack | The order inside the JACCL AllSum | modelled as exactly one fp32 addition per coordinate; both rank orders are proven, the network stack itself is not | **NOT proven** |
| Uninterpreted parts | Leaf functions (FMA chains, dequantization, RMSNorm, router, projections: `midFn`, `postFn`) | the proof shows both ranks feed them the same input, not what they compute; the MoE thread leaf may be ANY function `List a -> Float32` of its 32 elements, where an element can carry activation, quantised weight and block scale and bias, so the real dequantisation leaf is an instance | **Assumption** |
| Expert-index split | The proof also covers a 128 + 128 expert split | this is a model variation, **not** the production path (production splits the FFN dimension) | **Model assumption** |
| One real model | Qwen3-32B-4bit, 64 layers, 4 real short prompts: 0 ULP across batch sizes, same text with the turbo | **0 / 10,939,392** end-logit bit differences, **12/12** identical text SHA-256 ([`benchmarks/`](benchmarks/full_model_qwen3_32b.md)) | **Measured, one model, one chip** |
| Other workloads | Long contexts (16K/32K), free-text speed-ups, other models, other chips | not measured | **NOT measured** |

Details and every theorem's scope are in the header of [`lean/DetLLM_v3.lean`](lean/DetLLM_v3.lean).

### How the Lean model treats `Float32`

Lean's `Float32` is a primitive type; the file does not axiomatise it. Three things are used: (1) concrete bit-level
witnesses such as `(16777216 + 1) + 1 != 16777216 + (1 + 1)` are evaluated by the kernel (`decide +kernel`, no
`native_decide`); (2) commutativity of `Float32` addition is **proven** against Lean core's `Float32.Model`
(`f32_add_comm`); (3) every other floating-point operation is a free parameter, and the leaf functions between the
reductions (`midFn`, `postFn`: RMSNorm, router, projections, dequantisation) are **uninterpreted**. The theorems
therefore say "both ranks feed the same inputs through the same reduction order", not "the leaves compute the right
thing". The 128 + 128 **expert-index split** is a model variant; production splits the FFN dimension.

## M5 NAX Atlas (preview)

Metal 4 exposes the NAX matrix units through `mpp::tensor_ops::matmul2d`. On the M5 Ultra (architecture string
`applegpu_g17d`, the public output of MLX's `mx.metal.device_info()["architecture"]`, not an Apple-internal header) the
16x16 fragment layout of the cooperative tensors was observed through the public `get_multidimensional_index` API:

```text
qid = lane >> 2
fm  = (qid & 4) | ((lane >> 1) & 3)       fn = ((qid & 2) | (lane & 1)) * 4
```

[`nax_atlas/`](nax_atlas/README.md) documents the layout and ships a probe that re-derives it on your machine. We
ship no Apple headers or binaries. Results from M3, M4 and other M5 variants are very welcome (see the wishlist).

## Sliding-window rollback: 0-ULP batch-vs-sequential RoPE + 4096-slot O(1) ring buffer

Speculative decoding verifies `M = gamma + 1 = 17` tokens at once and then throws the rejected drafts away. With
sliding-window attention (`W = 2048`) that means rewinding the KV cache. [`zeroulp/rope_ring.py`](zeroulp/rope_ring.py)
keeps K and V in a fixed ring of **4096 slots** plus one integer `pos`. A rollback changes `pos` and nothing else: 0
KV-cache writes, a single integer pointer update.

Why 4096 for `W = 2048`: 4096 is a power of two, so the slot index is the bit mask `pos & 4095` with no modulo
division in the Metal kernel, and it leaves at least `W + gamma` slots (2048 + 16 = 2064 needed, 4096 provided), so
speculative drafts never overwrite a slot that the active window still reads. A ring of exactly 2048 slots is wrong
(it is one of the negative controls, `ring_2048`).
Key tiles are visited in absolute position order, never in ring-slot order, so a verify batch produces the same bits as
one token at a time. RoPE comes from a frozen fp32 table (one fp32 multiplication for the phase, `cos`/`sin` rounded
once from `float64`) and is applied in a Metal kernel with FMA contraction switched off.

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| Batch vs sequential across position 2048 | **0** bit diffs (= **0 ULP** between the batched and the sequential run) for `M` in {1, 2, 5, 8, 17} | start at position 2040, 64 follow-up tokens |
| Ring wrap-around at 4096 | **0** bit diffs (= **0 ULP** batch-vs-sequential) for `M` in {1, 8, 17} | start at position 4090 |
| O(1) rollback | 16/16 oracle-draft runs bit-identical to the sequential run; in all 8 write-then-rollback runs the rollback changed exactly `pos`: **0 KV-cache writes**, one integer pointer update | starts 2040 and 4090, 0/3/7/15 drafts accepted |
| Negative controls | **8/8** injected faults caught: `k_min` off by one, a ring of only 2048 slots (`ring_2048`), stale ring read, pairing `(i, i+32)`, `cos_sin_swapped`, 1-bit table flip, query scale after the rotation, slot-order tiles | same runs |
| RoPE at long range | `offset = 1,048,000`: `M = 17` vs `M = 1` **0** bit diffs; relative L2 vs `float64` **6.84e-3** (Q) / **6.49e-3** (K), limit 1e-2 | 2048 positions of history in the ring |

What "0 ULP" means here: the distance between the batched and the sequential run of the same kernel (batch
invariance). It is not accuracy. Against a `float64` reference the RoPE values sit about 6.8e-3 away in relative L2
(last row above); those are two separate statements and the second one is "deterministic, not exact".

Setup: one M5 Ultra, 64 query / 8 KV heads (one rank's share), head_dim 64, synthetic activations (not real text),
MLX 0.32.4. The public module was checked against the original research kernels: 125 kernel comparisons, 0 differing
values. The self-test re-runs a shorter version of every row above, including all 8 negative controls.

**Counter-probe: `mlx_lm` 0.32.3 `RotatingKVCache`.** `python -B -m zeroulp.rope_ring --apple-repro` drives the real
`mlx_lm` functions (`RotatingKVCache`, `trim_prompt_cache` and the start check of `speculative_generate_step`) with
synthetic marker keys; no model is loaded. Observed with `mlx_lm 0.32.3.dev8+g0d4d3d04f` (development build):

* Starting speculative decoding with a 2100-token `RotatingKVCache(max_size=2048)` raises a `ValueError` ("requires a
  trimmable prompt cache"). That is the safe behaviour.
* Starting below 2048 and generating across it is the quiet case. `RotatingKVCache.is_trimmable()` turns false once
  `offset >= max_size`, `trim_prompt_cache` then returns 0, and the rewind helper inside `speculative_generate_step`
  does not check that return value. The code path in `mlx_lm/generate.py`:
  `_rewind_cache(num_draft, num_accept)` calls `trim_prompt_cache(model_cache, num_draft - num_accept)` and discards
  the result; `trim_prompt_cache` returns 0 when `can_trim_prompt_cache(cache)` is false, and
  `RotatingKVCache.is_trimmable()` is `self.offset < self.max_size`. In the probe, **4 of 12** verify steps (all after the cache passed 2048) rewound
  nothing instead of 9 to 16 tokens; up to **51** rejected draft tokens stayed visible inside the window, and the cache
  offset ran 51 positions ahead of the true sequence length.

This is a design limit of a rotating cache that is exactly as large as its window (it has no spare slots to rewind
into), not carelessness, and it is the reason the ring here is twice the window. Whether a given model hits it depends
on whether its cache uses `RotatingKVCache` (sliding-window layers or `--max-kv-size`). We would be glad to help with
an upstream fix.

## AIR-Cert: certifying the compiled Metal 4.0 AIR (stage A)

The Lean model proves a reduction order in the IEEE `Float32` model. Whether Apple's Metal compiler keeps that order is
a separate question: with fast-math or FMA contraction enabled it may reassociate or fuse floating-point operations.
[`zeroulp/air_cert.py`](zeroulp/air_cert.py) checks the compiled result instead of trusting the source. It reads the
Metal bodies of all four GPU modules (`nax_kernels.py`, `rope_ring.py`, `sametext.py` and `replay_proof.py` together
with the real `c_ref/replay_core.h`) with `ast` (no MLX import, no GPU), wraps each of the 26 kernels like
`mlx.core.fast.metal_kernel`, compiles it with
`xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math -ffp-contract=off -S -emit-llvm`, and parses the emitted AIR
(`air64-apple-darwin27.2.0`, compiler build `metalfe-32023.922.4`) per function. CPU only, standard library only.

```bash
python3 -B -m zeroulp.air_cert --selftest                 # 26 kernels x 3 compilations + 15 negative controls + FMA matrix, exit 0 = ok
python3 -B -m zeroulp.air_cert --certify --json cert.json # canonical certificate (SHA-256 of source and AIR, no local paths)
python3 -B -m zeroulp.air_cert --negative                 # only the 15 negative controls
python3 -B -m zeroulp.air_cert --fma-matrix               # only the 40-cell FMA contraction probe
python3 -B -m zeroulp.air_cert --extract OUT_DIR          # write the extracted .metal files
```

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| No fast-math in the AIR | **0 fast-math flags** (`fast reassoc contract arcp afn nsz nnan ninf`) on any floating-point instruction, **0** `air.fast_*` intrinsics, **0** `llvm.fmuladd.*` (implicit contraction), **0** fast-math function attributes; every module carries `air.compile.fast_math_disable` | **26/26** shipped Metal kernels PASS: `nax_kernels` 6, `rope_ring` 3, `sametext` 5, `replay_proof` 12 |
| Explicit FMA only | **63** `air.fma.f32` calls in total, every one from an explicit `fma(...)` in the source (the `fma` count of each SameText and ReplayProof kernel must lie inside the explicit `DET_FMA(` / `metal::fma(` sites of its source); the default mode (no `-ffp-contract=off`) compiles to the same `fma` count with `0` `llvm.fmuladd` and `0` `contract` flags in all **17** SameText and ReplayProof kernels; with `#pragma clang fp contract(off)` the **12** ReplayProof kernels have `0` `llvm.fmuladd` in both modes | per-kernel `fma_count` and `latent_contraction` rules |
| No native math, no division | no library `exp` / `log` / `sqrt` / `pow` / `sin` / ... call and no `fdiv` in the SameText and ReplayProof kernels (the gate kernel keeps its one precise `exp`); the frozen polynomials are what runs | `native_math_call` and `float_division` rules |
| Strict NAX | `relaxed_precision = false` in **all 3** places the AIR encodes it (descriptor constant, Itanium mangling `ELb0`, 7th argument of every `__tensorops_impl_matmul2d_op_*` call); descriptor `K = 16` and an effective `K` step of 16 (loop stride 16 x 4, **0** merge `fadd`s) | the 4 NAX kernels |
| Reduction shape | SIMD `simd_shuffle_xor` butterflies with masks 16, 8, 4, 2, 1 (32 lanes = `treeSum` depth 5) in `det_rope_apply` and `det_sdpa_ring`; fixed `fadd` trees `treeSum:3` / `treeSum:4` in the Lean leaf order (the checker compares each tree with `treeSum n`, and Lean proves `strideLoop n = treeSum n`); the fixed 5-leaf `st_log` chain of every SameText `st_gumbel` call | per-kernel expectation derived from the kernel source |
| Reproducible compile | **3x bit-identical** AIR hash in all **26** kernels (the source path is canonicalised, nothing else in the module depends on it) | 3 compilations per kernel in `--selftest` |
| Negative controls | **15/15** compiler faults rejected, each with a rule id and the exact LLVM-IR line: `-ffast-math`, `-ffp-contract=fast`, `#pragma clang fp reassociate(on)`, `fast::exp`, `relaxed_precision = true`, `K` step 32, a shortened shuffle tree (the 7 NAX / RoPE-ring controls); `fast::log` in the Gumbel kernel, a removed `#pragma METAL fp contract(off)` under `-ffp-contract=fast`, a native `metal::exp`, a division `1.0f / x`, an extra `fma` site, a latent `a*b+c` (only the default-mode comparison sees it), the same `a*b+c` compiled without `-ffp-contract=off`, and an unchanged ReplayProof kernel under `-ffp-contract=fast` (the 8 SameText / ReplayProof controls) | `--selftest`, `--negative` |

The 26 kernels are every Metal kernel the four GPU modules ship (6 + 3 + 5 + 12); the self-test certifies exactly the
text the modules compile, extracted without importing them. The negative controls are the point of the exercise: a
checker that never fails proves nothing, so each fault class is injected and must be reported with the rule and the
line of the offending instruction.

### The FMA contraction probe: what Metal 4.0 does with `a*b+c` (40 cells)

`python3 -B -m zeroulp.air_cert --fma-matrix` compiles five minimal kernels (`out = a*b + c` in one expression, the same
with `#pragma clang fp contract(off)` and with `#pragma METAL fp contract(off)`, the split form `p = a*b; out = p + c`,
and the split form with the pragma) at `-O0` and `-O2` under four contraction modes (default, `off`, `on`, `fast`) with
`-std=metal4.0 -fno-fast-math`, and classifies the instructions in the emitted LLVM-IR. 5 x 2 x 4 = **40 cells**, all
compiled, each verdict with the line numbers of the instructions:

| Source | Default (no contract flag) | `-ffp-contract=off` | `-ffp-contract=fast` |
| :--- | :--- | :--- | :--- |
| `a*b + c` in one expression | **`llvm.fmuladd.f32`** (silent fusion; `-O0` line 33, `-O2` line 15) | separate `fmul` + `fadd` | `fmul` + `fadd` both tagged **`contract`** |
| `p = a*b; p + c` (split statements) | separate `fmul` + `fadd` | separate `fmul` + `fadd` | `fmul` + `fadd` both tagged **`contract`** (even though the statements are split) |
| either form with `#pragma clang fp contract(off)` or `#pragma METAL fp contract(off)` | separate `fmul` + `fadd` | separate | separate (the pragma wins in all 24 pragma cells) |

(`-ffp-contract=on` behaves like the default.) So under Apple's default Metal 4.0 safe math, a plain `a*b + c` is silently
turned into a fused multiply-add: this is why the `-ffp-contract=off` flag and the pragma in the SameText and ReplayProof
sources are required, not decoration, and why the certifier rejects both forms of contraction (`llvm.fmuladd` calls and
the `contract` flag). If a future Apple compiler changes this table, `--fma-matrix` shows it in about a second.

**The boundary, stated plainly.** Stage A certifies the **front end**: the AIR that `metalfe` emits. Apple's closed GPU
back end (`MTLCompilerService`, AIR -> `applegpu` machine code) is **not** certified; there we only have the bit-identity
measurements above (measured, not proven). The certificate is also tied to one compiler build: other Xcode or Metal
toolchain versions may emit different AIR, so please run it and send the result (see the wishlist).

Honest limits of the numbers above: the 2 Metal compiler warnings (one in `det_dense_nax_bf16`, one in
`det_dense_nax_bf16_splitk_half`) are known and are not rule violations. The explicit-`fma` count is a text analysis of
the source (a loop counts once); where a helper function has several call sites it is a range, so `replay_merge_det` is
the weakest case: **11** `air.fma.f32` calls in the range **11..20**, while the other 11 ReplayProof kernels match
exactly. The `fma` pin applies to SameText and ReplayProof only; the NAX and RoPE-ring kernels carry the generic rules.
The ReplayProof layer kernels are compiled with the template values `M = 5` and `L = 256` (two split-K blocks); other
values were not compiled.

## SameText: drafter-invariant speculative sampling at `T > 0`

Speculative decoding is easy to make exact at `T = 0` (greedy). At `T > 0` the usual accept/reject sampler is only equal
in *distribution*: change the drafter, the batch layout or the number of rounds and the sampled text changes.
`SameText` makes it equal in *bits*. The sampled token at absolute position `p` is
`argmax_v(logit_v / T + G(seed, p, v))`, where the Gumbel noise `G` comes from Philox-4x32-10 keyed by
`(seed, p, v)` only, never by the batch, the row or the draft. A draft token is accepted iff it equals the token the target
would sample at that position with the shared noise; on the first mismatch the ring is rolled back by one integer
and the target's own token is emitted. The frozen fp32 `log` (bit-level range reduction plus a fixed degree-9 polynomial,
every operation separately rounded, `fp contract(off)`) makes the GPU and the NumPy reference produce the same bits, and
ties go to the smallest index, so the reduction order of the GPU threads cannot change the winner.
The coupling idea (draft and target share the Gumbel noise) comes from Daliri et al., arXiv:2408.07978; what this module
adds is the position-keyed noise, the frozen fp32 formula, the bit-level GPU == CPU measurement and the check across the
2048 window and the 4096-slot ring.

```bash
python3 -B -m zeroulp.sametext --selftest    # Philox GPU == CPU, Random123 vectors, Gumbel-max, speculative == autoregressive, 2 negative controls
```

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| Philox on the GPU equals the CPU | **1,000,000** Philox uint32 words, **0** bit diffs, Random123 known-answer vectors pass on both; Gumbel noise: 1,044,480 values, **0** bit diffs | random and structured counters and keys; `--selftest` re-runs 131,072 words |
| Sampler is batch-invariant | **0** token and **0** score-bit differences GPU vs CPU and batch `M` in {5, 17} vs `M = 1` | `T` in {0.5, 0.8, 1.2}, 1020 rows, 170 forced exact ties per temperature (the smallest index wins) |
| Same text with and without the turbo | **24/24** identical token-stream SHA-256 and **0** differing logit rows | start `L` in {2040, 4090} x `T` in {0.5, 0.8, 1.2} x draft quality in {0 %, 50 %, 90 %, 100 %}, 64 tokens, `gamma = 16`; both the 2048 and the 4096 boundary are crossed |
| Rollbacks cost nothing | **636** real rollbacks, **0** KV-cache writes, only the position integer changes; 0 % draft quality (every draft wrong) included | the same 24 runs |
| Negative controls | **6/6** injected faults change the text: batch-dependent noise, no rollback, a 2048-slot ring, 1e-4 logit noise, a wrong seed, a reversed tie rule | the same runs; `--selftest` re-runs 2 of them |
| Price of the equality | acceptance of the Gumbel coupling is below classic rejection sampling by only **0.38 %** to **4.02 %** (relative), i.e. **2.5 %** to **4.9 %** fewer tokens per verify round at `gamma = 16` | 4 total-variation levels (0.05 .. 0.50) x 3 seeds x 20,000 draws, vocabulary 1024, measured acceptance rates 94.57 % vs 94.93 % at TV 0.05 and 47.88 % vs 49.89 % at TV 0.50 |
| Machine-checked | **20** Lean 4.36.0 theorems: `spec_loop_eq_autoreg`, `spec_drafter_invariant`, `ring4096_spec_loop_eq_autoreg` and the counterexample `ring2048_rollback_breaks`; **0** errors, **0** warnings, **0** `sorryAx`, **0** custom axioms; **4/4** mutants rejected (**94** theorems with `DetLLM_v3.lean`) | `lean/SameText.lean`, core library only, `python lean/verify_proofs.py` |

**The boundary, stated plainly.** The measurements use a **1-layer** target model (embedding, one sliding-window attention
layer with GQA-8 and RoPE, gated output projection, LM head) and a **synthetic vocabulary of 1024**, not a full model on
real text. They say that the schedule is bit-stable on one Apple GPU; the speed of the turbo is not part of this
table, only the gap in acceptance rate. The same method on a real 64-layer model, including wall-clock speed, is in
[Full model](#full-model-0-ulp-across-all-64-layers-of-qwen3-32b). The Lean theorems prove the algorithm in a model (batch invariance of the
verify pass and exactness of the sampler are hypotheses there); they are no proof about MLX, the Metal compiler or the
GPU. The coupling theory is not ours: see Daliri et al., arXiv:2408.07978.

## ReplayProof: pure C99 CPU == Metal GPU, 0 ULP

A deterministic GPU is only half a receipt if nobody else can recompute it. `ReplayProof` lets a plain CPU replay a
GPU transformer layer **Bit for Bit**. One shared fp32 core, [`c_ref/replay_core.h`](c_ref/replay_core.h), is compiled
twice from the same source text: by any C99 compiler into `libreplay_cpu` (`-ffp-contract=off -fno-fast-math`, warnings
are errors, no Metal or Apple dependency), and verbatim as the header of the Metal kernels in
[`zeroulp/replay_proof.py`](zeroulp/replay_proof.py). The core brings its own `det_exp_f32` (Cody-Waite range reduction,
a fixed minimax polynomial, `2^k` via bits), `det_rsqrt_f32` and `det_recip_f32` (bit-level start value plus fixed Newton
steps, so there is no division), `det_bf16_rne` (integer round-to-nearest-even) and one fixed pairwise summation tree for
every reduction. Every product that is added afterwards sits in its own statement: Metal contracts `a*b+c` inside one
expression into an `fma` even in its safe math mode (we measured it), C with `-ffp-contract=off` never does.

The layer: bf16 quantisation of every input, RMSNorm, Q projection, GQA attention (16 query heads, 4 KV heads, head
size 64, width 1024) with a fixed split-K online softmax over blocks of 128, output projection and residual, on seeded
synthetic weights, activations and KV cache.

```bash
python3 -B -m zeroulp.replay_proof --selftest   # 1,048,576 values per op + a full layer (L = 128, M = 5) CPU == GPU, 2 negative controls
python3 -B -m zeroulp.replay_proof --cpu-only   # no GPU: the C99 results must match the pinned Apple GPU SHA-256
```

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| The math functions agree | **0 / 1,048,576** bit diffs CPU vs GPU for `det_exp`, `det_rsqrt` and `bf16` each (`bf16` with 262,144 exact ties); max. relative error vs `float64` 8.04e-8 (`exp`) and 7.36e-8 (`rsqrt`). The native functions disagree: **873,454** diffs C `expf` vs `metal::exp`, **286,519** diffs `1/sqrtf` vs `metal::rsqrt` | `exp` on [-20, 0] incl. multiples of `ln 2` and their neighbours, `rsqrt` on [1e-6, 1e6] incl. powers of two, `bf16` on random bit patterns, ties, subnormals, infinities, NaN; `--selftest` re-runs exactly these 1,048,576 values |
| The whole layer agrees | **9/9** layer shapes with **0** bit diffs in the output, the projection and the bf16 output, identical SHA-256 CPU == GPU; **0** diffs batch `M` in {5, 17} vs single rows on both CPU and GPU | context `L` in {128, 512, 2048} x batch `M` in {1, 5, 17}; `--selftest` re-runs `L = 128`, `M = 5` and checks the SHA-256 of the full run |
| It is still accurate | relative L2 error vs a `float64` reference **rel. L2 <= 3.64e-7** in all 9 shapes (limit 1e-4) | same 9 shapes, both backends |
| It costs almost nothing in the layer | **-0.08 %** to **+0.77 %** layer time vs the native `metal::exp` / `metal::rsqrt` / division kernels (median of 30 runs, `L = 2048`, `M` = 17 and 1); honestly: in a pure math microkernel (64 `exp` + `rsqrt` per thread, no memory traffic) the deterministic version takes **1.47x** the native time | M5 Ultra GPU, MLX 0.32.4, the layer is dominated by memory and launch cost |
| Faults are caught | **6/6** negative controls change the output bits: native `metal::exp` / `rsqrt` on the GPU (2,598 diffs), `-ffp-contract=fast` on the CPU (1,588), reversed summation order (4,725), `bf16` truncation instead of RNE (5,120), one flipped input bit (1,022), one flipped weight bit (4,771); positive control 0 | `L = 512`, `M = 5` (the contraction control needs `L >= 256`, where split-K blocks are merged); `--selftest` re-runs 2 of them |

**The boundary, stated plainly.** This is measured, not proven, and only on an **Apple ARM64 CPU vs the Apple M5 Ultra
Metal GPU** (Apple clang 21, MLX 0.32.4). The C99 reference is written to be portable (it needs a correctly rounded
`fmaf`, which C99 requires), but **x86 Linux has not been measured yet**. The layer is one attention block on synthetic
data, not a full model. **Community PR welcome:** run `python3 -B -m zeroulp.replay_proof --cpu-only` on an x86 Linux box
(or any other CPU) and report whether it hits the same SHA-256 as our Apple GPU; the output also prints the SHA-256 of the
generated inputs, so a NumPy difference cannot be mistaken for a C99 difference.

## KV-ReplayProof: certifying KV-cache maintenance (D0..D3)

A prefix check or a greedy-token check does not see a KV cache that was changed silently: a stale caller snapshot, a
rotating cache that refuses to rewind, a flipped bit. [`zeroulp/kv_replay.py`](zeroulp/kv_replay.py) checks the cache
itself and the full logit vector:

![KV-ReplayProof](marketing/visuals/visual_15_zeroulp_kv_replay.png)

* **D0** a 64-bit digest of every page (256 tokens of one head of one tensor, plus one integer state page per layer) of
  an `mlx_lm` cache (`KVCache`, `QuantizedKVCache`, `RotatingKVCache`, or any cache with the same buffers), computed in
  place on the GPU by the integer-only Metal kernel `kv_page_hash_u32` and bit-identical to the C99 reference
  [`c_ref/kv_replay_cpu.c`](c_ref/kv_replay_cpu.c). Two position-salted xxHash32-style passes, combined with XOR, so
  every split over threads, SIMD groups and threadgroups gives the same bits. A checksum against accidental drift, not
  a cryptographic MAC.
* **D1** roundtrip: the digests before and after append + trim, or save + load, must be equal.
* **D2** the same digests for every threadgroup size (32 .. 512), on repeat, and on the CPU.
* **D3** the fp32 logits of the next step, compared bit for bit and in ULP by a C99 + ARM64 NEON diff (scalar path
  bit-identical), never only the greedy token.

```bash
python3 -B -m zeroulp.kv_replay --selftest   # AIR check, CPU == GPU on 70 pages x 5 threadgroup sizes x 2 paths, 13 negative controls (under a second, exit 0 = ok)
python3 -B -m zeroulp.kv_replay --cpu-only   # no GPU: C99 digests vs the pinned Apple GPU digests, NEON == scalar
```

| Claim | Measured result | Setup |
| :--- | :--- | :--- |
| No floating point in the hash | **0** floating-point instructions in the LLVM-IR of all 3 kernels, in the safe mode and under `-ffast-math`; **3x bit-identical** AIR hash; identical instruction stream safe vs fast-math; an injected `float` multiply is caught | `xcrun metal -std=metal4.0 -S -emit-llvm`, `air64-apple-darwin27.2.0` |
| GPU == C99 | **0** word diffs on 70 pages (**829,537** words, all 65,536 16-bit patterns as bf16, fp16, fp32 and uint32, fp32 specials, odd bf16 length) x 5 threadgroup sizes x 2 kernel paths; **0** diffs on a real **1.0 GiB** bf16 cache of Qwen3-32B (16,448 pages, 5 threadgroup sizes, C99 CPU); **13/13** negative controls caught (LSB flip, `+0.0 -> -0.0`, subnormal, NaN payload, neighbour swap, even repetition, every metadata field, padding, truncation) | M5 Ultra GPU, MLX 0.32.5 |
| The hash is fast | **1.59 ms** for the real 1.0 GiB cache (64 layers x 4,096 tokens, all 128 tensors hashed in place) = **628 GiB/s**; one dispatch over a contiguous copy **801 GiB/s**. Honestly: one isolated layer (16 MiB) takes **0.21 ms**, dominated by launch and synchronisation, not by bandwidth (0.025 ms per layer inside the full pass) | median of 10 after 3 warm-ups |
| The logit diff is fast | **0.053 ms** for 151,936 fp32 logits (public API incl. the ctypes call) vs **19.6 ms** for a pure Python bit loop (**370x**); honestly: vs a vectorised NumPy diff (**0.596 ms**) it is **11.2x** | median of 20 after 5 warm-ups, `CLOCK_MONOTONIC` |
| The C99 code is memory safe | **3,872** fuzz and edge cases under ASan + UBSan, **0** errors, NEON == scalar on all of them; both sanitizers proven live by a positive control each | Apple clang 21, `-fno-sanitize-recover=all` |
| Correct maintenance leaves no trace | **16/16** prompts with a bf16 `KVCache`: after **16** cycles (append 16 tokens, trim 16, `save_prompt_cache` + load, one decoding step, trim 1) the D0 digests of all 64 layers and the fp32 logits are bit-identical to a fresh prefill (**0 ULP**); 4-bit and 8/4-bit quantised caches show **0** extra drift from cycle 1 to cycle 16 | Qwen3-32B-4bit, `mlx_lm` 0.32.3.dev8+g0d4d3d04f, 16 prompts of 96 .. 156 tokens |
| Quantised caches, side note | median relative L2 logit error vs the bf16 cache: **0.0624** with 8-bit keys / 4-bit values vs **0.2249** with 4-bit keys and values (**3.61x** smaller) | same 16 prompts, group size 64 |
| Real faults are caught | **16/16** reproduced faults caught: 6 x `RotatingKVCache` beyond `max_size` (`trim_prompt_cache` silently returns 0), 6 x a shallow `cache.state` snapshot that a later write into the shared buffer changes, 4 x a single flipped bit or one stale token slot. D0 catches **16/16**, the logits alone (D3) **13/16** | same model |
| Why both D0 and D3 | in **3 of 16** faults the logits drift (max ULP > 0, rel. L2 > 0) while the greedy token stays the same, so a token check passes; in another 3 of 16 (single flipped cache bits) the logits are bit-identical, because the model rounds its logits to bf16, and only the cache digest sees the fault | same 16 faults |

**What this repository reproduces, and what it does not.** Reproducible with the commands above and no model download: the integer hash itself (GPU == C99 on 70 pages, 13 negative controls, 0 floating-point instructions in the LLVM-IR) and the C99/NEON checks (`--selftest`, `--cpu-only`). **Not reproducible from this repository:** the rows measured on the full 64-layer Qwen3-32B model on an M5 Ultra (the 1.0 GiB cache, 1.59 ms / 628 GiB/s, the 16-prompt maintenance and fault campaigns with 16/16 and 13/16, the 3.61x quantisation side note) and the timing and ASan/UBSan fuzz figures (0.053 ms, 3,872 cases). They come from an external evaluation run, no raw file for them ships here, and you should treat them as reported by the author, not as verified by you.

**Word limit.** Page offsets and lengths are 32-bit words, so one buffer side is limited to 2^32 words (16 GiB); larger tensors are rejected with a `ValueError` instead of being truncated.

**The boundary, stated plainly.** Measured on an **Apple M5 Ultra** only (MLX 0.32.5, Apple clang 21); x86 and CUDA are
not covered. The AIR check certifies the front end (LLVM-IR); the closed Apple back end is covered empirically by the
CPU == GPU comparison, not by a proof. KV-ReplayProof certifies and detects; it does not compress or repair a cache. The
digest catches accidental drift, not an attacker who builds a collision on purpose. The `fp32` logits of this model
are `bf16` values widened to `fp32`, which is why D3 cannot see faults below bf16 resolution.

## Zero-axiom proofs: KV page hash and integer logit mask

[`lean/KVReplayMask.lean`](lean/KVReplayMask.lean) adds **82** theorems (Lean 4.36.0, core library only, no import) and
holds them to a stricter rule than the other two files: `lean/verify_proofs.py` requires that **every** theorem reports
`does not depend on any axioms`. The Lean core bit operators on machine words carry `propext` inside their own
definitions, so the file builds XOR from `Nat` division by 2 and the right shift from division by a power of two.

| Claim | Theorems | Scope |
| :--- | :--- | :--- |
| XOR on 32- and 64-bit words is a commutative monoid, every word its own inverse | `xorN_assoc`, `xorN_comm`, `xor32_*`, `xor64_*` | all inputs |
| The GPU schedule equals the C loop | `gpu_schedule_eq_loop`, `kv_lane_gpu_eq_cpu`, `kv_lane_tg_invariant`, `kv_blocks_eq_loop`: word `i` to thread `i mod T` for **any** `T` (32 .. 512 or any other), any reduction tree, any chunk size | the page-hash model of `c_ref/kv_replay_cpu.c` |
| The position salt is needed and works | `unsalted_swap_blind` (without salt a swap is invisible), `c_vector_swap_changes_hash`, `c_vector_bit_flip_changes_hash` | pinned vectors |
| Model == compiled C99 library | `c_vector_aval`, `c_vector_seed`, `c_vector_page`, `ulp_witnesses` (kernel evaluation with `decide +kernel`, no `native_decide`) | the pinned inputs only, not general compiler correctness |
| ULP distance | `ulpDist_self`, `ulpDist_comm`, `ulpDist_eq_zero_iff`, `signed_zero_same_order` (+0.0 / -0.0 are 0 ULP apart) | 32-bit patterns |
| Integer logit mask | `mask_formats` (`bf16` 0xFF80, `fp16` 0xFC00, `fp32` 0xFF800000, never a finite -1e9), `bf16_subnormals_kept`, `nan_payloads_kept`, `ftz_path_breaks_subnormal` | bit model of the selection |
| Two mask layers in one kernel | `fused_eq_sequential`, `row_fused_eq_sequential`, `fused_comm`, `mask_idem` | every logit, every pair of decisions |
| Fail-closed and batch invariance | `guard_empty_fails_closed`, `guard_some_has_allowed`, `maskRow_blocked`, `batch_row_eq_single`, `batch_position_invariant`, `row_entry_eq` | model of the masking step |

The **11** mutants of this file (all rejected): a non-associative combiner, a schedule-invariance claim for a
non-associative operation, a removed position salt, a wrong C vector, a finite -1e9 sentinel, a fused mask that drops
layer B, a missing empty-allow-set reject, `sorry`, `native_decide`, an invented axiom, and a `propext` leak that only
the zero-axiom rule catches. **The boundary:** these are statements about the integer / bit model. They are no proof
about Apple's closed Metal compiler, the GPU driver or the hardware; the C vectors tie the model to the C code on the
pinned inputs, and that the GPU computes the model is measured (CPU == GPU digests), not proven. The logit-mask kernel
itself is not part of this repository; the file proves the masking rule it has to follow.

## Standing on shoulders

* [MLX](https://github.com/ml-explore/mlx) is the foundation these kernels run on, and the stock layer we compare
  against is MLX's own. It is excellent work, and the speed gap above is the price of a fixed reduction schedule, not a
  criticism of MLX.
* Ash Hart's **TensorFold** (Metal 4 NAX prompt-length invariance and Thunderbolt 5 RDMA multi-Mac engineering) is
  complementary work on the same frontier. ZeroULP does not compete with it: this repository is an open verifier plus
  formal-proof building block that can be pointed at any such server, TensorFold included. We ran `zeroulp.verify`
  against TensorFold 1.3.7 once (see [Live servers](#live-servers-and-the-gpu-back-end-stage-b)); that is a determinism
  check of one configuration, not a performance comparison of the projects, and a fair comparison from its authors or
  from the community would still be a great contribution.

## Roadmap

1. Lean: replace the uninterpreted middle functions (RMSNorm, router) by concrete definitions, one theorem at a time.
2. Verifier: per-token logprob comparison and a streaming mode.
3. NAX Atlas: layouts for more tile shapes and data types; M3/M4 comparisons.
4. SameText: a real sliding-window model on real text over long contexts, and the wall-clock speed of the turbo on free text (measured so far: one repetition-heavy prompt).
5. CI on hosted Apple-silicon runners for the probe and the self-tests.
6. ReplayProof: x86 Linux and other CPUs against the same SHA-256, then a full model layer (FFN / MoE) in the shared core.
7. KV-ReplayProof: a batched single-dispatch D0 for one layer (the isolated layer latency is launch-bound today) and
   `--cpu-only` reports from x86 and other CPUs.

## Community PR wishlist

* **Measurements from M3, M4, other M5 variants** (`probe_nax_layout.py --json`, `python -m zeroulp.nax_kernels`):
  please open a PR adding a file under `nax_atlas/reports/`. Failures are as valuable as passes.
* Reports from other servers and quantizations run through `zeroulp.verify` (attach `zeroulp_report.json`); for
  reasoning models please run it once with and once without `--hash-reasoning`.
* `python -m zeroulp.rope_ring --selftest` and `--apple-repro` output from other Macs and other `mlx_lm` versions.
* `python3 -B -m zeroulp.air_cert --selftest --json report.json` from other Xcode / Metal toolchain versions: a FAIL
  with a line number is exactly the data stage A needs.
* `python3 -B -m zeroulp.sametext --selftest` output from other Macs, plus a SameText run against a real sliding-window model.
* **x86 Linux verification of ReplayProof:** `python3 -B -m zeroulp.replay_proof --cpu-only` must report `5/5` cells equal
  to our Apple GPU SHA-256. Pass or fail, please open a PR with the JSON output, your CPU, OS and compiler.
* Lean: shorter proofs, a `Rounded` instance for bounded `Float32`, or a proof for a further kernel.
* A fair TensorFold and MLX comparison with the same inputs and the same timing method.
* Anything that breaks the claims above. Counterexamples first, please.

## Repository layout

```text
zeroulp/verify.py          one-file endpoint verifier (stdlib only)
zeroulp/nax_kernels.py     deterministic NAX kernels + hardware self-test (MLX, Metal 4)
zeroulp/rope_ring.py       0-ULP batch-vs-sequential RoPE + 4096-slot O(1) rollback ring buffer + self-test + mlx_lm counter-probe (MLX)
zeroulp/air_cert.py        AIR-Cert stage A: certifies the compiled Metal 4.0 AIR / LLVM-IR of all 26 kernels of the 4 GPU modules + 15 negative controls + FMA matrix (xcrun metal, no GPU)
zeroulp/sametext.py       SameText: Philox + Gumbel-max sampler, 1-layer target model, speculative vs autoregressive decoding + self-test (MLX)
zeroulp/replay_proof.py   ReplayProof: builds the C99 reference into a temporary directory, Metal kernels on the same core, CPU == GPU self-test, --cpu-only
zeroulp/kv_replay.py      KV-ReplayProof: integer-only Metal KV page hash, D0..D3 certifier for mlx_lm caches, AIR check, C99 + NEON ULP diff, --selftest / --cpu-only
c_ref/                     replay_core.h (shared fp32 core for C99 and Metal), replay_cpu.c / replay_cpu.h (pure C99 reference),
                           kv_replay_cpu.c / kv_replay_cpu.h (C99 + NEON reference of the KV page hash and the ULP diff)
lean/DetLLM_v3.lean        the 74 theorems         lean/verify_proofs.py   compile + audit + mutants
lean/SameText.lean         the 20 theorems (94 in total with DetLLM_v3.lean)
lean/KVReplayMask.lean     the 82 zero-axiom theorems (KV page hash + integer logit mask; 176 in total)
nax_atlas/                 fragment-layout documentation and live probe
benchmarks/                measurement reports (full 64-layer model, stage B, live servers) with the extracted raw numbers as JSON
tests/test_zeroulp.py      unit tests with a mock server, negative controls, AIR-Cert rules and live GPU tests
scripts/release_gate.py    the pre-release gate
```

## Companion tool: ModelReceipt

Verify checkpoint files on disk before serving them with [ModelReceipt](https://github.com/SelfHostedSI/ModelReceipt): a
streaming zero-dependency C99 `safetensors` header, Merkle-bundle, and BF16-metadata scanner (`--determinism-class` pairs directly with ZeroULP receipts).

## License, citation, AI use

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Cite with [CITATION.cff](CITATION.cff). How AI tools were
used in this project is described openly in [AI_USE.md](AI_USE.md). Security reports: see [SECURITY.md](SECURITY.md).
Author: Steven Kramp ([@SelfHostedSI](https://x.com/SelfHostedSI)).
