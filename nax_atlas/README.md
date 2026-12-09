# M5 NAX Atlas

An open, empirical map of how Metal 4's NAX matrix units lay out their operands. It exists because a deterministic
kernel has to know *exactly* which lane holds which element, and Apple does not publish that.

Everything here was observed through the **public Metal 4 API only** (`mpp::tensor_ops::matmul2d` and
`get_multidimensional_index`). No Apple headers, no Apple binaries, no disassembly are included in this repository.

## What was observed

Device: Apple M5 Ultra, macOS SDK 27.2. Its architecture string is `applegpu_g17d`; that is simply the public value
that MLX returns from `mx.metal.device_info()["architecture"]` (the probe prints the same field), not a string taken
from a private Apple header. `get_multidimensional_index` is declared in the public `MetalPerformancePrimitives`
headers of the Xcode macOS SDK; it is a young API, so treat it as observed behaviour, not as a stability guarantee.
Descriptor:
`matmul2d_descriptor(16, 32, 16, false, true, false, multiply_accumulate)` with `bf16 x bf16 -> fp32`,
`relaxed_precision = false`, one simdgroup (32 lanes).

```text
qid = lane >> 2
fm  = (qid & 4) | ((lane >> 1) & 3)        // row inside an 8-row half-tile, 0..7
fn  = ((qid & 2) | (lane & 1)) * 4         // first of four consecutive columns: 0, 4, 8, 12
```

| Operand | Tile | Elements per lane | Element `4*i + c` (or `8*f + 4*i + c`) holds |
| :--- | :--- | ---: | :--- |
| Left input `A` (`bf16`) | 16 x 16 (`m` x `k`) | 8 | `A[m = fm + 8*i][k = fn + c]`, `i` in 0..1, `c` in 0..3 |
| Right input `B` (`bf16`, transposed) | 32 x 16 (`n` x `k`) | 16 | `B[n = fm + 8*i][k = fn + c]`, `i` in 0..3, `c` in 0..3 |
| Destination `D` (`fp32`) | 16 x 32 (`m` x `n`) | 16 | `D[m = fm + 8*i][n = 16*f + fn + c]`, element `8*f + 4*i + c`, `f` in 0..1 |

Each fragment covers its tile exactly once (A: 32 x 8 = 256 = 16 x 16 elements; B and D: 32 x 16 = 512 = 32 x 16).
For the `fp32 x bf16` product used by `P V` in attention the left operand is `fp32` with 8 elements per lane and
the column offset `cbk = fn / 2` (see `zeroulp/nax_kernels.py`).

## Run the probe on your Mac

```bash
python -B nax_atlas/probe_nax_layout.py          # human readable
python -B nax_atlas/probe_nax_layout.py --json   # machine readable, attach it to a PR
```

Needs `mlx` and a GPU whose Metal 4 SDK supports NAX. Exit code `0` means the closed form above matches
the hardware, `1` means it differs (that is a result - please share it), `2` means nothing could be measured.

## Why the order matters

* With `relaxed_precision = false` and a fixed `K` step of 16, one output value is one sequential chain of
  `matmul2d` instructions. The `K` step is part of the schedule: with a 32-wide step the memory-destination path
  computes `D = A B` from zero and then adds `C += D`, which gives different bits (4,144 differing values in the
  self-test, `zeroulp.nax_kernels.nax_selftest`).
* Splitting `K` into two halves plus one fp32 addition is the schedule that two tensor-parallel ranks plus one
  AllSum compute. `zeroulp/nax_kernels.py` implements exactly this as `split_k_half=True`, and the Lean file proves
  that the two forms agree *in the model*.

## What this atlas does NOT claim

* It is observed behaviour on one GPU family and one SDK version, not a specification. Other chips, other SDKs and
  other descriptors (tile shapes, data types, `relaxed_precision = true`) may differ.
* It says nothing about the compiler's internal instruction selection beyond what the public API reveals.

## Contribute a chip

Run the probe and the self-test, then open a PR that adds `nax_atlas/reports/<chip>-<sdk>.json` (probe output) and
the self-test output. Please include `sw_vers`, the Xcode or Command Line Tools version and the MLX version.
