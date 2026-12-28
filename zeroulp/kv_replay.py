"""KV-ReplayProof: certify KV-cache maintenance Bit for Bit (D0..D3) with an integer-only Metal page hash and a
C99 + ARM64 NEON ULP diff of the fp32 logits.

Why: a prefix check or a greedy-token check does not see a KV cache that was changed silently (a stale caller
snapshot, a rotating cache that refuses to rewind, a flipped bit): the logits can move while the top-1 token stays
the same. KV-ReplayProof checks the cache itself and the full logit vector.

D0  a 64-bit digest of every page of an `mlx_lm` KV cache (`KVCache`, `QuantizedKVCache`, `RotatingKVCache`, and any
    cache with the same buffers, for example a cache with separate key and value bit widths), computed on the GPU by
    the integer-only Metal kernel `kv_page_hash_u32` and bit-identical to the C99 reference `c_ref/kv_replay_cpu.c`.
    A page is `PAGE_TOKENS` tokens of one head of one tensor (keys, values, and for quantised caches the packed data,
    the scales and the biases); one extra page per layer holds the integer state (offset, write index, ...).
D1  roundtrip: the digests before and after append + trim, or save + load of a checkpoint, must be equal.
D2  invariance: the same digests for every threadgroup size (32, 64, 128, 256, 512), on repeat, and on the CPU.
D3  the fp32 logits of the next step, compared bit for bit and in ULP by the C99 + NEON `kv_ulp_diff_f32` (never only
    the greedy token).

The page digest (formula in `c_ref/kv_replay_cpu.h`): two independent 32-bit passes; the seed of a pass mixes the 7
metadata words (layer, head, page, tag, dtype, length); every word is salted with its position and pushed through the
xxHash32 avalanche; the terms are combined with XOR, which is commutative and associative, so every split of a page
over GPU threads, SIMD groups and threadgroups gives the same bits. The Metal source contains no floating-point type
and no floating-point operation; `air_check` compiles it with `xcrun metal -std=metal4.0` in the safe mode (3x) and
under `-ffast-math` and counts the floating-point instructions in the emitted LLVM-IR (must be 0 in both modes).
The digest is a checksum against accidental drift, not a cryptographic MAC.

Command line:
    python3 -B -m zeroulp.kv_replay --selftest    # AIR check, CPU == GPU on 70 pages x 5 threadgroup sizes, 13 controls
    python3 -B -m zeroulp.kv_replay --cpu-only    # no GPU: C99 digests vs the pinned Apple GPU digests, NEON == scalar

Exit codes: 0 pass, 1 fail, 2 skipped (missing NumPy, no C compiler, a C build that fails
under `--cpu-only`, or no MLX / Metal GPU for `--selftest`).
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if __name__ != "__main__" or exc.name != "numpy":
        raise
    print(json.dumps({"skipped": 'NumPy required. In a checkout, run python3 -m pip install -e ".[cpu]"'}))
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_REF = os.path.join(ROOT, "c_ref")
CPU_H = os.path.join(C_REF, "kv_replay_cpu.h")
CPU_C = os.path.join(C_REF, "kv_replay_cpu.c")

PRIME32_1, PRIME32_2, PRIME32_3, PRIME32_4, PRIME32_5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1
TABLE_ROW = 8                   # 7 metadata words + index of the first word of the page
TG_SIZES = (32, 64, 128, 256, 512)
DEFAULT_TG = 256
PAGE_TOKENS = 256               # tokens per page (one head of one tensor)
BLOCK_WORDS = 16384             # words per threadgroup; a page of 256 tokens x 64 words is one block (single pass)
MAX_GPU_WORDS = 1 << 32         # word indices on the GPU are 32-bit

# dtype tags (metadata word 4); quantised data carries its bit width, a padded odd 16-bit array carries PAD_FLAG
DTYPE_TAG = {"bfloat16": 1, "float16": 2, "float32": 3, "uint32": 4, "int32": 5, "uint16": 6}
QUANT_TAG = 0x10                # packed quantised data: QUANT_TAG | bits
PAD_FLAG = 0x100
# kv tags (metadata word 3)
KV_K, KV_V, KV_K_SCALES, KV_V_SCALES, KV_K_BIASES, KV_V_BIASES, KV_META = 0, 1, 2, 3, 4, 5, 15
NONE_U32 = 0xFFFFFFFF

SELFTEST_SEED = 80_001
SELFTEST_RANDOM_PAGES = 62
SELFTEST_MULTI_BLOCK = 1024     # forces the two-pass path for the self-test pages

# Pinned on the Apple M5 Ultra GPU (MLX 0.32.5): SHA-256 of the 70 x 2 digest words of the self-test pages and of the
# 14 digests of the negative-control pages, plus the SHA-256 of the generated inputs (if an input differs on another
# platform, NumPy produced other pages and an output mismatch says nothing about the C99 reference).
# Both GPU values were equal to the C99 digests on every threadgroup size and both kernel paths when they were pinned.
GPU_SHA256 = {
    "selftest_pages": "d8157c2d198bd7483167405c7f5377271c63916eb347aff28a2ddb5a8a50abe1",
    "negative_controls": "45cbc082ec63f169792c3f2538691a5959ada489f11d239617f205e96853ba57",
}
INPUT_SHA256 = {
    "selftest_pages": "ecf942043c61c62df4beb72f35d243b03c1c4e29b54760f538751f1db108a6c5",
    "negative_controls": "5634ea08633a7aa68691d94d7b1aa02934e73d6aaf0e8b197466f1021cd52312",
}

# ======================================================================================
# 1. C99 reference: build (into a temporary directory) and call via ctypes
# ======================================================================================
_C_FLAGS = ("-std=c99", "-O3", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra", "-Werror", "-pedantic")
_BUILD: dict = {}
_TMP: list = []


def find_compiler() -> str | None:
    """The compiler lookup of ReplayProof (`CC`, then the system compiler); imported lazily (it imports MLX)."""
    from zeroulp.replay_proof import find_compiler as _find

    return _find()


def compiler_version(compiler: str | None = None) -> str:
    compiler = compiler or find_compiler()
    if compiler is None:
        return "none"
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=60)
    return proc.stdout.splitlines()[0].strip() if proc.returncode == 0 and proc.stdout else "unknown"


def _build_dir() -> str:
    if not _TMP:
        tmp = tempfile.TemporaryDirectory(prefix="zeroulp_kv_")
        atexit.register(tmp.cleanup)
        _TMP.append(tmp)
    return _TMP[0].name


def build_command(compiler: str, out_path: str) -> list[str]:
    link = ["-dynamiclib"] if sys.platform == "darwin" else ["-fPIC", "-shared"]
    cmd = [compiler, *_C_FLAGS, *link, CPU_C, "-o", out_path]
    return cmd if sys.platform == "darwin" else cmd + ["-lm"]


def build_c_reference(build_dir: str | None = None) -> str:
    """Compile `c_ref/kv_replay_cpu.c` (warnings are errors) into a temporary directory; return the library path."""
    if build_dir in _BUILD:
        return _BUILD[build_dir]
    compiler = find_compiler()
    if compiler is None:
        raise FileNotFoundError("no C compiler found (set CC, or install clang / gcc)")
    out = os.path.join(build_dir or _build_dir(), "libkv_replay_cpu" + (".dylib" if sys.platform == "darwin" else ".so"))
    proc = subprocess.run(build_command(compiler, out), capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or proc.stderr.strip():
        from zeroulp.replay_proof import ReferenceBuildError

        raise ReferenceBuildError(f"C99 build failed:\n{proc.stderr.strip()}")
    _BUILD[build_dir] = out
    return out


class UlpStats(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "n", "bit_diffs", "sign_zero_diffs", "nan_mismatches", "inf_mismatches", "max_ulp", "sum_ulp", "n_ulp",
        "first_diff_index", "neon_used")] + [(name, ctypes.c_double) for name in (
            "mean_ulp", "rel_l2", "sum_sq_diff", "sum_sq_ref")]


_U32P = ctypes.POINTER(ctypes.c_uint32)
_F32P = ctypes.POINTER(ctypes.c_float)
_CPU: list = []


class CPU:
    """ctypes wrapper around the C99 reference."""

    def __init__(self, build_dir: str | None = None):
        self.path = build_c_reference(build_dir)
        lib = self.lib = ctypes.CDLL(self.path)
        lib.kv_version.restype = ctypes.c_uint32
        lib.kv_have_neon.restype = ctypes.c_int32
        lib.kv_avalanche_u32.argtypes = [ctypes.c_uint32]
        lib.kv_avalanche_u32.restype = ctypes.c_uint32
        lib.kv_seed_u32.argtypes = [_U32P, ctypes.c_uint32]
        lib.kv_seed_u32.restype = ctypes.c_uint32
        lib.kv_page_hash_u32_cpu.argtypes = [_U32P, ctypes.c_uint64] + [ctypes.c_uint32] * 5 + [_U32P]
        lib.kv_page_hash_u32_cpu.restype = None
        lib.kv_page_hash_table_cpu.argtypes = [_U32P, ctypes.c_uint64, _U32P, ctypes.c_uint64, _U32P]
        lib.kv_page_hash_table_cpu.restype = ctypes.c_int32
        lib.kv_ulp_diff_f32.argtypes = [_F32P, _F32P, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(UlpStats)]
        lib.kv_ulp_diff_f32.restype = ctypes.c_int32
        self.neon = bool(lib.kv_have_neon())

    @staticmethod
    def _u32(a) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=np.uint32).reshape(-1)

    def avalanche(self, x: int) -> int:
        return int(self.lib.kv_avalanche_u32(int(x) & NONE_U32))

    def seed(self, meta, pass_index: int) -> int:
        m = self._u32(meta)
        return int(self.lib.kv_seed_u32(m.ctypes.data_as(_U32P), int(pass_index)))

    def page_hash(self, words, layer_id: int, head_id: int, page_idx: int, kv_tag: int, dtype_tag: int) -> tuple:
        w = self._u32(words)
        out = np.zeros(2, np.uint32)
        self.lib.kv_page_hash_u32_cpu(w.ctypes.data_as(_U32P), w.size, layer_id, head_id, page_idx, kv_tag, dtype_tag,
                                      out.ctypes.data_as(_U32P))
        return int(out[0]), int(out[1])

    def hash_table(self, words, table) -> np.ndarray:
        """Digests [n_pages, 2] of every row of a page table over one word buffer."""
        w = self._u32(words)
        t = self._u32(table)
        if t.size % TABLE_ROW:
            raise ValueError(f"incomplete page table row: {t.size} words is not a multiple of {TABLE_ROW}")
        n_pages = t.size // TABLE_ROW
        out = np.zeros(2 * max(n_pages, 1), np.uint32)
        rc = self.lib.kv_page_hash_table_cpu(w.ctypes.data_as(_U32P), w.size, t.ctypes.data_as(_U32P), n_pages,
                                             out.ctypes.data_as(_U32P))
        if rc != 0:
            raise ValueError(f"kv_page_hash_table_cpu returned {rc} (1 = page outside the buffer, 2 = null pointer)")
        return out[:2 * n_pages].reshape(n_pages, 2)

    def ulp_diff(self, candidate, reference, neon: bool = True) -> dict:
        a = np.ascontiguousarray(candidate, dtype=np.float32).reshape(-1)
        b = np.ascontiguousarray(reference, dtype=np.float32).reshape(-1)
        if a.size != b.size:
            raise ValueError(f"length mismatch {a.size} != {b.size}")
        s = UlpStats()
        rc = self.lib.kv_ulp_diff_f32(a.ctypes.data_as(_F32P), b.ctypes.data_as(_F32P), a.size, 1 if neon else 0,
                                      ctypes.byref(s))
        if rc != 0:
            raise ValueError(f"kv_ulp_diff_f32 returned {rc}")
        out = {name: getattr(s, name) for name, _t in UlpStats._fields_}
        out["neon_used"] = bool(out["neon_used"])
        if out["first_diff_index"] == 0xFFFFFFFFFFFFFFFF:
            out["first_diff_index"] = None
        return out


def cpu() -> CPU:
    if not _CPU:
        _CPU.append(CPU())
    return _CPU[0]


# ======================================================================================
# 2. The integer-only Metal kernels (no floating-point type or operation anywhere in this text)
# ======================================================================================
METAL_HEADER = """
#define KV_P1 0x9E3779B1u
#define KV_P2 0x85EBCA77u
#define KV_P3 0xC2B2AE3Du
#define KV_P4 0x27D4EB2Fu
#define KV_P5 0x165667B1u
inline uint kv_aval(uint h) {
    h ^= h >> 15;
    h *= KV_P2;
    h ^= h >> 13;
    h *= KV_P3;
    h ^= h >> 16;
    return h;
}
inline uint kv_rotl17(uint x) { return (x << 17) | (x >> 15); }
inline uint kv_seed(uint m0, uint m1, uint m2, uint m3, uint m4, uint m5, uint m6, uint pass) {
    uint m[7] = {m0, m1, m2, m3, m4, m5, m6};
    uint h = KV_P5 + pass * KV_P1 + 28u;
    for (uint k = 0u; k < 7u; k++) {
        h += m[k] * KV_P3;
        h = kv_rotl17(h) * KV_P4;
    }
    return kv_aval(h);
}
"""

# Pass 1: one threadgroup per block (a contiguous run of words of one page). Every thread XORs the salted avalanche
# terms of its words, `simd_xor` reduces a SIMD group, threadgroup memory reduces the SIMD groups. With FINAL = 1
# every page is one block and the kernel writes the finished digest; with FINAL = 0 it writes partial XORs.
PASS1_BODY = """
    uint tid = thread_position_in_threadgroup.x;
    uint tgs = threads_per_threadgroup.x;
    uint blk = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint red0[32];
    threadgroup uint red1[32];
    uint boff = blk * 4u;
    uint pg = blocks[boff + 0u];
    uint start = blocks[boff + 1u];
    uint count = blocks[boff + 2u];
    uint pos0 = blocks[boff + 3u];
    uint moff = pg * 8u;
    uint m0 = pages[moff + 0u];
    uint m1 = pages[moff + 1u];
    uint m2 = pages[moff + 2u];
    uint m3 = pages[moff + 3u];
    uint m4 = pages[moff + 4u];
    uint m5 = pages[moff + 5u];
    uint m6 = pages[moff + 6u];
    uint s0 = kv_seed(m0, m1, m2, m3, m4, m5, m6, 0u);
    uint s1 = kv_seed(m0, m1, m2, m3, m4, m5, m6, 1u);
    uint a0 = 0u;
    uint a1 = 0u;
    for (uint k = tid; k < count; k += tgs) {
        uint w = words[start + k];
        uint p = pos0 + k;
        a0 ^= kv_aval(w ^ (p * KV_P1 + s0));
        a1 ^= kv_aval(w ^ (p * KV_P2 + s1));
    }
    a0 = simd_xor(a0);
    a1 = simd_xor(a1);
    if (lane == 0u) {
        red0[sg] = a0;
        red1[sg] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint r0 = 0u;
        uint r1 = 0u;
        uint nsg = (tgs + 31u) / 32u;
        for (uint k = 0u; k < nsg; k++) {
            r0 ^= red0[k];
            r1 ^= red1[k];
        }
        if (FINAL != 0) {
            r0 = kv_aval(r0 ^ s0);
            r1 = kv_aval(r1 ^ s1);
        }
        out[2u * blk] = r0;
        out[2u * blk + 1u] = r1;
    }
"""

# Pass 2 (only for pages of several blocks): XOR the partials of each page, then the final avalanche with the seed.
PASS2_BODY = """
    uint p = thread_position_in_grid.x;
    if (p >= (uint)NP) {
        return;
    }
    uint first = page_first[p];
    uint last = page_first[p + 1u];
    uint r0 = 0u;
    uint r1 = 0u;
    for (uint k = first; k < last; k++) {
        r0 ^= partial[2u * k];
        r1 ^= partial[2u * k + 1u];
    }
    uint moff = p * 8u;
    uint m0 = pages[moff + 0u];
    uint m1 = pages[moff + 1u];
    uint m2 = pages[moff + 2u];
    uint m3 = pages[moff + 3u];
    uint m4 = pages[moff + 4u];
    uint m5 = pages[moff + 5u];
    uint m6 = pages[moff + 6u];
    out[2u * p] = kv_aval(r0 ^ kv_seed(m0, m1, m2, m3, m4, m5, m6, 0u));
    out[2u * p + 1u] = kv_aval(r1 ^ kv_seed(m0, m1, m2, m3, m4, m5, m6, 1u));
"""

PASS1_IO = ((("words", "uint32_t"), ("pages", "uint32_t"), ("blocks", "uint32_t")), (("out", "uint32_t"),))
PASS2_IO = ((("partial", "uint32_t"), ("pages", "uint32_t"), ("page_first", "uint32_t")), (("out", "uint32_t"),))

mx = None                       # mlx.core after the first successful `load_mlx()` (lazy import)
_KERNELS: dict = {}


def load_mlx() -> bool:
    """Import MLX on first use; True when MLX with a Metal GPU is available."""
    global mx
    if mx is None:
        try:
            import mlx.core as _mx
        except ImportError:
            return False
        mx = _mx
    return bool(mx.metal.is_available())


def _need_gpu() -> None:
    if not load_mlx():
        raise RuntimeError("MLX with a Metal GPU is not available: GPU functions are unavailable")


def _kernel(name: str):
    if name not in _KERNELS:
        if name == "pass1":
            ins, outs = PASS1_IO
            body = PASS1_BODY
        else:
            ins, outs = PASS2_IO
            body = PASS2_BODY
        _KERNELS[name] = mx.fast.metal_kernel(name="kv_page_hash_u32" if name == "pass1" else "kv_page_hash_u32_merge",
                                              input_names=[n for n, _t in ins], output_names=[n for n, _t in outs],
                                              source=body, header=METAL_HEADER)
    return _KERNELS[name]


class HashPlan:
    """The block table of one page table, on the GPU; built once per geometry and reused for every run."""

    def __init__(self, table, block_words: int = BLOCK_WORDS):
        _need_gpu()
        table = np.ascontiguousarray(table, dtype=np.uint32).reshape(-1, TABLE_ROW)
        n = table[:, 5].astype(np.int64)
        start = table[:, 7].astype(np.int64)
        if np.any(table[:, 6] != 0) or (n.size and int((start + n).max()) > MAX_GPU_WORDS):
            raise ValueError("the GPU path needs pages and buffers below 2^32 words")
        self.table = table
        self.n_pages = int(table.shape[0])
        self.words_needed = int((start + n).max()) if n.size else 0
        nb = np.maximum(1, -(-n // int(block_words)))
        first = np.concatenate([[0], np.cumsum(nb)]).astype(np.int64)
        pid = np.repeat(np.arange(self.n_pages), nb)
        j = np.arange(pid.size) - np.repeat(first[:-1], nb)
        pos0 = j * int(block_words)
        count = np.minimum(int(block_words), n[pid] - pos0)
        blocks = np.stack([pid, start[pid] + pos0, count, pos0], axis=1).astype(np.uint32)
        self.n_blocks = int(pid.size)
        self.single = bool(np.all(nb == 1))
        self.pages = mx.array(table.reshape(-1))
        self.blocks = mx.array(blocks.reshape(-1))
        self.page_first = mx.array(first.astype(np.uint32))

    def run(self, words, tg: int = DEFAULT_TG):
        """Lazy MLX array of 2 * n_pages digest words (call `mx.eval`)."""
        if tg not in TG_SIZES:
            raise ValueError(f"threadgroup size {tg} not in {TG_SIZES}")
        if words.dtype != mx.uint32 or words.ndim != 1:
            raise ValueError("words must be a 1-D uint32 array")
        if int(words.size) < self.words_needed:
            raise ValueError(f"the page table reads {self.words_needed} words, the buffer has {words.size}")
        if self.n_pages == 0:
            return mx.zeros((0,), mx.uint32)
        (part,) = _kernel("pass1")(inputs=[words, self.pages, self.blocks], template=[("FINAL", 1 if self.single else 0)],
                                   grid=(self.n_blocks * tg, 1, 1), threadgroup=(tg, 1, 1),
                                   output_shapes=[(2 * self.n_blocks,)], output_dtypes=[mx.uint32])
        if self.single:
            return part
        (out,) = _kernel("pass2")(inputs=[part, self.pages, self.page_first], template=[("NP", self.n_pages)],
                                  grid=(-(-self.n_pages // 64) * 64, 1, 1), threadgroup=(64, 1, 1),
                                  output_shapes=[(2 * self.n_pages,)], output_dtypes=[mx.uint32])
        return out


def gpu_hash_table(words, table, tg: int = DEFAULT_TG, block_words: int = BLOCK_WORDS) -> np.ndarray:
    """GPU digests [n_pages, 2] of a page table over a uint32 word buffer (NumPy or MLX)."""
    _need_gpu()
    w = words if isinstance(words, mx.array) else mx.array(np.ascontiguousarray(words, dtype=np.uint32).reshape(-1))
    plan = HashPlan(table, block_words)
    out = plan.run(w.reshape(-1), tg)
    mx.eval(out)
    return np.array(out).reshape(-1, 2)


# ======================================================================================
# 3. Arrays and caches -> words and page tables
# ======================================================================================
def _dtype_name(dtype) -> str:
    return str(dtype).split(".")[-1]


def dtype_tag_of(dtype) -> int:
    name = _dtype_name(dtype)
    if name not in DTYPE_TAG:
        raise ValueError(f"unsupported dtype {name}: use bfloat16, float16, float32, uint32, int32 or uint16")
    return DTYPE_TAG[name]


def array_words(arr):
    """(uint32 words, dtype tag) of an MLX array: a zero-copy `view(uint32)` for 16- and 32-bit dtypes; an odd number
    of 16-bit elements is padded with one zero element (and tagged with PAD_FLAG)."""
    _need_gpu()
    tag = dtype_tag_of(arr.dtype)
    flat = arr.reshape(-1)
    if arr.dtype.size == 2 and flat.size % 2:
        flat = mx.concatenate([flat, mx.zeros((1,), arr.dtype)])
        tag |= PAD_FLAG
    return flat.view(mx.uint32), tag


def numpy_words(arr: np.ndarray, dtype_tag: int | None = None):
    """(uint32 words, dtype tag) of a NumPy array of 16- or 32-bit elements (same rule as `array_words`)."""
    a = np.ascontiguousarray(arr).reshape(-1)
    if a.dtype.itemsize not in (2, 4):
        raise ValueError("16- or 32-bit elements only")
    tag = dtype_tag if dtype_tag is not None else DTYPE_TAG.get(a.dtype.name, DTYPE_TAG["uint32"])
    if a.dtype.itemsize == 2:
        if a.size % 2:
            a = np.concatenate([a, np.zeros(1, a.dtype)])
            tag |= PAD_FLAG
        return a.view(np.uint32), tag
    return a.view(np.uint32), tag


def hash_array(arr, layer_id: int = 0, head_id: int = 0, page_idx: int = 0, kv_tag: int = 0,
               tg: int = DEFAULT_TG) -> tuple:
    """GPU digest of one MLX array as a single page (zero-copy view)."""
    words, tag = array_words(arr)
    n = int(words.size)
    table = np.array([[layer_id, head_id, page_idx, kv_tag, tag, n & NONE_U32, n >> 32, 0]], np.uint32)
    d = gpu_hash_table(words, table, tg)
    return int(d[0, 0]), int(d[0, 1])


def _class_code(obj) -> int:
    return zlib.crc32(type(obj).__name__.encode("ascii"))


def _int_or_none(v) -> int:
    return NONE_U32 if v is None else int(v) & NONE_U32


def cache_components(cache) -> tuple[list, np.ndarray]:
    """The tensors of one layer cache as (kv_tag, dtype_tag, buffer, valid_tokens) and the integer state (uint32[9]).

    Dense caches (`keys` is an array) give 2 tensors, quantised caches (`keys` is a (data, scales, biases) tuple) give
    6. Only the valid tokens `[..., :min(offset, capacity), :]` of the full buffer are hashed; the capacity is not part
    of the state, the offset, the rotating write index and the bit widths are."""
    keys = getattr(cache, "keys", None)
    values = getattr(cache, "values", None)
    offset = int(getattr(cache, "offset", 0) or 0)
    bits = getattr(cache, "bits", None)
    k_bits = getattr(cache, "k_bits", bits)
    v_bits = getattr(cache, "v_bits", bits)
    group = getattr(cache, "group_size", None)
    comps = []
    capacity = None
    if keys is not None:
        if isinstance(keys, (tuple, list)):
            for i, (kt, vt) in enumerate(((KV_K, KV_V), (KV_K_SCALES, KV_V_SCALES), (KV_K_BIASES, KV_V_BIASES))):
                for tag, part, nbits in ((kt, keys[i], k_bits), (vt, values[i], v_bits)):
                    dtag = (QUANT_TAG | int(nbits)) if i == 0 and nbits is not None else dtype_tag_of(part.dtype)
                    comps.append((tag, dtag, part, min(offset, int(part.shape[-2]))))
            capacity = int(keys[0].shape[-2])
        else:
            for tag, part in ((KV_K, keys), (KV_V, values)):
                comps.append((tag, dtype_tag_of(part.dtype), part, min(offset, int(part.shape[-2]))))
            capacity = int(keys.shape[-2])
    valid = min(offset, capacity) if capacity is not None else 0
    state = np.array([_class_code(cache), offset & NONE_U32, valid, _int_or_none(getattr(cache, "_idx", None)),
                      _int_or_none(getattr(cache, "keep", None)), _int_or_none(getattr(cache, "max_size", None)),
                      _int_or_none(k_bits), _int_or_none(v_bits), _int_or_none(group)], np.uint32)
    return comps, state


def buffer_table(shape: tuple, itemsize: int, valid: int, layer_id: int, kv_tag: int, dtype_tag: int,
                 page_tokens: int = PAGE_TOKENS) -> np.ndarray:
    """Page table over the full row-contiguous buffer [..., capacity, width]: per leading index (head) the valid
    tokens in pages of `page_tokens`; `start` skips the unused capacity, so the buffer is hashed without a copy."""
    if len(shape) < 2:
        raise ValueError("a cache tensor needs a token axis and a width axis")
    cap, width = int(shape[-2]), int(shape[-1])
    if (width * itemsize) % 4:
        raise ValueError("token rows must be whole 32-bit words")
    wpt = width * itemsize // 4
    lead = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
    n_pages = -(-valid // page_tokens) if valid > 0 else 0
    if n_pages == 0:
        return np.zeros((0, TABLE_ROW), np.uint32)
    h = np.repeat(np.arange(lead, dtype=np.int64), n_pages)
    p = np.tile(np.arange(n_pages, dtype=np.int64), lead)
    ntok = np.minimum(page_tokens, valid - p * page_tokens)
    start = (h * cap + p * page_tokens) * wpt
    n_words = ntok * wpt
    last = int((h.max() * cap + (n_pages - 1) * page_tokens) * wpt) + int(n_words.max())
    if int(start.max()) >= 2 ** 32 or int(n_words.max()) >= 2 ** 32 or last > 2 ** 32:
        raise ValueError("buffer exceeds the 32-bit word limit (2**32 words = 16 GiB per side); refusing to truncate offsets")
    t = np.zeros((h.size, TABLE_ROW), np.int64)
    t[:, 0] = layer_id
    t[:, 1] = h
    t[:, 2] = p
    t[:, 3] = kv_tag
    t[:, 4] = dtype_tag
    t[:, 5] = n_words & NONE_U32
    t[:, 6] = n_words >> 32
    t[:, 7] = start
    return t.astype(np.uint32)


@dataclass
class CacheDigest:
    """D0 result: the page table (start column excluded from every comparison) and the 64-bit digest of every page."""

    table: np.ndarray       # [n_pages, 8] uint32: layer, head, page, kv_tag, dtype_tag, n_lo, n_hi, start
    digests: np.ndarray     # [n_pages, 2] uint32

    def keyed(self) -> dict:
        return {(int(r[0]), int(r[1]), int(r[2]), int(r[3])): (int(r[4]), int(r[5]), int(r[6]), int(d[0]), int(d[1]))
                for r, d in zip(self.table, self.digests)}

    def root(self) -> str:
        """SHA-256 over metadata and digests of all pages (independent of the buffer capacity)."""
        return hashlib.sha256(np.ascontiguousarray(self.table[:, :7]).tobytes()
                              + np.ascontiguousarray(self.digests).tobytes()).hexdigest()

    def layer_roots(self) -> dict:
        out = {}
        for layer in sorted({int(v) for v in self.table[:, 0]}):
            m = self.table[:, 0] == layer
            out[layer] = hashlib.sha256(np.ascontiguousarray(self.table[m, :7]).tobytes()
                                        + np.ascontiguousarray(self.digests[m]).tobytes()).hexdigest()
        return out


def compare_digests(a: CacheDigest, b: CacheDigest) -> dict:
    """Pages are matched by (layer, head, page, kv_tag); a page whose dtype, length or digest differs, or that exists
    on one side only, counts as different."""
    ka, kb = a.keyed(), b.keyed()
    keys = set(ka) | set(kb)
    diff = sorted(k for k in keys if ka.get(k) != kb.get(k))
    return {"identical": not diff, "pages_a": len(ka), "pages_b": len(kb), "differing_pages": len(diff),
            "only_in_a": sum(1 for k in diff if k not in kb), "only_in_b": sum(1 for k in diff if k not in ka),
            "differing_layers": sorted({k[0] for k in diff}),
            "differing_kv_tags": sorted({k[3] for k in diff})}


class KVReplayCertifier:
    """D0..D3 certification of the KV cache of one model (a list with one cache per layer)."""

    def __init__(self, page_tokens: int = PAGE_TOKENS, tg: int = DEFAULT_TG, block_words: int = BLOCK_WORDS):
        if tg not in TG_SIZES:
            raise ValueError(f"threadgroup size {tg} not in {TG_SIZES}")
        self.page_tokens = int(page_tokens)
        self.tg = int(tg)
        self.block_words = int(block_words)
        self._plans: dict = {}

    # -- building the jobs -------------------------------------------------------------------------------------
    def _plan(self, key: tuple, table: np.ndarray) -> HashPlan:
        if key not in self._plans:
            if len(self._plans) > 8192:
                self._plans.clear()
            self._plans[key] = HashPlan(table, self.block_words)
        return self._plans[key]

    def jobs(self, layers) -> list:
        """[(words, plan)] for every tensor of every layer plus one job for the integer state pages of all layers."""
        _need_gpu()
        out = []
        states = []
        for layer_id, cache in enumerate(layers):
            comps, state = cache_components(cache)
            states.append(state)
            for kv_tag, dtag, buf, valid in comps:
                if valid <= 0:
                    continue
                if buf.dtype.size not in (2, 4) or (int(buf.shape[-1]) * buf.dtype.size) % 4:
                    sl = buf[..., :valid, :]
                    pad = mx.zeros((*sl.shape[:-1], 1), sl.dtype)
                    buf = mx.concatenate([sl, pad], axis=-1) if buf.dtype.size == 2 else sl
                    dtag |= PAD_FLAG
                    valid = int(sl.shape[-2])
                shape = tuple(int(s) for s in buf.shape)
                table = buffer_table(shape, buf.dtype.size, valid, layer_id, kv_tag, dtag, self.page_tokens)
                plan = self._plan((layer_id, kv_tag, dtag, shape, valid), table)
                out.append((buf.view(mx.uint32).reshape(-1), plan))
        words = np.concatenate(states) if states else np.zeros(0, np.uint32)
        n_state = 9
        table = np.zeros((len(states), TABLE_ROW), np.uint32)
        table[:, 0] = np.arange(len(states))
        table[:, 3] = KV_META
        table[:, 4] = DTYPE_TAG["uint32"]
        table[:, 5] = n_state
        table[:, 7] = np.arange(len(states)) * n_state
        if len(states):
            out.append((mx.array(words), self._plan(("state", len(states)), table)))
        return out

    # -- D0 ----------------------------------------------------------------------------------------------------
    def d0(self, layers, tg: int | None = None) -> CacheDigest:
        """GPU digests of every page of every layer (integer Metal kernel)."""
        jobs = self.jobs(layers)
        outs = [plan.run(words, tg or self.tg) for words, plan in jobs]
        mx.eval(outs)
        return CacheDigest(np.concatenate([p.table for _w, p in jobs]) if jobs else np.zeros((0, TABLE_ROW), np.uint32),
                           np.concatenate([np.array(o).reshape(-1, 2) for o in outs]) if jobs else
                           np.zeros((0, 2), np.uint32))

    def d0_cpu(self, layers) -> CacheDigest:
        """The same digests from the C99 reference (the words are copied to the host)."""
        jobs = self.jobs(layers)
        ref = cpu()
        digests = [ref.hash_table(np.array(words), plan.table) for words, plan in jobs]
        return CacheDigest(np.concatenate([p.table for _w, p in jobs]) if jobs else np.zeros((0, TABLE_ROW), np.uint32),
                           np.concatenate(digests) if digests else np.zeros((0, 2), np.uint32))

    # -- D1 ----------------------------------------------------------------------------------------------------
    @staticmethod
    def d1(before: CacheDigest, after: CacheDigest) -> dict:
        """Roundtrip (append + trim, save + load): every page digest must be unchanged."""
        res = compare_digests(before, after)
        res["roundtrip_ok"] = res["identical"]
        return res

    # -- D2 ----------------------------------------------------------------------------------------------------
    def d2(self, layers, tgs=TG_SIZES, repeats: int = 2, with_cpu: bool = True) -> dict:
        """Threadgroup invariance, repeat determinism and CPU == GPU of the D0 digests."""
        ref = self.d0(layers, tgs[0])
        res = {"pages": int(ref.table.shape[0]), "root": ref.root(), "tg": {}, "repeat_diffs": 0, "cpu_diffs": None}
        for tg in tgs:
            d = self.d0(layers, tg)
            res["tg"][str(tg)] = int(np.count_nonzero(d.digests != ref.digests))
        for _ in range(max(0, repeats - 1)):
            res["repeat_diffs"] += int(np.count_nonzero(self.d0(layers, tgs[0]).digests != ref.digests))
        if with_cpu:
            res["cpu_diffs"] = int(np.count_nonzero(self.d0_cpu(layers).digests != ref.digests))
        res["ok"] = (all(v == 0 for v in res["tg"].values()) and res["repeat_diffs"] == 0
                     and res["cpu_diffs"] in (0, None))
        return res

    # -- D3 ----------------------------------------------------------------------------------------------------
    @staticmethod
    def d3(logits, reference, neon: bool = True) -> dict:
        return diff_logits(logits, reference, neon)


def hash_kv_cache(layers, page_tokens: int = PAGE_TOKENS, tg: int = DEFAULT_TG) -> CacheDigest:
    """D0 of a KV cache (list of layer caches) on the GPU."""
    return KVReplayCertifier(page_tokens, tg).d0(layers)


def _as_f32(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if mx is not None and isinstance(x, mx.array):
        return np.array(x.astype(mx.float32)).reshape(-1)
    return np.ascontiguousarray(np.asarray(x), dtype=np.float32).reshape(-1)


def diff_logits(candidate, reference, neon: bool = True) -> dict:
    """D3: bit / ULP statistics of two fp32 logit vectors (C99 + NEON) plus the greedy tokens on both sides.

    `drift` is True when any bit differs; `top1_match` alone is not a pass."""
    a, b = _as_f32(candidate), _as_f32(reference)
    res = cpu().ulp_diff(a, b, neon)
    ta, tb = int(np.argmax(a)), int(np.argmax(b))
    res.update({"top1_candidate": ta, "top1_reference": tb, "top1_match": ta == tb, "drift": res["bit_diffs"] > 0})
    return res


# ======================================================================================
# 4. AIR check: the Metal source compiled to LLVM-IR contains no floating-point instruction
# ======================================================================================
SAFE_FLAGS = ("-std=metal4.0", "-fno-fast-math", "-ffp-contract=off")
FAST_FLAGS = ("-std=metal4.0", "-ffast-math")
_FP_OPCODE_RE = re.compile(r"=\s*(fadd|fsub|fmul|fdiv|frem|fcmp|fneg|fptrunc|fpext|fptoui|fptosi|uitofp|sitofp)\b")
_FP_CALL_RE = re.compile(r"@(llvm\.fmuladd|llvm\.fma\b|air\.fma|air\.fast_)")
_FP_TYPE_RE = re.compile(r"(?<![\w.%@\"])(half|bfloat|float|double)(?![\w.\"])")
_FLOAT_TYPE_SOURCE_RE = re.compile(r"\b(half|bfloat|bfloat16_t|float|double|float[234]|half[234]|bfloat[234])\b")
# decimal floating-point literals (1.0, .5f, 2e3, 1.5e-3h); hex integers such as 0x1e5u are not matched
_FLOAT_LITERAL_SOURCE_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fFhH]?(?![\w.])"
                                      r"|(?<![\w.])\d+[eE][+-]?\d+[fFhH]?(?![\w.])")
_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# the bf16 alias the MLX-style wrapper always declares (unused by the kernels; not part of the shipped source)
_WRAPPER_BF16_TYPEDEF = "typedef bfloat bfloat16_t;"
METAL_STD_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
NEGATIVE_AIR_EDIT = ("        a0 ^= kv_aval(w ^ (p * KV_P1 + s0));\n",
                     "        a0 ^= kv_aval(w ^ (p * KV_P1 + s0)) ^ as_type<uint>(as_type<float>(w) * 0.5f);\n")


def strip_comments(text: str) -> str:
    """Metal / C++ source without `//` and `/* */` comments (comments may name versions such as 'Metal >= 3.1')."""
    return _COMMENT_RE.sub(" ", text)


def metal_source_floats(text: str) -> list[str]:
    """Floating-point type names or literals in the code of a Metal source text, comments excluded (the shipped
    kernels must have none)."""
    code = strip_comments(text)
    return sorted({m.group(0) for m in _FLOAT_TYPE_SOURCE_RE.finditer(code)}
                  | {m.group(0) for m in _FLOAT_LITERAL_SOURCE_RE.finditer(code)})


def _defines(air: str) -> list[str]:
    out, inside = [], False
    for line in air.splitlines():
        if line.startswith("define "):
            inside = True
        if inside:
            out.append(line)
        if inside and line.startswith("}"):
            inside = False
    return out


def fp_instruction_counts(air: str) -> dict:
    """Floating-point instructions in the function bodies of an LLVM-IR text, and floating-point declarations."""
    body = _defines(air)
    ops: dict = {}
    for line in body:
        for m in _FP_OPCODE_RE.finditer(line):
            ops[m.group(1)] = ops.get(m.group(1), 0) + 1
    calls = sum(1 for line in body if _FP_CALL_RE.search(line))
    typed = sum(1 for line in body if not line.startswith(("define ", "}")) and _FP_TYPE_RE.search(line))
    declares = sum(1 for line in air.splitlines() if line.startswith("declare ") and
                   (_FP_TYPE_RE.search(line) or _FP_CALL_RE.search(line)))
    total = sum(ops.values()) + calls + typed + declares
    return {"fp_opcodes": ops, "fp_calls": calls, "fp_typed_lines": typed, "fp_declares": declares, "total": total,
            "instructions": sum(1 for line in body if line.startswith("  ") and not line.strip().startswith(";")),
            "define_sha256": hashlib.sha256("\n".join(body).encode("utf-8")).hexdigest()}


def _air_kernels() -> list:
    from zeroulp import air_cert as AC

    io1, io2 = PASS1_IO, PASS2_IO
    return [
        (AC.KernelSpec("kv_page_hash_u32", "kv_page_hash_u32", "zeroulp/kv_replay.py", "PASS1_BODY", io1[0], io1[1],
                       (("FINAL", "int", "1"),)), PASS1_BODY),
        (AC.KernelSpec("kv_page_hash_u32_partial", "kv_page_hash_u32_partial", "zeroulp/kv_replay.py", "PASS1_BODY",
                       io1[0], io1[1], (("FINAL", "int", "0"),)), PASS1_BODY),
        (AC.KernelSpec("kv_page_hash_u32_merge", "kv_page_hash_u32_merge", "zeroulp/kv_replay.py", "PASS2_BODY",
                       io2[0], io2[1], (("NP", "int", "64"),)), PASS2_BODY),
    ]


def air_check(repeats: int = 3) -> dict:
    """Compile every kernel `repeats` times in the safe mode and once under `-ffast-math` (Metal 4.0, LLVM-IR), count
    the floating-point instructions (must be 0 in both modes), compare the AIR hashes, and run one negative control
    (an injected `float` multiply must be found)."""
    from zeroulp import air_cert as AC

    ok, why = AC.toolchain_available()
    if not ok:
        return {"skipped": why}
    header = METAL_STD_HEADER + METAL_HEADER
    jobs = []
    texts = {}
    for spec, body in _air_kernels():
        text = AC.wrap_kernel(spec, body, header)
        texts[spec.host_name] = text
        for r in range(repeats):
            jobs.append(((spec.host_name, "safe", r), text, spec.file_stem + ".metal", SAFE_FLAGS))
        jobs.append(((spec.host_name, "fast", 0), text, spec.file_stem + ".metal", FAST_FLAGS))
    spec0, body0 = _air_kernels()[0]
    if body0.count(NEGATIVE_AIR_EDIT[0]) != 1:
        raise RuntimeError("negative-control anchor not found exactly once in PASS1_BODY")
    neg_text = AC.wrap_kernel(spec0, body0.replace(*NEGATIVE_AIR_EDIT), header)
    jobs.append((("negative_float_op", "safe", 0), neg_text, "negative.metal", SAFE_FLAGS))
    comp = AC.compile_many(jobs)
    kernels = {}
    for spec, _body in _air_kernels():
        name = spec.host_name
        safe = [comp[(name, "safe", r)] for r in range(repeats)]
        fast = comp[(name, "fast", 0)]
        rec = {"compiled": all(c["rc"] == 0 for c in safe + [fast]),
               "warnings": sum(c["warnings"] for c in safe + [fast]),
               "air_sha256_safe": [AC.sha256_bytes(c["air"].encode("utf-8")) for c in safe],
               "air_sha256_fast": AC.sha256_bytes(fast["air"].encode("utf-8")),
               "fp_safe": fp_instruction_counts(safe[0]["air"]), "fp_fast": fp_instruction_counts(fast["air"]),
               "source_floats": metal_source_floats(texts[name].replace(_WRAPPER_BF16_TYPEDEF, ""))}
        rec["air_identical_repeats"] = len(set(rec["air_sha256_safe"])) == 1
        rec["instructions_identical_safe_vs_fast"] = rec["fp_safe"]["define_sha256"] == rec["fp_fast"]["define_sha256"]
        rec["ok"] = (rec["compiled"] and rec["warnings"] == 0 and rec["air_identical_repeats"]
                     and rec["fp_safe"]["total"] == 0 and rec["fp_fast"]["total"] == 0 and not rec["source_floats"])
        kernels[name] = rec
    neg = comp[("negative_float_op", "safe", 0)]
    neg_fp = fp_instruction_counts(neg["air"]) if neg["rc"] == 0 else {"total": -1}
    neg_src = metal_source_floats(neg_text.replace(_WRAPPER_BF16_TYPEDEF, ""))
    return {"toolchain": AC.metal_toolchain(), "safe_flags": list(SAFE_FLAGS), "fast_flags": list(FAST_FLAGS),
            "repeats": repeats, "kernels": kernels,
            "fp_instructions_safe": sum(k["fp_safe"]["total"] for k in kernels.values()),
            "fp_instructions_fast": sum(k["fp_fast"]["total"] for k in kernels.values()),
            "negative_control": {"compiled": neg["rc"] == 0, "fp_instructions": neg_fp.get("total", -1),
                                 "fp_opcodes": neg_fp.get("fp_opcodes", {}), "source_floats": neg_src,
                                 "caught": neg_fp.get("total", 0) > 0 and bool(neg_src)},
            "ok": all(k["ok"] for k in kernels.values()) and neg_fp.get("total", 0) > 0 and bool(neg_src)}


# ======================================================================================
# 5. Self-test pages, negative controls, ULP inputs (fixed seeds, platform independent)
# ======================================================================================
_SPECIALS = np.array([0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
                      0x3F800000, 0xBF800000, 0x3F800001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000,
                      0xFFC00000, 0x7FC00001, 0x7FC00002, 0x7F800001, 0x7FBFFFFF, 0xFFFFFFFF, 0x34000000, 0x4B800000],
                     np.uint32)


def selftest_pages() -> tuple:
    """70 pages in one word buffer: all 65,536 16-bit patterns as bf16, fp16, fp32 (pattern << 16) and uint32 pages,
    a page of fp32 special values, an empty page, a 1-word page, an odd bf16 page (padded) and 62 random pages of
    1 .. 20,000 words with random metadata. Returns (words uint32[], table uint32[n, 8], names)."""
    rng = np.random.default_rng(SELFTEST_SEED)
    pats = np.arange(65536, dtype=np.uint32)
    pages = [("all16_bf16", pats.astype(np.uint16).view(np.uint32), DTYPE_TAG["bfloat16"]),
             ("all16_fp16", pats.astype(np.uint16)[::-1].copy().view(np.uint32), DTYPE_TAG["float16"]),
             ("all16_fp32", pats << np.uint32(16), DTYPE_TAG["float32"]),
             ("all16_uint32", pats | (pats << np.uint32(16)), DTYPE_TAG["uint32"]),
             ("fp32_specials", rng.permutation(np.repeat(_SPECIALS, 64)), DTYPE_TAG["float32"]),
             ("empty", np.zeros(0, np.uint32), DTYPE_TAG["bfloat16"]),
             ("one_word", np.array([0x3F803F80], np.uint32), DTYPE_TAG["bfloat16"])]
    odd = rng.integers(0, 1 << 16, 1001, dtype=np.uint64).astype(np.uint16)
    w, tag = numpy_words(odd, DTYPE_TAG["bfloat16"])
    pages.append(("odd_bf16_padded", w, tag))
    dtypes = (DTYPE_TAG["bfloat16"], DTYPE_TAG["float16"], DTYPE_TAG["float32"], DTYPE_TAG["uint32"])
    for i in range(SELFTEST_RANDOM_PAGES):
        n = int(rng.integers(1, 20001))
        pages.append((f"random_{i}", rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32), dtypes[i % 4]))
    words = np.concatenate([p[1] for p in pages]).astype(np.uint32)
    table = np.zeros((len(pages), TABLE_ROW), np.uint32)
    start = 0
    for i, (_name, w, tag) in enumerate(pages):
        meta = rng.integers(0, 1 << 32, 3, dtype=np.uint64).astype(np.uint32) if i >= 8 else (0, i, i)
        table[i] = [meta[0], meta[1], meta[2], i % 6, tag, w.size, 0, start]
        start += w.size
    return words, table, [p[0] for p in pages]


NEGATIVE_CONTROLS = ("lsb_flip", "pos_zero_to_neg_zero", "bf16_subnormal_0x0001_to_0", "nan_payload_7fc1_to_7fc2",
                     "neighbour_word_swap", "even_repetition", "layer_id", "head_id", "page_idx", "kv_tag",
                     "dtype_tag", "odd_padding_vs_explicit_zero", "truncated_by_one_word")


def negative_control_pages() -> tuple:
    """A base bf16 page with +0.0, the subnormal 0x0001 and the NaN 0x7FC1 at known places, and one changed page per
    control (13). Returns (words, table, pairs) with pairs = [(name, row_a, row_b)] that must have different digests."""
    rng = np.random.default_rng(SELFTEST_SEED + 1)
    e = (rng.integers(0, 1 << 16, 4096, dtype=np.uint64).astype(np.uint16) & np.uint16(0x7F7F)) | np.uint16(0x0040)
    e[20], e[22], e[24] = 0x0000, 0x0001, 0x7FC1
    base = e.view(np.uint32).copy()
    rows = []          # (words, meta (layer, head, page, kv, dtype))
    meta0 = (7, 3, 5, 0, DTYPE_TAG["bfloat16"])
    rows.append((base, meta0))

    def changed(fn):
        f = e.copy()
        fn(f)
        return f.view(np.uint32).copy()

    pairs = []

    def add(name, words, meta, ref_row=0):
        rows.append((words, meta))
        pairs.append((name, ref_row, len(rows) - 1))

    add("lsb_flip", changed(lambda f: f.__setitem__(100, f[100] ^ np.uint16(1))), meta0)
    add("pos_zero_to_neg_zero", changed(lambda f: f.__setitem__(20, np.uint16(0x8000))), meta0)
    add("bf16_subnormal_0x0001_to_0", changed(lambda f: f.__setitem__(22, np.uint16(0x0000))), meta0)
    add("nan_payload_7fc1_to_7fc2", changed(lambda f: f.__setitem__(24, np.uint16(0x7FC2))), meta0)
    swapped = base.copy()
    swapped[300], swapped[301] = base[301], base[300]
    add("neighbour_word_swap", swapped, meta0)
    rows.append((np.full(base.size, 0x3F803F80, np.uint32), meta0))
    add("even_repetition", np.full(base.size, 0x40004000, np.uint32), meta0, ref_row=len(rows) - 1)
    for k, name in enumerate(("layer_id", "head_id", "page_idx", "kv_tag", "dtype_tag")):
        m = list(meta0)
        m[k] += 1
        add(name, base, tuple(m))
    odd = e[:4095]
    w_pad, tag_pad = numpy_words(odd, DTYPE_TAG["bfloat16"])
    explicit = np.concatenate([odd, np.zeros(1, np.uint16)]).view(np.uint32)
    rows.append((explicit, meta0))
    add("odd_padding_vs_explicit_zero", w_pad, (7, 3, 5, 0, tag_pad), ref_row=len(rows) - 1)
    add("truncated_by_one_word", base[:-1], meta0)
    words = np.concatenate([r[0] for r in rows]).astype(np.uint32)
    table = np.zeros((len(rows), TABLE_ROW), np.uint32)
    start = 0
    for i, (w, m) in enumerate(rows):
        table[i] = [m[0], m[1], m[2], m[3], m[4], w.size, 0, start]
        start += w.size
    return words, table, pairs


def ulp_inputs() -> list:
    """(name, candidate, reference) fp32 pairs for NEON == scalar: all 65,536 bf16 patterns against 5 changes, all
    24 x 24 special pairs, 151,936 logit-like values with 1-ULP and noise changes, and 40 random lengths 0 .. 3000."""
    rng = np.random.default_rng(SELFTEST_SEED + 2)
    pats = np.arange(65536, dtype=np.uint32)
    out = []
    for name, q in (("same", pats), ("lsb", pats ^ np.uint32(1)), ("sign", pats ^ np.uint32(0x8000)),
                    ("next", (pats + np.uint32(1)) & np.uint32(0xFFFF)),
                    ("random", rng.integers(0, 1 << 16, 65536, dtype=np.uint64).astype(np.uint32))):
        out.append((f"bf16_all_{name}", (pats << np.uint32(16)).view(np.float32), (q << np.uint32(16)).view(np.float32)))
    sa, sb = np.meshgrid(_SPECIALS, _SPECIALS)
    out.append(("specials_24x24", sa.reshape(-1).view(np.float32), sb.reshape(-1).view(np.float32)))
    logits = (rng.standard_normal(151936) * 3.0).astype(np.float32)
    one = logits.copy()
    sel = rng.choice(151936, 15000, replace=False)
    one[sel] = np.nextafter(one[sel], np.float32(np.inf))
    out.append(("logits_1ulp", one, logits))
    out.append(("logits_noise", (logits + rng.standard_normal(151936).astype(np.float32) * np.float32(1e-3)).astype(np.float32),
                logits))
    for i in range(40):
        n = int(rng.integers(0, 3001))
        a = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
        b = a.copy()
        k = int(rng.integers(0, n + 1))
        if k:
            b[rng.choice(n, k, replace=False)] = rng.choice(_SPECIALS, k) if i % 2 else rng.integers(
                0, 1 << 32, k, dtype=np.uint64).astype(np.uint32)
        out.append((f"random_{i}", a.view(np.float32), b.view(np.float32)))
    return out


def numpy_ulp_reference(a: np.ndarray, b: np.ndarray) -> dict:
    """Integer statistics with NumPy and a different formula (signed order in int64), for the self-test."""
    ua = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.int64)
    ub = np.ascontiguousarray(b, np.float32).view(np.uint32).astype(np.int64)
    sign = np.int64(0x80000000)
    mag_a, mag_b = ua & 0x7FFFFFFF, ub & 0x7FFFFFFF
    oa = np.where(ua & sign, -mag_a, mag_a)
    ob = np.where(ub & sign, -mag_b, mag_b)
    ne = ua != ub
    nan = ne & ((mag_a > 0x7F800000) | (mag_b > 0x7F800000))
    d = np.abs(oa - ob)[~nan]
    return {"bit_diffs": int(ne.sum()), "nan_mismatches": int(nan.sum()),
            "inf_mismatches": int((ne & ~nan & ((mag_a == 0x7F800000) | (mag_b == 0x7F800000))).sum()),
            "sign_zero_diffs": int((ne & ~nan & (oa == ob)).sum()),
            "max_ulp": int(d.max()) if d.size else 0, "sum_ulp": int(d.sum())}


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _input_sha(words: np.ndarray, table: np.ndarray) -> str:
    """SHA-256 of the generated inputs: the word buffer followed by the page table (both uint32, little endian)."""
    return hashlib.sha256(np.ascontiguousarray(words, dtype="<u4").tobytes()
                          + np.ascontiguousarray(table, dtype="<u4").tobytes()).hexdigest()


def _ulp_checks(ref: CPU) -> dict:
    cases = ulp_inputs()
    neon_diffs = numpy_diffs = 0
    for _name, a, b in cases:
        sn, ss = ref.ulp_diff(a, b, True), ref.ulp_diff(a, b, False)
        sn_cmp = {k: v for k, v in sn.items() if k != "neon_used"}
        ss_cmp = {k: v for k, v in ss.items() if k != "neon_used"}
        same = all((np.float64(sn_cmp[k]).view(np.uint64) == np.float64(ss_cmp[k]).view(np.uint64))
                   if isinstance(sn_cmp[k], float) else sn_cmp[k] == ss_cmp[k] for k in sn_cmp)
        neon_diffs += 0 if same else 1
        npref = numpy_ulp_reference(a, b)
        numpy_diffs += 0 if all(ss[k] == v for k, v in npref.items()) else 1
    return {"cases": len(cases), "values": int(sum(a.size for _n, a, _b in cases)), "neon_available": ref.neon,
            "neon_vs_scalar_diffs": neon_diffs, "numpy_reference_diffs": numpy_diffs,
            "ok": neon_diffs == 0 and numpy_diffs == 0}


def _negative_results(digests: np.ndarray, pairs: list) -> dict:
    return {name: bool((digests[a] != digests[b]).any()) for name, a, b in pairs}


# ======================================================================================
# 6. CPU-only check (any platform) and the live CPU == GPU self-test
# ======================================================================================
def cpu_only_check() -> dict:
    ref = cpu()
    words, table, _names = selftest_pages()
    nwords, ntable, pairs = negative_control_pages()
    d = ref.hash_table(words, table)
    nd = ref.hash_table(nwords, ntable)
    neg = _negative_results(nd, pairs)
    inputs = {"selftest_pages": _input_sha(words, table), "negative_controls": _input_sha(nwords, ntable)}
    cells = {"selftest_pages": _sha(d), "negative_controls": _sha(nd)}
    res = {"machine": platform.machine(), "system": platform.system(), "compiler": compiler_version(),
           "neon": ref.neon, "pages": int(table.shape[0]), "words": int(words.size),
           "inputs": {k: {"sha256": v, "expected": INPUT_SHA256[k], "match": v == INPUT_SHA256[k]} for k, v in inputs.items()},
           "cells": {k: {"cpu_sha256": v, "apple_gpu_sha256": GPU_SHA256[k], "match": v == GPU_SHA256[k]}
                     for k, v in cells.items()},
           "negative_controls_caught": sum(neg.values()), "negative_controls": neg, "ulp": _ulp_checks(ref)}
    res["ok"] = (all(c["match"] for c in res["cells"].values()) and all(i["match"] for i in res["inputs"].values())
                 and res["negative_controls_caught"] == len(pairs) and res["ulp"]["ok"])
    return res


def _synthetic_cache_check(cert: KVReplayCertifier) -> dict:
    """D0 / D1 / D2 on a small dense cache object (keys / values / offset): writes beyond the offset (append + trim)
    leave every digest unchanged, one flipped bit inside it changes exactly one page."""
    from types import SimpleNamespace

    rng = np.random.default_rng(SELFTEST_SEED + 3)
    shape = (1, 4, 512, 64)

    def layer(i):
        k = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16)
        return SimpleNamespace(keys=k, values=v, offset=300 + i)

    layers = [layer(i) for i in range(3)]
    before = cert.d0(layers)
    for c in layers:   # append 16 tokens beyond the offset, then trim them again (offset unchanged)
        c.keys[..., c.offset:c.offset + 16, :] = mx.ones((1, 4, 16, 64), mx.bfloat16)
    after = cert.d0(layers)
    d1 = cert.d1(before, after)
    # exactly one bit of one element: layer 1, keys, batch 0, head 2, token 10, dim 5 (a `...` index would select the
    # same element in all 4 heads, i.e. 4 bits on 4 pages)
    k = layers[1].keys
    host_before = np.array(k.view(mx.uint16))
    bits = k[0:1, 2:3, 10:11, 5:6].view(mx.uint16) ^ mx.array(1, mx.uint16)
    k[0:1, 2:3, 10:11, 5:6] = bits.view(mx.bfloat16)
    changed_bits = int(np.unpackbits((np.array(k.view(mx.uint16)) ^ host_before).view(np.uint8)).sum())
    after_flip = cert.d0(layers)
    flipped = compare_digests(before, after_flip)
    ka, kb = before.keyed(), after_flip.keyed()
    pages = sorted(p for p in set(ka) | set(kb) if ka.get(p) != kb.get(p))
    d2 = cert.d2(layers)
    return {"pages": int(before.table.shape[0]), "d1_append_trim_identical": d1["roundtrip_ok"],
            "one_bit_flip_changed_bits": changed_bits,
            "one_bit_flip_differing_pages": flipped["differing_pages"], "one_bit_flip_layers": flipped["differing_layers"],
            "one_bit_flip_page_keys": [list(p) for p in pages],
            "d2": d2, "ok": bool(d1["roundtrip_ok"] and changed_bits == 1 and flipped["differing_pages"] == 1
                                 and flipped["differing_layers"] == [1] and pages == [(1, 2, 0, KV_K)] and d2["ok"])}


def _dtype_view_check() -> dict:
    """The zero-copy `view(uint32)` path for bf16 / fp16 / fp32 / uint32 MLX arrays (and an odd bf16 length) equals
    the C99 digest of the same bits."""
    ref = cpu()
    pats = np.arange(65536, dtype=np.uint32)
    p16 = pats.astype(np.uint16)
    rng = np.random.default_rng(SELFTEST_SEED + 4)
    odd = rng.integers(0, 1 << 16, 1001, dtype=np.uint64).astype(np.uint16)
    cases = {"bfloat16": (mx.array(p16).view(mx.bfloat16), p16, DTYPE_TAG["bfloat16"]),
             "float16": (mx.array(p16).view(mx.float16), p16, DTYPE_TAG["float16"]),
             "float32": (mx.array(pats << np.uint32(16)).view(mx.float32), pats << np.uint32(16), DTYPE_TAG["float32"]),
             "uint32": (mx.array(pats), pats, DTYPE_TAG["uint32"]),
             "bfloat16_odd_1001": (mx.array(odd).view(mx.bfloat16), odd, DTYPE_TAG["bfloat16"])}
    out = {}
    for name, (arr, host, tag) in cases.items():
        g = hash_array(arr, 1, 2, 3, KV_K)
        w, t = numpy_words(host, tag)
        out[name] = g == ref.page_hash(w, 1, 2, 3, KV_K, t)
    return {"cases": out, "ok": all(out.values())}


def selftest() -> dict:
    """AIR check, CPU == GPU on 70 pages for 5 threadgroup sizes and both kernel paths, the pinned digests, 13
    negative controls on CPU and GPU, the dtype views, NEON == scalar ULP diff, and D0 / D1 / D2 on a small cache."""
    _need_gpu()
    t0 = time.time()
    ref = cpu()
    res: dict = {"device": str(mx.default_device()), "compiler": compiler_version(), "neon": ref.neon}
    res["air"] = air_check()
    words, table, names = selftest_pages()
    cpu_d = ref.hash_table(words, table)
    wmx = mx.array(words)
    grid = {}
    gpu_shas = set()
    for tg in TG_SIZES:
        for mode, bw in (("single_pass", BLOCK_WORDS * 8), ("two_pass", SELFTEST_MULTI_BLOCK)):
            g = gpu_hash_table(wmx, table, tg, bw)
            gpu_shas.add(_sha(g))
            grid[f"tg{tg}_{mode}"] = int(np.count_nonzero(g != cpu_d))
    in_sha = _input_sha(words, table)
    res["pages"] = {"n": int(table.shape[0]), "words": int(words.size), "all_16bit_patterns": names[:4],
                    "cpu_vs_gpu_word_diffs": grid, "input_sha256": in_sha, "digest_sha256_cpu": _sha(cpu_d),
                    "digest_sha256_gpu": sorted(gpu_shas),
                    "input_pinned_match": in_sha == INPUT_SHA256["selftest_pages"],
                    "pinned_match": (in_sha == INPUT_SHA256["selftest_pages"] and _sha(cpu_d) == GPU_SHA256["selftest_pages"]
                                     and gpu_shas == {GPU_SHA256["selftest_pages"]})}
    nwords, ntable, pairs = negative_control_pages()
    n_cpu = ref.hash_table(nwords, ntable)
    n_gpu = gpu_hash_table(mx.array(nwords), ntable)
    neg_cpu, neg_gpu = _negative_results(n_cpu, pairs), _negative_results(n_gpu, pairs)
    res["negative_controls"] = {"n": len(pairs), "caught_cpu": sum(neg_cpu.values()), "caught_gpu": sum(neg_gpu.values()),
                                "cpu_eq_gpu": bool(np.array_equal(n_cpu, n_gpu)), "detail": neg_gpu,
                                "input_sha256": _input_sha(nwords, ntable),
                                "digest_sha256_cpu": _sha(n_cpu), "digest_sha256_gpu": _sha(n_gpu),
                                "pinned_match": (_input_sha(nwords, ntable) == INPUT_SHA256["negative_controls"]
                                                 and _sha(n_cpu) == GPU_SHA256["negative_controls"]
                                                 and _sha(n_gpu) == GPU_SHA256["negative_controls"])}
    res["dtype_views"] = _dtype_view_check()
    res["ulp"] = _ulp_checks(ref)
    res["cache_api"] = _synthetic_cache_check(KVReplayCertifier())
    air_ok = res["air"].get("ok", False)
    res["summary"] = {
        "air_ok": air_ok,
        "cpu_eq_gpu": all(v == 0 for v in grid.values()),
        "pinned_ok": res["pages"]["pinned_match"] and res["negative_controls"]["pinned_match"],
        "negative_controls_caught": min(res["negative_controls"]["caught_cpu"], res["negative_controls"]["caught_gpu"]),
        "dtype_views_ok": res["dtype_views"]["ok"], "ulp_ok": res["ulp"]["ok"], "cache_api_ok": res["cache_api"]["ok"],
        "seconds": round(time.time() - t0, 2)}
    s = res["summary"]
    res["ok"] = bool(s["air_ok"] and s["cpu_eq_gpu"] and s["pinned_ok"] and s["negative_controls_caught"] == len(pairs)
                     and res["negative_controls"]["cpu_eq_gpu"] and s["dtype_views_ok"] and s["ulp_ok"]
                     and s["cache_api_ok"])
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="KV-ReplayProof: integer Metal page hash == C99, NEON ULP diff (self-test)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="live CPU == GPU self-test (default)")
    mode.add_argument("--cpu-only", action="store_true", help="no GPU: C99 digests vs the pinned Apple GPU digests")
    args = ap.parse_args(argv)
    if find_compiler() is None:
        print(json.dumps({"skipped": "no C compiler (set CC, or install clang / gcc)"}))
        return 2
    if args.cpu_only:
        from zeroulp.replay_proof import ReferenceBuildError

        try:
            result = cpu_only_check()
        except (ReferenceBuildError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"skipped": "C99 reference build failed"}))
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(result, indent=1))
        u = result["ulp"]
        sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: C99 page digests on {result['machine']} {result['system']} "
                         f"match the Apple GPU in {sum(c['match'] for c in result['cells'].values())}/{len(result['cells'])} "
                         f"cells, {result['negative_controls_caught']}/{len(NEGATIVE_CONTROLS)} negative controls caught, "
                         f"ULP diff NEON == scalar in {u['cases'] - u['neon_vs_scalar_diffs']}/{u['cases']} cases\n")
        return 0 if result["ok"] else 1
    if not load_mlx():
        print(json.dumps({"skipped": "no MLX / no Metal GPU (use --cpu-only)"}))
        return 2
    result = selftest()
    print(json.dumps(result, indent=1, default=str))
    s, a = result["summary"], result["air"]
    sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: integer Metal page hash == C99 on {result['pages']['n']} pages "
                     f"x {len(TG_SIZES)} threadgroup sizes x 2 paths ({sum(result['pages']['cpu_vs_gpu_word_diffs'].values())} "
                     f"word diffs), AIR fp instructions {a.get('fp_instructions_safe')}/{a.get('fp_instructions_fast')} "
                     f"(safe/fast-math), {s['negative_controls_caught']}/{result['negative_controls']['n']} negative controls "
                     f"caught, ULP diff NEON == scalar in {result['ulp']['cases'] - result['ulp']['neon_vs_scalar_diffs']}/"
                     f"{result['ulp']['cases']} cases, {s['seconds']} s\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
