"""SameText: bit-identical speculative sampling at temperature T > 0 on Apple silicon (MLX + Metal).

Speculative decoding with ANY draft produces Bit for Bit the same token stream as plain M = 1 sampling, also past
the 2048-token window and across the 4096-slot ring wrap-around. Four building blocks make that true:

1. `philox4x32_10`: the Philox-4x32-10 counter RNG (Salmon et al., SC'11) as a Metal function and as a NumPy reference
   in pure uint32 arithmetic (10 fixed rounds, integer only, so no rounding question arises at all).
2. A Gumbel-max sampler `token = argmax_v(logit_v * inv_T + G(seed, pos, v))`. The noise depends ONLY on
   `(seed, absolute position, vocab index)`, never on the batch, the batch row or the draft. `G = -log(-log(u))` is
   evaluated with a frozen fp32 formula (bit-level range reduction + fixed degree-9 polynomial, every multiply and
   add a separate correctly rounded IEEE operation, `fp contract(off)`, no library `log`), so the GPU and the NumPy
   reference produce the same bits. Ties go to the SMALLEST vocab index (a total order, so the reduction order of
   the GPU threads cannot change the winner).
3. A small deterministic target model (embedding, one sliding-window attention layer with GQA-8 and RoPE, gated
   output projection, residual, LM head). Every reduction runs in a fixed order that does not depend on the number
   of rows M, so a verify batch of M = gamma + 1 rows gives the same logit bits as M sequential single-token steps.
   Attention and the ring buffer are `zeroulp.rope_ring` (0-ULP RoPE + 4096-slot O(1) rollback ring, W = 2048).
4. Speculative decoding with Gumbel-max coupling: a draft token is accepted iff it equals the token the target
   samples at that position with the shared noise. On the first mismatch the ring is rolled back in O(1) (one
   integer) and the target's own token is emitted (correction, or the bonus token when all drafts match).

Scope: bit identity is measured for this fixed schedule on the GPU that ran it; the Lean file `lean/SameText.lean`
proves the ALGORITHMIC statement (batch-invariant verify + exact rollback + position-only sampler => identical
stream for every draft oracle). Neither is a proof about the Metal compiler or the GPU. The coupling idea (draft and
target share the Gumbel noise, so the draft is accepted iff both argmaxes agree) goes back to Daliri et al.,
arXiv:2408.07978; what is new here is the position-keyed noise, the frozen fp32 formula and the measured GPU == CPU
bit identity across the 2048 and 4096 boundaries.

Command line:
    python3 -B -m zeroulp.sametext --selftest      # live GPU self-test (under 1 s): JSON on stdout, PASS/FAIL on stderr
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from dataclasses import dataclass, field

import numpy as np

try:  # the NumPy references work without MLX; everything on the GPU needs it
    import mlx.core as mx
except ImportError:  # pragma: no cover - depends on the interpreter
    mx = None

U32 = 0xFFFFFFFF

# ======================================================================================
# 1. Philox-4x32-10
# ======================================================================================
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10

# Known-answer vectors of Random123 (kat_vectors, philox4x32 R = 10): counter, key, expected output.
PHILOX_KAT = (
    ((0x00000000, 0x00000000, 0x00000000, 0x00000000), (0x00000000, 0x00000000),
     (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF),
     (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
)

# Stream tags (third counter word): independent sub-streams of one seed.
STREAM_GUMBEL = 0x47554D42   # "GUMB": sampler noise, counter = (v // 4, position, tag, 0)
STREAM_DRAFT = 0x44524654    # "DRFT": draft-oracle coin flips
STREAM_ACCEPT = 0x41434350   # "ACCP": uniform for classic rejection sampling
STREAM_PROMPT = 0x50524D54   # "PRMT": synthetic prompt tokens


def philox4x32_10(c0, c1, c2, c3, k0, k1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy reference. Arguments are uint32 values or broadcastable arrays; returns four uint32 arrays."""
    arrs = np.broadcast_arrays(*(np.asarray(x, dtype=np.uint64) for x in (c0, c1, c2, c3, k0, k1)))
    c0, c1, c2, c3, k0, k1 = (a.copy() for a in arrs)
    for r in range(PHILOX_ROUNDS):
        if r:
            k0 = (k0 + PHILOX_W0) & U32
            k1 = (k1 + PHILOX_W1) & U32
        p0 = c0 * PHILOX_M0                 # < 2^64: exact in uint64
        p1 = c2 * PHILOX_M1
        hi0, lo0 = p0 >> 32, p0 & U32
        hi1, lo1 = p1 >> 32, p1 & U32
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return tuple(a.astype(np.uint32) for a in (c0, c1, c2, c3))


def split_seed(seed: int) -> tuple[int, int]:
    if not 0 <= int(seed) < (1 << 64):
        raise ValueError("seed must be a 64-bit unsigned integer")
    return int(seed) & U32, (int(seed) >> 32) & U32


_PHILOX_HEADER = """
inline uint4 st_philox4x32_10(uint4 c, uint2 k) {
    for (uint r = 0u; r < 10u; ++r) {
        if (r != 0u) { k.x += 0x9E3779B9u; k.y += 0xBB67AE85u; }
        uint lo0 = 0xD2511F53u * c.x;
        uint hi0 = metal::mulhi(0xD2511F53u, c.x);
        uint lo1 = 0xCD9E8D57u * c.z;
        uint hi1 = metal::mulhi(0xCD9E8D57u, c.z);
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    }
    return c;
}
"""

_PHILOX_RAW_SOURCE = """
uint i = thread_position_in_grid.x;
if (i >= cfg[0]) return;
uint4 c = uint4(ctr[4u * i], ctr[4u * i + 1u], ctr[4u * i + 2u], ctr[4u * i + 3u]);
uint4 r = st_philox4x32_10(c, uint2(key[2u * i], key[2u * i + 1u]));
out[4u * i] = r.x;
out[4u * i + 1u] = r.y;
out[4u * i + 2u] = r.z;
out[4u * i + 3u] = r.w;
"""

# ======================================================================================
# 2. Frozen fp32 log and Gumbel noise (identical formula on GPU and CPU)
# ======================================================================================
# log1p(f) = f + f^2 * Q(f) on f in [sqrt(1/2) - 1, sqrt(2) - 1]; Q fitted once in float64 (least squares on 4000
# Chebyshev nodes, degree 9), rounded once to fp32 and frozen as bit patterns. Max relative error of the polynomial
# 2.0e-9 (far below fp32 epsilon 6.0e-8); the fp32 evaluation adds a few ULP and is reported by `log_accuracy`.
LOG_Q_HEX = (0xBF000000, 0x3EAAAAA7, 0xBE7FFFFA, 0x3E4CD09B, 0xBE2AAFB0,
             0x3E11BEFE, 0xBDFE0220, 0x3DF16FD2, 0xBDEEBA0B, 0x3D8E2BEE)
LN2_HI_HEX = 0x3F317200   # 0.693145751953125 (few mantissa bits: e * LN2_HI is exact)
LN2_LO_HEX = 0x35BFBE8E   # ln 2 - LN2_HI rounded to fp32
SQRT2_BITS = 0x3FB504F3   # fp32(sqrt 2)


def _f32(h: int) -> np.float32:
    return np.array([h], dtype=np.uint32).view(np.float32)[0]


LOG_Q = tuple(_f32(h) for h in LOG_Q_HEX)
LN2_HI = _f32(LN2_HI_HEX)
LN2_LO = _f32(LN2_LO_HEX)


def log_f32(x: np.ndarray) -> np.ndarray:
    """Frozen fp32 natural log for positive normal fp32 inputs; every step one correctly rounded fp32 op."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    e = (bits >> 23).astype(np.int32) - 127
    mb = (bits & 0x007FFFFF) | 0x3F800000
    big = mb > SQRT2_BITS
    mb = np.where(big, mb - 0x00800000, mb).astype(np.uint32)
    e = e + big.astype(np.int32)
    f = mb.view(np.float32) - np.float32(1.0)        # exact (Sterbenz)
    q = np.full_like(f, LOG_Q[-1])
    for c in LOG_Q[-2::-1]:
        q = q * f
        q = q + c
    t = f * f
    s1 = t * q
    ef = e.astype(np.float32)
    s2 = ef * LN2_LO
    s3 = s1 + s2
    s4 = f + s3
    hi = ef * LN2_HI
    return hi + s4


def uniform_from_bits(w: np.ndarray) -> np.ndarray:
    """u = (2 * (w >> 9) + 1) * 2^-24: exact in fp32, never 0 and never 1 (2^23 distinct values)."""
    k = (np.asarray(w, dtype=np.uint32) >> 9).astype(np.uint32)
    return (2 * k + 1).astype(np.float32) * np.float32(2.0 ** -24)


def gumbel_from_uniform(u: np.ndarray) -> np.ndarray:
    a = log_f32(u)          # < 0
    c = log_f32(-a)         # -a in [5.96e-8, 16.64]: always a normal fp32
    return -c


def gumbel_float64(u: np.ndarray) -> np.ndarray:
    """Strict float64 reference (accuracy check only; the sampler never uses it)."""
    return -np.log(-np.log(np.asarray(u, dtype=np.float64)))


def _metal_hex(h: int) -> str:
    return f"as_type<float>(0x{h:08X}u)"


def _log_header() -> str:
    q = LOG_Q_HEX
    horner = [f"    float q = {_metal_hex(q[-1])};"]
    for h in q[-2::-1]:
        horner.append("    q = q * f;")
        horner.append(f"    q = q + {_metal_hex(h)};")
    return (
        "inline float st_log(float x) {\n"
        "    uint bits = as_type<uint>(x);\n"
        "    int e = int(bits >> 23u) - 127;\n"
        "    uint mb = (bits & 0x007FFFFFu) | 0x3F800000u;\n"
        f"    if (mb > 0x{SQRT2_BITS:08X}u) {{ mb -= 0x00800000u; e += 1; }}\n"
        "    float f = as_type<float>(mb) - 1.0f;\n"
        + "\n".join(horner) + "\n"
        "    float t = f * f;\n"
        "    float s1 = t * q;\n"
        "    float ef = float(e);\n"
        f"    float s2 = ef * {_metal_hex(LN2_LO_HEX)};\n"
        "    float s3 = s1 + s2;\n"
        "    float s4 = f + s3;\n"
        f"    float hi = ef * {_metal_hex(LN2_HI_HEX)};\n"
        "    return hi + s4;\n"
        "}\n"
        "inline float st_uniform(uint w) {\n"
        "    uint k = w >> 9u;\n"
        "    return float(2u * k + 1u) * 5.9604644775390625e-08f;\n"
        "}\n"
        "inline float st_gumbel(uint w) {\n"
        "    float a = st_log(st_uniform(w));\n"
        "    float c = st_log(-a);\n"
        "    return -c;\n"
        "}\n"
        "inline bool st_better(float s, uint i, float bs, uint bi, uint rev) {\n"
        "    if (i == 0xFFFFFFFFu) return false;\n"
        "    if (bi == 0xFFFFFFFFu) return true;\n"
        "    if (s > bs) return true;\n"
        "    if (s == bs) return rev != 0u ? (i > bi) : (i < bi);\n"
        "    return false;\n"
        "}\n"
    )


_HEADER = "#pragma METAL fp contract(off)\n" + _PHILOX_HEADER + _log_header()

_GUMBEL_SOURCE = """
uint b = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
uint M = cfg[0];
uint V = cfg[1];
if (t >= M || 4u * b >= V) return;
uint4 r = st_philox4x32_10(uint4(b, rowpos[t], cfg[4], 0u), uint2(cfg[2], cfg[3]));
out[t * V + 4u * b] = st_gumbel(r.x);
out[t * V + 4u * b + 1u] = st_gumbel(r.y);
out[t * V + 4u * b + 2u] = st_gumbel(r.z);
out[t * V + 4u * b + 3u] = st_gumbel(r.w);
"""

_SAMPLER_SOURCE = """
uint tid = thread_position_in_threadgroup.x;   // 0..255
uint t = threadgroup_position_in_grid.y;       // batch row
uint M = cfg[0];
uint V = cfg[1];
uint REV = cfg[5];
if (t >= M) return;                            // uniform per threadgroup
float inv_t = scal[0];
uint pos = rowpos[t];
float best_s = -INFINITY;
uint best_i = 0xFFFFFFFFu;
for (uint b = tid; 4u * b < V; b += 256u) {
    uint4 r = st_philox4x32_10(uint4(b, pos, cfg[4], 0u), uint2(cfg[2], cfg[3]));
    uint w[4] = {r.x, r.y, r.z, r.w};
    for (uint k = 0u; k < 4u; ++k) {
        uint v = 4u * b + k;
        float p = logits[t * V + v] * inv_t;
        float s = p + st_gumbel(w[k]);
        if (st_better(s, v, best_s, best_i, REV)) { best_s = s; best_i = v; }
    }
}
// The comparison is a strict total order on (score, index): any reduction tree gives the same winner.
for (ushort m = 16; m >= 1; m >>= 1) {
    float os = simd_shuffle_xor(best_s, m);
    uint oi = simd_shuffle_xor(best_i, m);
    if (st_better(os, oi, best_s, best_i, REV)) { best_s = os; best_i = oi; }
}
threadgroup float tg_s[8];
threadgroup uint tg_i[8];
uint sg = tid >> 5u;
if ((tid & 31u) == 0u) { tg_s[sg] = best_s; tg_i[sg] = best_i; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    float bs = tg_s[0];
    uint bi = tg_i[0];
    for (uint s = 1u; s < 8u; ++s) {
        if (st_better(tg_s[s], tg_i[s], bs, bi, REV)) { bs = tg_s[s]; bi = tg_i[s]; }
    }
    tok[t] = bi;
    score[t] = bs;
}
"""

# ======================================================================================
# 3. Deterministic linear algebra kernels for the target model (fixed order, independent of M)
# ======================================================================================
_LINEAR_SOURCE = """
#pragma METAL fp contract(off)
uint n = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
uint M = cfg[0];
uint K = cfg[1];
uint N = cfg[2];
if (n >= N || t >= M) return;
float acc = 0.0f;
for (uint k = 0u; k < K; ++k) {
    acc = metal::fma(a[t * K + k], w[k * N + n], acc);   // one sequential chain per output element
}
if (cfg[3] != 0u) { acc = res[t * N + n] + acc; }
out[t * N + n] = acc;
"""

_GATE_SOURCE = """
#pragma METAL fp contract(off)
uint i = thread_position_in_grid.x;
if (i >= cfg[0]) return;
float gv = g[i];
float den = 1.0f + metal::precise::exp(-gv);
out[i] = o[i] / den;
"""

_KERNELS: dict = {}


def _need_mlx() -> None:
    if mx is None:
        raise RuntimeError("MLX is not importable: GPU functions are unavailable")


def _kernel(name: str, inputs: list, outputs: list, source: str, header: str = ""):
    _need_mlx()
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=source, header=header,
            ensure_row_contiguous=True, compile_options={"math_mode": "safe"},
        )
    return _KERNELS[name]


# ---- GPU wrappers ----
def philox_gpu(counters: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """`counters [n, 4]`, `keys [n, 2]` uint32 -> `[n, 4]` uint32 computed by the Metal kernel."""
    counters = np.ascontiguousarray(counters, dtype=np.uint32)
    keys = np.ascontiguousarray(keys, dtype=np.uint32)
    n = int(counters.shape[0])
    out = _kernel("sametext_philox_raw", ["ctr", "key", "cfg"], ["out"], _PHILOX_RAW_SOURCE, _HEADER)(
        inputs=[mx.array(counters.reshape(-1)), mx.array(keys.reshape(-1)), mx.array([n], dtype=mx.uint32)],
        grid=(n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(4 * n,)], output_dtypes=[mx.uint32],
    )[0]
    mx.eval(out)
    return np.array(out).reshape(n, 4)


def _cfg(m: int, vocab: int, seed: int, stream: int, rev: bool) -> "mx.array":
    k0, k1 = split_seed(seed)
    return mx.array([m, vocab, k0, k1, stream, 1 if rev else 0], dtype=mx.uint32)


def gumbel_gpu(seed: int, positions: np.ndarray, vocab: int, stream: int = STREAM_GUMBEL) -> np.ndarray:
    pos = np.ascontiguousarray(positions, dtype=np.uint32)
    m = int(pos.shape[0])
    if vocab % 4:
        raise ValueError("vocab must be a multiple of 4")
    out = _kernel("sametext_gumbel", ["rowpos", "cfg"], ["out"], _GUMBEL_SOURCE, _HEADER)(
        inputs=[mx.array(pos), _cfg(m, vocab, seed, stream, False)],
        grid=(vocab // 4, m, 1), threadgroup=(min(256, vocab // 4), 1, 1),
        output_shapes=[(m, vocab)], output_dtypes=[mx.float32],
    )[0]
    mx.eval(out)
    return np.array(out)


def sample_gpu(logits: "mx.array", inv_t: np.float32, seed: int, positions: np.ndarray,
               reversed_tiebreak: bool = False, stream: int = STREAM_GUMBEL) -> tuple["mx.array", "mx.array"]:
    """Gumbel-max on the GPU. `logits [M, V]` fp32, row t uses absolute position `positions[t]`."""
    m, vocab = (int(x) for x in logits.shape)
    pos = np.ascontiguousarray(positions, dtype=np.uint32)
    if pos.shape != (m,) or vocab % 4 or logits.dtype != mx.float32:
        raise ValueError("expected fp32 logits [M, V] (V % 4 == 0) and M positions")
    tok, score = _kernel("sametext_gumbel_max", ["logits", "rowpos", "cfg", "scal"], ["tok", "score"],
                         _SAMPLER_SOURCE, _HEADER)(
        inputs=[logits, mx.array(pos), _cfg(m, vocab, seed, stream, reversed_tiebreak),
                mx.array(np.array([inv_t], dtype=np.float32))],
        grid=(256, m, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m,), (m,)], output_dtypes=[mx.uint32, mx.float32],
    )
    return tok, score


def gumbel_reference(seed: int, positions: np.ndarray, vocab: int, stream: int = STREAM_GUMBEL) -> np.ndarray:
    """NumPy reference of the noise `[M, V]` fp32."""
    k0, k1 = split_seed(seed)
    b = np.arange(vocab // 4, dtype=np.uint32)[None, :]
    pos = np.asarray(positions, dtype=np.uint32)[:, None]
    w = np.stack(philox4x32_10(b, pos, stream, 0, k0, k1), axis=-1).reshape(pos.shape[0], vocab)
    return gumbel_from_uniform(uniform_from_bits(w))


def sample_reference(logits: np.ndarray, inv_t: np.float32, seed: int, positions: np.ndarray,
                     reversed_tiebreak: bool = False, stream: int = STREAM_GUMBEL) -> dict:
    """NumPy reference of the sampler: tokens, winning score, number of exact ties at the maximum per row."""
    logits = np.asarray(logits, dtype=np.float32)
    g = gumbel_reference(seed, positions, logits.shape[1], stream)
    s = (logits * np.float32(inv_t)) + g
    best = s.max(axis=1)
    hit = s == best[:, None]
    if reversed_tiebreak:
        tok = s.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1)
    else:
        tok = np.argmax(hit, axis=1)
    return {"tok": tok.astype(np.uint32), "score": s[np.arange(s.shape[0]), tok].astype(np.float32),
            "n_ties": hit.sum(axis=1).astype(np.int64)}


def inv_temperature(temperature: float) -> np.float32:
    """1/T computed once in float64 and rounded once to fp32; the GPU and the CPU get the same bits."""
    if not temperature > 0:
        raise ValueError("temperature must be > 0")
    return np.float32(1.0 / float(temperature))


def log_accuracy(n: int = 1 << 20, seed: int = 7301) -> dict:
    """Frozen fp32 log and Gumbel against float64 `np.log` on uniform inputs from Philox."""
    c = np.arange(n // 4, dtype=np.uint32)
    k0, k1 = split_seed(seed)
    w = np.stack(philox4x32_10(c, 0, STREAM_GUMBEL, 0, k0, k1), axis=-1).reshape(-1)
    u = uniform_from_bits(w)
    lf = log_f32(u).astype(np.float64)
    l64 = np.log(u.astype(np.float64))
    rel = np.abs(lf - l64) / np.abs(l64)
    g32 = gumbel_from_uniform(u).astype(np.float64)
    g64 = gumbel_float64(u)
    # edge inputs: smallest/largest uniform and powers of two around 1
    edge = np.array([2.0 ** -24, 1 - 2.0 ** -24, 0.5, 0.25, 0.70710677, 0.70710683, 1.4142135, 1.4142137, 16.6355],
                    dtype=np.float32)
    rel_edge = np.abs(log_f32(edge).astype(np.float64) - np.log(edge.astype(np.float64)))
    rel_edge = rel_edge / np.maximum(np.abs(np.log(edge.astype(np.float64))), 1e-300)
    return {"n": int(u.size), "log_max_rel_err": float(rel.max()), "log_edge_max_rel_err": float(rel_edge.max()),
            "gumbel_max_abs_err": float(np.abs(g32 - g64).max()), "gumbel_range": [float(g32.min()), float(g32.max())]}


# ======================================================================================
# 4. ZeroULP rope_ring (0-ULP RoPE + 4096-slot rollback ring)
# ======================================================================================
def load_rope_ring():
    """Import `zeroulp.rope_ring` lazily, so the NumPy references work on machines without MLX."""
    _need_mlx()
    return importlib.import_module("zeroulp.rope_ring")


# ======================================================================================
# 5. Target model: 1 attention layer + LM head, every reduction batch-invariant
# ======================================================================================
@dataclass(frozen=True)
class TargetConfig:
    d_model: int = 256
    vocab: int = 1024
    nqh: int = 8            # GQA-8, head_dim 64 (fixed by rope_ring)
    nkvh: int = 1
    window: int = 2048
    w_ring: int = 4096
    q_scale: float = 1.0
    eps: float = 1e-5
    lm_scale: float = 2.5   # logit standard deviation is roughly lm_scale * rms(h)
    model_seed: int = 7_300_001
    prompt_seed: int = 7_300_002
    tie_probe: bool = False  # LM-head columns v and v + V/2 identical (negative control `reversed_tiebreak`)

    @property
    def width(self) -> int:
        return (2 * self.nqh + 2 * self.nkvh) * 64


class TargetModel:
    """Tiny deterministic LM over rope_ring's 0-ULP RoPE + ring-buffer attention."""

    def __init__(self, cfg: TargetConfig = TargetConfig()):
        _need_mlx()
        self.cfg = cfg
        self.rr = load_rope_ring()
        rng = np.random.default_rng(cfg.model_seed)
        d, v = cfg.d_model, cfg.vocab

        def normal(shape, scale):
            return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)

        emb = normal((v, d), 1.0)
        w_qkvg = normal((d, cfg.width), 1.0 / np.sqrt(d))
        w_o = normal((cfg.nqh * 64, d), 1.0 / np.sqrt(cfg.nqh * 64))
        w_lm = normal((d, v), cfg.lm_scale / np.sqrt(d))
        if cfg.tie_probe:
            w_lm[:, v // 2:] = w_lm[:, :v // 2]
        self.weights_sha256 = hashlib.sha256(b"".join(a.tobytes() for a in (emb, w_qkvg, w_o, w_lm))).hexdigest()
        self.emb_np = emb
        self.emb, self.w_qkvg, self.w_o, self.w_lm = (mx.array(a) for a in (emb, w_qkvg, w_o, w_lm))
        self._dummy = mx.zeros((1,), dtype=mx.float32)
        self._snapshots: dict = {}

    # ---- deterministic kernels ----
    def linear(self, a: "mx.array", w: "mx.array", res: "mx.array | None" = None) -> "mx.array":
        m, k = (int(x) for x in a.shape)
        n = int(w.shape[1])
        cfg = mx.array([m, k, n, 0 if res is None else 1], dtype=mx.uint32)
        return _kernel("sametext_det_linear", ["a", "w", "res", "cfg"], ["out"], _LINEAR_SOURCE)(
            inputs=[a, w, self._dummy if res is None else res, cfg], grid=(n, m, 1), threadgroup=(min(256, n), 1, 1),
            output_shapes=[(m, n)], output_dtypes=[mx.float32],
        )[0]

    def gate(self, o: "mx.array", g: "mx.array") -> "mx.array":
        n = int(o.size)
        return _kernel("sametext_det_gate", ["o", "g", "cfg"], ["out"], _GATE_SOURCE)(
            inputs=[o, g, mx.array([n], dtype=mx.uint32)], grid=(n, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[tuple(o.shape)], output_dtypes=[mx.float32],
        )[0]

    def prompt(self, length: int) -> np.ndarray:
        k0, k1 = split_seed(self.cfg.prompt_seed)
        w = philox4x32_10(np.arange(length, dtype=np.uint32), 0, STREAM_PROMPT, 0, k0, k1)[0]
        return (w % np.uint32(self.cfg.vocab)).astype(np.uint32)

    def _qk(self, tokens: np.ndarray, p0: int):
        x = self.emb[mx.array(np.asarray(tokens, dtype=np.uint32))]
        qkvg = self.linear(x, self.w_qkvg)
        q, kn, vn, g = self.rr.det_qk_norm_rope_split(qkvg, self.cfg.nqh, self.cfg.nkvh, self.cfg.q_scale,
                                                      self.cfg.eps, p0)
        return x, q, kn, vn, g

    def forward(self, ring, tokens: np.ndarray, unguarded: bool = False):
        """Rows `tokens[t]` on positions `ring.pos + t` -> (logits [M, V] fp32, k_new, v_new). Does not write."""
        m = len(tokens)
        x, q, kn, vn, g = self._qk(tokens, ring.pos)
        o = self.rr.det_sdpa_sliding_ring(q, ring, kn, vn, unguarded=unguarded)
        y = self.gate(o.reshape(m, self.cfg.nqh * 64), g.reshape(m, self.cfg.nqh * 64))
        h = self.linear(y, self.w_o, res=x)
        logits = self.linear(h, self.w_lm)
        return logits, kn, vn

    def ring_after_prompt(self, length: int, w_ring: int | None = None):
        """Fresh ring holding positions 0..length-2 of the prompt (the last prompt token is the pending token)."""
        w_ring = self.cfg.w_ring if w_ring is None else w_ring
        key = (length, w_ring)
        if key not in self._snapshots:
            toks = self.prompt(length)
            ring = self.rr.RingKVCache(self.cfg.nkvh, w_ring=w_ring, window=self.cfg.window, pos=0)
            while ring.pos < length - 1:
                m = min(512, length - 1 - ring.pos)
                _x, _q, kn, vn, _g = self._qk(toks[ring.pos:ring.pos + m], ring.pos)
                ring.accept(kn, vn, m)
                mx.eval(ring.k_ring, ring.v_ring)
            self._snapshots[key] = ring.snapshot()
        return self.rr.RingKVCache.from_snapshot(self._snapshots[key], window=self.cfg.window)


# ======================================================================================
# 6. Decoding: autoregressive M = 1 and speculative with Gumbel-max coupling
# ======================================================================================
FAULTS = ("batch_dependent_rng", "no_rollback", "noisy_logits", "wrong_seed", "reversed_tiebreak")
NOISE_REL = 1e-4


@dataclass
class DecodeResult:
    tokens: list = field(default_factory=list)
    logit_sha: list = field(default_factory=list)   # SHA-256 of the fp32 logit row that produced each token
    rounds: int = 0
    accepted_drafts: int = 0
    rollbacks: int = 0
    rollback_ring_writes: int = 0
    rollback_changed_only_pos: bool = True
    cpu_token_diffs: int = 0
    cpu_score_bit_diffs: int = 0
    rows_cpu_checked: int = 0
    rows_with_ties: int = 0

    def stream_sha256(self, n: int | None = None) -> str:
        t = self.tokens if n is None else self.tokens[:n]
        return hashlib.sha256(np.asarray(t, dtype="<u4").tobytes()).hexdigest()


def _row_sha(logits_np: np.ndarray, t: int) -> str:
    return hashlib.sha256(np.ascontiguousarray(logits_np[t]).tobytes()).hexdigest()


def _cpu_check(res: DecodeResult, logits_np, inv_t, seed, pos, tok_np, score_np, rev) -> None:
    ref = sample_reference(logits_np, inv_t, seed, pos, reversed_tiebreak=rev)
    res.cpu_token_diffs += int(np.count_nonzero(ref["tok"] != tok_np))
    res.cpu_score_bit_diffs += int(np.count_nonzero(ref["score"].view(np.uint32) != score_np.view(np.uint32)))
    res.rows_cpu_checked += int(tok_np.shape[0])
    res.rows_with_ties += int(np.count_nonzero(ref["n_ties"] > 1))


def autoregressive_decode(model: TargetModel, seed: int, temperature: float, n_tokens: int = 64,
                          prompt_len: int = 2040, cpu_check: bool = False) -> DecodeResult:
    """Plain sampling, one token per step (M = 1). Token at position p uses Gumbel noise (seed, p)."""
    inv_t = inv_temperature(temperature)
    ring = model.ring_after_prompt(prompt_len)
    pending = int(model.prompt(prompt_len)[-1])
    res = DecodeResult()
    while len(res.tokens) < n_tokens:
        p = ring.pos                                   # position of the pending token
        logits, kn, vn = model.forward(ring, np.array([pending], dtype=np.uint32))
        pos = np.array([p + 1], dtype=np.uint32)
        tok, score = sample_gpu(logits, inv_t, seed, pos)
        mx.eval(logits, tok, score, kn, vn)
        ring.accept(kn, vn, 1)
        logits_np, tok_np, score_np = np.array(logits), np.array(tok), np.array(score)
        if cpu_check:
            _cpu_check(res, logits_np, inv_t, seed, pos, tok_np, score_np, False)
        pending = int(tok_np[0])
        res.tokens.append(pending)
        res.logit_sha.append(_row_sha(logits_np, 0))
        res.rounds += 1
    return res


def speculative_decode(model: TargetModel, seed: int, temperature: float, draft_oracle, gamma: int = 16,
                       n_tokens: int = 64, prompt_len: int = 2040, w_ring: int | None = None,
                       fault: str | None = None, cpu_check: bool = False) -> DecodeResult:
    """Speculative decoding with Gumbel-max coupling.

    Per round: verify block `[pending, d_1 .. d_gamma]` (M = gamma + 1 rows, positions P .. P + gamma) in ONE forward
    pass; row t is sampled with the noise of the absolute position P + t + 1; the first j drafts that equal the
    sampled tokens are accepted, the sampled token of row j is emitted as correction / bonus token; all M KV rows are
    written (`commit_all`) and the ring is rolled back in O(1) to P + j + 1. `draft_oracle(p_first, gamma, history)`
    may return ANY tokens. `fault` switches on one negative control (see FAULTS)."""
    if fault not in (None,) + FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    inv_t = inv_temperature(temperature)
    ring = model.ring_after_prompt(prompt_len, w_ring)
    unguarded = ring.w_ring < model.cfg.window + gamma   # only the ring_2048 control runs outside R1/R2
    pending = int(model.prompt(prompt_len)[-1])
    p_tok = ring.pos                                     # stream position of the pending token
    sample_seed = seed + 1 if fault == "wrong_seed" else seed
    rev = fault == "reversed_tiebreak"
    rows_consumed = 0
    res = DecodeResult()
    noise_rng = np.random.default_rng(7_399_001)
    while len(res.tokens) < n_tokens:
        drafts = [int(d) % model.cfg.vocab for d in draft_oracle(p_tok + 1, gamma, list(res.tokens))]
        if len(drafts) != gamma:
            raise ValueError("draft oracle must return exactly gamma tokens")
        block = np.array([pending] + drafts, dtype=np.uint32)
        m = gamma + 1
        logits, kn, vn = model.forward(ring, block, unguarded=unguarded)
        if fault == "noisy_logits":
            ln = np.array(logits)
            z = noise_rng.standard_normal(ln.shape, dtype=np.float32)
            logits = mx.array(ln + ln * (np.float32(NOISE_REL) * z))
        if fault == "batch_dependent_rng":
            pos = (prompt_len + rows_consumed + np.arange(m)).astype(np.uint32)   # stateful per-row stream
        else:
            pos = (p_tok + 1 + np.arange(m)).astype(np.uint32)                   # absolute positions
        rows_consumed += m
        tok, score = sample_gpu(logits, inv_t, sample_seed, pos, reversed_tiebreak=rev)
        mx.eval(logits, tok, score, kn, vn)
        logits_np, tok_np, score_np = np.array(logits), np.array(tok), np.array(score)
        if cpu_check:
            _cpu_check(res, logits_np, inv_t, sample_seed, pos, tok_np, score_np, rev)
        j = 0
        while j < gamma and drafts[j] == int(tok_np[j]):
            j += 1
        p_block = ring.pos
        ring.commit_all(kn, vn)
        if fault != "no_rollback":
            before = (ring.n_writes, id(ring.k_ring), id(ring.v_ring))
            ring.rollback(p_block + j + 1, unguarded=unguarded)
            after = (ring.n_writes, id(ring.k_ring), id(ring.v_ring))
            res.rollback_ring_writes += after[0] - before[0]
            res.rollback_changed_only_pos &= before[1:] == after[1:] and ring.pos == p_block + j + 1
        res.rounds += 1
        res.accepted_drafts += j
        res.rollbacks += int(j < gamma)
        for t in range(j + 1):
            res.tokens.append(int(tok_np[t]))
            res.logit_sha.append(_row_sha(logits_np, t))
        pending = int(tok_np[j])
        p_tok += j + 1
    del res.tokens[n_tokens:]
    del res.logit_sha[n_tokens:]
    return res


def make_draft_oracle(reference: list, quality: float, vocab: int, prompt_len: int, seed: int = 7_300_303):
    """Draft = the true token with probability `quality` (coin from Philox, position only), otherwise a token that
    is guaranteed to be wrong (0 % = adversarial). Beyond the reference: arbitrary tokens."""
    k0, k1 = split_seed(seed)
    thr = int(round(float(quality) * 4294967296.0))

    def oracle(p_first: int, gamma: int, _history: list) -> list:
        pos = np.arange(p_first, p_first + gamma, dtype=np.uint64)
        w = philox4x32_10(pos.astype(np.uint32), 0, STREAM_DRAFT, 0, k0, k1)
        coin, alt = w[0].astype(np.uint64), w[1]
        out = []
        for i, p in enumerate(pos.tolist()):
            k = p - prompt_len                               # index into the generated stream
            if 0 <= k < len(reference):
                true = int(reference[k])
                out.append(true if int(coin[i]) < thr else (true + 1 + int(alt[i]) % (vocab - 1)) % vocab)
            else:
                out.append(int(alt[i]) % vocab)
        return out

    return oracle


# ======================================================================================
# 7. Acceptance-rate benchmark: Gumbel-max coupling vs classic rejection sampling
# ======================================================================================
def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p, np.float64) - np.asarray(q, np.float64)).sum())


def gumbel_coupling_exact(p: np.ndarray, q: np.ndarray) -> float:
    """P(argmax(log p + G) == argmax(log q + G)) = sum_i 1 / sum_j max(p_j / p_i, q_j / q_i) (float64)."""
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    ok = (p > 0) & (q > 0)
    p, q = p[ok], q[ok]
    r = np.maximum(p[None, :] / p[:, None], q[None, :] / q[:, None])
    return float((1.0 / r.sum(axis=1)).sum())


def controlled_pair(tv: float, vocab: int = 1024, seed: int = 7_300_404, logit_std: float = 2.5):
    """Target p (softmax of Gaussian logits) and draft q = (1 - lam) p + lam * perm(p) with TV(p, q) == tv."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(vocab) * logit_std
    p = np.exp(z - z.max())
    p /= p.sum()
    r = p[rng.permutation(vocab)]
    tv_pr = tv_distance(p, r)
    lam = tv / tv_pr
    if not 0 < lam <= 1:
        raise ValueError(f"cannot reach TV {tv} (TV(p, perm p) = {tv_pr:.3f})")
    q = (1 - lam) * p + lam * r
    return p, q


def acceptance_benchmark(tv_levels=(0.05, 0.15, 0.30, 0.50), n: int = 20_000, seeds=(73_001, 73_002, 73_003),
                         vocab: int = 1024, gamma: int = 16, chunk: int = 4096) -> dict:
    """Same draft token y ~ q (Gumbel-max with the shared noise) for both methods:
       Gumbel coupling accepts iff y == argmax(log p + G); rejection sampling accepts iff u < p(y) / q(y)."""
    rows = []
    for tv in tv_levels:
        p, q = controlled_pair(tv, vocab)
        lp = mx.array(np.log(p).astype(np.float32)[None, :])
        lq = mx.array(np.log(q).astype(np.float32)[None, :])
        exact = gumbel_coupling_exact(p, q)
        tv_real = tv_distance(p, q)
        for seed in seeds:
            match = acc = 0
            for s in range(0, n, chunk):
                m = min(chunk, n - s)
                pos = np.arange(s, s + m, dtype=np.uint32)
                x, _ = sample_gpu(mx.broadcast_to(lp, (m, vocab)), np.float32(1.0), seed, pos)
                y, _ = sample_gpu(mx.broadcast_to(lq, (m, vocab)), np.float32(1.0), seed, pos)
                mx.eval(x, y)
                xn, yn = np.array(x), np.array(y)
                match += int(np.count_nonzero(xn == yn))
                k0, k1 = split_seed(seed)
                w = philox4x32_10(pos, 0, STREAM_ACCEPT, 0, k0, k1)[0]
                u = (w.astype(np.float64) + 0.5) / 4294967296.0
                acc += int(np.count_nonzero(u < np.minimum(1.0, p[yn] / q[yn])))
            rows.append({"tv": tv, "tv_realised": tv_real, "seed": seed, "n": n,
                         "gumbel_match_rate": match / n, "rejection_accept_rate": acc / n,
                         "theory_rejection": 1 - tv_real, "theory_gumbel_exact": exact,
                         "lower_bound": (1 - tv_real) / (1 + tv_real)})
    summary = []
    for tv in tv_levels:
        rs = [r for r in rows if r["tv"] == tv]
        g = float(np.mean([r["gumbel_match_rate"] for r in rs]))
        a = float(np.mean([r["rejection_accept_rate"] for r in rs]))
        nn = sum(r["n"] for r in rs)
        r0 = rs[0]

        def toks(alpha):  # expected tokens per verify round with gamma drafts (Leviathan et al., eq. 1)
            return (1 - alpha ** (gamma + 1)) / (1 - alpha) if alpha < 1 else gamma + 1.0

        summary.append({
            "tv": tv, "n_total": nn, "gumbel_match_rate": g, "rejection_accept_rate": a,
            "difference_gumbel_minus_rejection": g - a, "relative_gap": (a - g) / a if a else None,
            "theory_rejection": r0["theory_rejection"], "theory_gumbel_exact": r0["theory_gumbel_exact"],
            "lower_bound": r0["lower_bound"], "se_gumbel": float(np.sqrt(max(g * (1 - g), 1e-12) / nn)),
            "se_rejection": float(np.sqrt(max(a * (1 - a), 1e-12) / nn)),
            "tokens_per_round_gumbel": toks(g), "tokens_per_round_rejection": toks(a),
            "kill_threshold_crossed": bool(g < 0.75 * a),
        })
    return {"rows": rows, "summary": summary, "gamma": gamma, "vocab": vocab}


# ======================================================================================
# 8. Building blocks of the measurement
# ======================================================================================
def philox_bit_identity(n_draws: int = 1_000_000, seed: int = 7_300_505) -> dict:
    """GPU vs NumPy on `n_draws` uint32 words (random + structured counters and keys) plus the Random123 KATs."""
    n = (n_draws + 3) // 4
    rng = np.random.default_rng(seed)
    ctr = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    key = rng.integers(0, 1 << 32, size=(n, 2), dtype=np.uint64).astype(np.uint32)
    half = n // 2                                    # second half: the sampler's own counter layout
    ctr[half:, 0] = np.arange(n - half, dtype=np.uint32) % 256
    ctr[half:, 1] = (np.arange(n - half, dtype=np.uint32) // 256) + 2000
    ctr[half:, 2] = STREAM_GUMBEL
    ctr[half:, 3] = 0
    gpu = philox_gpu(ctr, key)
    cpu = np.stack(philox4x32_10(ctr[:, 0], ctr[:, 1], ctr[:, 2], ctr[:, 3], key[:, 0], key[:, 1]), axis=-1)
    kat_c = np.array([k[0] for k in PHILOX_KAT], dtype=np.uint32)
    kat_k = np.array([k[1] for k in PHILOX_KAT], dtype=np.uint32)
    kat_e = np.array([k[2] for k in PHILOX_KAT], dtype=np.uint32)
    kat_cpu = np.stack(philox4x32_10(*kat_c.T, *kat_k.T), axis=-1)
    kat_gpu = philox_gpu(kat_c, kat_k)
    return {"n_uint32": int(gpu.size), "bit_diffs_words": int(np.count_nonzero(gpu != cpu)),
            "bit_diffs_bits": int(np.unpackbits((gpu ^ cpu).view(np.uint8)).sum()),
            "gpu_sha256": hashlib.sha256(gpu.tobytes()).hexdigest(),
            "cpu_sha256": hashlib.sha256(cpu.tobytes()).hexdigest(),
            "kat_cpu_ok": bool(np.array_equal(kat_cpu, kat_e)), "kat_gpu_ok": bool(np.array_equal(kat_gpu, kat_e))}


def sampler_bit_identity(model: TargetModel | None = None, temperatures=(0.5, 0.8, 1.2), batch_sizes=(1, 5, 17),
                         n_rows: int = 1020, p0: int = 2040, seed: int = 7_300_606, vocab: int = 1024) -> dict:
    """Gumbel-max on the GPU in batches of M rows vs M = 1 vs the NumPy reference (tokens, score bits, noise bits).

    Rows: Gaussian logits (std 2.5) plus 1/6 constructed tie rows (duplicated logits, saturating scale)."""
    rng = np.random.default_rng(seed)
    logits = (rng.standard_normal((n_rows, vocab), dtype=np.float32) * np.float32(2.5)).astype(np.float32)
    tie_rows = np.arange(0, n_rows, 6)
    logits[tie_rows, vocab // 2:] = logits[tie_rows, :vocab // 2]
    logits[tie_rows] *= np.float32(2.0 ** 34)        # |G| < 17 is absorbed: exact ties between v and v + V/2
    positions = (p0 + np.arange(n_rows)).astype(np.uint32)
    g_gpu = gumbel_gpu(seed, positions, vocab)
    g_cpu = gumbel_reference(seed, positions, vocab)
    out = {"n_rows": n_rows, "vocab": vocab, "noise_values": int(g_gpu.size),
           "noise_bit_diffs": int(np.count_nonzero(g_gpu.view(np.uint32) != g_cpu.view(np.uint32))), "configs": {}}
    lm = mx.array(logits)
    for temp in temperatures:
        inv_t = inv_temperature(temp)
        ref = sample_reference(logits, inv_t, seed, positions)
        ref_rev = sample_reference(logits, inv_t, seed, positions, reversed_tiebreak=True)
        m1_tok = None
        for m in batch_sizes:
            toks, scores = [], []
            for s in range(0, n_rows, m):
                tk, sc = sample_gpu(lm[s:s + m], inv_t, seed, positions[s:s + m])
                toks.append(tk)
                scores.append(sc)
            mx.eval(*toks, *scores)
            tok = np.concatenate([np.array(x) for x in toks])
            sco = np.concatenate([np.array(x) for x in scores])
            if m == 1:
                m1_tok, m1_sco = tok, sco
            out["configs"][f"T{temp}_M{m}"] = {
                "gpu_vs_cpu_token_diffs": int(np.count_nonzero(tok != ref["tok"])),
                "gpu_vs_cpu_score_bit_diffs": int(np.count_nonzero(sco.view(np.uint32) != ref["score"].view(np.uint32))),
                "batch_vs_m1_token_diffs": int(np.count_nonzero(tok != m1_tok)),
                "batch_vs_m1_score_bit_diffs": int(np.count_nonzero(sco.view(np.uint32) != m1_sco.view(np.uint32))),
            }
        rt, _ = sample_gpu(lm, inv_t, seed, positions, reversed_tiebreak=True)
        rt = np.array(rt)
        out["configs"][f"T{temp}_tiebreak"] = {
            "tie_rows": int(tie_rows.size), "rows_with_ties_cpu": int(np.count_nonzero(ref["n_ties"] > 1)),
            "reversed_gpu_vs_cpu_token_diffs": int(np.count_nonzero(rt != ref_rev["tok"])),
            "reversed_vs_smallest_index_token_diffs": int(np.count_nonzero(rt != ref["tok"])),
            "smallest_index_rule_holds": bool(np.all(ref["tok"][tie_rows] < vocab // 2)),
        }
    return out


def model_batch_invariance(model: TargetModel, prompt_len: int, n_tok: int = 34, batch_sizes=range(1, 18)) -> dict:
    """Logit bits of fully accepted blocks of size M vs M = 1 from the same ring state."""
    toks = model.prompt(prompt_len + n_tok)[prompt_len - 1:prompt_len - 1 + n_tok]

    def run(m):
        ring = model.ring_after_prompt(prompt_len)
        rows = []
        for s in range(0, n_tok, m):
            blk = toks[s:s + m]
            lg, kn, vn = model.forward(ring, blk)
            mx.eval(lg, kn, vn)
            ring.accept(kn, vn, len(blk))
            rows.append(np.array(lg))
        return np.concatenate(rows).view(np.uint32)

    ref = run(1)
    diffs = {f"M{m}": int(np.count_nonzero(run(m) != ref)) for m in batch_sizes if m != 1}
    return {"prompt_len": prompt_len, "n_tok": n_tok, "logit_values": int(ref.size), "bit_diffs": diffs,
            "total_bit_diffs": int(sum(diffs.values()))}


def compare_runs(ref: DecodeResult, test: DecodeResult, n_tokens: int) -> dict:
    a, b = ref.tokens[:n_tokens], test.tokens[:n_tokens]
    diff = [i for i in range(min(len(a), len(b))) if a[i] != b[i]] + list(range(min(len(a), len(b)), max(len(a), len(b))))
    ldiff = sum(1 for x, y in zip(ref.logit_sha[:n_tokens], test.logit_sha[:n_tokens]) if x != y)
    return {"sha_ref": ref.stream_sha256(n_tokens), "sha_test": test.stream_sha256(n_tokens),
            "identical": ref.stream_sha256(n_tokens) == test.stream_sha256(n_tokens),
            "token_diffs": len(diff), "first_diff": diff[0] if diff else None, "logit_row_diffs": int(ldiff)}


GRID_L = (2040, 4090)
GRID_T = (0.5, 0.8, 1.2)
GRID_Q = (0.0, 0.5, 0.9, 1.0)
NEGATIVE_CONTROLS = ("neg_batch_dependent_rng", "neg_no_rollback", "neg_ring_2048", "neg_noisy_logits",
                     "neg_wrong_seed", "neg_reversed_tiebreak")
TIE_PROBE_T = 2.0 ** -30   # inv_T = 2^30: Gumbel noise is absorbed, duplicated LM-head columns tie exactly
# Power of `neg_noisy_logits`: relative 1e-4 logit noise flips a sampled token with probability ~3.7e-4 per row
# (measured on 58,140 model rows per temperature before the freeze). 24 x 64 tokens alone give only ~43 % power,
# so the control additionally runs two long streams; expected flips ~ 24,576 * 3.7e-4 ~ 9, P(0 flips) < 1e-4.
NOISE_LONG_RUNS = ((2040, 0.8, 0.5), (4090, 0.8, 0.5))
NOISE_LONG_TOKENS = 12_288
NOISE_FLIP_RATE_MEASURED = 3.7e-4


def end_to_end(seed: int = 7_300_707, gamma: int = 16, n_tokens: int = 64, grid_l=GRID_L, grid_t=GRID_T,
               grid_q=GRID_Q, controls=NEGATIVE_CONTROLS, cfg: TargetConfig = TargetConfig(), log=None,
               noise_long_runs=NOISE_LONG_RUNS, noise_long_tokens: int = NOISE_LONG_TOKENS) -> dict:
    """The 24 main runs (spec vs autoregressive) and the 6 negative controls."""
    model = TargetModel(cfg)
    runs, refs = {}, {}
    for L in grid_l:
        for T in grid_t:
            ref = autoregressive_decode(model, seed, T, n_tokens, L, cpu_check=True)
            refs[(L, T)] = ref
            for q in grid_q:
                orc = make_draft_oracle(ref.tokens, q, cfg.vocab, L)
                sp = speculative_decode(model, seed, T, orc, gamma, n_tokens, L, cpu_check=True)
                c = compare_runs(ref, sp, n_tokens)
                c.update(rounds=sp.rounds, accepted_drafts=sp.accepted_drafts, rollbacks=sp.rollbacks,
                         rollback_ring_writes=sp.rollback_ring_writes, rollback_changed_only_pos=sp.rollback_changed_only_pos,
                         acceptance_rate=sp.accepted_drafts / max(1, sp.rounds * gamma),
                         gpu_cpu_token_diffs=sp.cpu_token_diffs + ref.cpu_token_diffs,
                         gpu_cpu_score_bit_diffs=sp.cpu_score_bit_diffs + ref.cpu_score_bit_diffs,
                         rows_cpu_checked=sp.rows_cpu_checked + ref.rows_cpu_checked,
                         rows_with_ties=sp.rows_with_ties + ref.rows_with_ties,
                         positions=[L, L + n_tokens - 1])
                runs[f"L{L}_T{T}_Q{int(round(q * 100))}"] = c
                if log:
                    log(f"main L={L} T={T} q={q}: identical={c['identical']} rounds={c['rounds']}")
    neg = {}
    for name in controls:
        fault = name[4:] if name not in ("neg_ring_2048",) else None
        per = {}
        if name == "neg_reversed_tiebreak":
            pmodel = TargetModel(TargetConfig(**{**cfg.__dict__, "tie_probe": True}))
            for L in grid_l:
                pref = autoregressive_decode(pmodel, seed, TIE_PROBE_T, n_tokens, L, cpu_check=True)
                for q in grid_q:
                    orc = make_draft_oracle(pref.tokens, q, cfg.vocab, L)
                    good = speculative_decode(pmodel, seed, TIE_PROBE_T, orc, gamma, n_tokens, L)
                    bad = speculative_decode(pmodel, seed, TIE_PROBE_T, orc, gamma, n_tokens, L, fault=fault)
                    cg, cb = compare_runs(pref, good, n_tokens), compare_runs(pref, bad, n_tokens)
                    per[f"L{L}_Q{int(round(q * 100))}"] = {
                        "token_diffs": cb["token_diffs"], "logit_row_diffs": cb["logit_row_diffs"],
                        "probe_positive_control_identical": cg["identical"],
                        "probe_rows_with_ties": pref.rows_with_ties, "probe_rows_checked": pref.rows_cpu_checked}
        else:
            for (L, T), ref in refs.items():
                for q in grid_q:
                    orc = make_draft_oracle(ref.tokens, q, cfg.vocab, L)
                    if name == "neg_ring_2048":
                        sp = speculative_decode(model, seed, T, orc, gamma, n_tokens, L, w_ring=2048)
                    else:
                        sp = speculative_decode(model, seed, T, orc, gamma, n_tokens, L, fault=fault)
                    c = compare_runs(ref, sp, n_tokens)
                    per[f"L{L}_T{T}_Q{int(round(q * 100))}"] = {"token_diffs": c["token_diffs"],
                                                                "logit_row_diffs": c["logit_row_diffs"]}
            if name == "neg_noisy_logits":
                for L, T, q in noise_long_runs:
                    lref = autoregressive_decode(model, seed, T, noise_long_tokens, L)
                    orc = make_draft_oracle(lref.tokens, q, cfg.vocab, L)
                    sp = speculative_decode(model, seed, T, orc, gamma, noise_long_tokens, L, fault=fault)
                    c = compare_runs(lref, sp, noise_long_tokens)
                    per[f"long_L{L}_T{T}_Q{int(round(q * 100))}_N{noise_long_tokens}"] = {
                        "token_diffs": c["token_diffs"], "logit_row_diffs": c["logit_row_diffs"],
                        "first_diff": c["first_diff"]}
        neg[name] = {"runs": per, "token_diffs_total": sum(v["token_diffs"] for v in per.values()),
                     "logit_row_diffs_total": sum(v["logit_row_diffs"] for v in per.values()),
                     "runs_with_token_diffs": sum(1 for v in per.values() if v["token_diffs"] > 0), "n_runs": len(per)}
        if name == "neg_reversed_tiebreak":
            neg[name]["probe_positive_controls_identical"] = all(v["probe_positive_control_identical"] for v in per.values())
            neg[name]["temperature"] = TIE_PROBE_T
        if name == "neg_noisy_logits":
            n_pos = len(grid_l) * len(grid_t) * len(grid_q) * n_tokens + len(noise_long_runs) * noise_long_tokens
            neg[name].update(noise_rel=NOISE_REL, flip_rate_measured_before_freeze=NOISE_FLIP_RATE_MEASURED,
                             positions_total=n_pos, expected_flips=n_pos * NOISE_FLIP_RATE_MEASURED)
        if log:
            log(f"{name}: token_diffs_total={neg[name]['token_diffs_total']}")
    return {"seed": seed, "gamma": gamma, "n_tokens": n_tokens, "config": dict(cfg.__dict__),
            "weights_sha256": model.weights_sha256, "runs": runs, "negative_controls": neg}


# ======================================================================================
# 9. Live self-test (under 1 s on one Apple GPU)
# ======================================================================================
SELFTEST_SEED = 7_300_707
SELFTEST_LENGTH = 4090          # the 64 generated positions cross the 4096-slot ring boundary
SELFTEST_TEMPERATURE = 0.8
SELFTEST_QUALITIES = (0.0, 0.5)
SELFTEST_TOKENS = 64
SELFTEST_GAMMA = 16
SELFTEST_DRAWS = 131_072        # uint32 words, at least 100,000


def selftest(n_tokens: int = SELFTEST_TOKENS) -> dict:
    """Philox GPU == CPU, Random123 vectors, Gumbel-max GPU == CPU and batch == M = 1, speculative == autoregressive
    token stream (SHA-256) across the 4096 boundary with real rollbacks, and two negative controls that must fail."""
    _need_mlx()
    t0 = time.time()
    res: dict = {"device": str(mx.default_device()), "length": SELFTEST_LENGTH, "temperature": SELFTEST_TEMPERATURE,
                 "gamma": SELFTEST_GAMMA, "n_tokens": n_tokens}
    ph = philox_bit_identity(n_draws=SELFTEST_DRAWS)
    res["philox"] = {"n_uint32": ph["n_uint32"], "word_diffs": ph["bit_diffs_words"], "bit_diffs": ph["bit_diffs_bits"],
                     "random123_vectors_cpu": ph["kat_cpu_ok"], "random123_vectors_gpu": ph["kat_gpu_ok"]}
    sb = sampler_bit_identity(n_rows=60, temperatures=(SELFTEST_TEMPERATURE,))
    cells = [v for k, v in sb["configs"].items() if "_M" in k]
    res["gumbel_max"] = {"noise_values": sb["noise_values"], "noise_bit_diffs": sb["noise_bit_diffs"],
                         "cells": len(cells), "total_diffs": int(sum(sum(v.values()) for v in cells))}
    model = TargetModel()
    ref = autoregressive_decode(model, SELFTEST_SEED, SELFTEST_TEMPERATURE, n_tokens, SELFTEST_LENGTH, cpu_check=True)
    runs = {}
    for q in SELFTEST_QUALITIES:
        orc = make_draft_oracle(ref.tokens, q, model.cfg.vocab, SELFTEST_LENGTH)
        sp = speculative_decode(model, SELFTEST_SEED, SELFTEST_TEMPERATURE, orc, SELFTEST_GAMMA, n_tokens,
                                SELFTEST_LENGTH, cpu_check=True)
        c = compare_runs(ref, sp, n_tokens)
        runs[f"q{q}"] = {"identical": c["identical"], "sha256": c["sha_test"], "token_diffs": c["token_diffs"],
                         "logit_row_diffs": c["logit_row_diffs"], "rounds": sp.rounds, "rollbacks": sp.rollbacks,
                         "rollback_ring_writes": sp.rollback_ring_writes,
                         "rollback_changed_only_pos": sp.rollback_changed_only_pos,
                         "gpu_vs_cpu_diffs": sp.cpu_token_diffs + sp.cpu_score_bit_diffs}
    res["autoregressive_sha256"] = ref.stream_sha256(n_tokens)
    res["autoregressive_gpu_vs_cpu_diffs"] = ref.cpu_token_diffs + ref.cpu_score_bit_diffs
    res["speculative"] = runs
    negatives = {}
    for name in ("neg_batch_dependent_rng", "neg_ring_2048"):
        diffs = 0
        for q in SELFTEST_QUALITIES:
            orc = make_draft_oracle(ref.tokens, q, model.cfg.vocab, SELFTEST_LENGTH)
            if name == "neg_ring_2048":
                bad = speculative_decode(model, SELFTEST_SEED, SELFTEST_TEMPERATURE, orc, SELFTEST_GAMMA, n_tokens,
                                         SELFTEST_LENGTH, w_ring=2048)
            else:
                bad = speculative_decode(model, SELFTEST_SEED, SELFTEST_TEMPERATURE, orc, SELFTEST_GAMMA, n_tokens,
                                         SELFTEST_LENGTH, fault=name[4:])
            diffs += compare_runs(ref, bad, n_tokens)["token_diffs"]
        negatives[name] = {"token_diffs": diffs, "caught": diffs > 0}
    res["negative_controls"] = negatives
    philox_ok = (ph["n_uint32"] >= 100_000 and ph["bit_diffs_words"] == 0 and ph["kat_cpu_ok"] and ph["kat_gpu_ok"])
    gumbel_ok = sb["noise_bit_diffs"] == 0 and res["gumbel_max"]["total_diffs"] == 0 and len(cells) == 3
    spec_ok = (res["autoregressive_gpu_vs_cpu_diffs"] == 0 and all(
        r["identical"] and r["logit_row_diffs"] == 0 and r["rollback_ring_writes"] == 0 and r["rollback_changed_only_pos"]
        and r["gpu_vs_cpu_diffs"] == 0 for r in runs.values()) and runs["q0.0"]["rollbacks"] > 0
        and runs["q0.5"]["rollbacks"] > 0 and len({r["sha256"] for r in runs.values()} | {res["autoregressive_sha256"]}) == 1)
    neg_ok = all(v["caught"] for v in negatives.values())
    res["summary"] = {"philox_ok": philox_ok, "gumbel_max_ok": gumbel_ok, "spec_equals_autoreg_ok": spec_ok,
                      "negative_controls_caught": sum(v["caught"] for v in negatives.values()),
                      "rollbacks": sum(r["rollbacks"] for r in runs.values()),
                      "seconds": round(time.time() - t0, 2)}
    res["ok"] = bool(philox_ok and gumbel_ok and spec_ok and neg_ok)
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="SameText: drafter-invariant speculative sampling (self-test)")
    ap.add_argument("--selftest", action="store_true", help="live GPU self-test (default)")
    ap.add_argument("--tokens", type=int, default=SELFTEST_TOKENS, help="tokens per run (default 64)")
    args = ap.parse_args(argv)
    if mx is None or not mx.metal.is_available():
        print(json.dumps({"skipped": "no MLX / no Metal GPU"}))
        return 2
    result = selftest(args.tokens)
    print(json.dumps(result, indent=1))
    s, p, g = result["summary"], result["philox"], result["gumbel_max"]
    sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: Philox {p['n_uint32']} uint32 GPU == CPU ({p['bit_diffs']} bit diffs), "
                     f"Gumbel-max {g['total_diffs']} diffs, speculative == autoregressive SHA-256 at L={result['length']}, "
                     f"T={result['temperature']}, {s['rollbacks']} rollbacks with 0 ring writes, "
                     f"{s['negative_controls_caught']}/2 negative controls caught, {s['seconds']} s\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
