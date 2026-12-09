"""Metal RoPE that is 0-ULP batch-vs-sequential (batch invariance, not exactness vs float64) + a 4096-slot O(1) rollback ring buffer for sliding-window attention (W = 2048).

Runs on one Apple-silicon Mac with MLX. Plain Metal (no NAX needed). Standard library + NumPy + MLX.

Building blocks
---------------
1. `build_rope_table`: a frozen RoPE table. The 32 inverse frequencies are stored as fp32 bit patterns (computed once
   in float64 and rounded once to fp32); `theta = fp32(fp32(p) * inv_i)` is exactly one fp32 multiplication; `cos`
   and `sin` are evaluated in float64 and rounded once to fp32. An entry depends only on the position `p`, so the
   table is built in blocks of 65,536 positions, each with a SHA-256 of its bytes.
2. `det_qk_norm_rope_split` (Metal, `math_mode=safe`, `#pragma METAL fp contract(off)`, every FMA written out):
   Q/K RMSNorm, query scale before the rotation, pairwise RoPE on `(2i, 2i+1)`, bf16 output. Row `t` sits on
   position `p0 + t`, so the result of a row never depends on how many rows are in the batch.
3. `RingKVCache`: a fixed ring `[n_kv_heads, w_ring, 64]` bf16 for K and V plus ONE integer `pos`. Position `p`
   lives in slot `p & (w_ring - 1)`. `rollback(new_pos)` changes exactly that integer: no copy, 0 KV-cache writes.
4. `det_sdpa_sliding_ring` (Metal, `math_mode=safe`): GQA-8 split-K attention over the window `k_min..pos_q`.
   Key tiles sit on ABSOLUTE 32-position boundaries and are visited in POSITION order (not slot order), with a fixed
   split count `S = 16`; positions `< pos` are read from the ring, positions `>= pos` from this block's own `k_new`
   / `v_new` (two-source read). Pass 2 is a fixed balanced 16-leaf binary tree. Hence a batch of `M` draft tokens
   gives bit-identically the result of `M` sequential single-token steps, across position 2048 and across the
   4096-slot wrap-around.

Why 4096 slots for a 2048 window: a verify block of `M` tokens needs `window + M - 1` live slots (invariant R1),
and a rollback of `gamma` rejected tokens is only safe while `gamma <= w_ring - window + 1` (invariant R2). Both
are checked; `ring_2048` (a ring exactly as large as the window) is one of the negative controls below.

Fault switches (negative controls only):
    qk:   `pairing_i_i32`, `cos_sin_swapped`, `q_scale_after_rotation`, plus a 1-bit flip via `build_rope_table`
    sdpa: `kmin_delta=+1/-1`, `read_stale_ring`, `slot_order`, plus `RingKVCache(w_ring=2048)`

Command line:
    python -B -m zeroulp.rope_ring --selftest       # live GPU self-test: JSON on stdout, PASS/FAIL line on stderr
    python -B -m zeroulp.rope_ring --apple-repro    # reproduce the observed mlx_lm RotatingKVCache rollback limit

Scope: bit identity is a property of this fixed schedule on the GPU that ran it, measured, not proven. The RoPE
table is accurate to about 1e-2 relative L2 against float64 out to position 1,048,000 (fp32 position phase); it is
deterministic, not exact.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import mlx.core as mx

HEAD_DIM = 64
N_PAIRS = 32
N_SPLITS = 16
ROPE_THETA = 500000.0
W_RING_DEFAULT = 4096
WINDOW_DEFAULT = 2048
TABLE_BLOCK = 65536

# inv_i = fp32(500000^(-2i/64)), i = 0..31, computed in float64 and rounded once to fp32 (frozen).
INV_FREQ_HEX = (
    0x3F800000, 0x3F29E1C5, 0x3EE177BB, 0x3E959EE3, 0x3E4693AF, 0x3E03C69F, 0x3DAEE4AD, 0x3D681E68,
    0x3D1A08C8, 0x3CCC6F49, 0x3C87A9C3, 0x3C340D6C, 0x3BEEF74E, 0x3B9E9402, 0x3B527720, 0x3B0BAA41,
    0x3AB95D22, 0x3A7603EA, 0x3A23418D, 0x39D8AC81, 0x398FC8F8, 0x393ED4F4, 0x38FD45C2, 0x38A8126B,
    0x385F10C4, 0x381406CB, 0x37C47611, 0x37825F34, 0x372D07A7, 0x36E5A54D, 0x369864A7, 0x364A41B0,
)

QK_FAULTS = {None: 0, "pairing_i_i32": 1, "cos_sin_swapped": 2, "q_scale_after_rotation": 3}
SDPA_FAULTS = {None: 0, "read_stale_ring": 1, "slot_order": 2}


# ======================================================================================
# 1. Frozen RoPE table
# ======================================================================================
def inv_freq_frozen() -> np.ndarray:
    return np.array(INV_FREQ_HEX, dtype=np.uint32).view(np.float32)


def inv_freq_recomputed(theta: float = ROPE_THETA) -> np.ndarray:
    i = np.arange(N_PAIRS, dtype=np.float64)
    return (np.float64(theta) ** (-2.0 * i / float(HEAD_DIM))).astype(np.float32)


def build_rope_table(offset: int, count: int, bitflip: tuple | None = None) -> tuple[np.ndarray, str]:
    """Table `[count, 32, 2]` fp32 (cos, sin) for positions `offset..offset+count-1` plus the SHA-256 of its bytes.

    `bitflip = (p_rel, i, component, bit)` flips exactly one bit (negative control only)."""
    if offset < 0 or count <= 0 or offset + count > (1 << 24):
        raise ValueError(f"positions {offset}..{offset + count - 1} outside 0..2^24 (fp32(p) must be exact)")
    inv = inv_freq_frozen()
    p32 = np.arange(offset, offset + count, dtype=np.int64).astype(np.float32)
    theta32 = np.multiply(p32[:, None], inv[None, :], dtype=np.float32)  # exactly one fp32 multiplication
    th64 = theta32.astype(np.float64)
    tab = np.empty((count, N_PAIRS, 2), dtype=np.float32)
    tab[:, :, 0] = np.cos(th64).astype(np.float32)
    tab[:, :, 1] = np.sin(th64).astype(np.float32)
    if bitflip is not None:
        p_rel, i, comp, bit = bitflip
        u = tab.view(np.uint32)
        u[p_rel, i, comp] ^= np.uint32(1 << bit)
    return tab, hashlib.sha256(tab.tobytes()).hexdigest()


_TABLE_CACHE: dict = {}


def rope_block(b: int) -> tuple[mx.array, int, int, str]:
    """Block `b` (positions `b*65536 .. b*65536+65535`) as an MLX array, plus base, length and SHA-256."""
    if b not in _TABLE_CACHE:
        tab, sha = build_rope_table(b * TABLE_BLOCK, TABLE_BLOCK)
        _TABLE_CACHE[b] = (mx.array(tab), b * TABLE_BLOCK, TABLE_BLOCK, sha)
    return _TABLE_CACHE[b]


def table_for(p_from: int, p_to: int) -> tuple[mx.array, int, int]:
    """The table block that contains every position `p_from..p_to` (inclusive)."""
    b = p_from // TABLE_BLOCK
    if p_to // TABLE_BLOCK != b:
        raise ValueError(f"positions {p_from}..{p_to} cross a table block boundary")
    tab, base, n, _sha = rope_block(b)
    return tab, base, n


# ======================================================================================
# 2. Kernel `det_qk_norm_rope_split`
# ======================================================================================
_QK_NORM_ROPE_SOURCE = """
#pragma METAL fp contract(off)
uint lane = thread_position_in_threadgroup.x;
uint h_idx = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;

uint M = cfg[0];
uint NQH = cfg[1];
uint NKVH = cfg[2];
uint P0 = cfg[3];
uint USE_ROPE = cfg[4];
uint TAB_BASE = cfg[5];
uint FAULT = cfg[6];
float q_scale = scal[0];
float eps = scal[1];

if (t >= M || h_idx >= NQH + NKVH) return;

uint row_base = t * (2u * NQH + 2u * NKVH) * 64u;
bool is_q = h_idx < NQH;
uint src = row_base + h_idx * 64u;   // K heads follow directly after the Q heads

float v0 = qkvg[src + lane];
float v1 = qkvg[src + lane + 32u];
float s = metal::fma(v0, v0, v1 * v1);
s += simd_shuffle_xor(s, 16u);
s += simd_shuffle_xor(s, 8u);
s += simd_shuffle_xor(s, 4u);
s += simd_shuffle_xor(s, 2u);
s += simd_shuffle_xor(s, 1u);
float rstd = metal::precise::rsqrt(s / 64.0f + eps);
float r0 = float(bfloat16_t(v0 * rstd));
float r1 = float(bfloat16_t(v1 * rstd));
if (is_q && FAULT != 3u) {
    r0 = float(bfloat16_t(r0 * q_scale));
    r1 = float(bfloat16_t(r1 * q_scale));
}

if (USE_ROPE != 0u) {
    device const float2* tab = (device const float2*)rope_cs;
    uint row = (P0 + t - TAB_BASE) * 32u;
    float o0;
    float o1;
    if (FAULT == 1u) {
        // negative control: pairing (i, i+32) instead of (2i, 2i+1)
        float2 cs = tab[row + lane];
        o0 = metal::fma(r0, cs.x, -(r1 * cs.y));
        o1 = metal::fma(r1, cs.x, r0 * cs.y);
    } else {
        float p0v = simd_shuffle_xor(r0, 1u);              // partner d0 ^ 1
        float p1v = simd_shuffle_xor(r1, 1u);              // partner d1 ^ 1
        float2 cs0 = tab[row + (lane >> 1u)];              // pair i = d0 / 2  (0..15)
        float2 cs1 = tab[row + ((lane + 32u) >> 1u)];      // pair i = d1 / 2  (16..31)
        if (FAULT == 2u) {
            cs0 = cs0.yx;
            cs1 = cs1.yx;
        }
        bool even = (lane & 1u) == 0u;                     // d0 and d1 have the same parity
        o0 = even ? metal::fma(r0, cs0.x, -(p0v * cs0.y)) : metal::fma(r0, cs0.x, p0v * cs0.y);
        o1 = even ? metal::fma(r1, cs1.x, -(p1v * cs1.y)) : metal::fma(r1, cs1.x, p1v * cs1.y);
    }
    r0 = o0;
    r1 = o1;
}
if (is_q && FAULT == 3u) {
    // negative control: query scale after instead of before the rotation
    r0 = float(bfloat16_t(float(bfloat16_t(r0)) * q_scale));
    r1 = float(bfloat16_t(float(bfloat16_t(r1)) * q_scale));
}

if (is_q) {
    uint qdst = (t * NQH + h_idx) * 64u;
    q_out[qdst + lane] = bfloat16_t(r0);
    q_out[qdst + lane + 32u] = bfloat16_t(r1);
    uint goff = row_base + (NQH + 2u * NKVH + h_idx) * 64u;
    g_out[qdst + lane] = qkvg[goff + lane];
    g_out[qdst + lane + 32u] = qkvg[goff + lane + 32u];
} else {
    uint kh = h_idx - NQH;
    uint kdst = (kh * M + t) * 64u;                         // k_new [NKVH, M, 64]
    k_out[kdst + lane] = bfloat16_t(r0);
    k_out[kdst + lane + 32u] = bfloat16_t(r1);
    uint voff = row_base + (NQH + NKVH + kh) * 64u;
    v_out[kdst + lane] = bfloat16_t(qkvg[voff + lane]);
    v_out[kdst + lane + 32u] = bfloat16_t(qkvg[voff + lane + 32u]);
}
"""


# ======================================================================================
# 3. Kernel `det_sdpa_sliding_ring`, pass 1 (fixed S = 16 split-K, position-ordered tiles)
# ======================================================================================
_SDPA_RING_PASS1_SOURCE = """
uint tid = thread_position_in_threadgroup.x;
uint sid = tid >> 5u;   // 0..7 (query head inside the GQA-8 group)
uint lane = tid & 31u;  // 0..31

uint sp = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;
uint kv_h = threadgroup_position_in_grid.z;

uint M = cfg[0];
uint NQH = cfg[1];
uint NKVH = cfg[2];
uint P0 = cfg[3];
uint W_MASK = cfg[4];
uint WIN = cfg[5];
uint FAULT = cfg[6];
uint KMIN_PLUS = cfg[7];
uint KMIN_MINUS = cfg[8];

if (sp >= 16u || t >= M || kv_h >= NKVH) return;

uint h = kv_h * 8u + sid;
uint pos_q = P0 + t;
uint k_min = (WIN != 0u && pos_q + 1u > WIN) ? (pos_q + 1u - WIN) : 0u;
if (KMIN_PLUS != 0u) { k_min = k_min + 1u; }
if (KMIN_MINUS != 0u && k_min > 0u) { k_min = k_min - 1u; }
uint tile_lo = k_min >> 5u;
uint n_tiles = (pos_q >> 5u) - tile_lo + 1u;   // tiles on absolute 32-position boundaries, depend only on pos_q
uint tps = (n_tiles + 15u) / 16u;              // S = 16, fixed
uint j_beg = sp * tps;
uint j_end = min(n_tiles, j_beg + tps);

uint rot = 0u;
if (FAULT == 2u) {
    // negative control: tiles in ring-slot order instead of position order
    uint nt_ring = (W_MASK + 1u) >> 5u;
    uint slot_lo = tile_lo & (nt_ring - 1u);
    uint to_wrap = (nt_ring - slot_lo) & (nt_ring - 1u);
    if (to_wrap != 0u && to_wrap < n_tiles) { rot = to_wrap; }
}

uint idx_sp = (t * NQH + h) * 16u + sp;
if (j_beg >= j_end) {
    if (lane == 0u) {
        part_m[idx_sp] = -INFINITY;
        part_l[idx_sp] = 0.0f;
    }
    part_o[idx_sp * 64u + lane] = 0.0f;
    part_o[idx_sp * 64u + lane + 32u] = 0.0f;
    return;
}

threadgroup float4 tg_q[8 * 16];
threadgroup ushort4 tg_k[32 * 17];
alignas(8) threadgroup bfloat16_t tg_v[32 * 64];

if (lane < 16u) {
    uint q_off4 = (t * NQH + h) * 16u + lane;
    ushort4 qraw = *((device const ushort4*)(q + q_off4 * 4u));
    tg_q[sid * 16u + lane] = float4(
        float(as_type<bfloat16_t>(qraw.x)),
        float(as_type<bfloat16_t>(qraw.y)),
        float(as_type<bfloat16_t>(qraw.z)),
        float(as_type<bfloat16_t>(qraw.w))
    );
}

float o0 = 0.0f;
float o1 = 0.0f;
float m_cur = -INFINITY;
float l_cur = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

uint W_RING = W_MASK + 1u;
uint n_local = j_end - j_beg;
for (uint ti = 0u; ti < n_local; ++ti) {
    uint jj = j_beg + ti + rot;
    if (jj >= n_tiles) { jj -= n_tiles; }
    uint tile = tile_lo + jj;
    uint k0 = tile * 32u;

    for (uint c = 0u; c < 2u; ++c) {
        uint idx4 = c * 256u + tid;
        uint row = idx4 >> 4u;
        uint col_v4 = idx4 & 15u;
        uint ki = k0 + row;
        bool ok = (ki >= k_min) && (ki <= pos_q);
        if (ok) {
            device const bfloat16_t* kp;
            device const bfloat16_t* vp;
            if (ki >= P0 && FAULT != 1u) {
                uint jn = ki - P0;                          // tokens of this block: straight from k_new / v_new
                kp = k_new + (kv_h * M + jn) * 64u;
                vp = v_new + (kv_h * M + jn) * 64u;
            } else {
                uint slot = ki & W_MASK;                    // the past: from the ring
                kp = k_ring + (kv_h * W_RING + slot) * 64u;
                vp = v_ring + (kv_h * W_RING + slot) * 64u;
            }
            tg_k[row * 17u + col_v4] = *((device const ushort4*)(kp + col_v4 * 4u));
            *((threadgroup ushort4*)(tg_v + row * 64u + col_v4 * 4u)) = *((device const ushort4*)(vp + col_v4 * 4u));
        } else {
            tg_k[row * 17u + col_v4] = ushort4(0u);         // invalid: always an explicit 0, never read memory
            *((threadgroup ushort4*)(tg_v + row * 64u + col_v4 * 4u)) = ushort4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kl = k0 + lane;
    bool okl = (kl >= k_min) && (kl <= pos_q);
    float sc = -INFINITY;
    if (okl) {
        float dot = 0.0f;
        uint qb = sid * 16u;
        uint kb = lane * 17u;
        for (uint g = 0u; g < 16u; ++g) {
            float4 qv = tg_q[qb + g];
            ushort4 kv = tg_k[kb + g];
            dot = metal::fma(qv.x, float(as_type<bfloat16_t>(kv.x)), dot);
            dot = metal::fma(qv.y, float(as_type<bfloat16_t>(kv.y)), dot);
            dot = metal::fma(qv.z, float(as_type<bfloat16_t>(kv.z)), dot);
            dot = metal::fma(qv.w, float(as_type<bfloat16_t>(kv.w)), dot);
        }
        sc = dot * 0.125f;
    }

    float mx_v = sc;
    mx_v = metal::max(mx_v, simd_shuffle_xor(mx_v, 16u));
    mx_v = metal::max(mx_v, simd_shuffle_xor(mx_v, 8u));
    mx_v = metal::max(mx_v, simd_shuffle_xor(mx_v, 4u));
    mx_v = metal::max(mx_v, simd_shuffle_xor(mx_v, 2u));
    mx_v = metal::max(mx_v, simd_shuffle_xor(mx_v, 1u));

    float m_new = metal::max(m_cur, mx_v);
    float alpha = (m_cur == -INFINITY) ? 0.0f : metal::exp(m_cur - m_new);
    float pv = okl ? metal::exp(sc - m_new) : 0.0f;

    float l_tile = pv;
    l_tile += simd_shuffle_xor(l_tile, 16u);
    l_tile += simd_shuffle_xor(l_tile, 8u);
    l_tile += simd_shuffle_xor(l_tile, 4u);
    l_tile += simd_shuffle_xor(l_tile, 2u);
    l_tile += simd_shuffle_xor(l_tile, 1u);

    float ot0 = 0.0f;
    float ot1 = 0.0f;
    for (uint r = 0u; r < 32u; r += 4u) {
        float p0 = simd_shuffle(pv, ushort(r + 0u));
        float p1 = simd_shuffle(pv, ushort(r + 1u));
        float p2 = simd_shuffle(pv, ushort(r + 2u));
        float p3 = simd_shuffle(pv, ushort(r + 3u));
        ot0 = metal::fma(p0, float(tg_v[(r + 0u) * 64u + lane]), ot0);
        ot1 = metal::fma(p0, float(tg_v[(r + 0u) * 64u + lane + 32u]), ot1);
        ot0 = metal::fma(p1, float(tg_v[(r + 1u) * 64u + lane]), ot0);
        ot1 = metal::fma(p1, float(tg_v[(r + 1u) * 64u + lane + 32u]), ot1);
        ot0 = metal::fma(p2, float(tg_v[(r + 2u) * 64u + lane]), ot0);
        ot1 = metal::fma(p2, float(tg_v[(r + 2u) * 64u + lane + 32u]), ot1);
        ot0 = metal::fma(p3, float(tg_v[(r + 3u) * 64u + lane]), ot0);
        ot1 = metal::fma(p3, float(tg_v[(r + 3u) * 64u + lane + 32u]), ot1);
    }
    o0 = metal::fma(alpha, o0, ot0);
    o1 = metal::fma(alpha, o1, ot1);
    l_cur = metal::fma(alpha, l_cur, l_tile);
    m_cur = m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (lane == 0u) {
    part_m[idx_sp] = m_cur;
    part_l[idx_sp] = l_cur;
}
part_o[idx_sp * 64u + lane] = o0;
part_o[idx_sp * 64u + lane + 32u] = o1;
"""

# Pass 2: fixed balanced 16-leaf binary tree over the splits, then one division.
_SDPA_REDUCE_SOURCE = """
uint d = thread_position_in_threadgroup.x;
uint t = threadgroup_position_in_grid.x;
uint h = threadgroup_position_in_grid.y;

uint M = cfg[0];
uint NQH = cfg[1];
uint REV = cfg[2];
if (t >= M || h >= NQH || d >= 64u) return;

uint base = (t * NQH + h) * 16u;
float mv[16];
float lv[16];
float ov[16];
for (uint s = 0u; s < 16u; ++s) {
    uint idx = base + s;
    mv[s] = part_m[idx];
    lv[s] = part_l[idx];
    ov[s] = part_o[idx * 64u + d];
}

// exact global maximum (associative and commutative)
float m_glob = mv[0];
for (uint s = 1u; s < 16u; ++s) {
    m_glob = metal::max(m_glob, mv[s]);
}

float ls[16];
float os[16];
for (uint s = 0u; s < 16u; ++s) {
    float w = (mv[s] == -INFINITY) ? 0.0f : metal::exp(mv[s] - m_glob);
    ls[s] = w * lv[s];
    os[s] = w * ov[s];
}

float l_tot;
float o_tot;
if (REV == 0u) {
    // strictly balanced 4-level 16-leaf binary tree
    float l1[8], o1[8];
    for (uint i = 0u; i < 8u; ++i) {
        l1[i] = ls[2u * i] + ls[2u * i + 1u];
        o1[i] = os[2u * i] + os[2u * i + 1u];
    }
    float l2[4], o2[4];
    for (uint i = 0u; i < 4u; ++i) {
        l2[i] = l1[2u * i] + l1[2u * i + 1u];
        o2[i] = o1[2u * i] + o1[2u * i + 1u];
    }
    l_tot = (l2[0] + l2[1]) + (l2[2] + l2[3]);
    o_tot = (o2[0] + o2[1]) + (o2[2] + o2[3]);
} else {
    // negative control: linear backward sum instead of the binary tree
    l_tot = 0.0f;
    o_tot = 0.0f;
    for (int s = 15; s >= 0; --s) {
        l_tot += ls[uint(s)];
        o_tot += os[uint(s)];
    }
}

out[(t * NQH + h) * 64u + d] = o_tot / l_tot;
"""

_KERNELS: dict = {}


def _kernel(name: str, inputs: list, outputs: list, source: str):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
    return _KERNELS[name]


_TABLE_DUMMY: list = []


def det_qk_norm_rope_split(
    qkvg_fp32: mx.array,
    nqh: int,
    nkvh: int,
    query_scale: float,
    eps: float,
    p0: int,
    rope_tab: tuple | None = None,
    use_rope: bool = True,
    fault: str | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """`qkvg_fp32 [M, (2 nqh + 2 nkvh) * 64]` -> `q [M, nqh, 64]` bf16, `k_new/v_new [nkvh, M, 64]` bf16, `g [M, nqh, 64]` fp32.

    Row `t` sits on position `p0 + t`. `rope_tab = (table, base, length)`, e.g. from `table_for`."""
    if fault not in QK_FAULTS:
        raise ValueError(f"unknown qk fault switch {fault!r}")
    m = int(qkvg_fp32.shape[0])
    if int(qkvg_fp32.shape[1]) != (2 * nqh + 2 * nkvh) * HEAD_DIM:
        raise ValueError("qkvg width does not match nqh/nkvh")
    if qkvg_fp32.dtype != mx.float32:
        raise ValueError("qkvg must be fp32")
    if use_rope:
        if rope_tab is None:
            rope_tab = table_for(p0, p0 + m - 1)
        tab, base, n = rope_tab
        if p0 < base or p0 + m > base + n:
            raise ValueError(f"positions {p0}..{p0 + m - 1} not in table {base}..{base + n - 1}")
    else:
        if not _TABLE_DUMMY:
            _TABLE_DUMMY.append(mx.zeros((1, N_PAIRS, 2), dtype=mx.float32))
        tab, base = _TABLE_DUMMY[0], 0
    cfg = mx.array([m, nqh, nkvh, p0, 1 if use_rope else 0, base, QK_FAULTS[fault]], dtype=mx.uint32)
    scal = mx.array([query_scale, eps], dtype=mx.float32)
    q_o, k_o, v_o, g_o = _kernel(
        "zeroulp_det_qk_norm_rope_split", ["qkvg", "rope_cs", "cfg", "scal"], ["q_out", "k_out", "v_out", "g_out"],
        _QK_NORM_ROPE_SOURCE,
    )(
        inputs=[qkvg_fp32, tab, cfg, scal],
        grid=(32 * (nqh + nkvh), m, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, nqh, HEAD_DIM), (nkvh, m, HEAD_DIM), (nkvh, m, HEAD_DIM), (m, nqh, HEAD_DIM)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32],
    )
    return q_o, k_o, v_o, g_o


# ======================================================================================
# 4. Ring buffer
# ======================================================================================
class RingKVCache:
    """Fixed ring `[nkvh, w_ring, 64]` bf16 for K and for V plus exactly one integer `pos` (= number of valid tokens).

    Position `p` lives in slot `p & (w_ring - 1)`. Rolling back changes only `pos` (no copy, no write)."""

    def __init__(self, nkvh: int, w_ring: int = W_RING_DEFAULT, window: int = WINDOW_DEFAULT, pos: int = 0,
                 k_ring: mx.array | None = None, v_ring: mx.array | None = None):
        if w_ring <= 0 or (w_ring & (w_ring - 1)) != 0 or w_ring % 32 != 0:
            raise ValueError("w_ring must be a power of two and a multiple of 32")
        self.nkvh = nkvh
        self.w_ring = w_ring
        self.window = window
        self.k_ring = k_ring if k_ring is not None else mx.zeros((nkvh, w_ring, HEAD_DIM), dtype=mx.bfloat16)
        self.v_ring = v_ring if v_ring is not None else mx.zeros((nkvh, w_ring, HEAD_DIM), dtype=mx.bfloat16)
        self.pos = int(pos)
        self.n_writes = 0  # counts ring writes (evidence for "0 writes" on rollback)

    # ---- snapshot (test harness only, not on the verify path) ----
    def snapshot(self) -> tuple[np.ndarray, np.ndarray, int]:
        mx.eval(self.k_ring, self.v_ring)
        return np.array(self.k_ring.view(mx.uint16)), np.array(self.v_ring.view(mx.uint16)), self.pos

    @classmethod
    def from_snapshot(cls, snap: tuple, window: int = WINDOW_DEFAULT) -> "RingKVCache":
        k_u16, v_u16, pos = snap
        nkvh, w_ring, _ = k_u16.shape
        k = mx.array(k_u16).view(mx.bfloat16)
        v = mx.array(v_u16).view(mx.bfloat16)
        return cls(nkvh, w_ring=w_ring, window=window, pos=pos, k_ring=k, v_ring=v)

    # ---- writes ----
    def _write(self, k_new: mx.array, v_new: mx.array, p_start: int, n: int) -> None:
        if n <= 0:
            return
        if n > self.w_ring:
            raise ValueError("block larger than the ring")
        s0 = p_start & (self.w_ring - 1)
        n1 = min(n, self.w_ring - s0)
        self.k_ring[:, s0:s0 + n1, :] = k_new[:, :n1, :]
        self.v_ring[:, s0:s0 + n1, :] = v_new[:, :n1, :]
        if n1 < n:  # wrap-around from slot w_ring-1 to slot 0
            self.k_ring[:, 0:n - n1, :] = k_new[:, n1:n, :]
            self.v_ring[:, 0:n - n1, :] = v_new[:, n1:n, :]
        self.n_writes += 1

    def accept(self, k_new: mx.array, v_new: mx.array, n_accepted: int) -> None:
        """Commit: write only the first `n_accepted` rows (positions `pos..pos+n-1`) and set `pos += n`."""
        m = int(k_new.shape[1])
        if not 0 <= n_accepted <= m:
            raise ValueError("n_accepted outside 0..M")
        self._write(k_new, v_new, self.pos, n_accepted)
        self.pos += n_accepted

    def commit_all(self, k_new: mx.array, v_new: mx.array) -> None:
        """Write all `M` rows (including drafts that may be rejected later) and set `pos += M`; then `rollback`."""
        m = int(k_new.shape[1])
        self._write(k_new, v_new, self.pos, m)
        self.pos += m

    def rollback(self, new_pos: int, unguarded: bool = False) -> None:
        """Rewind: changes EXACTLY ONE INTEGER (`pos`), no data copy, 0 KV-cache writes."""
        if not 0 <= new_pos <= self.pos:
            raise ValueError("rollback only goes backwards")
        if not unguarded and self.window and (self.pos - new_pos) > self.w_ring - self.window + 1:
            raise ValueError("invariant R2 violated: gamma > w_ring - window + 1")
        self.pos = int(new_pos)


# ======================================================================================
# 5. `det_sdpa_sliding_ring`
# ======================================================================================
def det_sdpa_sliding_ring(
    q: mx.array,
    ring: RingKVCache,
    k_new: mx.array,
    v_new: mx.array,
    window: int | None = None,
    fault: str | None = None,
    kmin_delta: int = 0,
    unguarded: bool = False,
) -> mx.array:
    """`q [M, nqh, 64]` bf16 (row t on position `ring.pos + t`), `k_new/v_new [nkvh, M, 64]` bf16 -> `[M, nqh, 64]` fp32.

    Reads positions `< ring.pos` from the ring and `>= ring.pos` from `k_new`/`v_new` (two-source read)."""
    if fault not in SDPA_FAULTS:
        raise ValueError(f"unknown sdpa fault switch {fault!r}")
    if kmin_delta not in (-1, 0, 1):
        raise ValueError("kmin_delta must be -1, 0 or +1")
    m, nqh, hd = (int(x) for x in q.shape)
    nkvh = int(k_new.shape[0])
    if hd != HEAD_DIM or nqh != 8 * nkvh or tuple(k_new.shape) != (nkvh, m, HEAD_DIM) or tuple(v_new.shape) != (nkvh, m, HEAD_DIM):
        raise ValueError("expected GQA-8, head_dim 64 and k_new/v_new [nkvh, M, 64]")
    if nkvh != ring.nkvh:
        raise ValueError("nkvh does not match the ring")
    win = ring.window if window is None else int(window)
    p0 = ring.pos
    if not unguarded:
        if win == 0:
            if p0 > ring.w_ring:
                raise ValueError("full attention: every position < p0 must fit in the ring without wrap-around")
        elif ring.w_ring < win + m - 1:
            raise ValueError(f"invariant R1 violated: w_ring={ring.w_ring} < window + M - 1 = {win + m - 1}")
    cfg1 = mx.array(
        [m, nqh, nkvh, p0, ring.w_ring - 1, win, SDPA_FAULTS[fault], 1 if kmin_delta > 0 else 0, 1 if kmin_delta < 0 else 0],
        dtype=mx.uint32,
    )
    pm, pl, po = _kernel(
        "zeroulp_det_sdpa_sliding_ring_pass1",
        ["q", "k_ring", "v_ring", "k_new", "v_new", "cfg"],
        ["part_m", "part_l", "part_o"],
        _SDPA_RING_PASS1_SOURCE,
    )(
        inputs=[q, ring.k_ring, ring.v_ring, k_new, v_new, cfg1],
        grid=(256 * N_SPLITS, m, nkvh),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, nqh, N_SPLITS), (m, nqh, N_SPLITS), (m, nqh, N_SPLITS, HEAD_DIM)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    cfg2 = mx.array([m, nqh, 0], dtype=mx.uint32)
    return _kernel("zeroulp_det_sdpa_ring_reduce", ["part_m", "part_l", "part_o", "cfg"], ["out"], _SDPA_REDUCE_SOURCE)(
        inputs=[pm, pl, po, cfg2],
        grid=(64 * m, nqh, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m, nqh, HEAD_DIM)],
        output_dtypes=[mx.float32],
    )[0]


# ======================================================================================
# 6. Bit comparison
# ======================================================================================
def bits(a: mx.array) -> np.ndarray:
    """Raw bits of a bf16 (uint16) or fp32 (uint32) array."""
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    if a.dtype == mx.float32:
        return np.array(a.view(mx.uint32))
    raise ValueError(f"dtype {a.dtype} not supported")


def _ordered(u: np.ndarray) -> np.ndarray:
    if u.dtype == np.uint16:
        i = u.view(np.int16).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFF), i)
    i = u.view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def ulp_compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare two raw-bit arrays: number of differing elements and the largest ULP distance."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"shape/dtype differ: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    n_diff = int(np.count_nonzero(a != b))
    max_ulp = int(np.abs(_ordered(a) - _ordered(b)).max()) if a.size else 0
    return {"n": int(a.size), "n_diff": n_diff, "max_ulp": max_ulp}


# ======================================================================================
# 7. Self-test harness: batch-vs-sequential rollouts, oracle drafts with rollback, negative controls
# ======================================================================================
@dataclass(frozen=True)
class Geometry:
    """Per-Mac geometry of one sliding-window layer (default: 64 query and 8 KV heads, head_dim 64)."""

    nqh: int = 64
    nkvh: int = 8
    q_scale: float = 5.4730064863875
    eps: float = 1e-5
    seed: int = 70_001
    seed_wrong: int = 70_999
    window: int = WINDOW_DEFAULT

    @property
    def width(self) -> int:
        return (2 * self.nqh + 2 * self.nkvh) * HEAD_DIM


GAMMA = 16              # draft tokens per verify step
M_VERIFY = GAMMA + 1    # verify block size
L2_LIMIT = 1.0e-2
OFFSET_1M = 1_048_000


def synthetic_rows(seed: int, p_start: int, n: int, width: int) -> np.ndarray:
    """Synthetic qkvg rows; the row of position p depends only on (seed, p), never on the batch size."""
    out = np.empty((n, width), dtype=np.float32)
    for t in range(n):
        out[t] = np.random.default_rng([seed, p_start + t]).standard_normal(width, dtype=np.float32)
    return out


def _qk(geo: Geometry, rows: np.ndarray, p0: int, rope_tab=None, fault=None):
    m = rows.shape[0]
    tab = rope_tab if rope_tab is not None else table_for(p0, p0 + m - 1)
    return det_qk_norm_rope_split(mx.array(rows), geo.nqh, geo.nkvh, geo.q_scale, geo.eps, p0, rope_tab=tab, fault=fault)


_PREFILL: dict = {}


def prefill(geo: Geometry, length: int, w_ring: int = W_RING_DEFAULT, start: int = 0) -> tuple:
    """Ring snapshot after positions `start..length-1` (shared start state of the batch and the M = 1 rollout)."""
    key = (geo, length, w_ring, start)
    if key not in _PREFILL:
        ring = RingKVCache(geo.nkvh, w_ring=w_ring, window=geo.window, pos=start)
        p = start
        while p < length:
            m = min(512, length - p)
            _q, kn, vn, _g = _qk(geo, synthetic_rows(geo.seed, p, m, geo.width), p)
            ring.accept(kn, vn, m)
            mx.eval(ring.k_ring, ring.v_ring)
            p += m
        _PREFILL[key] = ring.snapshot()
    return _PREFILL[key]


def _block(geo: Geometry, ring: RingKVCache, rows: np.ndarray, out: dict, n_keep: int, **f) -> tuple:
    p0 = ring.pos
    m = rows.shape[0]
    q, kn, vn, _g = _qk(geo, rows, p0, rope_tab=f.get("rope_tab"), fault=f.get("qk_fault"))
    o = det_sdpa_sliding_ring(q, ring, kn, vn, fault=f.get("sdpa_fault"), kmin_delta=f.get("kmin_delta", 0),
                              unguarded=f.get("unguarded", False))
    mx.eval(o, q, kn, vn)
    bo, bq, bk = bits(o), bits(q), bits(kn)
    for t in range(min(n_keep, m)):
        out[p0 + t] = (bo[t].ravel(), bq[t].ravel(), bk[:, t].ravel())
    return kn, vn


def rollout(geo: Geometry, ring: RingKVCache, n_tok: int, m_block: int, out: dict | None = None, **f) -> dict:
    """Verify blocks of size `m_block` (the last one may be smaller) from `ring.pos`, each block fully accepted."""
    out = {} if out is None else out
    end = ring.pos + n_tok
    while ring.pos < end:
        m = min(m_block, end - ring.pos)
        kn, vn = _block(geo, ring, synthetic_rows(geo.seed, ring.pos, m, geo.width), out, m, **f)
        ring.accept(kn, vn, m)
    return out


def reference_m1(geo: Geometry, length: int, n_tok: int, w_ring: int = W_RING_DEFAULT, start: int = 0) -> dict:
    ring = RingKVCache.from_snapshot(prefill(geo, length, w_ring, start), window=geo.window)
    return rollout(geo, ring, n_tok, 1)


def compare(ref: dict, test: dict) -> dict:
    missing = [p for p in test if p not in ref]
    if missing:
        raise KeyError(f"reference missing for positions {missing[:5]}")
    pos = sorted(test)
    res = {"positions": [pos[0], pos[-1]] if pos else [], "n_pos": len(pos)}
    total_diff, total_ulp = 0, 0
    for i, name in enumerate(("out", "q", "k")):
        a = np.concatenate([ref[p][i] for p in pos]) if pos else np.zeros(0, np.uint32)
        b = np.concatenate([test[p][i] for p in pos]) if pos else np.zeros(0, np.uint32)
        v = ulp_compare(a, b)
        res[name] = v
        total_diff += v["n_diff"]
        total_ulp = max(total_ulp, v["max_ulp"])
    res["n_diff"] = total_diff
    res["max_ulp"] = total_ulp
    res["bit_identical"] = total_diff == 0 and total_ulp == 0
    return res


def _state(ring: RingKVCache) -> dict:
    return {k: (("array", id(v)) if isinstance(v, mx.array) else v) for k, v in vars(ring).items()}


def rollback_run(geo: Geometry, length: int, j: int, mode: str, n_more: int, w_ring: int = W_RING_DEFAULT, **f) -> tuple:
    """Oracle draft: one verify block of M = 17 at `length` whose rows from index `j` on are wrong; accept `j` rows;
    then `n_more` further tokens in blocks of 17. `mode`: `accept_only` or `write_then_rollback`."""
    ring = RingKVCache.from_snapshot(prefill(geo, length, w_ring), window=geo.window)
    rows = synthetic_rows(geo.seed, length, M_VERIFY, geo.width)
    rows[j:] = synthetic_rows(geo.seed_wrong, length, M_VERIFY, geo.width)[j:]
    out: dict = {}
    kn, vn = _block(geo, ring, rows, out, j, **f)
    rb = None
    if mode == "accept_only":
        ring.accept(kn, vn, j)
    elif mode == "write_then_rollback":
        ring.commit_all(kn, vn)
        before = _state(ring)
        ring.rollback(length + j, unguarded=f.get("unguarded", False))
        after = _state(ring)
        changed = sorted(k for k in before if before[k] != after[k])
        rb = {"changed_fields": changed, "pos_before": before["pos"], "pos_after": after["pos"],
              "ring_arrays_identical": before["k_ring"] == after["k_ring"] and before["v_ring"] == after["v_ring"],
              "writes_during_rollback": after["n_writes"] - before["n_writes"]}
        rb["exactly_one_integer"] = changed == ["pos"] and rb["ring_arrays_identical"] and rb["writes_during_rollback"] == 0
    else:
        raise ValueError(mode)
    rollout(geo, ring, n_more, M_VERIFY, out, **f)
    return out, rb


def rope_float64(geo: Geometry, rows: np.ndarray, p0: int) -> tuple[np.ndarray, np.ndarray]:
    """float64 reference of norm + query scale + RoPE (exact inverse frequencies and exact positions)."""
    m = rows.shape[0]
    x = rows.astype(np.float64).reshape(m, 2 * geo.nqh + 2 * geo.nkvh, HEAD_DIM)
    q = x[:, :geo.nqh]
    k = x[:, geo.nqh:geo.nqh + geo.nkvh]

    def norm(a):
        return a / np.sqrt((a * a).mean(-1, keepdims=True) + geo.eps)

    i = np.arange(N_PAIRS, dtype=np.float64)
    inv = ROPE_THETA ** (-2.0 * i / HEAD_DIM)
    th = (p0 + np.arange(m, dtype=np.float64))[:, None] * inv[None, :]
    c, s = np.cos(th)[:, None, :], np.sin(th)[:, None, :]

    def rot(a):
        a0, a1 = a[..., 0::2], a[..., 1::2]
        o = np.empty_like(a)
        o[..., 0::2] = a0 * c - a1 * s
        o[..., 1::2] = a1 * c + a0 * s
        return o

    return rot(norm(q) * geo.q_scale), rot(norm(k))


def rope_accuracy(geo: Geometry, p0: int, m: int = M_VERIFY) -> dict:
    rows = synthetic_rows(geo.seed, p0, m, geo.width)
    q, kn, _v, _g = _qk(geo, rows, p0)
    qf = np.array(q.astype(mx.float32), dtype=np.float64)
    kf = np.array(kn.astype(mx.float32), dtype=np.float64).transpose(1, 0, 2)
    qr, kr = rope_float64(geo, rows, p0)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    return {"offset": p0, "M": m, "rel_l2_q": rel(qf, qr), "rel_l2_k": rel(kf, kr)}


def negative_controls(geo: Geometry, n_tok: int) -> dict:
    """The 8 injected faults; every one must change bits against the sequential M = 1 rollout."""
    ref_2040 = reference_m1(geo, 2040, n_tok + GAMMA)
    ref_4090 = reference_m1(geo, 4090, n_tok + GAMMA)

    def plain(length, ref, **f):
        ring = RingKVCache.from_snapshot(prefill(geo, length, f.pop("w_ring", W_RING_DEFAULT)), window=geo.window)
        return compare(ref, rollout(geo, ring, n_tok, M_VERIFY, **f))

    def rb(length, ref, j=3, w_ring=W_RING_DEFAULT, **f):
        out, _ = rollback_run(geo, length, j, "write_then_rollback", n_tok, w_ring=w_ring, **f)
        return compare(ref, out)

    p_flip, i_flip, bit_flip = 2040 + 5, 3, 20
    tab_flip, _sha = build_rope_table(0, TABLE_BLOCK, bitflip=(p_flip, i_flip, 0, bit_flip))
    rope_flip = (mx.array(tab_flip), 0, TABLE_BLOCK)
    kmin_p = plain(2040, ref_2040, kmin_delta=1)
    kmin_m = plain(2040, ref_2040, kmin_delta=-1)
    controls = {
        "k_min_plus_minus_1": {"n_diff": min(kmin_p["n_diff"], kmin_m["n_diff"])},
        "ring_2048": rb(4090, ref_4090, w_ring=2048, unguarded=True),
        "read_stale_ring": rb(2040, ref_2040, sdpa_fault="read_stale_ring"),
        "pairing_i_i32": plain(2040, ref_2040, qk_fault="pairing_i_i32"),
        "cos_sin_swapped": plain(2040, ref_2040, qk_fault="cos_sin_swapped"),
        "rope_table_1bit_flip": plain(2040, ref_2040, rope_tab=rope_flip),
        "q_scale_after_rotation": plain(2040, ref_2040, qk_fault="q_scale_after_rotation"),
        "slot_order": plain(4090, ref_4090, sdpa_fault="slot_order"),
    }
    return {name: int(c["n_diff"]) for name, c in controls.items()}


def selftest(geo: Geometry | None = None, n_tok: int = 32) -> dict:
    """Live GPU self-test. Every check compares raw bits against a sequential M = 1 rollout from the same ring state."""
    geo = geo or Geometry()
    res: dict = {"geometry": {"nqh": geo.nqh, "nkvh": geo.nkvh, "window": geo.window, "w_ring": W_RING_DEFAULT},
                 "n_tok": n_tok, "device": str(mx.default_device())}
    table = {"inv_freq_frozen_equals_float64": bool(np.array_equal(inv_freq_frozen().view(np.uint32),
                                                                   inv_freq_recomputed().view(np.uint32))),
             "block0_sha256_stable": build_rope_table(0, TABLE_BLOCK)[1] == build_rope_table(0, TABLE_BLOCK)[1]}
    res["rope_table"] = table
    acc = [rope_accuracy(geo, p) for p in (0, OFFSET_1M)]
    res["rope_accuracy"] = acc
    crossing = {}
    for length, ms in ((2040, (2, 5, 17)), (4090, (8, 17))):
        ref = reference_m1(geo, length, n_tok)
        for m in ms:
            ring = RingKVCache.from_snapshot(prefill(geo, length), window=geo.window)
            c = compare(ref, rollout(geo, ring, n_tok, m))
            crossing[f"L{length}_M{m}"] = {"n_diff": c["n_diff"], "max_ulp": c["max_ulp"]}
    res["batch_vs_sequential"] = crossing
    rollbacks = {}
    for length in (2040, 4090):
        ref = reference_m1(geo, length, n_tok + GAMMA)
        for j in (0, 7, 15):
            for mode in ("accept_only", "write_then_rollback"):
                out, rb = rollback_run(geo, length, j, mode, n_tok)
                c = compare(ref, out)
                entry = {"n_diff": c["n_diff"], "max_ulp": c["max_ulp"]}
                if rb is not None:
                    entry.update(changed_fields=rb["changed_fields"], writes_during_rollback=rb["writes_during_rollback"],
                                 exactly_one_integer=rb["exactly_one_integer"])
                rollbacks[f"L{length}_j{j}_{mode}"] = entry
    res["rollback"] = rollbacks
    start = OFFSET_1M - geo.window
    ref_1m = reference_m1(geo, OFFSET_1M, n_tok, start=start)
    ring_1m = RingKVCache.from_snapshot(prefill(geo, OFFSET_1M, start=start), window=geo.window)
    c1m = compare(ref_1m, rollout(geo, ring_1m, n_tok, M_VERIFY))
    res["offset_1048000_M17"] = {"n_diff": c1m["n_diff"], "max_ulp": c1m["max_ulp"]}
    neg = negative_controls(geo, n_tok)
    res["negative_controls"] = neg
    guards = {}
    try:
        RingKVCache(geo.nkvh).rollback(1)
        guards["forward_rollback_refused"] = False
    except ValueError:
        guards["forward_rollback_refused"] = True
    try:
        small = RingKVCache(geo.nkvh, w_ring=2048, window=geo.window, pos=4000)
        z = mx.zeros((M_VERIFY, geo.nqh, HEAD_DIM), dtype=mx.bfloat16)
        kz = mx.zeros((geo.nkvh, M_VERIFY, HEAD_DIM), dtype=mx.bfloat16)
        det_sdpa_sliding_ring(z, small, kz, kz)
        guards["ring_2048_refused_by_r1"] = False
    except ValueError:
        guards["ring_2048_refused_by_r1"] = True
    res["guards"] = guards
    ok = (all(table.values())
          and all(a["rel_l2_q"] <= L2_LIMIT and a["rel_l2_k"] <= L2_LIMIT for a in acc)
          and all(v["n_diff"] == 0 and v["max_ulp"] == 0 for v in crossing.values())
          and all(v["n_diff"] == 0 and v["max_ulp"] == 0 for v in rollbacks.values())
          and all(v["exactly_one_integer"] for v in rollbacks.values() if "exactly_one_integer" in v)
          and res["offset_1048000_M17"]["n_diff"] == 0
          and all(n > 0 for n in neg.values())
          and all(guards.values()))
    res["summary"] = {
        "bit_diffs_across_2048_and_4096": sum(v["n_diff"] for v in crossing.values()),
        "bit_diffs_after_rollback": sum(v["n_diff"] for v in rollbacks.values()),
        "writes_during_rollback": sum(v.get("writes_during_rollback", 0) for v in rollbacks.values()),
        "negative_controls_caught": f"{sum(1 for n in neg.values() if n > 0)}/{len(neg)}",
    }
    res["ok"] = bool(ok)
    return res


# ======================================================================================
# 8. Reproduction of the observed mlx_lm RotatingKVCache rollback limit (no model, synthetic marker keys)
# ======================================================================================
def apple_repro(window: int = 2048, start: int = 1990, gamma: int = GAMMA, steps: int = 12) -> dict:
    """Drive the real `mlx_lm` functions (`RotatingKVCache`, `trim_prompt_cache`, the start check of
    `speculative_generate_step`) with synthetic marker keys: key value = position for accepted tokens, a negative
    number for rejected draft tokens. No model is loaded. Reports what the cache holds after each verify step."""
    import mlx_lm
    from mlx_lm.generate import speculative_generate_step
    from mlx_lm.models.cache import RotatingKVCache, can_trim_prompt_cache, trim_prompt_cache

    def filled(n):
        c = RotatingKVCache(max_size=window)
        t = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
        c.update_and_fetch(t, t)
        return c

    res: dict = {"mlx_lm_version": getattr(mlx_lm, "__version__", "?"), "window": window}
    res["trimmable_after_prompt"] = {str(n): bool(can_trim_prompt_cache([filled(n)])) for n in (2040, 2047, 2048, 2100)}

    class _Stub:  # never called before the start check
        layers = [None]

    try:
        gen = speculative_generate_step(mx.array([1], dtype=mx.uint32), _Stub(), _Stub(),
                                        prompt_cache=[filled(2100)], num_draft_tokens=gamma)
        next(gen)
        res["start_with_2100_tokens"] = {"error": None}
    except ValueError as ex:
        res["start_with_2100_tokens"] = {"error": "ValueError", "message": str(ex)}
    except Exception as ex:  # noqa: BLE001
        res["start_with_2100_tokens"] = {"error": type(ex).__name__, "message": str(ex)[:200]}

    # Runtime probe: verify block (gamma + 1) through update_and_fetch, then the rewind call trim_prompt_cache.
    c = filled(start)
    valid = list(range(start))
    p, neg = start, -1
    pattern = (3, 16, 0, 7, 5, 1)
    rows = []
    for s in range(steps):
        n = pattern[s % len(pattern)]
        tags = []
        for k in range(gamma + 1):
            if k <= n:
                tags.append(float(p + k))
            else:
                tags.append(float(neg))
                neg -= 1
        a = mx.array(tags, dtype=mx.float32).reshape(1, 1, -1, 1)
        c.update_and_fetch(a, a)
        requested = gamma - n
        trimmed = trim_prompt_cache([c], requested)
        valid += list(range(p, p + n + 1))
        p += n + 1
        visible = np.array(c._temporal_order(c.keys)).reshape(-1)[-(window - 1):]
        expected = np.array(valid[-(window - 1):], dtype=np.float32)
        rows.append({
            "step": s, "accepted": n, "trim_requested": requested, "trim_done": int(trimmed),
            "cache_offset": int(c.offset), "true_length": len(valid),
            "rejected_tokens_visible": int((visible < 0).sum()),
            "content_correct": bool(visible.shape == expected.shape and np.array_equal(visible, expected)),
        })
    refused = [x for x in rows if x["trim_requested"] > 0 and x["trim_done"] < x["trim_requested"]]
    res["runtime_probe"] = {"start": start, "gamma": gamma, "steps": rows}
    res["summary"] = {
        "verify_steps": len(rows),
        "trims_refused": len(refused),
        "first_refused_at_offset": refused[0]["cache_offset"] if refused else None,
        "max_rejected_tokens_visible": max(x["rejected_tokens_visible"] for x in rows),
        "max_offset_drift": max(x["cache_offset"] - x["true_length"] for x in rows),
        "steps_with_wrong_content": sum(1 for x in rows if not x["content_correct"]),
    }
    res["limit_observed"] = bool(refused) and res["summary"]["max_rejected_tokens_visible"] > 0
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys

    ap =argparse.ArgumentParser(description="0-ULP RoPE + 4096-slot O(1) rollback ring buffer (self-test / repro)")
    ap.add_argument("--selftest", action="store_true", help="live GPU self-test (default)")
    ap.add_argument("--apple-repro", action="store_true", help="reproduce the mlx_lm RotatingKVCache rollback limit")
    ap.add_argument("--tokens", type=int, default=32, help="tokens per rollout in the self-test (default 32)")
    args = ap.parse_args(argv)
    if args.apple_repro:
        try:
            result = apple_repro()
        except ImportError as ex:
            print(json.dumps({"skipped": f"mlx_lm not importable: {ex}"}))
            return 2
        print(json.dumps(result, indent=1))
        return 0
    if not mx.metal.is_available():
        print(json.dumps({"skipped": "no Metal GPU"}))
        return 2
    result = selftest(n_tok=args.tokens)
    print(json.dumps(result, indent=1))
    s = result["summary"]
    sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: {s['bit_diffs_across_2048_and_4096']} bit diffs across "
                     f"2048/4096, {s['bit_diffs_after_rollback']} after rollback, {s['writes_during_rollback']} writes "
                     f"on rollback, {s['negative_controls_caught']} negative controls caught\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    sys.exit(main())
