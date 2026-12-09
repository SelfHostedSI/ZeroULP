"""Deterministic Metal 4 NAX kernels (`mpp::tensor_ops::matmul2d`) with a bit-exact schedule ("0 ULP").

Standalone port of the DetLayer v3 building blocks. Runs on one Apple-silicon Mac with MLX and a Metal 4 SDK
whose GPU supports NAX (observed on `applegpu_g17d`, M5 Ultra, macOS SDK 27.2).

Building blocks
---------------
1. `det_dense_nax_bf16`: dense projection `x[M, K] @ w[N, K]^T` as a NAX chain `bf16 x bf16 -> fp32` with
   `relaxed_precision = false` and a fixed `K` step of 16 (negative control: 32). Every output value is exactly one
   sequential NAX chain from `C = 0` over the whole `K` (`split_k_half=False`), or two half chains `0..K/2` and
   `K/2..K`, each from `C = 0`, plus exactly one fp32 addition `p0 + p1` (`split_k_half=True`; this is what
   tensor-parallel rank 0 + rank 1 + AllSum computes). Rows are zero-padded to blocks of 16. The result depends only
   on the `x` row, the `w` row, the `K` step and the half-chain choice - not on `M`, on the row/column slot or on the
   tile size.
2. `det_sdpa_v3_nax`: GQA-8 attention with a fixed split-K tree of `S = 16` splits. Every simdgroup handles 16
   rows (token x 8 query heads of one KV head). `Q K^T` runs on NAX `bf16 x bf16 -> fp32` (`K` step 16 over
   `head_dim`), the online softmax is row-local in a fixed order, `P V` runs on NAX `fp32 x bf16 -> fp32`
   (`relaxed = false`, `K` step 16 over the keys). Each row processes exactly the tiles of its own split in the same
   order as in a sequential `M = 1` rollout, hence 0 ULP across `M`. A fixed 4-level binary tree combines the splits.
3. `nax_selftest`: hardware self-test of the NAX invariances on the running Mac.

The fragment layouts of the cooperative tensors were determined live through the public
`get_multidimensional_index` API; see `nax_atlas/` and `nax_atlas/probe_nax_layout.py`.

Scope: determinism is a property of this fixed reduction schedule on the GPU that ran it. It is NOT claimed to be
identical to any other kernel, device family or compiler version, and it is not a proof about the Metal compiler.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx

N_SPLITS = 16
K_STEP = 16
K_STEP_WRONG = 32  # negative control: a 32-wide step changes the accumulation order

_HDR = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# Lane coordinates of the 16x16 fragments (bf16 x bf16, observed live):
#   fm = row (0..7, the second row is fm + 8), fn = first of 4 consecutive columns (0, 4, 8, 12)
_LANE = """
    const int qid = int(lane >> 2);
    const int fm = (qid & 4) | int((lane >> 1) & 3u);
    const int fn = ((qid & 2) | int(lane & 1u)) * 4;
"""

# ======================================================================================
# Kernel 0: x [M, K] (fp32 or bf16) -> bf16 in the A-fragment layout, rows zero-padded to blocks of 16
# ======================================================================================
_PACK_SOURCE = """
    const uint lane = thread_position_in_grid.x & 31u;
    const uint s = thread_position_in_grid.x >> 5;
    const uint t = thread_position_in_grid.y;
    const int M = int(cfg[0]);
    const int K = int(cfg[1]);
""" + _LANE + """
    vec<bfloat, 8> v;
    for (int i = 0; i < 2; ++i) {
        int r = 16 * int(t) + fm + 8 * i;
        vec<XT, 4> xv = vec<XT, 4>(0);
        if (r < M) xv = *(const device vec<XT, 4>*)(x + ulong(r) * ulong(K) + 16 * s + fn);
        for (int c = 0; c < 4; ++c) v[4 * i + c] = bfloat(xv[c]);   // round-to-nearest-even, like astype(bfloat16)
    }
    ((device vec<bfloat, 8>*)xp)[(ulong(t) * ulong(K / 16) + s) * 32u + lane] = v;
"""


def _dense_source(tm: int, kstep: int, u: int, direct: bool = False) -> str:
    """Generate the dense kernel: per simdgroup 32 columns x 16*tm rows, chain over K/KH in steps of `kstep`.

    `direct=True` (only `tm == 1`, i.e. M <= 16): the A fragment is loaded straight from `x` (fp32/bf16) and rounded
    to bf16 with round-to-nearest-even, rows >= M become +0 -> exactly the same bits as pack kernel + fragment buffer,
    one kernel launch less.
    """
    if direct and tm != 1:
        raise ValueError("direct requires tm == 1")
    ks = kstep // 16
    L: list[str] = []
    a = L.append
    a("""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint h = sg / NSG;                 // half chain (0 | 1)
    const uint sn = sg - h * NSG;
    const int M = int(cfg[0]);
    const int N = int(cfg[1]);
    const int K = int(cfg[2]);
    const int KS = K / 16;
""" + _LANE + """
    const int n0 = int(threadgroup_position_in_grid.x) * (NSG * 32) + int(sn) * 32;
    const int KL = K / KH;
    const int kb = int(h) * KL;
    const device bfloat* wr0 = (const device bfloat*)w + ulong(n0 + fm) * ulong(K) + kb + fn;
    const ulong wstep = 8ul * ulong(K);
""")
    if direct:
        a("""
    const bool xv0 = fm < M;
    const bool xv1 = fm + 8 < M;
    const device XT* xr0 = x + ulong(min(fm, M - 1)) * ulong(K) + kb + fn;
    const device XT* xr1 = x + ulong(min(fm + 8, M - 1)) * ulong(K) + kb + fn;
""")
    else:
        a("    const device vec<bfloat, 8>* xpv = (const device vec<bfloat, 8>*)xp + (kb / 16) * 32 + lane;")
    a("    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);")
    a("    matmul2d<desc, execution_simdgroup> op;")
    a("    auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();")
    a("    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();")
    for t in range(tm):
        a(f"    auto cc{t} = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();")
        a(f"    for (int e = 0; e < 16; ++e) cc{t}[e] = 0.0f;   // start with C = 0")
    if ks > 1:
        a("    auto cd = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();")
    a(f"    for (int k0 = 0; k0 < KL; k0 += {kstep * u}) {{")
    for uu in range(u):
        for s in range(ks):
            ko = f"(k0 + {uu * kstep + 16 * s})"
            for i in range(4):
                a(f"        vec<bfloat, 4> bw_{uu}_{s}_{i} = *(const device vec<bfloat, 4>*)(wr0 + {i} * wstep + {ko});")
            for t in range(tm):
                if direct:
                    a(f"        vec<XT, 4> xa_{uu}_{s} = *(const device vec<XT, 4>*)(xr0 + {ko});")
                    a(f"        vec<XT, 4> xb_{uu}_{s} = *(const device vec<XT, 4>*)(xr1 + {ko});")
                    a(f"        vec<bfloat, 8> ax_{uu}_{s}_{t};")
                    a("        for (int c = 0; c < 4; ++c) {")
                    a(f"            ax_{uu}_{s}_{t}[c] = xv0 ? bfloat(xa_{uu}_{s}[c]) : bfloat(0.0f);   // RNE like the pack kernel")
                    a(f"            ax_{uu}_{s}_{t}[4 + c] = xv1 ? bfloat(xb_{uu}_{s}[c]) : bfloat(0.0f);")
                    a("        }")
                else:
                    a(f"        vec<bfloat, 8> ax_{uu}_{s}_{t} = xpv[({t} * KS + {ko} / 16) * 32];")
    for uu in range(u):
        for t in range(tm):
            if ks > 1:
                # Negative control, K step 32: like matmul2d(K=32) with a memory destination -> D = chain from 0, then C += D
                a("        for (int e = 0; e < 16; ++e) cd[e] = 0.0f;")
            for s in range(ks):
                # B fragment (transposed): element 4 i + c = w[n0 + fm + 8 i][k + fn + c]
                for i in range(4):
                    for c in range(4):
                        a(f"        cb[{4 * i + c}] = bw_{uu}_{s}_{i}[{c}];")
                # A fragment: element 4 i + c = x[16 t + fm + 8 i][k + fn + c]
                for e in range(8):
                    a(f"        ca[{e}] = ax_{uu}_{s}_{t}[{e}];")
                a(f"        op.run(ca, cb, {'cd' if ks > 1 else f'cc{t}'});")
            if ks > 1:
                a(f"        for (int e = 0; e < 16; ++e) cc{t}[e] = cc{t}[e] + cd[e];")
    a("    }")

    # Destination fragment: element 8 f + 4 i + c = out[fm + 8 i][n0 + 16 f + fn + c]
    def acc(t: int, f: int, i: int, c: int) -> str:
        return f"cc{t}[{8 * f + 4 * i + c}]"

    a("    if (KH == 2) {")
    a(f"        threadgroup float red[NSG * {tm} * 16 * 32];")
    a("        if (h == 1u) {")
    for t in range(tm):
        for e in range(16):
            a(f"            red[((int(sn) * {tm} + {t}) * 16 + {e}) * 32 + int(lane)] = cc{t}[{e}];")
    a("        }")
    a("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    a("        if (h == 1u) return;")
    for t in range(tm):
        for e in range(16):
            a(f"        cc{t}[{e}] = cc{t}[{e}] + red[((int(sn) * {tm} + {t}) * 16 + {e}) * 32 + int(lane)];   // p0 + p1")
    a("    }")
    for t in range(tm):
        for i in range(2):
            a(f"    if ({16 * t + 8 * i} + fm < M) {{")
            a(f"        device float* o_ = out + ulong({16 * t + 8 * i} + fm) * ulong(N) + n0 + fn;")
            for f in range(2):
                a(f"        *(device float4*)(o_ + {16 * f}) = float4({acc(t, f, i, 0)}, {acc(t, f, i, 1)}, {acc(t, f, i, 2)}, {acc(t, f, i, 3)});")
            a("    }")
    return "\n".join(L)


# ======================================================================================
# Kernel S1: DetTree-SDPA v3 (NAX) pass 1 - 16 rows per simdgroup, one (split, KV head, row group) per threadgroup
# ======================================================================================
_SDPA_HEAD = """
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint sp = threadgroup_position_in_grid.x;
    const uint kv_h = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.z * RTG + sgi;

    const int M = int(cfg[0]);
    const int NQH = int(cfg[1]);
    const int L_TOTAL = int(cfg[3]);
    const int L_PREFIX = int(cfg[4]);
    const int REV = int(cfg[5]);
    const float scale = as_type<float>(cfg[6]);
    const int ROWS = 8 * M;
    threadgroup float ptg[RTG][TU][16 * 32];
    if (int(rt) * 16 >= ROWS) return;
""" + _LANE + """
    const int cbk = fn >> 1;   // fp32 fragments: first of 2 columns (0, 2, 4, 6), second group + 8

    // Rows of this lane: r = 16 rt + fm + 8 i -> token t = r / 8, head g = r % 8; each row owns its split range
    int rbeg[2], rend[2], posq[2];
    bool rok[2];
    for (int i = 0; i < 2; ++i) {
        int r = int(rt) * 16 + fm + 8 * i;
        rok[i] = r < ROWS;
        int t = rok[i] ? r / 8 : 0;
        int pq = L_PREFIX + t;
        int nt = (pq + 32) / 32;
        int tps = (nt + 15) / 16;
        int tb = int(sp) * tps;
        int te = min(nt, tb + tps);
        posq[i] = pq;
        rbeg[i] = (rok[i] && tb < te) ? tb : (1 << 30);
        rend[i] = (rok[i] && tb < te) ? te : -1;
    }
    const int gbeg = simd_min(min(rbeg[0], rbeg[1]));
    const int gend = simd_max(max(rend[0], rend[1]));

    constexpr auto dqk = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroup> opqk;
    constexpr auto dpv = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dpv, execution_simdgroup> oppv;

    auto qca = opqk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qcb = opqk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pca = oppv.template get_left_input_cooperative_tensor<float, bfloat, float>();
    auto pcb = oppv.template get_right_input_cooperative_tensor<float, bfloat, float>();

    vec<bfloat, 4> qa[4][2];
    for (int i = 0; i < 2; ++i) {
        int r = int(rt) * 16 + fm + 8 * i;
        int t = rok[i] ? r / 8 : 0, g = r % 8;
        const device bfloat* qr = (const device bfloat*)q + (ulong(t) * ulong(NQH) + ulong(kv_h) * 8ul + ulong(g)) * 64ul + fn;
        for (int s = 0; s < 4; ++s) qa[s][i] = rok[i] ? *(const device vec<bfloat, 4>*)(qr + 16 * s) : vec<bfloat, 4>(0);
    }

    float m_cur[2] = {-INFINITY, -INFINITY};
    float l_cur[2] = {0.0f, 0.0f};
    float o[2][16];   // [b][8 i + 2 j + c] -> row fm + 8 i, d = 32 b + cbk + 8 j + c
    for (int b = 0; b < 2; ++b) for (int e = 0; e < 16; ++e) o[b][e] = 0.0f;

    const device bfloat* kbase = (const device bfloat*)k_cache + ulong(kv_h) * ulong(L_TOTAL) * 64ul;
    const device bfloat* vbase = (const device bfloat*)v_cache + ulong(kv_h) * ulong(L_TOTAL) * 64ul;
    const int ntl = max(gend - gbeg, 0);

"""

_SDPA_FOOT = """    // --- write the partial results in the layout of the pass-2 reduction ---
    for (int i = 0; i < 2; ++i) {
        if (!rok[i]) continue;
        int r = int(rt) * 16 + fm + 8 * i;
        int t = r / 8, g = r % 8;
        uint idx = (uint(t) * uint(NQH) + kv_h * 8u + uint(g)) * 16u + sp;
        if (fn == 0) { part_m[idx] = m_cur[i]; part_l[idx] = l_cur[i]; }
        device float* po = part_o + ulong(idx) * 64ul + cbk;
        for (int b = 0; b < 2; ++b) for (int j = 0; j < 4; ++j)
            *(device float2*)(po + 32 * b + 8 * j) = float2(o[b][8 * i + 2 * j], o[b][8 * i + 2 * j + 1]);
    }
"""


def _sdpa_pass1_source(tu: int) -> str:
    """Pass 1 with `tu` tiles per loop iteration (speed only: loads and NAX operations of several tiles overlap;
    per row the order stays tile by tile exactly as with `tu = 1`)."""
    L: list[str] = []
    a = L.append
    a(_SDPA_HEAD)
    a(f"    for (int ti = 0; ti < ntl; ti += {tu}) {{")
    for z in range(tu):
        a(f"        const bool ok{z} = (ti + {z}) < ntl;")
        a(f"        const int tile{z} = REV ? (gend - 1 - (ti + {z})) : (gbeg + ti + {z});")
        a(f"        const int k0{z} = tile{z} * 32;")
        # K fragments (transposed): element 4 ii + c = K[k0 + fm + 8 ii][16 s + fn + c]
        a(f"        vec<bfloat, 4> kf{z}[4][4];")
        a("        for (int ii = 0; ii < 4; ++ii) {")
        a(f"            const device bfloat* kr = kbase + ulong(clamp(k0{z} + fm + 8 * ii, 0, L_TOTAL - 1)) * 64ul + fn;")
        a(f"            for (int s = 0; s < 4; ++s) kf{z}[s][ii] = *(const device vec<bfloat, 4>*)(kr + 16 * s);")
        a("        }")
    for z in range(tu):
        # S = Q K^T (16 x 32): 4 NAX steps over head_dim, start with C = 0
        a(f"        auto cs{z} = opqk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qca)>, metal::remove_addrspace_t<decltype(qcb)>, float>();")
        a(f"        for (int e = 0; e < 16; ++e) cs{z}[e] = 0.0f;")
        a("        for (int s = 0; s < 4; ++s) {")
        a("            for (int i = 0; i < 2; ++i) for (int c = 0; c < 4; ++c) qca[4 * i + c] = qa[s][i][c];")
        a(f"            for (int ii = 0; ii < 4; ++ii) for (int c = 0; c < 4; ++c) qcb[4 * ii + c] = kf{z}[s][ii][c];")
        a(f"            opqk.run(qca, qcb, cs{z});")
        a("        }")
    for z in range(tu):
        # Row-local online softmax in tile order (only rows whose split contains this tile)
        a(f"        float alpha{z}[2];")
        a(f"        bool upd{z}[2];")
        a("        for (int i = 0; i < 2; ++i) {")
        a(f"            upd{z}[i] = ok{z} && tile{z} >= rbeg[i] && tile{z} < rend[i];")
        a("            float sv[8];")
        a("            float mx_l = -INFINITY;")
        a("            for (int j = 0; j < 8; ++j) {")
        a(f"                int key = k0{z} + 16 * (j >> 2) + fn + (j & 3);")
        a(f"                float s_ = (key <= posq[i]) ? cs{z}[8 * (j >> 2) + 4 * i + (j & 3)] * scale : -INFINITY;")
        a("                sv[j] = s_;")
        a("                mx_l = metal::max(mx_l, s_);")
        a("            }")
        a("            mx_l = metal::max(mx_l, simd_shuffle_xor(mx_l, 1u));")
        a("            mx_l = metal::max(mx_l, simd_shuffle_xor(mx_l, 8u));")
        a("            float m_new = metal::max(m_cur[i], mx_l);")
        a("            float al = (m_cur[i] == -INFINITY) ? 0.0f : metal::exp(m_cur[i] - m_new);")
        a("            float pr[8];")
        a("            for (int j = 0; j < 8; ++j) {")
        a(f"                int key = k0{z} + 16 * (j >> 2) + fn + (j & 3);")
        a(f"                pr[j] = (upd{z}[i] && key <= posq[i]) ? metal::exp(sv[j] - m_new) : 0.0f;")
        a(f"                ptg[sgi][{z}][(fm + 8 * i) * 32 + 16 * (j >> 2) + fn + (j & 3)] = pr[j];")
        a("            }")
        a("            float lt = ((pr[0] + pr[1]) + (pr[2] + pr[3])) + ((pr[4] + pr[5]) + (pr[6] + pr[7]));")
        a("            lt = lt + simd_shuffle_xor(lt, 1u);")
        a("            lt = lt + simd_shuffle_xor(lt, 8u);")
        a(f"            alpha{z}[i] = al;")
        a(f"            if (upd{z}[i]) {{")
        a("                l_cur[i] = metal::fma(al, l_cur[i], lt);")
        a("                m_cur[i] = m_new;")
        a("            }")
        a("        }")
    a("        simdgroup_barrier(mem_flags::mem_threadgroup);")
    # O_tile = P V (16 x 64): NAX fp32 x bf16, 2 steps over the 32 keys, start with C = 0
    a("        for (int b = 0; b < 2; ++b) {")
    for z in range(tu):
        a(f"            auto co{z} = oppv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pca)>, metal::remove_addrspace_t<decltype(pcb)>, float>();")
        a(f"            for (int e = 0; e < 16; ++e) co{z}[e] = 0.0f;")
        a("            for (int s = 0; s < 2; ++s) {")
        # A (fp32): element 4 i + 2 hh + c = P[fm + 8 i][16 s + cbk + 8 hh + c]
        a("                for (int i = 0; i < 2; ++i) for (int hh = 0; hh < 2; ++hh) for (int c = 0; c < 2; ++c)")
        a(f"                    pca[4 * i + 2 * hh + c] = ptg[sgi][{z}][(fm + 8 * i) * 32 + 16 * s + cbk + 8 * hh + c];")
        # B (bf16, not transposed): element 8 i + 2 j + c = V[k0 + 16 s + fm + 8 i][32 b + cbk + 8 j + c]
        a("                for (int i = 0; i < 2; ++i) {")
        a(f"                    const device bfloat* vr = vbase + ulong(clamp(k0{z} + 16 * s + fm + 8 * i, 0, L_TOTAL - 1)) * 64ul + 32 * b + cbk;")
        a("                    for (int j = 0; j < 4; ++j) {")
        a("                        vec<bfloat, 2> vv = *(const device vec<bfloat, 2>*)(vr + 8 * j);")
        a("                        pcb[8 * i + 2 * j] = vv[0];")
        a("                        pcb[8 * i + 2 * j + 1] = vv[1];")
        a("                    }")
        a("                }")
        a(f"                oppv.run(pca, pcb, co{z});")
        a("            }")
    for z in range(tu):
        a("            for (int i = 0; i < 2; ++i) {")
        a(f"                if (!upd{z}[i]) continue;")
        a(f"                for (int e = 8 * i; e < 8 * i + 8; ++e) o[b][e] = metal::fma(alpha{z}[i], o[b][e], co{z}[e]);")
        a("            }")
    a("        }")
    a("        simdgroup_barrier(mem_flags::mem_threadgroup);")
    a("    }")
    a(_SDPA_FOOT)
    return "\n".join(L)


# ======================================================================================
# Kernel S2: pass 2 - fixed 4-level 16-leaf binary tree over the splits (threadgroup = 64)
# ======================================================================================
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

// Exact global maximum (associative and commutative)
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
    // Strictly balanced 4-level binary tree with 16 leaves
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
    // Negative control: linear backward sum instead of the binary tree
    l_tot = 0.0f;
    o_tot = 0.0f;
    for (int s = 15; s >= 0; --s) {
        l_tot += ls[uint(s)];
        o_tot += os[uint(s)];
    }
}

out[(t * NQH + h) * 64u + d] = o_tot / l_tot;
"""

_KN: dict = {}


def _pack_kernel():
    if "pack" not in _KN:
        _KN["pack"] = mx.fast.metal_kernel(
            name="zeroulp_nax_pack_x", input_names=["x", "cfg"], output_names=["xp"], source=_PACK_SOURCE,
            header=_HDR, ensure_row_contiguous=True, compile_options={"math_mode": "safe"},
        )
    return _KN["pack"]


def _dense_kernel(tm: int, kstep: int, u: int, direct: bool = False):
    key = ("dense", tm, kstep, u, direct)
    if key not in _KN:
        _KN[key] = mx.fast.metal_kernel(
            name=f"zeroulp_nax_dense_tm{tm}_k{kstep}_u{u}{'_direct' if direct else ''}",
            input_names=["x" if direct else "xp", "w", "cfg"], output_names=["out"],
            source=_dense_source(tm, kstep, u, direct), header=_HDR, ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
    return _KN[key]


def _sdpa_pass1_kernel(tu: int):
    key = ("sdpa1", tu)
    if key not in _KN:
        _KN[key] = mx.fast.metal_kernel(
            name=f"zeroulp_nax_sdpa_v3_pass1_tu{tu}", input_names=["q", "k_cache", "v_cache", "cfg"],
            output_names=["part_m", "part_l", "part_o"], source=_sdpa_pass1_source(tu), header=_HDR,
            ensure_row_contiguous=True, compile_options={"math_mode": "safe"},
        )
    return _KN[key]


def _sdpa_reduce_kernel():
    if "reduce" not in _KN:
        _KN["reduce"] = mx.fast.metal_kernel(
            name="zeroulp_nax_sdpa_v3_reduce", input_names=["part_m", "part_l", "part_o", "cfg"],
            output_names=["out"], source=_SDPA_REDUCE_SOURCE, ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
    return _KN["reduce"]


# Speed parameters (they change only the speed, never the bits): simdgroups along N per threadgroup, unrolling
DENSE_NSG = 2
DENSE_U = 4
DENSE_DIRECT = True   # M <= 16 without a separate pack kernel (bit-identical, speed only)
SDPA_RTG = 3
SDPA_TU = 2


def pack_x_bf16(x_in: mx.array) -> mx.array:
    """`x [M, K]` (fp32/bf16) -> bf16 in the NAX A-fragment layout, rows zero-padded to blocks of 16."""
    m, k = int(x_in.shape[0]), int(x_in.shape[1])
    tm = (m + 15) // 16
    cfg = mx.array([m, k], dtype=mx.uint32)
    return _pack_kernel()(
        inputs=[x_in, cfg], template=[("XT", x_in.dtype)], grid=(32 * (k // 16), tm, 1),
        threadgroup=(256 if k >= 128 else 32 * (k // 16), 1, 1),
        output_shapes=[(tm * (k // 16) * 32 * 8,)], output_dtypes=[mx.bfloat16],
    )[0]


def det_dense_nax_bf16(x_in: mx.array, w_bf16: mx.array, *, split_k_half: bool = False, bad_k_step: bool = False) -> mx.array:
    """`x_in [M, K]` (fp32 is rounded to bf16 with RNE) times `w_bf16 [N, K]^T` -> `[M, N]` fp32 on NAX.

    `split_k_half=False`: one NAX chain over the whole `K`, starting from `C = 0`.
    `split_k_half=True`: two half chains `0..K/2` and `K/2..K`, each from `C = 0`, plus `p0 + p1`
    (equals TP = 2 with one AllSum).
    `bad_k_step=True`: negative control, `K` step 32 instead of 16. Observed live (M5 Ultra): with cooperative
    destination tensors MPP splits a 32-wide step bit-identically into two 16-wide instructions; with a memory
    destination `matmul2d(K=32)` computes `D = A B` from 0 per step and then `C += D`. Exactly that semantics is
    reproduced here, which yields different bits than the reference chain.
    """
    if x_in.ndim != 2 or w_bf16.ndim != 2:
        raise ValueError("det_dense_nax_bf16 expects x [M, K] and w [N, K]")
    m, k = int(x_in.shape[0]), int(x_in.shape[1])
    n, kw = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if w_bf16.dtype != mx.bfloat16:
        raise ValueError(f"w must be bfloat16, got {w_bf16.dtype}")
    if x_in.dtype not in (mx.float32, mx.bfloat16):
        raise ValueError(f"x must be float32 or bfloat16, got {x_in.dtype}")
    if k != kw:
        raise ValueError(f"K mismatch: x {k} vs w {kw}")
    if m < 1:
        raise ValueError("M >= 1 expected")
    kh = 2 if split_k_half else 1
    kstep = K_STEP_WRONG if bad_k_step else K_STEP
    u = DENSE_U
    if k % (kh * kstep * u) != 0:
        raise ValueError(f"K={k} must be divisible by {kh * kstep * u}")
    if n % 32 != 0:
        raise ValueError(f"N={n} must be divisible by 32")
    nsg = DENSE_NSG if n % (32 * DENSE_NSG) == 0 else 1
    tm = (m + 15) // 16
    cfg = mx.array([m, n, k], dtype=mx.uint32)
    if tm == 1 and DENSE_DIRECT:
        # M <= 16: load the A fragment straight from x (no pack kernel, bit-identical)
        kern, ein, tpl = _dense_kernel(1, kstep, u, True), x_in, [("XT", x_in.dtype)]
    else:
        kern, ein, tpl = _dense_kernel(tm, kstep, u), pack_x_bf16(x_in), []
    return kern(
        inputs=[ein, w_bf16, cfg],
        template=tpl + [("KH", kh), ("NSG", nsg)],
        grid=((n // (nsg * 32)) * nsg * kh * 32, 1, 1),
        threadgroup=(nsg * kh * 32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32],
    )[0]


def _scale_bits(scale: float) -> int:
    return int(np.array([scale], dtype=np.float32).view(np.uint32)[0])


def det_sdpa_v3_nax(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    scale: float,
    *,
    l_prefix: int,
    split_order_reversed: bool = False,
) -> mx.array:
    """`q [M, nqh, 64]` bf16, `k_cache`/`v_cache [nkvh, L_total, 64]` bf16 (nqh == 8 * nkvh) -> `[M, nqh, 64]` fp32.

    Token `t` sees the keys `0..l_prefix + t` (causal) with `N_SPLITS = 16` fixed splits per token, followed by the
    fixed 4-level binary tree (pass 2). `split_order_reversed` is the negative control.
    """
    m, nqh, hd = (int(s) for s in q.shape)
    nkvh, l_total, hd2 = (int(s) for s in k_cache.shape)
    if hd != 64 or hd2 != 64 or nqh != 8 * nkvh or tuple(v_cache.shape) != tuple(k_cache.shape):
        raise ValueError(f"GQA-8 with D=64 expected, got q {q.shape}, k {k_cache.shape}, v {v_cache.shape}")
    if q.dtype != mx.bfloat16 or k_cache.dtype != mx.bfloat16 or v_cache.dtype != mx.bfloat16:
        raise ValueError("q, k_cache and v_cache must be bfloat16")
    if l_prefix < 0 or l_prefix + m > l_total:
        raise ValueError(f"l_prefix+M={l_prefix + m} > l_total={l_total}")
    nrt = (8 * m + 15) // 16
    rtg = min(SDPA_RTG, nrt)
    nz = (nrt + rtg - 1) // rtg
    rev = 1 if split_order_reversed else 0
    cfg1 = mx.array([m, nqh, nkvh, l_total, l_prefix, rev, _scale_bits(scale)], dtype=mx.uint32)
    pm, pl, po = _sdpa_pass1_kernel(SDPA_TU)(
        inputs=[q, k_cache, v_cache, cfg1],
        template=[("RTG", rtg), ("TU", SDPA_TU)],
        grid=(32 * rtg * N_SPLITS, nkvh, nz),
        threadgroup=(32 * rtg, 1, 1),
        output_shapes=[(m, nqh, N_SPLITS), (m, nqh, N_SPLITS), (m, nqh, N_SPLITS, 64)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    cfg2 = mx.array([m, nqh, rev], dtype=mx.uint32)
    return _sdpa_reduce_kernel()(
        inputs=[pm, pl, po, cfg2],
        grid=(64 * m, nqh, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m, nqh, 64)],
        output_dtypes=[mx.float32],
    )[0]


# ======================================================================================
# Hardware self-test
# ======================================================================================
def diff_bits(a: mx.array, b: mx.array) -> int:
    """Number of fp32 values whose bit patterns differ (shape mismatch counts as everything differing)."""
    an = np.array(a.astype(mx.float32) if a.dtype != mx.float32 else a)
    bn = np.array(b.astype(mx.float32) if b.dtype != mx.float32 else b)
    if an.shape != bn.shape:
        return int(max(an.size, bn.size))
    return int(np.count_nonzero(an.view(np.uint32) != bn.view(np.uint32)))


def nax_selftest(seed: int = 693) -> dict:
    """Check live that `matmul2d` (`bf16 x bf16 -> fp32`, `relaxed=false`, `K` step 16) behaves as assumed."""
    rng = np.random.default_rng(seed)
    k, n = 8192, 256
    x = mx.array((rng.standard_normal((17, k)) * 0.5).astype(np.float32))
    w = mx.array((rng.standard_normal((n, k)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x, w)
    base = det_dense_nax_bf16(x[:16], w)
    # Row slot: reverse the rows -> the result rows must be reversed
    perm_r = mx.array(np.arange(15, -1, -1, dtype=np.int32))
    row = det_dense_nax_bf16(mx.contiguous(x[:16][perm_r]), w)
    row_diffs = diff_bits(row, base[perm_r])
    # Column slot: weight rows (= output columns) reversed and rotated by 37
    perm_c = mx.array(np.roll(np.arange(n - 1, -1, -1, dtype=np.int32), 37))
    col = det_dense_nax_bf16(x[:16], mx.contiguous(w[perm_c]))
    col_diffs = diff_bits(col, base[:, perm_c])
    # Zero-row padding across M
    ref17 = det_dense_nax_bf16(x, w)
    mx.eval(ref17)
    pad_diffs = 0
    for m in (1, 2, 5, 9, 16, 17):
        pad_diffs += diff_bits(det_dense_nax_bf16(mx.contiguous(x[:m]), w), ref17[:m])
    # Two half chains K/2 (TP=1) == one K/2 chain per rank plus one fp32 addition (TP=2)
    tp1 = det_dense_nax_bf16(x, w, split_k_half=True)
    p0 = det_dense_nax_bf16(mx.contiguous(x[:, : k // 2]), mx.contiguous(w[:, : k // 2]))
    p1 = det_dense_nax_bf16(mx.contiguous(x[:, k // 2:]), mx.contiguous(w[:, k // 2:]))
    splitk_diffs = diff_bits(tp1, p0 + p1)
    # Negative control: K step 32 instead of 16 must change bits
    bad_k_step_diffs = diff_bits(det_dense_nax_bf16(x, w, bad_k_step=True), ref17)
    ok = row_diffs == 0 and col_diffs == 0 and pad_diffs == 0 and splitk_diffs == 0 and bad_k_step_diffs > 0
    return {
        "ok": bool(ok),
        "row_diffs": int(row_diffs),
        "col_diffs": int(col_diffs),
        "pad_diffs": int(pad_diffs),
        "splitk_diffs": int(splitk_diffs),
        "bad_k_step_diffs": int(bad_k_step_diffs),
    }


if __name__ == "__main__":
    import json
    import sys

    sys.dont_write_bytecode = True
    result = nax_selftest()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)
