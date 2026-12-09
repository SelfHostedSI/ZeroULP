/*
 * ReplayProof: one shared IEEE-754 fp32 core for the C99 CPU reference AND the Metal GPU kernels.
 *
 * This single file is used verbatim by c_ref/replay_cpu.c (#include) and by zeroulp/replay_proof.py
 * (as the Metal kernel header text). Both sides therefore compile the same source text.
 *
 * The including file defines first:
 *   DET_FMA(a,b,c)  fmaf / metal::fma        DET_INLINE   static inline / inline
 *   DET_U32, DET_I32  uint32_t,int32_t / uint,int
 *   DET_AS_U32(x), DET_AS_F32(u)  bit reinterpretation (memcpy / as_type)
 *   DET_PRIV   address space of thread-local pointers ("" / thread)
 *   DET_GIN    pointer to an input buffer   (const float* / const device float*)
 *   DET_GOUT   pointer to an output buffer  (float* / device float*)
 *   DET_EXP_SEL, DET_RSQRT_SEL, DET_RECIP_SEL  select det_* (default) or native (GPU negative control only)
 *
 * Rules for bit identity:
 *   - Every intended multiply-add is an explicit DET_FMA.
 *   - Every product that is added afterwards sits in its OWN statement. Metal contracts a*b+c inside one
 *     expression into an fma even in the "safe" math mode (measured); C with -ffp-contract=off never does.
 *     Separate statements are fused by neither.
 *   - No division, no hardware exp/rsqrt/sqrt, no subnormals on the compute path.
 *   - Every sum runs over the same fixed pairwise tree (det_tree), independent of the batch size M.
 */

/* ---------------- Geometry of the test layer (one source for C and Python) ---------------- */
#define RP_D 1024          /* model width = RP_HQ * RP_DH                     */
#define RP_HQ 16           /* query heads                                     */
#define RP_HKV 4           /* KV heads (GQA, group of 4)                      */
#define RP_DH 64           /* head width                                      */
#define RP_CH 128          /* fixed split-K block size (independent of M, L)  */
#define RP_QSCALE 0.125f   /* 1/sqrt(RP_DH), an exact power of two           */
#define RP_INV_D 0.0009765625f /* 1/RP_D, exact                               */
#define RP_EPS 1e-6f
#define DET_TREE_MAX 24

/* ---------------- det_exp_f32: Cody-Waite + Cephes minimax polynomial + 2^k via bits ---------------- */
#define DET_EXP_LO (-80.0f)                 /* below: exactly 0 (no subnormals)              */
#define DET_EXP_HI 88.0f                    /* above: clamped                                */
#define DET_INV_LN2 1.44269502162933349609375f
#define DET_RND_C 12582912.0f                /* 1.5 * 2^23: round to the nearest integer      */
#define DET_LN2_HI 0.693359375f              /* few mantissa bits: k*LN2_HI is exact          */
#define DET_LN2_LO (-2.12194440e-4f)

DET_INLINE float det_exp_f32(float x) {
    if (!(x >= DET_EXP_LO)) {
        return 0.0f;                         /* NaN -> 0 as well (fixed rule)                 */
    }
    if (x > DET_EXP_HI) {
        x = DET_EXP_HI;
    }
    float t = DET_FMA(x, DET_INV_LN2, DET_RND_C);
    float kf = t - DET_RND_C;                /* k = rint(x/ln2), an exact integer             */
    DET_I32 k = (DET_I32)kf;
    float r = DET_FMA(-kf, DET_LN2_HI, x);
    r = DET_FMA(-kf, DET_LN2_LO, r);         /* |r| <= ln2/2                                  */
    float p = 1.9875691500e-4f;
    p = DET_FMA(p, r, 1.3981999507e-3f);
    p = DET_FMA(p, r, 8.3334519073e-3f);
    p = DET_FMA(p, r, 4.1665795894e-2f);
    p = DET_FMA(p, r, 1.6666665459e-1f);
    p = DET_FMA(p, r, 5.0000001201e-1f);
    float r2 = r * r;
    float y = DET_FMA(p, r2, r);
    y = y + 1.0f;
    float s = DET_AS_F32((DET_U32)(k + 127) << 23);
    return y * s;
}

/* ---------------- det_rsqrt_f32: bit-level start value + 3 fixed Newton steps ---------------- */
#define DET_RSQRT_MAGIC 0x5F375A86u
DET_INLINE float det_rsqrt_f32(float x) {
    if (!(x > 0.0f)) {
        return DET_AS_F32(0x7FC00000u);     /* x <= 0 or NaN -> NaN                          */
    }
    if (x > 3.0e38f) {
        return 0.0f;
    }
    float h = 0.5f * x;
    float y = DET_AS_F32(DET_RSQRT_MAGIC - (DET_AS_U32(x) >> 1));
    for (DET_I32 n = 0; n < 3; n++) {
        float hy = h * y;
        float e = DET_FMA(-hy, y, 0.5f);     /* 0.5 - h*y*y                                   */
        y = DET_FMA(y, e, y);                /* y * (1.5 - h*y*y)                             */
    }
    return y;
}

/* ---------------- det_recip_f32: bit-level start value + 4 fixed Newton steps (replaces division) ---------------- */
#define DET_RECIP_MAGIC 0x7EF311C3u
DET_INLINE float det_recip_f32(float x) {
    float y = DET_AS_F32(DET_RECIP_MAGIC - DET_AS_U32(x));
    for (DET_I32 n = 0; n < 4; n++) {
        float e = DET_FMA(-x, y, 1.0f);      /* 1 - x*y                                       */
        y = DET_FMA(y, e, y);
    }
    return y;
}

/* ---------------- bf16: round-to-nearest-even in pure integer arithmetic ---------------- */
DET_INLINE float det_bf16_rne(float x) {
    DET_U32 b = DET_AS_U32(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return DET_AS_F32((b | 0x00400000u) & 0xFFFF0000u);   /* NaN stays a (quiet) NaN */
    }
    DET_U32 bias = 0x7FFFu + ((b >> 16) & 1u);
    return DET_AS_F32((b + bias) & 0xFFFF0000u);
}

/* Only for the negative control wrong_bf16_trunc (CPU): truncate instead of RNE. */
DET_INLINE float det_bf16_trunc(float x) {
    return DET_AS_F32(DET_AS_U32(x) & 0xFFFF0000u);
}

/* ---------------- treeSum: fixed pairwise tree, kept as a stack (O(log n) memory) ---------------- */
/* For n = 2^k, det_tree_push(0..n-1) gives exactly ((v0+v1)+(v2+v3))+... ; left + right. */
typedef struct {
    float s[DET_TREE_MAX];
} det_tree;

DET_INLINE void det_tree_push(DET_PRIV det_tree *t, DET_I32 i, float v) {
    DET_I32 lvl = 0;
    while ((i >> lvl) & 1) {
        float left = t->s[lvl];
        v = left + v;
        lvl++;
    }
    t->s[lvl] = v;
}

DET_INLINE float det_tree_result(DET_PRIV det_tree *t, DET_I32 n) {
    DET_I32 lvl = 0;
    while ((1 << lvl) < n) {
        lvl++;
    }
    return t->s[lvl];
}

/* Dot product sum_i a[i*sa] * b[i*sb] over the fixed tree (n = 2^k). */
DET_INLINE float det_dot_tree(DET_GIN a, DET_I32 sa, DET_GIN b, DET_I32 sb, DET_I32 n) {
    det_tree t;
    for (DET_I32 i = 0; i < n; i++) {
        float p = a[i * sa] * b[i * sb];
        det_tree_push(&t, i, p);
    }
    return det_tree_result(&t, n);
}

/* RMSNorm factor: DET_RSQRT_SEL(mean(x^2) + eps). */
DET_INLINE float det_rms_factor(DET_GIN x, DET_I32 n) {
    float ss = det_dot_tree(x, 1, x, 1, n);
    float arg = DET_FMA(ss, RP_INV_D, RP_EPS);
    return DET_RSQRT_SEL(arg);
}

/* Split-K block: maximum, p_j = exp(s_j - m), l = treeSum(p). Writes p, returns l, m via *m_out. */
DET_INLINE float det_chunk_stats(DET_GIN s, DET_GOUT p, DET_I32 n, DET_PRIV float *m_out) {
    float m = s[0];
    for (DET_I32 j = 1; j < n; j++) {
        float v = s[j];
        m = (v > m) ? v : m;
    }
    det_tree t;
    for (DET_I32 j = 0; j < n; j++) {
        float d = s[j] - m;
        float e = DET_EXP_SEL(d);
        p[j] = e;
        det_tree_push(&t, j, e);
    }
    *m_out = m;
    return det_tree_result(&t, n);
}

/* Online-softmax merge of two partial blocks (a on the left, b on the right). */
typedef struct {
    float m[DET_TREE_MAX];
    float l[DET_TREE_MAX];
    float o[DET_TREE_MAX];
} det_mtree;

DET_INLINE void det_merge_push(DET_PRIV det_mtree *t, DET_I32 i, float m, float l, float o) {
    DET_I32 lvl = 0;
    while ((i >> lvl) & 1) {
        float ma = t->m[lvl];
        float la = t->l[lvl];
        float oa = t->o[lvl];
        float mm = (m > ma) ? m : ma;
        float da = ma - mm;
        float db = m - mm;
        float fa = DET_EXP_SEL(da);
        float fb = DET_EXP_SEL(db);
        float las = la * fa;
        float lbs = l * fb;
        float oas = oa * fa;
        float obs = o * fb;
        m = mm;
        l = las + lbs;
        o = oas + obs;
        lvl++;
    }
    t->m[lvl] = m;
    t->l[lvl] = l;
    t->o[lvl] = o;
}

/* Result after all n = 2^k blocks: o / l via DET_RECIP_SEL. */
DET_INLINE float det_merge_result(DET_PRIV det_mtree *t, DET_I32 n) {
    DET_I32 lvl = 0;
    while ((1 << lvl) < n) {
        lvl++;
    }
    float inv = DET_RECIP_SEL(t->l[lvl]);
    return t->o[lvl] * inv;
}
