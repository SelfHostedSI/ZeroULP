/* KV-ReplayProof: pure C99 CPU reference (integer KV page hash + IEEE-754 bit / ULP diff of fp32 vectors).
 * No Metal or Apple dependency; ARM64 NEON is used when the compiler targets it, with a bit-identical scalar path.
 * Build: cc -std=c99 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pedantic -fPIC -shared -lm
 * (macOS: -dynamiclib instead of -fPIC -shared). zeroulp/kv_replay.py builds it into a temporary directory. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "kv_replay_cpu.h"

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define KV_NEON 1
#else
#define KV_NEON 0
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#define KV_VERSION 1u
#define KV_SIGN 0x80000000u
#define KV_MAG 0x7FFFFFFFu
#define KV_INF 0x7F800000u
#define KV_LANES 8   /* double partial sums: value i goes to lane i % 8 on both paths */
#define KV_BLOCK 256 /* block of the fixed summation order (32 iterations of 8 values) */

uint32_t kv_version(void) { return KV_VERSION; }

int32_t kv_have_neon(void) { return KV_NEON; }

/* ---------------------------------------------------------------------------------------------------------------
 * 1. Integer page hash
 * ------------------------------------------------------------------------------------------------------------- */
static inline uint32_t kv_aval(uint32_t h) {
    h ^= h >> 15;
    h *= KV_PRIME32_2;
    h ^= h >> 13;
    h *= KV_PRIME32_3;
    h ^= h >> 16;
    return h;
}

static inline uint32_t kv_rotl17(uint32_t x) { return (x << 17) | (x >> 15); }

uint32_t kv_avalanche_u32(uint32_t h) { return kv_aval(h); }

uint32_t kv_seed_u32(const uint32_t meta[KV_META_WORDS], uint32_t pass) {
    uint32_t h = KV_PRIME32_5 + pass * KV_PRIME32_1 + 28u;
    int k;
    for (k = 0; k < KV_META_WORDS; k++) {
        h += meta[k] * KV_PRIME32_3;
        h = kv_rotl17(h) * KV_PRIME32_4;
    }
    return kv_aval(h);
}

static void kv_hash_words(const uint32_t *words, uint64_t n_words, const uint32_t meta[KV_META_WORDS],
                          uint32_t out_h[2]) {
    uint32_t s0 = kv_seed_u32(meta, 0u);
    uint32_t s1 = kv_seed_u32(meta, 1u);
    uint32_t a0 = 0u;
    uint32_t a1 = 0u;
    uint64_t i;
    for (i = 0; i < n_words; i++) {
        uint32_t p = (uint32_t)i;
        uint32_t w = words[i];
        a0 ^= kv_aval(w ^ (p * KV_PRIME32_1 + s0));
        a1 ^= kv_aval(w ^ (p * KV_PRIME32_2 + s1));
    }
    out_h[0] = kv_aval(a0 ^ s0);
    out_h[1] = kv_aval(a1 ^ s1);
}

void kv_page_hash_u32_cpu(const uint32_t *words, uint64_t n_words, uint32_t layer_id, uint32_t head_id,
                          uint32_t page_idx, uint32_t kv_tag, uint32_t dtype_tag, uint32_t out_h[2]) {
    uint32_t meta[KV_META_WORDS];
    meta[0] = layer_id;
    meta[1] = head_id;
    meta[2] = page_idx;
    meta[3] = kv_tag;
    meta[4] = dtype_tag;
    meta[5] = (uint32_t)n_words;
    meta[6] = (uint32_t)(n_words >> 32);
    kv_hash_words(words, n_words, meta, out_h);
}

int32_t kv_page_hash_table_cpu(const uint32_t *words, uint64_t n_total, const uint32_t *table, uint64_t n_pages,
                               uint32_t *out_h) {
    uint64_t r;
    if (n_pages > 0 && (table == NULL || out_h == NULL)) return 2;
    for (r = 0; r < n_pages; r++) {
        const uint32_t *row = table + r * KV_TABLE_ROW;
        uint64_t n = (uint64_t)row[5] | ((uint64_t)row[6] << 32);
        uint64_t start = (uint64_t)row[7];
        if (start > n_total || n > n_total - start) return 1;
        if (n > 0 && words == NULL) return 2;
        kv_hash_words(words != NULL ? words + start : NULL, n, row, out_h + 2 * r);
    }
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------
 * 2. Bit / ULP diff of two fp32 vectors
 * ------------------------------------------------------------------------------------------------------------- */
static inline uint32_t kv_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

typedef struct kv_acc {
    uint64_t eq, nanm, infm, zero_d, max_ulp, sum_ulp;
    double sd[KV_LANES], sr[KV_LANES];
} kv_acc;

/* Values lo .. hi - 1 of one block (lo is a multiple of KV_BLOCK, hi - lo <= KV_BLOCK), every category exact. The
 * double sums of a block start at +0.0 in each of the 8 lanes (value i goes to lane i % 8) and are added to the lane
 * totals at the end of the block: this blocked order is the fixed summation order of both paths. Values that are not
 * finite on either side contribute +0.0. */
static void kv_block_exact(kv_acc *acc, const float *a, const float *b, uint64_t lo, uint64_t hi) {
    double ld[KV_LANES] = {0.0};
    double lr[KV_LANES] = {0.0};
    uint64_t i;
    int k;
    for (i = lo; i < hi; i++) {
        uint32_t ua = kv_bits(a[i]);
        uint32_t ub = kv_bits(b[i]);
        uint32_t ma = ua & KV_MAG;
        uint32_t mb = ub & KV_MAG;
        int eq = ua == ub;
        unsigned lane = (unsigned)(i % KV_LANES);
        double x = 0.0;
        double y = 0.0;
        double d;
        if (eq) acc->eq++;
        if (!eq && (ma > KV_INF || mb > KV_INF)) {
            acc->nanm++;
        } else {
            uint32_t ulp = ((ua ^ ub) & KV_SIGN) ? ma + mb : (ma > mb ? ma - mb : mb - ma);
            if (!eq && (ma == KV_INF || mb == KV_INF)) acc->infm++;
            if (ulp == 0u) acc->zero_d++;
            if (ulp > acc->max_ulp) acc->max_ulp = ulp;
            acc->sum_ulp += ulp;
        }
        if (ma < KV_INF && mb < KV_INF) {
            x = (double)a[i];
            y = (double)b[i];
        }
        d = x - y;
        ld[lane] = fma(d, d, ld[lane]);
        lr[lane] = fma(y, y, lr[lane]);
    }
    for (k = 0; k < KV_LANES; k++) {
        acc->sd[k] += ld[k];
        acc->sr[k] += lr[k];
    }
}

static uint64_t kv_first_diff(const float *a, const float *b, uint64_t n) {
    uint64_t i;
    for (i = 0; i < n; i++) {
        if (kv_bits(a[i]) != kv_bits(b[i])) return i;
    }
    return UINT64_MAX;
}

static void kv_finish(const kv_acc *acc, uint64_t n, kv_ulp_stats *out) {
    double sd = ((acc->sd[0] + acc->sd[1]) + (acc->sd[2] + acc->sd[3])) +
                ((acc->sd[4] + acc->sd[5]) + (acc->sd[6] + acc->sd[7]));
    double sr = ((acc->sr[0] + acc->sr[1]) + (acc->sr[2] + acc->sr[3])) +
                ((acc->sr[4] + acc->sr[5]) + (acc->sr[6] + acc->sr[7]));
    out->n = n;
    out->bit_diffs = n - acc->eq;
    out->nan_mismatches = acc->nanm;
    out->inf_mismatches = acc->infm;
    /* zero_d counts the pairs with ULP distance 0 that are not NaN mismatches: identical pairs and +0.0 / -0.0 */
    out->sign_zero_diffs = acc->zero_d - acc->eq;
    out->max_ulp = acc->max_ulp;
    out->sum_ulp = acc->sum_ulp;
    out->n_ulp = n - acc->nanm;
    out->mean_ulp = out->n_ulp ? (double)acc->sum_ulp / (double)out->n_ulp : 0.0;
    out->sum_sq_diff = sd;
    out->sum_sq_ref = sr;
    if (sr > 0.0) {
        out->rel_l2 = sqrt(sd) / sqrt(sr);
    } else {
        out->rel_l2 = sd > 0.0 ? (double)INFINITY : 0.0;
    }
}

static void kv_diff_scalar(const float *a, const float *b, uint64_t n, kv_acc *acc) {
    uint64_t lo;
    for (lo = 0; lo < n; lo += KV_BLOCK) kv_block_exact(acc, a, b, lo, n - lo < KV_BLOCK ? n : lo + KV_BLOCK);
}

#if KV_NEON
static inline void kv_add2(double *t, float64x2_t v) { vst1q_f64(t, vaddq_f64(vld1q_f64(t), v)); }

/* Blocks of 256 values without NaN / Inf on either side: exact integer statistics and the double sums of the block
 * in lane i % 8 (the same operations in the same order as kv_block_exact). A block with a NaN or an Inf is redone
 * by kv_block_exact, so the result equals the scalar path for every input. */
static void kv_diff_neon(const float *a, const float *b, uint64_t n, kv_acc *acc) {
    const uint32x4_t vmag = vdupq_n_u32(KV_MAG);
    const float64x2_t zero = vdupq_n_f64(0.0);
    const uint64x2_t vexp = vdupq_n_u64(0x7FF0000000000000ull);
    uint64x2_t tsum = vdupq_n_u64(0);
    uint32x4_t tmax = vdupq_n_u32(0);
    uint64_t nb = n / KV_BLOCK;
    uint64_t blk;
    for (blk = 0; blk < nb; blk++) {
        uint64_t base = blk * KV_BLOCK;
        float64x2_t d01 = zero, d23 = zero, d45 = zero, d67 = zero;
        float64x2_t r01 = zero, r23 = zero, r45 = zero, r67 = zero;
        uint64x2_t s0 = vdupq_n_u64(0), s1 = vdupq_n_u64(0);
        uint32x4_t e0 = vdupq_n_u32(0), e1 = vdupq_n_u32(0), z0 = vdupq_n_u32(0), z1 = vdupq_n_u32(0);
        uint32x4_t m0 = vdupq_n_u32(0);
        float64x2_t t;
        int k;
        for (k = 0; k < KV_BLOCK; k += 8) {
            const float *pa = a + base + k;
            const float *pb = b + base + k;
            float32x4_t fa0 = vld1q_f32(pa), fb0 = vld1q_f32(pb);
            float32x4_t fa1 = vld1q_f32(pa + 4), fb1 = vld1q_f32(pb + 4);
            uint32x4_t a0 = vreinterpretq_u32_f32(fa0), b0 = vreinterpretq_u32_f32(fb0);
            uint32x4_t a1 = vreinterpretq_u32_f32(fa1), b1 = vreinterpretq_u32_f32(fb1);
            uint32x4_t ma0 = vandq_u32(a0, vmag), mb0 = vandq_u32(b0, vmag);
            uint32x4_t ma1 = vandq_u32(a1, vmag), mb1 = vandq_u32(b1, vmag);
            uint32x4_t x0 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(veorq_u32(a0, b0)), 31));
            uint32x4_t x1 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(veorq_u32(a1, b1)), 31));
            uint32x4_t u0 = vbslq_u32(x0, vaddq_u32(ma0, mb0), vabdq_u32(ma0, mb0));
            uint32x4_t u1 = vbslq_u32(x1, vaddq_u32(ma1, mb1), vabdq_u32(ma1, mb1));
            float64x2_t xa, xb, dd;
            e0 = vsubq_u32(e0, vceqq_u32(a0, b0));
            e1 = vsubq_u32(e1, vceqq_u32(a1, b1));
            z0 = vsubq_u32(z0, vceqzq_u32(u0));
            z1 = vsubq_u32(z1, vceqzq_u32(u1));
            m0 = vmaxq_u32(m0, vmaxq_u32(u0, u1));
            s0 = vpadalq_u32(s0, u0);
            s1 = vpadalq_u32(s1, u1);
            xa = vcvt_f64_f32(vget_low_f32(fa0));
            xb = vcvt_f64_f32(vget_low_f32(fb0));
            dd = vsubq_f64(xa, xb);
            d01 = vfmaq_f64(d01, dd, dd);
            r01 = vfmaq_f64(r01, xb, xb);
            xa = vcvt_high_f64_f32(fa0);
            xb = vcvt_high_f64_f32(fb0);
            dd = vsubq_f64(xa, xb);
            d23 = vfmaq_f64(d23, dd, dd);
            r23 = vfmaq_f64(r23, xb, xb);
            xa = vcvt_f64_f32(vget_low_f32(fa1));
            xb = vcvt_f64_f32(vget_low_f32(fb1));
            dd = vsubq_f64(xa, xb);
            d45 = vfmaq_f64(d45, dd, dd);
            r45 = vfmaq_f64(r45, xb, xb);
            xa = vcvt_high_f64_f32(fa1);
            xb = vcvt_high_f64_f32(fb1);
            dd = vsubq_f64(xa, xb);
            d67 = vfmaq_f64(d67, dd, dd);
            r67 = vfmaq_f64(r67, xb, xb);
        }
        /* A NaN or an Inf on either side makes one of the block sums NaN or +Inf; finite values cannot overflow
         * (at most 32 squares below 4.7e77 per lane). */
        t = vaddq_f64(vaddq_f64(vaddq_f64(d01, d23), vaddq_f64(d45, d67)), vaddq_f64(vaddq_f64(r01, r23), vaddq_f64(r45, r67)));
        if (vmaxvq_u32(vreinterpretq_u32_u64(vcgeq_u64(vandq_u64(vreinterpretq_u64_f64(t), vexp), vexp))) != 0u) {
            kv_block_exact(acc, a, b, base, base + KV_BLOCK);
        } else {
            kv_add2(acc->sd, d01);
            kv_add2(acc->sd + 2, d23);
            kv_add2(acc->sd + 4, d45);
            kv_add2(acc->sd + 6, d67);
            kv_add2(acc->sr, r01);
            kv_add2(acc->sr + 2, r23);
            kv_add2(acc->sr + 4, r45);
            kv_add2(acc->sr + 6, r67);
            tsum = vaddq_u64(tsum, vaddq_u64(s0, s1));
            tmax = vmaxq_u32(tmax, m0);
            acc->eq += vaddvq_u32(vaddq_u32(e0, e1));
            acc->zero_d += vaddvq_u32(vaddq_u32(z0, z1));
        }
    }
    {
        uint64_t m = vmaxvq_u32(tmax);
        if (m > acc->max_ulp) acc->max_ulp = m;
        acc->sum_ulp += vgetq_lane_u64(tsum, 0) + vgetq_lane_u64(tsum, 1);
    }
    if (nb * KV_BLOCK < n) kv_block_exact(acc, a, b, nb * KV_BLOCK, n);
}

static uint64_t kv_first_diff_neon(const float *a, const float *b, uint64_t n) {
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32x4_t eq = vceqq_u32(vreinterpretq_u32_f32(vld1q_f32(a + i)), vreinterpretq_u32_f32(vld1q_f32(b + i)));
        if (vminvq_u32(eq) == 0u) break;
    }
    for (; i < n; i++) {
        if (kv_bits(a[i]) != kv_bits(b[i])) return i;
    }
    return UINT64_MAX;
}
#endif

int32_t kv_ulp_diff_f32(const float *a, const float *b, uint64_t n, int use_neon, kv_ulp_stats *out) {
    kv_acc acc;
    if (out == NULL || (n > 0 && (a == NULL || b == NULL))) return 2;
    memset(&acc, 0, sizeof acc);
    memset(out, 0, sizeof *out);
#if KV_NEON
    if (use_neon) {
        kv_diff_neon(a, b, n, &acc);
        kv_finish(&acc, n, out);
        out->first_diff_index = out->bit_diffs ? kv_first_diff_neon(a, b, n) : UINT64_MAX;
        out->neon_used = 1;
        return 0;
    }
#else
    (void)use_neon;
#endif
    kv_diff_scalar(a, b, n, &acc);
    kv_finish(&acc, n, out);
    out->first_diff_index = out->bit_diffs ? kv_first_diff(a, b, n) : UINT64_MAX;
    out->neon_used = 0;
    return 0;
}
