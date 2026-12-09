/* ReplayProof: pure C99 CPU reference. No Metal or Apple dependency (any C99 compiler with fmaf).
 * Build: cc -std=c99 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pedantic -fPIC -shared -lm
 * (macOS: -dynamiclib instead of -fPIC -shared). zeroulp/replay_proof.py builds it into a temporary directory. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "replay_cpu.h"

static inline uint32_t rp_as_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float rp_as_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

#define DET_FMA(a, b, c) fmaf((a), (b), (c))
#define DET_INLINE static inline
#define DET_U32 uint32_t
#define DET_I32 int32_t
#define DET_AS_U32(x) rp_as_u32(x)
#define DET_AS_F32(u) rp_as_f32(u)
#define DET_PRIV
#define DET_GIN const float *
#define DET_GOUT float *
#define DET_EXP_SEL det_exp_f32
#define DET_RSQRT_SEL det_rsqrt_f32
#define DET_RECIP_SEL det_recip_f32

#include "replay_core.h"

#define RP_G (RP_HQ / RP_HKV)

void rp_dims(int32_t out[5]) {
    out[0] = RP_D;
    out[1] = RP_HQ;
    out[2] = RP_HKV;
    out[3] = RP_DH;
    out[4] = RP_CH;
}

void rp_exp_arr(const float *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = det_exp_f32(x[i]);
}

void rp_rsqrt_arr(const float *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = det_rsqrt_f32(x[i]);
}

void rp_recip_arr(const float *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = det_recip_f32(x[i]);
}

void rp_bf16_arr(const float *x, float *y, int64_t n, int32_t trunc) {
    for (int64_t i = 0; i < n; i++) y[i] = trunc ? det_bf16_trunc(x[i]) : det_bf16_rne(x[i]);
}

void rp_native_exp_arr(const float *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = expf(x[i]);
}

void rp_native_rsqrt_arr(const float *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        float s = sqrtf(x[i]);
        y[i] = 1.0f / s;
    }
}

float rp_tree_sum(const float *x, int32_t n) {
    det_tree t;
    for (int32_t i = 0; i < n; i++) det_tree_push(&t, i, x[i]);
    return det_tree_result(&t, n);
}

/* Negative control: linear sum in reversed order. */
static float rp_dot_rev(const float *a, int32_t sa, const float *b, int32_t sb, int32_t n) {
    float acc = a[(n - 1) * sa] * b[(n - 1) * sb];
    for (int32_t i = n - 2; i >= 0; i--) {
        float p = a[i * sa] * b[i * sb];
        acc = acc + p;
    }
    return acc;
}

static float rp_dot(int32_t flags, const float *a, int32_t sa, const float *b, int32_t sb, int32_t n) {
    if (flags & RP_FLAG_REVSUM) return rp_dot_rev(a, sa, b, sb, n);
    return det_dot_tree(a, sa, b, sb, n);
}

static void rp_quant(const float *src, float *dst, int64_t n, int32_t flags) {
    rp_bf16_arr(src, dst, n, (flags & RP_FLAG_BF16_TRUNC) ? 1 : 0);
}

int32_t rp_layer(int32_t m_rows, int32_t l_ctx, const float *x_raw, const float *g_raw,
                 const float *wq_raw, const float *wo_raw, const float *k_raw, const float *v_raw,
                 float *a_out, float *y_out, float *yb_out, int32_t flags) {
    const int32_t D = RP_D, DH = RP_DH, HQ = RP_HQ, HKV = RP_HKV, CH = RP_CH;
    if (m_rows < 1 || l_ctx < CH || (l_ctx % CH) != 0) return 1;
    const int32_t C = l_ctx / CH;
    if ((C & (C - 1)) != 0) return 1;
    const int64_t kv = (int64_t)l_ctx * HKV * DH;
    const int64_t md = (int64_t)m_rows * D;
    const int64_t mhl = (int64_t)m_rows * HQ * l_ctx;
    const int64_t mhc = (int64_t)m_rows * HQ * C;

    float *x = malloc(sizeof(float) * md), *g = malloc(sizeof(float) * D);
    float *wq = malloc(sizeof(float) * D * D), *wo = malloc(sizeof(float) * D * D);
    float *k = malloc(sizeof(float) * kv), *v = malloc(sizeof(float) * kv);
    float *r = malloc(sizeof(float) * m_rows), *xn = malloc(sizeof(float) * md), *q = malloc(sizeof(float) * md);
    float *s = malloc(sizeof(float) * mhl), *p = malloc(sizeof(float) * mhl);
    float *cm = malloc(sizeof(float) * mhc), *cl = malloc(sizeof(float) * mhc);
    float *oc = malloc(sizeof(float) * mhc * DH), *att = malloc(sizeof(float) * md);
    int32_t rc = 0;
    if (!x || !g || !wq || !wo || !k || !v || !r || !xn || !q || !s || !p || !cm || !cl || !oc || !att) {
        rc = 2;
        goto done;
    }
    rp_quant(x_raw, x, md, flags);
    rp_quant(g_raw, g, D, flags);
    rp_quant(wq_raw, wq, (int64_t)D * D, flags);
    rp_quant(wo_raw, wo, (int64_t)D * D, flags);
    rp_quant(k_raw, k, kv, flags);
    rp_quant(v_raw, v, kv, flags);

    /* RMSNorm */
    for (int32_t m = 0; m < m_rows; m++) {
        if (flags & RP_FLAG_REVSUM) {
            float ss = rp_dot_rev(x + (int64_t)m * D, 1, x + (int64_t)m * D, 1, D);
            float arg = DET_FMA(ss, RP_INV_D, RP_EPS);
            r[m] = det_rsqrt_f32(arg);
        } else {
            r[m] = det_rms_factor(x + (int64_t)m * D, D);
        }
    }
    for (int32_t m = 0; m < m_rows; m++) {
        for (int32_t i = 0; i < D; i++) {
            float t = x[(int64_t)m * D + i] * r[m];
            xn[(int64_t)m * D + i] = t * g[i];
        }
    }
    /* Q projection (scale 1/sqrt(DH) is exact) */
    for (int32_t m = 0; m < m_rows; m++) {
        for (int32_t o = 0; o < D; o++) {
            float d = rp_dot(flags, xn + (int64_t)m * D, 1, wq + o, D, D);
            q[(int64_t)m * D + o] = d * RP_QSCALE;
        }
    }
    /* Scores */
    for (int32_t m = 0; m < m_rows; m++)
        for (int32_t h = 0; h < HQ; h++)
            for (int32_t j = 0; j < l_ctx; j++) {
                const float *qa = q + (int64_t)m * D + h * DH;
                const float *ka = k + (int64_t)j * HKV * DH + (h / RP_G) * DH;
                s[((int64_t)m * HQ + h) * l_ctx + j] = rp_dot(flags, qa, 1, ka, 1, DH);
            }
    /* Split-K blocks: statistics */
    for (int32_t m = 0; m < m_rows; m++)
        for (int32_t h = 0; h < HQ; h++)
            for (int32_t c = 0; c < C; c++) {
                int64_t base = ((int64_t)m * HQ + h) * l_ctx + (int64_t)c * CH;
                int64_t idx = ((int64_t)m * HQ + h) * C + c;
                float mc;
                cl[idx] = det_chunk_stats(s + base, p + base, CH, &mc);
                cm[idx] = mc;
            }
    /* Split-K blocks: partial outputs */
    for (int32_t m = 0; m < m_rows; m++)
        for (int32_t h = 0; h < HQ; h++)
            for (int32_t c = 0; c < C; c++)
                for (int32_t d = 0; d < DH; d++) {
                    const float *pa = p + ((int64_t)m * HQ + h) * l_ctx + (int64_t)c * CH;
                    const float *va = v + (int64_t)c * CH * HKV * DH + (h / RP_G) * DH + d;
                    oc[(((int64_t)m * HQ + h) * C + c) * DH + d] = rp_dot(flags, pa, 1, va, HKV * DH, CH);
                }
    /* Fixed merge tree over the blocks */
    for (int32_t m = 0; m < m_rows; m++)
        for (int32_t h = 0; h < HQ; h++)
            for (int32_t d = 0; d < DH; d++) {
                det_mtree t;
                for (int32_t c = 0; c < C; c++) {
                    int64_t idx = ((int64_t)m * HQ + h) * C + c;
                    det_merge_push(&t, c, cm[idx], cl[idx], oc[idx * DH + d]);
                }
                att[(int64_t)m * D + h * DH + d] = det_merge_result(&t, C);
            }
    /* Output projection + residual */
    for (int32_t m = 0; m < m_rows; m++)
        for (int32_t o = 0; o < D; o++) {
            float a = rp_dot(flags, att + (int64_t)m * D, 1, wo + o, D, D);
            float xv = x[(int64_t)m * D + o];
            float yv = xv + a;
            a_out[(int64_t)m * D + o] = a;
            y_out[(int64_t)m * D + o] = yv;
            yb_out[(int64_t)m * D + o] = det_bf16_rne(yv);
        }
done:
    free(x); free(g); free(wq); free(wo); free(k); free(v); free(r); free(xn); free(q);
    free(s); free(p); free(cm); free(cl); free(oc); free(att);
    return rc;
}
