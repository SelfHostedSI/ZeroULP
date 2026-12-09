/* ReplayProof: public C99 interface of the CPU reference (libreplay_cpu). */
#ifndef REPLAY_CPU_H
#define REPLAY_CPU_H

#include <stdint.h>

#define RP_FLAG_REVSUM 1      /* negative control: reversed linear sums instead of the fixed tree */
#define RP_FLAG_BF16_TRUNC 2  /* negative control: truncate to bf16 instead of RNE               */

/* Geometry from replay_core.h: [D, HQ, HKV, DH, CH] */
void rp_dims(int32_t out[5]);

/* Element-wise operations (n values). */
void rp_exp_arr(const float *x, float *y, int64_t n);
void rp_rsqrt_arr(const float *x, float *y, int64_t n);
void rp_recip_arr(const float *x, float *y, int64_t n);
void rp_bf16_arr(const float *x, float *y, int64_t n, int32_t trunc);
void rp_native_exp_arr(const float *x, float *y, int64_t n);   /* libm expf (negative control)  */
void rp_native_rsqrt_arr(const float *x, float *y, int64_t n); /* 1/sqrtf (negative control)    */
float rp_tree_sum(const float *x, int32_t n);                   /* fixed pairwise tree, n = 2^k  */

/* Full forward pass of one layer: bf16 quantisation of the raw inputs, RMSNorm, Q projection,
 * GQA SDPA with a fixed split-K tree, output projection, residual.
 * x_raw [M*D], g_raw [D], wq_raw/wo_raw [D*D] (row = input), k_raw/v_raw [L*HKV*DH].
 * Outputs: a [M*D] (projection), y [M*D] = x + a, yb [M*D] = bf16(y).
 * Returns 0 = ok, 1 = wrong geometry, 2 = out of memory. */
int32_t rp_layer(int32_t m_rows, int32_t l_ctx, const float *x_raw, const float *g_raw,
                 const float *wq_raw, const float *wo_raw, const float *k_raw, const float *v_raw,
                 float *a_out, float *y_out, float *yb_out, int32_t flags);

#endif
