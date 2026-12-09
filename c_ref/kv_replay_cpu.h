/* KV-ReplayProof: public C99 interface of the CPU reference (libkv_replay_cpu).
 *
 * 1. kv_page_hash_u32_cpu: a 64-bit digest (two independent 32-bit passes) of one KV-cache page. Pure 32-bit
 *    integer arithmetic, no floating point. It is the bit-exact reference of the Metal kernel `kv_page_hash_u32`
 *    in zeroulp/kv_replay.py. The per-word terms are combined with XOR, which is commutative and associative, so
 *    any split of a page over GPU threads, SIMD groups and threadgroups gives the same digest.
 *
 *      seed s_p     = xxh32-style mix of the 7 metadata words (layer_id, head_id, page_idx, kv_tag, dtype_tag,
 *                     n_words low 32 bits, n_words high 32 bits), start value PRIME32_5 + p * PRIME32_1 + 28
 *      term m_p(i)  = avalanche(words[i] ^ (i * K_p + s_p))     K_0 = PRIME32_1, K_1 = PRIME32_2, i = (uint32_t)i
 *      digest h_p   = avalanche(XOR over i of m_p(i) ^ s_p)
 *      avalanche(h) = the xxHash32 final mix (xor-shift 15, * PRIME32_2, xor-shift 13, * PRIME32_3, xor-shift 16)
 *
 *    The position salt i * K_p makes a word's term depend on where it sits, so swapping two words or repeating a
 *    word an even number of times does not cancel out. The avalanche is a bijection of 32-bit words, so a change of
 *    a single word always changes both halves of the digest. It is a checksum against accidental drift, not a
 *    cryptographic MAC: someone who wants a collision can construct one.
 *
 * 2. kv_ulp_diff_f32: exact IEEE-754 comparison of two fp32 vectors (for example the logits of one decoding step)
 *    on the level of the 32-bit patterns, with an ARM64 NEON path and a scalar path that give bit-identical
 *    statistics (same integer counts, same double sums in the same order). Fixed summation order of the two double
 *    sums: value i goes to lane i % 8; inside each block of 256 values a lane sum starts at +0.0 and accumulates
 *    with fma in index order; at the end of a block each lane sum is added to its lane total; the 8 lane totals are
 *    combined as ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)).
 */
#ifndef KV_REPLAY_CPU_H
#define KV_REPLAY_CPU_H

#include <stdint.h>

#define KV_PRIME32_1 0x9E3779B1u
#define KV_PRIME32_2 0x85EBCA77u
#define KV_PRIME32_3 0xC2B2AE3Du
#define KV_PRIME32_4 0x27D4EB2Fu
#define KV_PRIME32_5 0x165667B1u

#define KV_META_WORDS 7 /* layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi       */
#define KV_TABLE_ROW 8  /* one row of a page table: the 7 metadata words + first word index */

/* Result of kv_ulp_diff_f32. ULP distance of a pair (x, y) that is not a NaN mismatch: with the sign-magnitude
 * order (+0.0 and -0.0 both map to 0, +Inf is one step above the largest finite value)
 *     same sign: |mag(x) - mag(y)|          different signs: mag(x) + mag(y)        (mag = bits & 0x7FFFFFFF)
 * so -0.0 vs +0.0 has distance 0 and is counted in sign_zero_diffs instead. */
typedef struct kv_ulp_stats {
    uint64_t n;                /* pairs compared                                                              */
    uint64_t bit_diffs;        /* pairs whose 32-bit patterns differ (every category below is a subset)       */
    uint64_t sign_zero_diffs;  /* +0.0 vs -0.0                                                                */
    uint64_t nan_mismatches;   /* different bits and at least one side NaN (left out of the ULP statistics)   */
    uint64_t inf_mismatches;   /* different bits, at least one side +-Inf, no NaN                             */
    uint64_t max_ulp;          /* largest ULP distance over the pairs that are not NaN mismatches             */
    uint64_t sum_ulp;          /* exact sum of those ULP distances                                            */
    uint64_t n_ulp;            /* number of those pairs (n - nan_mismatches)                                  */
    uint64_t first_diff_index; /* first index with different bits, UINT64_MAX if none                       */
    uint64_t neon_used;        /* 1 when the NEON path ran                                                    */
    double mean_ulp;           /* sum_ulp / n_ulp (0 when n_ulp == 0)                                         */
    double rel_l2;             /* sqrt(sum_sq_diff) / sqrt(sum_sq_ref); 0 when both are 0, +Inf when only ref is 0 */
    double sum_sq_diff;        /* sum of (a - b)^2 in double over the pairs where both values are finite      */
    double sum_sq_ref;         /* sum of b^2 over the same pairs (b is the reference)                          */
} kv_ulp_stats;

uint32_t kv_version(void);
int32_t kv_have_neon(void);

/* Building blocks, exported for tests. */
uint32_t kv_avalanche_u32(uint32_t h);
uint32_t kv_seed_u32(const uint32_t meta[KV_META_WORDS], uint32_t pass);

/* Digest of one page of n_words 32-bit words. out_h[0] = pass 0, out_h[1] = pass 1. */
void kv_page_hash_u32_cpu(const uint32_t *words, uint64_t n_words, uint32_t layer_id, uint32_t head_id,
                          uint32_t page_idx, uint32_t kv_tag, uint32_t dtype_tag, uint32_t out_h[2]);

/* Digests of many pages of one word buffer. table: n_pages rows of KV_TABLE_ROW words (7 metadata words, then
 * the index of the first word of the page in `words`; the page length is n_lo | n_hi << 32 from the metadata).
 * out_h: 2 * n_pages words. Returns 0 = ok, 1 = a page lies outside the buffer (nothing is read past n_total),
 * 2 = null pointer. */
int32_t kv_page_hash_table_cpu(const uint32_t *words, uint64_t n_total, const uint32_t *table, uint64_t n_pages,
                               uint32_t *out_h);

/* Compare a (the candidate) with b (the reference), n values. use_neon = 0 forces the scalar path; with
 * use_neon != 0 the NEON path runs when the library was built for ARM64 NEON. Returns 0 = ok, 2 = null pointer. */
int32_t kv_ulp_diff_f32(const float *a, const float *b, uint64_t n, int use_neon, kv_ulp_stats *out);

#endif
