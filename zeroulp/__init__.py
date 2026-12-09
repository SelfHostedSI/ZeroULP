"""ZeroULP: open verification, determinism and formal-proof building blocks for local LLM inference.

* `zeroulp.verify`      - one-file verifier for OpenAI-compatible local endpoints (repeat / seed / cross-endpoint).
* `zeroulp.nax_kernels` - deterministic Metal 4 NAX kernels (needs MLX; imported lazily, not by this package).
* `zeroulp.rope_ring`   - 0-ULP RoPE + 4096-slot O(1) rollback ring buffer for sliding-window attention (needs MLX).
* `zeroulp.sametext`    - drafter-invariant speculative sampling at T > 0 (Philox + Gumbel-max; needs MLX, imported lazily).
* `zeroulp.replay_proof` - pure C99 CPU == Metal GPU replay of a transformer layer, 0 ULP (C reference in `c_ref/`; GPU part needs MLX).
* `zeroulp.kv_replay`   - KV-ReplayProof: integer-only Metal KV-cache page hash (bit-identical to the C99 reference in
                          `c_ref/kv_replay_cpu.c`) plus a C99 + ARM64 NEON fp32 logit ULP diff; D0..D3 certification of
                          KV-cache append, trim, rollback and checkpoint (GPU part needs MLX, imported lazily).
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
