# Pre-Ship Quantization Audit Guide (Two-Tier + Release Certificate)

Apache-2.0 — Pure Python 3.10+ standard library (ZeroULP) + native C99 (ModelReceipt). Zero ML framework dependencies required on the auditing client.

---

## 1. Scope Boundary: Why Two Tiers Are Required

Static weight checks and live inference probes detect disjoint failure classes:

| Dimension | Tier A: Static (`modelreceipt --quant-audit`) | Tier B: Live (`python3 -m zeroulp.quant_audit`) |
|---|---|---|
| **Input** | Checkpoint shards (`*.safetensors`) on disk | Running OpenAI-compatible `/v1/completions` (+ `/tokenize`, optional `--tokenizer-dir`) |
| **Catches** | Non-finite `.scales`/`.biases` (`NaN`/`Inf`), extreme scale-leverage outliers (`max_abs_scale / p999_abs_scale > 50` when `max_abs_scale > 1.0`), zero-anchor/boundary-z ratios, and lossless negative-scale gauge relabeling (`neg_scale_frac`) | `±BOS` double-dissociation seesaw faults (`collapsed_with_bos` / `collapsed_without_bos`), `mean_nll_ratio` skew, MCQ answer flips, greedy 3-gram repetition loops, Python 1–3 space indentation artifacts, and `tokenizer_config.json` / `chat_template.jinja` BOS lint |
| **Blind spots alone** | Cannot observe activation outliers, KV/attention collapse induced by BOS presence or absence, chat-template BOS mismatches, or decoding loops | Cannot inspect per-group scale leverage inside weights or cryptographically hash checkpoint shards |

A quantized checkpoint can pass Tier A cleanly (`leverage_warning: false`, `0` non-finite parameters) and still collapse under `+BOS` or `no-BOS` at inference time (`FAIL_BOS_SEESAW`), or pass brief single-arm inference checks while hiding extreme weight scale outliers. Unified release certificates cross-bind both tiers to the same checkpoint via `bundle_merkle_root_sha256`.

---

## 2. Exit Code Reference

### Unified CLI (`python3 -m zeroulp.release_cert`)

| Exit Code | Verdict | Meaning |
|---:|---|---|
| `0` | `PASS` | Both Tier A and Tier B present and clean, verified BOS control (`bos_control.verified: true`), Merkle roots consistent (`bound: true` when both supplied), and all provided `.tsr` receipts valid and distinct |
| `2` | `WARN` | No hard failures, but `incomplete_coverage` (single tier only), `unbound_merkle_root` (one-sided Merkle root: supplied by one tier and omitted by the other), or non-fatal Tier B warning (`tier_b_unverified_bos`, `mild_bos_nll_skew`, `mild_loop_rate_skew`, `mild_qa_flip`, `mcq_probe_unscored`, `syntax_indent_artifact`, `bos_runtime_mismatch`, `chat_template_missing_bos`) |
| `3` | `FAIL` | Tier A failure (`tier_a_status_fail`, `tier_a_leverage_warning`, `tier_a_nonfinite_params`), Tier B `FAIL_BOS_SEESAW`, `bundle_merkle_root_mismatch`, `.tsr` error (invalid DER, digest mismatch, missing `--tsr` in `--verify-cert`, or duplicate TSR path/content/token), invalid `--verify-cert` payload or flag conflict, or malformed/missing input |
| `4` | `USAGE` | CLI argument parsing error |

### Component CLIs

- **Tier B (`python3 -m zeroulp.quant_audit`):** `0` = `PASS`, `1` = `ERROR` (runtime, HTTP transport, invalid `--tokenizer-dir`, or malformed server response), `2` = `WARN` (or CLI usage error), `3` = `FAIL_BOS_SEESAW`.
- **Standalone DER verifier (`python3 -m zeroulp.tsa_der`):** `0` = verified, `1` = verification/I/O error (`TSAVerificationError`, `ValueError`, or `OSError`), `2` = CLI usage error.
- **Tier A (`modelreceipt --quant-audit`):** `0` = `OK`/`WARN`, `1` = usage, `2` = structural/I/O error, `5` = health `FAIL` (`NaN`/`Inf`).

---

## 3. CLI Reference

### `python3 -m zeroulp.quant_audit`

- `--base-url BASE_URL` (required): OpenAI-compatible endpoint base URL (e.g. `http://127.0.0.1:8080/v1`)
- `--model MODEL` (required): Model identifier on the endpoint
- `--tokenizer-dir TOKENIZER_DIR`: Optional local model/tokenizer directory for `config.json`, `tokenizer_config.json`, and `chat_template.jinja` lint
- `--out OUT`: Output JSON receipt file or directory (default: `quant_audit.json`)
- `--timeout TIMEOUT`: Per-request HTTP timeout in seconds (default: `30.0`)
- `--bundle-merkle-root BUNDLE_MERKLE_ROOT`: Optional 64-char SHA-256 Merkle root from ModelReceipt
- `--api-key-env API_KEY_ENV`: Optional environment variable holding a bearer token
- `--timestamp [TSA_URL]`: Request and verify an RFC 3161 timestamp receipt for the JSON report

### `python3 -m zeroulp.release_cert`

- `--tier-a-json TIER_A_JSON`: Pre-computed `modelreceipt --quant-audit` JSON file
- `--modelreceipt-bin MODELRECEIPT_BIN`: Path to `modelreceipt` executable for live Tier A audit (requires `--checkpoint`)
- `--checkpoint CHECKPOINT`: Safetensors file or directory for `--modelreceipt-bin`
- `--quant-bits QUANT_BITS`: Optional bitwidth override passed to `modelreceipt` (requires `--modelreceipt-bin`)
- `--tier-b-json TIER_B_JSON`: Pre-computed `zeroulp.quant_audit` JSON file
- `--base-url BASE_URL`: OpenAI-compatible endpoint URL for live Tier B audit (requires `--model`)
- `--model MODEL`: Model identifier for live Tier B audit
- `--tokenizer-dir TOKENIZER_DIR`: Optional local tokenizer directory for Tier B lint
- `--timeout TIMEOUT`: HTTP timeout in seconds for live Tier B audit (default: `30.0`)
- `--api-key-env API_KEY_ENV`: Optional environment variable holding a bearer token
- `--tsr TSR`: RFC 3161 `.tsr` file to verify (repeatable; duplicate paths, file contents, or `(serial_hex, gen_time_utc, policy_oid)` tokens are rejected with exit `3`)
- `--verify-cert VERIFY_CERT`: Offline mode to verify an existing release certificate JSON and `--tsr` (requires at least one `--tsr`; cannot be combined with generation flags or `--out`)
- `--out OUT`: Optional path to write canonical release certificate JSON
- `--json`: Print canonical certificate JSON to stdout
- `--quiet`: Suppress stdout/stderr status output

### `python3 -m zeroulp.tsa_der`

- `--tsr TSR` (required): Path to RFC 3161 `.tsr` file
- `--digest DIGEST` | `--data DATA` (one required, mutually exclusive): Expected 64-char SHA-256 hex digest, or file whose SHA-256 digest is checked against the `.tsr`
- `--verify-chain`: Also invoke `openssl ts -verify`
- `--ca-file CA_FILE`: CA bundle PEM for `--verify-chain`
- `--untrusted UNTRUSTED`: Optional untrusted intermediate chain PEM for `--verify-chain`

---

## 4. Step-by-Step Workflow

### Step 1 — Tier A: Static Weight & Scale Audit (`modelreceipt`)

Generate a Merkle-bound static audit receipt without dumping full tensor lists (`--no-tensors`):

```bash
./modelreceipt --quant-audit --no-tensors --merkle ./model_dir > tier_a.json
# Optional bitwidth override if config.json lacks quantization.bits:
./modelreceipt --quant-audit --no-tensors --merkle --quant-bits 4 ./model_dir > tier_a.json
```

Extract the checkpoint Merkle root (if cross-binding manually):

```bash
MERKLE_ROOT=$(python3 -c 'import json; d=json.load(open("tier_a.json")); print(d.get("bundle_merkle_root_sha256") or d["merkle_root_sha256"])')
```

### Step 2 — Tier B: Live `±BOS` Seesaw Probe (`zeroulp.quant_audit`)

Start your local OpenAI-compatible inference server (e.g. on `http://127.0.0.1:8080/v1`), then run the 16-probe `+BOS` vs `no-BOS` audit:

```bash
python3 -m zeroulp.quant_audit \
  --base-url http://127.0.0.1:8080/v1 \
  --model my-quantized-model \
  --tokenizer-dir ./model_dir \
  --bundle-merkle-root "$MERKLE_ROOT" \
  --out tier_b.json
```

For authenticated endpoints, pass the environment variable name (never the token literal): `--api-key-env API_KEY`.

### Step 3 — Unified Release Certificate (`zeroulp.release_cert`)

**Option A — Combine pre-computed Tier A and Tier B JSON files:**

```bash
python3 -m zeroulp.release_cert \
  --tier-a-json tier_a.json \
  --tier-b-json tier_b.json \
  --out release_cert.json
```

**Option B — Run both tiers end-to-end in one command:**

```bash
python3 -m zeroulp.release_cert \
  --modelreceipt-bin ./modelreceipt \
  --checkpoint ./model_dir \
  --quant-bits 4 \
  --base-url http://127.0.0.1:8080/v1 \
  --model my-quantized-model \
  --tokenizer-dir ./model_dir \
  --out release_cert.json
```

### Step 4 — Timestamp & Offline Dual-TSA Verification (`--verify-cert`)

Request RFC 3161 `.tsr` receipts over the exact SHA-256 of `release_cert.json` (e.g., from two independent Time Stamping Authorities), then verify offline with zero network access:

```bash
# Example: create RFC 3161 query and submit to two independent TSAs
openssl ts -query -data release_cert.json -sha256 -no_nonce -cert -out cert.tsq
curl -sS -H "Content-Type: application/timestamp-query" --data-binary @cert.tsq https://tsa-a.example/tsr -o tsa1.tsr
curl -sS -H "Content-Type: application/timestamp-query" --data-binary @cert.tsq https://tsa-b.example/tsr -o tsa2.tsr

# Offline structural DER + raw-byte digest + metadata consistency verification
python3 -m zeroulp.release_cert \
  --verify-cert release_cert.json \
  --tsr tsa1.tsr \
  --tsr tsa2.tsr

# Optional: also verify X.509 certificate chain via OpenSSL for a single .tsr
python3 -m zeroulp.tsa_der \
  --tsr tsa1.tsr \
  --data release_cert.json \
  --verify-chain \
  --ca-file tsa_ca_bundle.pem
```

> **Operational checks:** `--verify-cert` requires at least one `--tsr` (use two distinct TSAs for dual-TSA policy) and rejects duplicate TSR paths, duplicate raw `.tsr` SHA-256 digests, or duplicate `(serial_hex, gen_time_utc, policy_oid)` tokens with exit `3`. Keep `release_cert.json` byte-identical after timestamping—reformatting or appending whitespace changes its SHA-256 and fails `--tsr` verification.

---

## 5. Sample JSON Snippets

### Tier A (`tier_a.json`, excerpt)

```json
{
  "modelreceipt": "1.4",
  "status": "OK",
  "merkle_root_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "quant_audit": {
    "version": "1.0.0",
    "scheme": "mr-quant-audit-v1",
    "bits": 4,
    "bits_source": "config_json",
    "pair_count": 256,
    "n_groups": 154163200,
    "n_nonfinite_scales": 0,
    "n_nonfinite_biases": 0,
    "zero_anchor_frac": 0.768515,
    "boundary_z_frac": 0.0,
    "neg_scale_frac": 0.504,
    "neg_scale_informational_lossless_relabeling": true,
    "max_abs_scale": 0.173828,
    "p999_abs_scale": 0.030801,
    "scale_p999_ratio": 5.64365,
    "leverage_warning": false
  }
}
```

### Tier B (`tier_b.json`, excerpt)

```json
{
  "schema": "zeroulp-quant-audit/1",
  "created_utc": "2026-12-09T12:00:00Z",
  "base_url": "http://127.0.0.1:8080/v1",
  "model": "my-quantized-model",
  "probe_count": 16,
  "probe_suite_sha256": "3333333333333333333333333333333333333333333333333333333333333333",
  "bundle_merkle_root_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "bos_control": {
    "mode": "verified_token_id_bos",
    "verified": true,
    "bos_token_id": 1,
    "bos_token": "<s>"
  },
  "metrics": {
    "mean_nll_ratio": 1.012,
    "nll_plus_bos": 0.81,
    "nll_no_bos": 0.80,
    "pos0_nll_delta": 0.005,
    "qa_flip_count": 0,
    "qa_flip_rate": 0.0,
    "qa_acc_plus_bos": 1.0,
    "qa_acc_no_bos": 1.0,
    "qa_target_mass_plus_bos": 0.99,
    "qa_target_mass_no_bos": 0.99,
    "loop_rate_plus_bos": 0.0,
    "loop_rate_no_bos": 0.0,
    "loop_rate_diff": 0.0,
    "indent_artifact_count": 0
  },
  "verdict": "PASS",
  "exit_code": 0,
  "polarity_fault": null,
  "remediation_hint": null,
  "warnings": []
}
```

### Unified Release Certificate (`release_cert.json`, excerpt)

```json
{
  "schema": "zeroulp-quant-release-cert/1",
  "created_utc": "2026-12-09T12:00:00Z",
  "verdict": "PASS",
  "exit_code": 0,
  "coverage": "dual_tier",
  "incomplete_coverage": false,
  "reasons": [],
  "informational_notes": [
    "neg_scale_frac=0.504000 (informational lossless gauge relabeling; non-warning)"
  ],
  "cross_binding": {
    "tier_a_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "tier_b_sha256": "2222222222222222222222222222222222222222222222222222222222222222",
    "bound": true,
    "tier_a_merkle_root": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "tier_b_merkle_root": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "bundle_merkle_root_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  }
}
```
