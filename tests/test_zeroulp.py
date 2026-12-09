"""ZeroULP test suite.

Run:  python -B -W error -m unittest discover -s tests -v

* `VerifyTests`   - `zeroulp.verify` against a local mock HTTP server, including negative controls: a flaky server, a
                    batch-dependent server, a seed-dependent server and two endpoints that disagree must all FAIL.
* `ReceiptTests`  - the RFC 3161 request is well-formed DER and carries nothing but the 32-byte hash.
* `NaxKernelTests`- live GPU tests (skipped without MLX + Metal): self-test, K-step negative control, batch invariance,
                    tensor-parallel split equality, split-K tree order.
* `RopeRingTests` - live GPU tests of the 0-ULP RoPE + 4096-slot rollback ring buffer: self-test, batch vs sequential
                    across 2048 and the 4096 wrap-around, O(1) rollback (one integer, 0 writes), negative controls
                    (`ring_2048`, `cos_sin_swapped`, ...), guards R1/R2, and the optional `mlx_lm` reproduction.
* `AirCertTests`  - `zeroulp.air_cert` (Metal 4.0 AIR / LLVM-IR certifier, 26 kernels of all 4 GPU modules): pure-text
                    rules on hand-written LLVM-IR with exact line numbers (fast math, fma count, native math, division,
                    latent contraction), the FMA matrix classifier, tree-shape helpers, the clean exit on machines without
                    the Metal compiler, and (with `xcrun metal`) the live self-test, the 40-cell FMA matrix, every one of
                    the 15 negative controls and the 3x bit-identical AIR hash.
* `SameTextCpuTests` / `SameTextGpuTests` - `zeroulp.sametext` (drafter-invariant speculative sampling at T > 0): Random123
                    vectors, the frozen fp32 log, tie rule, coupling theory, the draft oracle, then live GPU == CPU bits, the
                    speculative == autoregressive SHA-256 across 2048/4096 with real rollbacks and the negative controls.
* `ReplayProofCpuTests` / `ReplayProofGpuTests` - `zeroulp.replay_proof` (pure C99 CPU == Metal GPU, 0 ULP): warning-free
                    C99 build outside the repository, one shared core without division or library math, bf16 RNE ties,
                    the fixed summation tree, the pinned Apple GPU SHA-256 on the CPU alone, CPU negative controls, clean
                    skips; then live 0 bit diffs on 1,048,576 values per op and on full layers, and the negative controls.
* `KVReplayCpuTests` / `KVReplayGpuTests` - `zeroulp.kv_replay` (KV-ReplayProof): the page digest against an independent
                    pure-Python formula, the table function, the pinned Apple GPU digests on the CPU alone, 13 negative
                    controls, NEON == scalar ULP diff and its special values, the source and LLVM-IR float scans; then
                    live: the self-test, 0 floating-point instructions, CPU == GPU for 5 threadgroup sizes, a single bit
                    flip changes one page, quantised caches, a rotating cache that refuses to trim and a shallow snapshot.
* `GateTests`     - the release gate and the proof audit detect what they claim to detect (negative controls).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import importlib.util
import json
import os
import platform
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from zeroulp import air_cert as AC  # noqa: E402
from zeroulp import verify as V  # noqa: E402


def load_script(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relative))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Mock OpenAI-compatible server
# --------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt, seed = body["messages"][0]["content"], body["seed"]
        with srv.lock:
            srv.inflight += 1
            srv.calls += 1
            call_no = srv.calls
        try:
            base = "answer-" + hashlib.sha256(prompt.encode()).hexdigest()[:12]
            if srv.mode == "flaky":
                text = f"{base}-call{call_no}"
            elif srv.mode == "seed":
                text = f"{base}-seed{seed}"
            elif srv.mode == "batch":
                threading.Event().wait(0.2)  # let parallel requests overlap
                with srv.lock:
                    text = f"{base}-batch{srv.inflight}"
            elif srv.mode == "other":
                text = base + "-other-weights"
            else:
                text = base
            message = {"role": "assistant", "content": text}
            if srv.mode == "reasoning_stable":        # reasoning model: stable thinking text next to the answer
                message["reasoning_content"] = "think-" + base
            elif srv.mode == "reasoning_flaky":       # answer is stable, only the thinking text drifts
                message["reasoning_content"] = f"think-{base}-call{call_no}"
            elif srv.mode == "reasoning_alias":       # some servers call the field `reasoning`
                message["reasoning"] = f"think-{base}-call{call_no}"
        finally:
            with srv.lock:
                srv.inflight -= 1
        payload = json.dumps({"choices": [{"message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class MockServer:
    def __init__(self, mode: str = "deterministic"):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.mode, self.httpd.inflight, self.httpd.calls, self.httpd.lock = mode, 0, 0, threading.Lock()
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class _TsaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.headers["Content-Type"], data))
        self.send_response(200)
        self.send_header("Content-Length", "7")
        self.end_headers()
        self.wfile.write(b"FAKE-TS")


PROMPTS = ["first prompt", "second prompt"]


def run_verify(servers: dict[str, str], **kw) -> dict:
    opts = dict(runs=3, rounds=2, concurrency=2, timeout=20.0, max_tokens=8)
    opts.update(kw)
    return V.verify(servers, "mock-model", PROMPTS, **opts)


def failed(rep: dict) -> set[str]:
    return {r["check"] for r in rep["results"] if r["ok"] is False}


class VerifyTests(unittest.TestCase):
    def test_deterministic_endpoint_passes_everything(self):
        with MockServer() as url:
            rep = run_verify({"a": url})
        self.assertTrue(rep["ok"], rep["results"])
        self.assertEqual(rep["checks_failed"], 0)
        self.assertEqual({r["check"] for r in rep["results"]}, {"repeat", "seed", "concurrency"})
        self.assertEqual(rep["checks_executed"], 6)

    def test_flaky_endpoint_fails_repeat(self):
        with MockServer("flaky") as url:
            rep = run_verify({"a": url})
        self.assertFalse(rep["ok"])
        self.assertIn("repeat", failed(rep))

    def test_batch_dependent_endpoint_fails_only_concurrency(self):
        with MockServer("batch") as url:
            rep = run_verify({"a": url})
        self.assertEqual(failed(rep), {"concurrency"})

    def test_seed_dependent_endpoint_fails_seed_check(self):
        with MockServer("seed") as url:
            rep = run_verify({"a": url})
        self.assertIn("seed", failed(rep))

    def test_temperature_above_zero_skips_seed_check(self):
        with MockServer() as url:
            rep = run_verify({"a": url}, temperature=0.7)
        skipped = [r for r in rep["results"] if r["check"] == "seed"]
        self.assertTrue(all(r["ok"] is None for r in skipped))
        self.assertTrue(rep["ok"])

    def test_cross_endpoint_equal_and_different(self):
        with MockServer() as a, MockServer() as b:
            self.assertTrue(run_verify({"a": a, "b": b})["ok"])
        with MockServer() as a, MockServer("other") as b:
            rep = run_verify({"a": a, "b": b}, concurrency=0)
        self.assertEqual(failed(rep), {"cross"})

    def test_default_hash_ignores_reasoning_and_report_is_unchanged(self):
        """Backward compatibility: without the flag only `content` is hashed and the report has no new key."""
        with MockServer("reasoning_flaky") as url:
            rep = run_verify({"a": url})
        self.assertTrue(rep["ok"], rep["results"])
        self.assertNotIn("hash_reasoning", rep)
        with MockServer() as url:
            plain = run_verify({"a": url})
        self.assertEqual(sorted(plain), sorted(rep))

    def test_default_digest_is_the_plain_content_hash(self):
        self.assertEqual(V.output_digest("abc"), V.sha256_hex("abc"))
        self.assertEqual(V.output_digest("abc", "ignored"), V.sha256_hex("abc"))

    def test_reasoning_digest_is_separate_and_domain_separated(self):
        digest = V.output_digest("answer", "thinking", hash_reasoning=True)
        self.assertNotEqual(digest, V.output_digest("answer", hash_reasoning=False))
        self.assertNotEqual(digest, V.output_digest("answer", "thinking2", hash_reasoning=True))
        self.assertNotEqual(digest, V.output_digest("answer2", "thinking", hash_reasoning=True))
        # moving text from one field to the other must not collide, and an empty field is a defined value
        self.assertNotEqual(V.output_digest("ab", "", hash_reasoning=True), V.output_digest("", "ab", hash_reasoning=True))
        self.assertEqual(digest, V.output_digest("answer", "thinking", hash_reasoning=True))

    def test_hash_reasoning_catches_drift_in_the_thinking_text_only(self):
        with MockServer("reasoning_flaky") as url:
            rep = run_verify({"a": url}, hash_reasoning=True)
        self.assertFalse(rep["ok"])
        self.assertIn("repeat", failed(rep))
        self.assertTrue(rep["hash_reasoning"])

    def test_hash_reasoning_accepts_the_alias_field_and_stable_reasoning(self):
        with MockServer("reasoning_alias") as url:
            self.assertFalse(run_verify({"a": url}, hash_reasoning=True)["ok"])
        with MockServer("reasoning_stable") as url:
            rep = run_verify({"a": url}, hash_reasoning=True)
        self.assertTrue(rep["ok"], rep["results"])
        self.assertEqual(rep["checks_failed"], 0)

    def test_hash_reasoning_on_a_server_without_reasoning_still_passes(self):
        with MockServer() as url:
            self.assertTrue(run_verify({"a": url}, hash_reasoning=True)["ok"])

    def test_cli_hash_reasoning_flag(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with tempfile.TemporaryDirectory() as tmp, MockServer("reasoning_flaky") as url:
                base = ["-e", f"a={url}", "--model", "m", "--runs", "2", "--rounds", "1", "--out", tmp, "--prompt", "hello"]
                self.assertEqual(V.main(base), 0)                           # default: content only -> PASS
                self.assertEqual(V.main(base + ["--hash-reasoning"]), 1)    # with the flag the drift is caught
                with open(os.path.join(tmp, "zeroulp_report.md"), encoding="utf-8") as handle:
                    self.assertIn("reasoning_content", handle.read())

    def test_cli_exit_codes_and_files(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self._cli_exit_codes_and_files()

    def _cli_exit_codes_and_files(self):
        with tempfile.TemporaryDirectory() as tmp, MockServer() as url:
            code = V.main(["-e", f"a={url}", "--model", "m", "--runs", "2", "--rounds", "1", "--out", tmp, "--prompt", "hello"])
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "zeroulp_report.json"), encoding="utf-8") as handle:
                self.assertTrue(json.load(handle)["ok"])
            with open(os.path.join(tmp, "zeroulp_report.md"), encoding="utf-8") as handle:
                self.assertIn("**PASS**", handle.read())
        with tempfile.TemporaryDirectory() as tmp, MockServer("flaky") as url:
            self.assertEqual(V.main(["-e", f"a={url}", "--model", "m", "--runs", "2", "--out", tmp, "--prompt", "hello"]), 1)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(V.main(["-e", "a=http://127.0.0.1:9", "--model", "m", "--timeout", "2", "--out", tmp]), 2)


def _der(blob: bytes, offset: int = 0) -> tuple[int, bytes, int]:
    """Minimal DER reader (short lengths only): returns (tag, content, next offset)."""
    tag, length = blob[offset], blob[offset + 1]
    assert length < 0x80
    return tag, blob[offset + 2: offset + 2 + length], offset + 2 + length


class ReceiptTests(unittest.TestCase):
    def test_query_is_well_formed_der(self):
        digest = hashlib.sha256(b"report").digest()
        query = V.build_timestamp_query(digest, nonce=bytes(range(1, 9)))
        tag, body, end = _der(query)
        self.assertEqual((tag, end), (0x30, len(query)))
        tag, version, pos = _der(body)
        self.assertEqual((tag, version), (0x02, b"\x01"))
        tag, imprint, pos = _der(body, pos)
        self.assertEqual(tag, 0x30)
        tag, algorithm, ipos = _der(imprint)
        self.assertEqual(algorithm, bytes.fromhex("06096086480165030402010500"))  # OID sha256 + NULL
        tag, hashed, _ = _der(imprint, ipos)
        self.assertEqual((tag, hashed), (0x04, digest))
        tag, nonce, pos = _der(body, pos)
        self.assertEqual((tag, nonce), (0x02, bytes(range(1, 9))))
        tag, cert_req, pos = _der(body, pos)
        self.assertEqual((tag, cert_req, pos), (0x01, b"\xff", len(body)))
        with self.assertRaises(ValueError):
            V.build_timestamp_query(b"short")

    def test_receipt_request_contains_only_the_hash(self):
        tsa = ThreadingHTTPServer(("127.0.0.1", 0), _TsaHandler)
        tsa.received = []
        thread = threading.Thread(target=tsa.serve_forever, daemon=True)
        thread.start()
        try:
            report = b'{"secret prompt": "must never leave the machine"}\n'
            with tempfile.TemporaryDirectory() as tmp:
                info = V.request_receipt(report, f"http://127.0.0.1:{tsa.server_address[1]}/tsr", os.path.join(tmp, "r.json"))
                with open(os.path.join(tmp, "r.json.tsr"), "rb") as handle:
                    self.assertEqual(handle.read(), b"FAKE-TS")
        finally:
            tsa.shutdown()
            tsa.server_close()
            thread.join(timeout=5)
        (content_type, sent), = tsa.received
        self.assertEqual(content_type, "application/timestamp-query")
        self.assertEqual(len(sent), 69)  # 2-byte header + 67-byte request: hash, nonce, flags - nothing else
        self.assertIn(hashlib.sha256(report).digest(), sent)
        self.assertNotIn(b"secret", sent)
        self.assertEqual(info["sha256"], hashlib.sha256(report).hexdigest())


# --------------------------------------------------------------------------------------
# Live GPU tests
# --------------------------------------------------------------------------------------
try:
    import mlx.core as mx
    import numpy as np
    from zeroulp import nax_kernels as NX
    from zeroulp import rope_ring as RR
    from zeroulp import sametext as ST

    HAVE_GPU = bool(mx.metal.is_available())
except Exception:  # pragma: no cover - machines without MLX
    HAVE_GPU = False

try:
    import mlx_lm  # noqa: F401

    HAVE_MLX_LM = True
except Exception:  # pragma: no cover - machines without mlx_lm
    HAVE_MLX_LM = False


@unittest.skipUnless(HAVE_GPU, "needs MLX with a Metal GPU that supports Metal 4 NAX")
class NaxKernelTests(unittest.TestCase):
    @staticmethod
    def bf16(rng, shape, scale):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)

    def test_selftest(self):
        result = NX.nax_selftest()
        self.assertTrue(result["ok"], result)
        for field in ("row_diffs", "col_diffs", "pad_diffs", "splitk_diffs"):
            self.assertEqual(result[field], 0, field)
        self.assertGreater(result["bad_k_step_diffs"], 0)

    def test_wrong_k_step_negative_control(self):
        rng = np.random.default_rng(1)
        x = mx.array((rng.standard_normal((5, 4096)) * 0.5).astype(np.float32))
        w = self.bf16(rng, (64, 4096), 0.05)
        ref = NX.det_dense_nax_bf16(x, w)
        self.assertEqual(NX.diff_bits(ref, NX.det_dense_nax_bf16(x, w)), 0, "repeat must be bit-identical")
        self.assertGreater(NX.diff_bits(ref, NX.det_dense_nax_bf16(x, w, bad_k_step=True)), 0, "K step 32 must change bits")

    def test_dense_batch_size_invariance(self):
        rng = np.random.default_rng(2)
        x = mx.array((rng.standard_normal((17, 4096)) * 0.5).astype(np.float32))
        w = self.bf16(rng, (96, 4096), 0.05)
        full = NX.det_dense_nax_bf16(x, w)
        for m in (1, 2, 5, 9, 16):
            part = NX.det_dense_nax_bf16(mx.contiguous(x[:m]), w)
            self.assertEqual(NX.diff_bits(part, full[:m]), 0, f"M={m}")

    def test_two_ranks_equal_one_rank_with_half_chains(self):
        rng = np.random.default_rng(3)
        x = mx.array((rng.standard_normal((9, 4096)) * 0.5).astype(np.float32))
        w = self.bf16(rng, (64, 4096), 0.05)
        tp1 = NX.det_dense_nax_bf16(x, w, split_k_half=True)
        p0 = NX.det_dense_nax_bf16(mx.contiguous(x[:, :2048]), mx.contiguous(w[:, :2048]))
        p1 = NX.det_dense_nax_bf16(mx.contiguous(x[:, 2048:]), mx.contiguous(w[:, 2048:]))
        self.assertEqual(NX.diff_bits(tp1, p0 + p1), 0)
        self.assertGreater(NX.diff_bits(tp1, NX.det_dense_nax_bf16(x, w)), 0, "one long chain is a different schedule")

    def test_sdpa_batch_invariance_and_tree_order(self):
        rng = np.random.default_rng(4)
        nkvh, total, prefix, m = 2, 400, 300, 5
        k = self.bf16(rng, (nkvh, total, 64), 1.0)
        v = self.bf16(rng, (nkvh, total, 64), 1.0)
        q = self.bf16(rng, (m, 8 * nkvh, 64), 1.0)
        batch = NX.det_sdpa_v3_nax(q, k, v, 0.125, l_prefix=prefix)
        for t in range(m):
            single = NX.det_sdpa_v3_nax(mx.contiguous(q[t:t + 1]), k, v, 0.125, l_prefix=prefix + t)
            self.assertEqual(NX.diff_bits(single, batch[t:t + 1]), 0, f"token {t}")
        reversed_order = NX.det_sdpa_v3_nax(q, k, v, 0.125, l_prefix=prefix, split_order_reversed=True)
        self.assertGreater(NX.diff_bits(batch, reversed_order), 0, "reversed split order must change bits")


@unittest.skipUnless(HAVE_GPU, "needs MLX with a Metal GPU")
class RopeRingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = RR.Geometry(nqh=16, nkvh=2)  # small geometry, same kernels

    def test_selftest(self):
        result = RR.selftest(n_tok=16)
        self.assertTrue(result["ok"], result["summary"])
        self.assertEqual(result["summary"]["bit_diffs_across_2048_and_4096"], 0)
        self.assertEqual(result["summary"]["bit_diffs_after_rollback"], 0)
        self.assertEqual(result["summary"]["writes_during_rollback"], 0)
        self.assertEqual(result["summary"]["negative_controls_caught"], "8/8")
        for acc in result["rope_accuracy"]:
            self.assertLessEqual(max(acc["rel_l2_q"], acc["rel_l2_k"]), RR.L2_LIMIT, acc)

    def test_frozen_table(self):
        self.assertTrue(np.array_equal(RR.inv_freq_frozen().view(np.uint32), RR.inv_freq_recomputed().view(np.uint32)))
        tab, sha = RR.build_rope_table(1000, 64)
        tab2, sha2 = RR.build_rope_table(0, 2048)
        self.assertEqual(tab.tobytes(), tab2[1000:1064].tobytes(), "an entry depends only on its position")
        flipped, sha3 = RR.build_rope_table(1000, 64, bitflip=(5, 3, 0, 20))
        self.assertEqual(int(np.count_nonzero(flipped.view(np.uint32) != tab.view(np.uint32))), 1)
        self.assertNotEqual(sha, sha3)
        with self.assertRaises(ValueError):
            RR.build_rope_table((1 << 24) - 10, 64)

    def test_batch_equals_sequential_across_2048_and_ring_wrap(self):
        for length, m in ((2040, 17), (2040, 5), (4090, 17)):
            ref = RR.reference_m1(self.geo, length, 24)
            ring = RR.RingKVCache.from_snapshot(RR.prefill(self.geo, length), window=self.geo.window)
            c = RR.compare(ref, RR.rollout(self.geo, ring, 24, m))
            self.assertTrue(c["bit_identical"], (length, m, c))

    def test_rollback_changes_one_integer_and_stays_bit_exact(self):
        ref = RR.reference_m1(self.geo, 4090, 24 + RR.GAMMA)
        for j in (0, 3, 15):
            out, rb = RR.rollback_run(self.geo, 4090, j, "write_then_rollback", 24)
            self.assertEqual(rb["changed_fields"], ["pos"])
            self.assertEqual(rb["writes_during_rollback"], 0)
            self.assertTrue(rb["exactly_one_integer"])
            self.assertTrue(RR.compare(ref, out)["bit_identical"], j)

    def test_negative_controls_ring_2048_and_cos_sin_swapped(self):
        ref = RR.reference_m1(self.geo, 4090, 24 + RR.GAMMA)
        out, _ = RR.rollback_run(self.geo, 4090, 3, "write_then_rollback", 24, w_ring=2048, unguarded=True)
        self.assertGreater(RR.compare(ref, out)["n_diff"], 0, "a 2048-slot ring must corrupt a 2048 window at M = 17")
        ring = RR.RingKVCache.from_snapshot(RR.prefill(self.geo, 4090), window=self.geo.window)
        bad = RR.rollout(self.geo, ring, 24, RR.M_VERIFY, qk_fault="cos_sin_swapped")
        self.assertGreater(RR.compare(ref, bad)["n_diff"], 0, "swapped cos/sin must change bits")

    def test_guards(self):
        ring = RR.RingKVCache(2, pos=100)
        with self.assertRaises(ValueError):
            ring.rollback(101)
        with self.assertRaises(ValueError):
            ring.rollback(100 - (RR.W_RING_DEFAULT - RR.WINDOW_DEFAULT + 2))
        ring.rollback(90)
        self.assertEqual(ring.pos, 90)
        small = RR.RingKVCache(2, w_ring=2048, pos=4000)
        q = mx.zeros((17, 16, 64), dtype=mx.bfloat16)
        kv = mx.zeros((2, 17, 64), dtype=mx.bfloat16)
        with self.assertRaises(ValueError):
            RR.det_sdpa_sliding_ring(q, small, kv, kv)
        with self.assertRaises(ValueError):
            RR.det_qk_norm_rope_split(mx.zeros((1, 40 * 64)), 16, 2, 1.0, 1e-5, 0, fault="no_such_fault")

    @unittest.skipUnless(HAVE_MLX_LM, "needs mlx_lm")
    def test_mlx_lm_reproduction_runs(self):
        result = RR.apple_repro()
        summary = result["summary"]
        self.assertEqual(summary["verify_steps"], 12)
        self.assertEqual(summary["max_offset_drift"], max(r["cache_offset"] - r["true_length"]
                                                          for r in result["runtime_probe"]["steps"]))
        if result["mlx_lm_version"].startswith("0.32.3"):  # the version the published numbers were taken with
            self.assertTrue(result["limit_observed"])
            self.assertEqual(summary["trims_refused"], 4)
            self.assertEqual(summary["max_rejected_tokens_visible"], 51)
            self.assertEqual(result["start_with_2100_tokens"]["error"], "ValueError")


# --------------------------------------------------------------------------------------
# AIR-Cert (Metal 4.0 AIR / LLVM-IR certifier)
# --------------------------------------------------------------------------------------
HAVE_METAL_COMPILER = AC.toolchain_available()[0]

_AIR_HEAD = """; ModuleID = '<src>/k.metal'
target triple = "air64-apple-darwin27.2.0"

define void @k(float addrspace(1)* %a) local_unnamed_addr #0 {
entry:
  %x = load float, float addrspace(1)* %a, align 4
"""
_AIR_TAIL = """  store float %z, float addrspace(1)* %a, align 4
  ret void
}

declare float @air.fast_exp.f32(float)
declare float @llvm.fmuladd.f32(float, float, float)
attributes #0 = { mustprogress nounwind }
!air.kernel = !{!0}
!air.compile_options = !{!1}
!0 = !{void (float addrspace(1)*)* @k, !{}}
!1 = !{!"@OPTION@"}
"""


def synthetic_air(body: str, option: str = "air.compile.fast_math_disable") -> str:
    """Tiny hand-written AIR module: kernel `k` with `body` instructions (the first one is on line 7)."""
    return _AIR_HEAD + body + _AIR_TAIL.replace("@OPTION@", option)


class AirCertTests(unittest.TestCase):
    def analyze(self, body: str, **kwargs) -> dict:
        return AC.analyze_air(synthetic_air(body, **kwargs), "k")

    def test_clean_module_passes(self):
        rec = self.analyze("  %y = fadd float %x, %x\n  %z = fmul float %y, %x\n")
        self.assertEqual(rec["status"], "PASS", rec["diagnostics"])
        self.assertEqual(rec["fast_math"]["fmf_flagged_instructions"], 0)

    def test_every_fast_math_flag_is_rejected_with_its_line_number(self):
        for flag in AC.FORBIDDEN_FMF:
            with self.subTest(flag=flag):
                rec = self.analyze(f"  %y = fadd {flag} float %x, %x\n  %z = fmul float %y, %x\n")
                self.assertEqual(rec["status"], "FAIL")
                hit = [d for d in rec["diagnostics"] if d["rule"] == "fast_math_flag"]
                self.assertEqual([d["line"] for d in hit], [7])
                self.assertIn(flag, hit[0]["detail"])
                self.assertIn("fadd", hit[0]["instr"])

    def test_fast_intrinsics_fmuladd_and_compile_option_are_rejected(self):
        rec = self.analyze("  %y = call float @air.fast_exp.f32(float %x)\n  %z = fadd float %y, %x\n")
        self.assertEqual([(d["rule"], d["line"]) for d in rec["diagnostics"]], [("air_fast_intrinsic", 7)])
        rec = self.analyze("  %y = call float @llvm.fmuladd.f32(float %x, float %x, float %x)\n  %z = fadd float %y, %x\n")
        self.assertEqual([(d["rule"], d["line"]) for d in rec["diagnostics"]], [("implicit_contraction", 7)])
        rec = self.analyze("  %y = fadd float %x, %x\n  %z = fadd float %y, %x\n", option="air.compile.fast_math_enable")
        self.assertEqual(rec["rules_hit"], ["compile_option_fast_math"])
        self.assertGreater(rec["diagnostics"][0]["line"], 0)

    def test_missing_kernel_is_a_failure(self):
        rec = AC.analyze_air(synthetic_air("  %z = fadd float %x, %x\n"), "other_kernel")
        self.assertEqual((rec["status"], rec["diagnostics"][0]["rule"]), ("FAIL", "kernel_missing"))

    def test_nax_relaxed_precision_is_rejected_in_all_three_encodings(self):
        desc = ('@desc = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" '
                "{ i32 16, i32 32, i32 16, i8 0, i8 1, i8 @R@, i32 1 }, align 4\n")
        mangled = "declare void @_ZN3mpp10tensor_ops8matmul2dINS0_17matmul2d_descriptorELi16ELi32ELi16ELb0ELb1ELb@R@ELNS0_4modeE1EEEvv()\n"
        for relaxed in (0, 1):
            text = (synthetic_air("  %z = fadd float %x, %x\n") + desc.replace("@R@", str(relaxed))
                    + mangled.replace("@R@", str(relaxed)))
            mod = AC.parse_air(text)
            nax = AC.nax_analysis(mod, AC.reachable(mod, "k"))
            self.assertEqual(nax["relaxed_in_descriptor"], [relaxed])
            self.assertEqual(nax["relaxed_in_mangling"], [relaxed])
            self.assertEqual(bool(nax["diagnostics"]), relaxed == 1)
            if relaxed:
                self.assertTrue(all(d["line"] > 0 for d in nax["diagnostics"]))
                self.assertEqual({d["rule"] for d in nax["diagnostics"]}, {"nax_relaxed_precision"})

    def test_tree_shapes_match_lean_tree_sum(self):
        for n in range(0, 7):
            self.assertEqual(AC.stride_loop_shape(n), AC.tree_sum_shape(n))
        self.assertEqual(AC.butterfly_shape(AC.SIMD_MASKS), AC.tree_sum_shape(AC.TREE_DEPTH_SIMD))
        self.assertEqual(AC.butterfly_lanes(AC.SIMD_MASKS), 32)
        self.assertEqual(AC.butterfly_lanes(AC.SIMD_MASKS[:-1]), 16)           # shortened tree reaches only 16 lanes
        self.assertEqual(AC.butterfly_shape((1, 2, 4, 8, 16)), AC.tree_sum_shape(5))
        self.assertNotEqual(AC.classify_tree(AC.tree_sum_shape(2), 4, 2), "linear:4")
        self.assertEqual(AC.classify_tree("(L+(L+(L+L)))", 4, 3), "linear:4")

    def test_threadgroup_tree_without_barrier_is_rejected(self):
        ins = AC.Instr(42, "%v = fadd float %a, %b", "%v", "fadd", 1)
        tree = {"function": "k", "levels": 6, "fadds_per_level": 1, "barrier_each_level": False, "loop_header_line": 40,
                "own_slot_in_register": 0, "_ins": ins}
        rg = {"simd_chains": [], "tg_trees": [tree], "fixed_trees": [], "barriers": {}}
        expected = {"tg_trees": {"levels": 6, "min_count": 1}}
        diags = AC.evaluate("k", {"diagnostics": []}, None, rg, expected)
        self.assertEqual([(d["rule"], d["line"]) for d in diags], [("tg_tree_barrier", 42)])
        tree["barrier_each_level"] = True
        self.assertEqual(AC.evaluate("k", {"diagnostics": []}, None, rg, expected), [])

    def test_extraction_is_pure_complete_and_deterministic(self):
        first, second = AC.extract_sources(), AC.extract_sources()
        self.assertEqual({k: v["sha256"] for k, v in first["files"].items()},
                         {k: v["sha256"] for k, v in second["files"].items()})
        self.assertEqual(len(AC.KERNEL_SPECS), 7)
        self.assertEqual(len(first["files"]), 27)                               # 26 kernels + the K-step-32 fixture
        self.assertEqual(len(first["kernels"]), 26)
        self.assertEqual(sorted(first["origins_sha256"]), sorted(
            ["zeroulp/nax_kernels.py", "zeroulp/rope_ring.py", "zeroulp/sametext.py", "zeroulp/replay_proof.py",
             "c_ref/replay_core.h"]))
        for spec in AC.KERNEL_SPECS:
            text = first["files"][spec.file_stem]["text"]
            self.assertIn("kernel", text)
            self.assertNotIn("mlx.core", text.split("[[kernel]]")[-1])
            self.assertEqual(text, AC.wrap_kernel(spec, AC.kernel_body(spec, AC.load_kernel_module(
                AC.resolve_origin(spec.origin, AC.PACKAGE_DIR), AC.SOURCE_GENERATORS[spec.origin])),
                AC._header_for(spec, {AC._NAX: AC.load_kernel_module(AC.resolve_origin(AC._NAX, AC.PACKAGE_DIR),
                                                                     AC.SOURCE_GENERATORS[AC._NAX])})))
        self.assertIn("32", first["files"]["negctl_det_dense_nax_bf16_k32"]["text"])
        with tempfile.TemporaryDirectory() as tmp:
            manifest = AC.write_extraction(tmp)
            self.assertEqual(sorted(os.listdir(tmp)), sorted([f"{k}.metal" for k in manifest["files"]] + ["EXTRACTION.json"]))
            self.assertEqual(AC.private_hits(json.dumps(manifest)), [])

    def test_all_26_kernels_of_the_four_gpu_modules_are_built(self):
        kernels = AC.build_kernels()
        self.assertEqual(len(kernels), 26)
        per_module = {m: sorted(n for n, k in kernels.items() if k.module == m) for m in AC.MODULES}
        self.assertEqual([len(per_module[m]) for m in AC.MODULES], [6, 3, 5, 12])
        self.assertEqual(set(per_module["sametext"]),
                         {"sametext_philox_raw", "sametext_gumbel", "sametext_gumbel_max", "sametext_det_linear",
                          "sametext_det_gate"})
        files = AC.extract_sources()["files"]
        for name, k in kernels.items():
            self.assertEqual(k.text.count("[[kernel]]"), 1 + (k.text.count("[[host_name") > 0), name)   # +1 for a template
            self.assertEqual(k.text, files[k.spec.file_stem]["text"])
            self.assertEqual(AC.private_hits(k.text), [], name)
        # the ReplayProof kernels are built on the real shared core header and carry the pragma variant
        with open(os.path.join(ROOT, "c_ref", "replay_core.h"), encoding="utf-8") as handle:
            core = handle.read()
        for name in per_module["replay_proof"]:
            self.assertIn(core.strip()[:200], kernels[name].text)
            self.assertIn("#pragma clang fp contract(off)", kernels[name].alt_text["pragma_clang"])
            self.assertNotIn("#pragma clang fp contract(off)", kernels[name].text)

    def test_explicit_fma_sites_are_derived_from_the_source(self):
        pinned = {"sametext_philox_raw": (0, 0), "sametext_gumbel": (0, 0), "sametext_det_linear": (1, 1),
                  "replay_op_exp_det_det": (9, 9), "replay_op_rsqrt_det_det": (2, 2), "replay_op_recip_det_det": (2, 2),
                  "replay_op_bf16_det": (0, 0), "replay_rms_det": (3, 3), "replay_xn_det": (0, 0),
                  "replay_stats_det": (9, 9), "replay_merge_det": (11, 20), "replay_out_det": (0, 0)}
        kernels = AC.build_kernels()
        for name, bounds in pinned.items():
            self.assertEqual(kernels[name].policy.expected_fma, bounds, name)
        sample = ("DET_INLINE float helper(float a) { return DET_FMA(a, a, a); }\n"
                  "[[kernel]] void k(device float* o [[buffer(0)]]) {\n o[0] = helper(1.0f) + helper(2.0f) + metal::fma(1.0f, 2.0f, 3.0f);\n}\n")
        self.assertEqual(AC.static_fma_sites(sample), (2, 3))
        self.assertEqual(AC.sametext_expected("[[kernel]] void k() { float g = st_gumbel(1u); threadgroup_barrier(mem_flags::mem_threadgroup); }"),
                         {"fixed_trees": {"other:5:3": 2}, "barriers": {"wg_barrier": 1}})

    def test_fma_native_division_and_latent_rules_have_exact_line_numbers(self):
        body = ("  %y = call float @air.fma.f32(float %x, float %x, float %x)\n"
                "  %z = fdiv float %y, %x\n"
                "  %w = call float @air.exp.f32(float %z)\n")
        air = synthetic_air(body)
        comp = {"rc": 0, "warnings": 0, "errors": 0, "stderr_tail": "", "air": air, "flags": []}
        policy = AC.Policy(check_native=True, check_fdiv=True, expected_fma=(1, 1))
        rec = AC.analyze_compiled("k", policy, comp)
        self.assertEqual([(d["rule"], d["line"]) for d in rec["diagnostics"]],
                         [("float_division", 8), ("native_math_call", 9)])
        self.assertEqual(rec["fma"]["calls"], 1)
        rec = AC.analyze_compiled("k", AC.Policy(expected_fma=(2, 3)), comp)
        self.assertEqual([(d["rule"], d["line"]) for d in rec["diagnostics"]], [("fma_count", 7)])
        rec = AC.analyze_compiled("k", AC.Policy(check_native=True, allow_native=("air.exp.",), expected_fma=(1, 1)), comp)
        self.assertEqual(rec["status"], "PASS")
        # latent contraction: the default-mode module has an `llvm.fmuladd` that the certified module does not have
        latent = synthetic_air("  %y = call float @llvm.fmuladd.f32(float %x, float %x, float %x)\n  %z = fadd float %y, %x\n")
        d = AC.latent_diags("k", AC.parse_air(synthetic_air("  %y = fmul float %x, %x\n  %z = fadd float %y, %x\n")),
                            ["k"], latent)
        self.assertEqual([(x["rule"], x["line"]) for x in d], [("latent_contraction", 7)])
        flagged = synthetic_air("  %y = fmul contract float %x, %x\n  %z = fadd float %y, %x\n")
        self.assertEqual(AC.latent_diags("k", AC.parse_air(synthetic_air("  %y = fmul float %x, %x\n  %z = fadd float %y, %x\n")),
                                         ["k"], flagged)[0]["line"], 7)
        same = synthetic_air("  %y = fmul float %x, %x\n  %z = fadd float %y, %x\n")
        self.assertEqual(AC.latent_diags("k", AC.parse_air(same), ["k"], same), [])

    def test_matrix_cell_classifier_and_checks(self):
        fused = synthetic_air("  %y = call float @llvm.fmuladd.f32(float %x, float %x, float %x)\n")
        split = synthetic_air("  %y = fmul float %x, %x\n  %z = fadd float %y, %x\n")
        flagged = synthetic_air("  %y = fmul contract float %x, %x\n  %z = fadd contract float %y, %x\n")
        explicit = synthetic_air("  %y = call float @air.fma.f32(float %x, float %x, float %x)\n")
        other = synthetic_air("  %y = fadd float %x, %x\n")
        cases = {"fused_intrinsic": fused, "split": split, "fused_flag": flagged, "other": other}
        for verdict, air in cases.items():
            self.assertEqual(AC.classify_cell(air, "k")["verdict"], verdict)
        self.assertEqual(AC.classify_cell(explicit, "k")["verdict"], "fused_intrinsic")
        cell = AC.classify_cell(fused, "k")
        self.assertEqual((cell["counts"]["fmuladd"], cell["instructions"][0]["line"]), (1, 7))
        self.assertEqual([i["line"] for i in AC.classify_cell(split, "k")["instructions"]], [7, 8])
        # the README statements on a synthetic matrix: every check is true for the measured Apple behaviour, and any lie is seen
        table = {("A_fused", "default"): "fused_intrinsic", ("A_fused", "off"): "split", ("A_fused", "on"): "fused_intrinsic",
                 ("A_fused", "fast"): "fused_flag", ("B_split", "fast"): "fused_flag"}
        cells = []
        for kernel in AC.MATRIX_BODIES:
            for opt in AC.MATRIX_OPTS:
                for contract, _flag in AC.MATRIX_CONTRACTS:
                    verdict = table.get((kernel, contract), "split")
                    n = {"fmuladd": 1 if verdict == "fused_intrinsic" else 0}
                    cells.append({"kernel": kernel, "opt": opt, "contract": contract, "verdict": verdict, "rc": 0,
                                  "counts": n, "instructions": [{"line": 7}]})
        matrix = {"cells": cells, "compiled": len(cells), "total": len(cells)}
        self.assertEqual(len(cells), 40)
        self.assertTrue(all(AC.matrix_checks(matrix).values()), AC.matrix_checks(matrix))
        broken = {"cells": [dict(c, verdict="split") if (c["kernel"], c["contract"]) == ("A_fused", "default") else c
                            for c in cells], "compiled": 40, "total": 40}
        self.assertFalse(AC.matrix_checks(broken)["default_contracts_a_b_c_to_fmuladd"])
        leaky = {"cells": [dict(c, verdict="fused_intrinsic") if c["kernel"] == "A_fused_pragma_metal" and c["opt"] == "-O2"
                           and c["contract"] == "fast" else c for c in cells], "compiled": 40, "total": 40}
        self.assertFalse(AC.matrix_checks(leaky)["pragmas_split_in_every_mode"])
        self.assertFalse(AC.matrix_checks({"cells": cells[:-1], "compiled": 39, "total": 39})["complete"])
        rows = AC.matrix_lines(matrix)
        self.assertEqual(len(rows), 1 + len(AC.MATRIX_BODIES) * len(AC.MATRIX_OPTS))
        self.assertIn("fused_intrinsic@7", rows[1])

    def test_fifteen_negative_controls_are_registered(self):
        names = [nc.name for nc in AC.NEGATIVE_CONTROLS]
        self.assertEqual(len(names), 15)
        self.assertEqual(len(set(names)), 15)
        rules = {nc.expect_rule for nc in AC.NEGATIVE_CONTROLS}
        for rule in ("native_math_call", "float_division", "fma_count", "latent_contraction", "implicit_contraction",
                     "air_fast_intrinsic", "fast_math_flag", "nax_relaxed_precision", "nax_k_step", "simd_tree_shape"):
            self.assertIn(rule, rules)
        modules = {AC.build_kernels()[nc.kernel].module for nc in AC.NEGATIVE_CONTROLS}
        self.assertEqual(modules, {"nax_kernels", "rope_ring", "sametext", "replay_proof"})

    def test_mutation_anchor_must_match_exactly(self):
        nc = AC.NegativeControl("x", "k", "s", "r", "d", old="abc", new="d", count=2)
        self.assertEqual(AC.mutate("abc-abc", nc), "d-d")
        with self.assertRaises(ValueError):
            AC.mutate("abc", nc)
        text = AC.extract_sources()["files"]
        for control in AC.NEGATIVE_CONTROLS:                                    # every anchor still exists in the sources
            self.assertIsInstance(AC.mutate(text[control.source]["text"], control), str)

    def test_canonical_air_and_private_string_scan(self):
        raw = "; ModuleID = '" + "/Us" + "ers/someone/work/k.metal'\nsource_filename = \"" + "/Us" + "ers/someone/work/k.metal\"\n"
        self.assertNotIn("someone", AC.canonicalize_air(raw))
        self.assertIn("<src>/k.metal", AC.canonicalize_air(raw))
        self.assertTrue(AC.private_hits(raw))
        self.assertTrue(AC.private_hits("write to a.b@" + "example.org"))
        self.assertEqual(AC.private_hits(AC.canonicalize_air(raw)), [])

    def test_clean_exit_without_the_metal_compiler(self):
        for system in ("Linux", "Windows"):
            buffer = io.StringIO()
            with unittest.mock.patch.object(AC.platform, "system", return_value=system):
                ok, why = AC.toolchain_available()
                code = AC.selftest(out=buffer)
            self.assertFalse(ok)
            self.assertIn("macOS", why)
            self.assertEqual(code, AC.EXIT_SKIPPED)
            self.assertIn("SKIPPED", buffer.getvalue())
            self.assertIn("--skip-air", buffer.getvalue())
        with unittest.mock.patch.object(AC.shutil, "which", return_value=None), \
                unittest.mock.patch.object(AC.platform, "system", return_value="Darwin"):
            self.assertEqual(AC.toolchain_available()[0], False)
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(AC.main(["--certify"]), AC.EXIT_SKIPPED)
            self.assertIn("xcrun not found", captured.getvalue())

    def test_command_line_requires_a_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            AC.main([])
        self.assertEqual(caught.exception.code, 2)

    def test_fma_matrix_command_without_the_metal_compiler_is_a_clean_skip(self):
        buffer = io.StringIO()
        with unittest.mock.patch.object(AC.platform, "system", return_value="Linux"), contextlib.redirect_stdout(buffer):
            self.assertEqual(AC.main(["--fma-matrix"]), AC.EXIT_SKIPPED)
        self.assertIn("SKIPPED", buffer.getvalue())

    @unittest.skipUnless(HAVE_METAL_COMPILER, "needs xcrun with the Metal compiler")
    def test_selftest_passes_end_to_end(self):
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            report = os.path.join(tmp, "report.json")
            self.assertEqual(AC.selftest(json_out=report, out=buffer), 0, buffer.getvalue())
            with open(report, encoding="utf-8") as handle:
                data = json.load(handle)
        last = buffer.getvalue().strip().splitlines()[-1]
        self.assertTrue(last.startswith("PASS: 26/26 kernels, 0 fast-math flags, 0 air.fast_*, 0 llvm.fmuladd, "
                                        "63 explicit air.fma.f32"), last)
        self.assertIn("3x bit-identical AIR hash", last)
        self.assertIn("15/15 negative controls caught with LLVM-IR line numbers", last)
        self.assertIn("FMA matrix 40/40 cells", last)
        self.assertTrue(data["ok"] and data["bit_identical_air"] and data["fma_matrix"]["ok"])
        self.assertTrue(AC.verify_manifest_hash(data["certificate"]))
        self.assertEqual(AC.private_hits(json.dumps(data)), [])

    @unittest.skipUnless(HAVE_METAL_COMPILER, "needs xcrun with the Metal compiler")
    def test_certificate_numbers_and_strict_nax(self):
        cert = AC.certify_all(repeats=2)
        s = cert["summary"]
        self.assertEqual((s["kernels"], s["pass"], s["compile_rc_nonzero"]), (26, 26, 0))
        self.assertEqual({m: (v["kernels"], v["pass"]) for m, v in s["modules"].items()},
                         {"nax_kernels": (6, 6), "rope_ring": (3, 3), "sametext": (5, 5), "replay_proof": (12, 12)})
        self.assertEqual((s["fmf_flagged_instructions"], s["air_fast_intrinsic_calls"], s["fmuladd_calls"],
                          s["fast_math_fn_attributes"]), (0, 0, 0, 0))
        self.assertEqual(s["fma_calls_total"], 63)
        self.assertEqual((s["nax_kernels"], s["nax_strict"]), (4, 4))
        self.assertEqual((s["bit_identical"], s["latent_checked"], s["latent_clean"]), (26, 17, 17))
        self.assertEqual((s["pragma_checked"], s["pragma_clean"]), (12, 12))
        for name in ("det_dense_nax_bf16", "det_dense_nax_bf16_splitk_half", "det_sdpa_v3_nax"):
            nax = cert["kernels"][name]["nax"]
            self.assertEqual(nax["relaxed_in_descriptor"], [0])
            self.assertEqual(nax["relaxed_in_mangling"], [0])
            self.assertEqual(set(nax["relaxed_in_call_args"]), {"0"})
            self.assertEqual({k["k_step_effective"] for k in nax["k_loops"]}, {AC.NAX_K_STEP})
        self.assertEqual(cert["kernels"]["det_rope_apply"]["reduction"]["simd_chains"][0]["masks"], [16, 8, 4, 2, 1])
        self.assertEqual(cert["kernels"]["det_rope_apply"]["reduction"]["simd_chains"][0]["lean_shape"], "treeSum:5")
        self.assertEqual(cert["kernels"]["det_sdpa_ring"]["fast_math"]["compile_option_fast_math"], "disable")
        fma = {n: r["fma"]["calls"] for n, r in cert["kernels"].items() if r["fma"]["calls"]}
        self.assertEqual(sum(fma.values()), 63)
        self.assertEqual(fma["replay_merge_det"], 11)                              # inside the 11..20 explicit sites
        self.assertEqual(set(cert["kernels"]["replay_merge_det"]["fma"]["by_callee"]), {"air.fma.f32"})
        self.assertEqual(cert["kernels"]["replay_xn_det"]["contract_default"]["fmuladd"], 0)
        self.assertGreater(cert["kernels"]["replay_xn_det"]["contract_fast"]["fmuladd"]
                           + cert["kernels"]["replay_xn_det"]["contract_fast"]["contract_flagged"], 0)
        self.assertTrue(AC.verify_manifest_hash(cert))
        self.assertEqual(cert["certificate_sha256"], AC.certify_all(repeats=2)["certificate_sha256"])

    @unittest.skipUnless(HAVE_METAL_COMPILER, "needs xcrun with the Metal compiler")
    def test_every_negative_control_is_caught_with_a_line_number(self):
        results = {r["name"]: r for r in AC.run_negative_controls()}
        self.assertEqual(len(results), len(AC.NEGATIVE_CONTROLS))
        self.assertEqual(len(results), 15)
        for must in ("neg_ffast_math", "neg_fp_contract_fast", "neg_nax_relaxed_precision", "neg_fast_exp_intrinsic",
                     "neg_k_step_32", "neg_wrong_shuffle_depth", "neg_sametext_fast_log", "neg_replay_native_exp",
                     "neg_replay_float_division", "neg_replay_extra_fma", "neg_replay_fused_abc_latent",
                     "neg_replay_fused_abc_default_flags", "neg_replay_fp_contract_fast_clean"):
            self.assertIn(must, results)
        for name, r in results.items():
            with self.subTest(control=name):
                self.assertTrue(r["caught"], r)
                self.assertEqual(r["status"], "FAIL")
                self.assertEqual(r["compile_rc"], 0)
                self.assertIn(r["expect_rule"], r["rules_hit"])
                self.assertGreater(r["first_diagnostic"]["line"], 0)
                self.assertTrue(r["first_diagnostic"]["instr"])
        self.assertIn("fast", results["neg_ffast_math"]["first_diagnostic"]["detail"])
        self.assertIn("air.fast_", results["neg_fast_exp_intrinsic"]["first_diagnostic"]["detail"])
        self.assertIn("air.fast_", results["neg_sametext_fast_log"]["first_diagnostic"]["detail"])
        self.assertIn("fdiv", results["neg_replay_float_division"]["first_diagnostic"]["instr"])
        self.assertIn("exp", results["neg_replay_native_exp"]["first_diagnostic"]["detail"])
        # the latent case is invisible under the certified flags alone: only the default-mode comparison sees it
        self.assertEqual(results["neg_replay_fused_abc_latent"]["rules_hit"], ["latent_contraction"])

    @unittest.skipUnless(HAVE_METAL_COMPILER, "needs xcrun with the Metal compiler")
    def test_fma_matrix_shows_the_contraction_of_apple_metal_4_in_the_llvm_ir(self):
        matrix = AC.fma_matrix()
        self.assertEqual((matrix["compiled"], matrix["total"]), (40, 40))
        self.assertTrue(matrix["ok"], matrix["checks"])
        cells = {(c["kernel"], c["opt"], c["contract"]): c for c in matrix["cells"]}
        for opt in AC.MATRIX_OPTS:
            default = cells[("A_fused", opt, "default")]
            self.assertEqual(default["verdict"], "fused_intrinsic")
            self.assertEqual([i["op"] for i in default["instructions"]], ["llvm.fmuladd.f32"])
            off = cells[("A_fused", opt, "off")]
            self.assertEqual([i["op"] for i in off["instructions"]], ["fmul", "fadd"])
            self.assertTrue(all(not i["fmf"] for i in off["instructions"]))
            fast = cells[("B_split", opt, "fast")]                                  # separate statements, still tagged
            self.assertEqual(fast["verdict"], "fused_flag")
            self.assertTrue(all("contract" in i["fmf"] for i in fast["instructions"]))
            for kernel in ("A_fused_pragma_clang", "A_fused_pragma_metal", "B_split_pragma"):
                for contract, _flag in AC.MATRIX_CONTRACTS:
                    self.assertEqual(cells[(kernel, opt, contract)]["verdict"], "split", (kernel, opt, contract))
        self.assertEqual(AC.matrix_checks(matrix), matrix["checks"])

    @unittest.skipUnless(HAVE_METAL_COMPILER, "needs xcrun with the Metal compiler")
    def test_a_real_fast_math_compile_of_a_shipped_kernel_fails(self):
        item = AC.extract_sources()["files"]["det_rope_apply"]
        clean = AC.certify_text(item["text"], "det_rope_apply.metal", "det_rope_apply")
        fast = AC.certify_text(item["text"], "det_rope_apply.metal", "det_rope_apply", flags=("-std=metal4.0", "-ffast-math"))
        self.assertEqual((clean["status"], fast["status"]), ("PASS", "FAIL"))
        self.assertGreater(fast["fast_math"]["fmf_flagged_instructions"], 0)
        self.assertNotEqual(clean["air_sha256"], fast["air_sha256"])


# --------------------------------------------------------------------------------------
# SameText: drafter-invariant speculative sampling
# --------------------------------------------------------------------------------------
# SHA-256 of the 64-token autoregressive stream at L = 4090, T = 0.8, seed 7300707 (first 16 hex digits). It was measured
# once in the full research run and must be reproduced bit for bit by the shipped module.
SAMETEXT_REFERENCE_SHA_PREFIX = "8bea3607a902266b"

try:
    import numpy as np  # noqa: F811
    from zeroulp import sametext as ST  # noqa: F811

    HAVE_NUMPY = True
except Exception:  # pragma: no cover - machines without NumPy
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, "needs NumPy")
class SameTextCpuTests(unittest.TestCase):
    def test_random123_known_answer_vectors(self):
        for ctr, key, expected in ST.PHILOX_KAT:
            out = ST.philox4x32_10(*ctr, *key)
            self.assertEqual(tuple(int(x) for x in out), expected)

    def test_seed_bounds(self):
        self.assertEqual(ST.split_seed((5 << 32) | 7), (7, 5))
        for bad in (-1, 1 << 64):
            with self.assertRaises(ValueError):
                ST.split_seed(bad)

    def test_uniform_is_never_zero_or_one(self):
        w = np.array([0, 511, 1 << 31, 0xFFFFFFFF], dtype=np.uint32)
        u = ST.uniform_from_bits(w)
        self.assertTrue(np.all(u > 0) and np.all(u < 1))
        self.assertEqual(float(u[0]), 2.0 ** -24)

    def test_frozen_log_and_gumbel_accuracy(self):
        acc = ST.log_accuracy(n=1 << 14)
        self.assertLess(acc["log_max_rel_err"], 2e-7)
        self.assertLess(acc["log_edge_max_rel_err"], 2e-7)
        self.assertLess(acc["gumbel_max_abs_err"], 5e-6)

    def test_temperature_must_be_positive(self):
        self.assertEqual(ST.inv_temperature(0.5), np.float32(2.0))
        for t in (0.0, -1.0):
            with self.assertRaises(ValueError):
                ST.inv_temperature(t)

    def test_ties_go_to_the_smallest_index_and_the_reversed_rule_differs(self):
        logits = np.zeros((2, 8), dtype=np.float32)
        logits[:, 2] = logits[:, 6] = np.float32(2.0 ** 40)
        pos = np.array([10, 11])
        self.assertEqual(ST.sample_reference(logits, np.float32(1.0), 1, pos)["tok"].tolist(), [2, 2])
        self.assertEqual(ST.sample_reference(logits, np.float32(1.0), 1, pos, reversed_tiebreak=True)["tok"].tolist(), [6, 6])

    def test_the_noise_depends_only_on_seed_position_and_index(self):
        a = ST.gumbel_reference(7, np.array([2040, 2041, 2042]), 64)
        b = ST.gumbel_reference(7, np.array([2041]), 64)          # same position in a different batch row
        self.assertTrue(np.array_equal(a[1].view(np.uint32), b[0].view(np.uint32)))
        c = ST.gumbel_reference(8, np.array([2041]), 64)
        self.assertFalse(np.array_equal(b.view(np.uint32), c.view(np.uint32)))

    def test_coupling_theory(self):
        p = np.array([0.5, 0.3, 0.2])
        self.assertAlmostEqual(ST.gumbel_coupling_exact(p, p), 1.0, places=12)
        for tv in (0.05, 0.5):
            p, q = ST.controlled_pair(tv, vocab=256)
            self.assertAlmostEqual(ST.tv_distance(p, q), tv, places=12)
            g = ST.gumbel_coupling_exact(p, q)
            self.assertGreaterEqual(g, (1 - tv) / (1 + tv))
            self.assertLessEqual(g, 1 - tv + 1e-12)

    def test_draft_oracle_quality(self):
        ref = list(range(100, 140))
        wrong = ST.make_draft_oracle(ref, 0.0, 1024, 2040)(2040, 16, [])
        right = ST.make_draft_oracle(ref, 1.0, 1024, 2040)(2040, 16, [])
        self.assertEqual(right, ref[:16])
        self.assertTrue(all(a != b for a, b in zip(wrong, ref[:16])))

    def test_cli_reports_a_clean_skip_without_metal(self):
        out = io.StringIO()
        with unittest.mock.patch.object(ST, "mx", None), contextlib.redirect_stdout(out):
            self.assertEqual(ST.main(["--selftest"]), 2)
        self.assertIn("skipped", out.getvalue())

    def test_module_loads_the_shipped_ring_lazily(self):
        with open(os.path.join(ROOT, "zeroulp", "sametext.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('importlib.import_module("zeroulp.rope_ring")', source)
        self.assertNotIn("ref/rope_ring", source)


@unittest.skipUnless(HAVE_GPU, "needs MLX with a Metal GPU")
class SameTextGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = ST.selftest()

    def test_selftest_passes_and_is_fast(self):
        r = self.result
        self.assertTrue(r["ok"], r["summary"])
        self.assertLess(r["summary"]["seconds"], 4.0)

    def test_philox_gpu_equals_cpu_and_random123(self):
        p = self.result["philox"]
        self.assertGreaterEqual(p["n_uint32"], 100_000)
        self.assertEqual((p["word_diffs"], p["bit_diffs"]), (0, 0))
        self.assertTrue(p["random123_vectors_cpu"] and p["random123_vectors_gpu"])
        self.assertEqual(ST.philox_bit_identity(n_draws=20_000)["bit_diffs_words"], 0)

    def test_gumbel_max_is_bit_identical_on_gpu_cpu_and_across_batch_sizes(self):
        g = self.result["gumbel_max"]
        self.assertEqual((g["noise_bit_diffs"], g["total_diffs"]), (0, 0))
        out = ST.sampler_bit_identity(n_rows=60)
        for name, cell in out["configs"].items():
            if "_M" in name:
                self.assertEqual(sum(cell.values()), 0, name)
            else:
                self.assertTrue(cell["smallest_index_rule_holds"], name)
                self.assertGreater(cell["reversed_vs_smallest_index_token_diffs"], 0, name)

    def test_speculative_equals_autoregressive_across_the_ring_boundary_with_real_rollbacks(self):
        r = self.result
        self.assertTrue(r["autoregressive_sha256"].startswith(SAMETEXT_REFERENCE_SHA_PREFIX), r["autoregressive_sha256"])
        for name, run in r["speculative"].items():
            self.assertTrue(run["identical"], name)
            self.assertEqual(run["sha256"], r["autoregressive_sha256"])
            self.assertEqual((run["token_diffs"], run["logit_row_diffs"], run["rollback_ring_writes"]), (0, 0, 0))
            self.assertGreater(run["rollbacks"], 0)
            self.assertTrue(run["rollback_changed_only_pos"])
        self.assertGreater(r["length"] + r["n_tokens"], 4096)

    def test_both_negative_controls_are_caught(self):
        for name, ctl in self.result["negative_controls"].items():
            self.assertTrue(ctl["caught"], name)
            self.assertGreater(ctl["token_diffs"], 0, name)

    def test_unknown_fault_is_refused(self):
        model = ST.TargetModel()
        orc = ST.make_draft_oracle([0] * 8, 0.0, model.cfg.vocab, 2040)
        with self.assertRaises(ValueError):
            ST.speculative_decode(model, 1, 0.8, orc, 4, 4, 2040, fault="does_not_exist")


# --------------------------------------------------------------------------------------
# ReplayProof: pure C99 CPU == Metal GPU, 0 ULP
# --------------------------------------------------------------------------------------
try:
    import numpy as np  # noqa: F811
    from zeroulp import replay_proof as RP

    HAVE_C_REFERENCE = RP.find_compiler() is not None
except Exception:  # pragma: no cover - machines without NumPy
    HAVE_C_REFERENCE = False

# SHA-256 of the layer output y at L = 128, M = 5, recorded on the GPU in the full research run (9/9 shapes, 0 bit diffs).
REPLAY_REFERENCE_SHA_Y = "36f09e6206d1ed8138118c4e8653a3b3b95c422cad12d550b5281c23d32082c3"


@unittest.skipUnless(HAVE_C_REFERENCE, "needs NumPy and a C compiler")
class ReplayProofCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = RP.CPU()

    def test_build_is_warning_free_and_outside_the_repository(self):
        self.assertFalse(os.path.abspath(self.cpu.path).startswith(ROOT + os.sep), self.cpu.path)
        self.assertEqual(sorted(os.listdir(os.path.join(ROOT, "c_ref"))),
                         ["kv_replay_cpu.c", "kv_replay_cpu.h", "replay_core.h", "replay_cpu.c", "replay_cpu.h"])
        cmd = RP.build_command("cc", "out", "ref")
        for flag in ("-std=c99", "-O2", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra", "-Werror", "-pedantic"):
            self.assertIn(flag, cmd)
        self.assertEqual(self.cpu.dims(), (RP.D, RP.HQ, RP.HKV, RP.DH, RP.CH))

    def test_one_shared_core_without_division_or_library_math(self):
        with open(RP.CORE_H, encoding="utf-8") as handle:
            core = handle.read()
        self.assertTrue(RP.metal_header("det").endswith(core))
        self.assertTrue(RP.metal_header("native").endswith(core))
        with open(RP.CPU_C, encoding="utf-8") as handle:
            self.assertIn('#include "replay_core.h"', handle.read())
        code = []
        for line in core.splitlines():
            line = line.split("/*")[0]
            if line.strip() and not line.lstrip().startswith("*"):
                code.append(line)
        code = "\n".join(code)
        self.assertNotIn("/", code)                       # no division anywhere in the core
        for banned in ("expf", "sqrt", "exp(", "rsqrt(", "pow"):
            self.assertNotIn(banned, code.replace("det_exp_f32(", "").replace("det_rsqrt_f32(", ""))

    def test_bf16_round_to_nearest_even_ties_and_edges(self):
        cases = {0x3F808000: 0x3F800000, 0x3F818000: 0x3F820000, 0x3F808001: 0x3F810000, 0x3F807FFF: 0x3F800000,
                 0x7F7FFFFF: 0x7F800000, 0x80000000: 0x80000000, 0x7F800000: 0x7F800000}
        x = np.array(list(cases), np.uint32).view(np.float32)
        got = self.cpu.bf16(x).view(np.uint32)
        self.assertEqual([int(v) for v in got], list(cases.values()))
        nan = self.cpu.bf16(np.array([0x7F800001], np.uint32).view(np.float32))
        self.assertTrue(np.isnan(nan[0]))
        self.assertNotEqual(int(self.cpu.bf16(x[:1], trunc=True).view(np.uint32)[0]), 0x3F820000)

    def test_fixed_summation_tree(self):
        v = np.array([1e8, 1.0, -1e8, 1.0, 3.0, 5.0, 7.0, 11.0], np.float32)
        f = np.float32
        pairwise = ((f(v[0] + v[1]) + f(v[2] + v[3])) + (f(v[4] + v[5]) + f(v[6] + v[7])))
        linear = f(0.0)
        for t in v:
            linear = f(linear + t)
        self.assertEqual(self.cpu.tree_sum(v), float(pairwise))
        self.assertNotEqual(float(pairwise), float(linear))   # the order is observable

    def test_math_functions_are_accurate_and_handle_edges(self):
        x = np.linspace(-20.0, 0.0, 4097, dtype=np.float32)
        ref = np.exp(x.astype(np.float64))
        self.assertLess(float(np.max(np.abs(self.cpu.exp(x) - ref) / ref)), 1e-6)
        r = np.exp(np.linspace(np.log(1e-6), np.log(1e6), 4097)).astype(np.float32)
        ref = 1.0 / np.sqrt(r.astype(np.float64))
        self.assertLess(float(np.max(np.abs(self.cpu.rsqrt(r) - ref) / ref)), 1e-6)
        self.assertLess(float(np.max(np.abs(self.cpu.recip(r[r < 4096]) * r[r < 4096].astype(np.float64) - 1.0))), 1e-6)
        edge = self.cpu.exp(np.array([-100.0, np.nan], np.float32))
        self.assertEqual(edge.tolist(), [0.0, 0.0])
        self.assertTrue(np.all(np.isnan(self.cpu.rsqrt(np.array([0.0, -1.0, np.nan], np.float32)))))

    def test_cpu_alone_reproduces_the_pinned_apple_gpu_sha256(self):
        out = RP.cpu_only_check()
        self.assertTrue(all(v["match"] for v in out["inputs"].values()), out["inputs"])
        self.assertEqual((out["matches"], out["cells_total"]), (5, 5), out["cells"])
        self.assertEqual(out["cells"]["layer_L128_M5_y"]["cpu_sha256"], REPLAY_REFERENCE_SHA_Y)
        self.assertTrue(out["ok"])

    def test_batch_invariance_on_the_cpu(self):
        raw = RP.layer_inputs(128)
        many = self.cpu.layer(raw, 5)["y"]
        for i in range(5):
            one = self.cpu.layer(dict(raw, x=raw["x"][i:i + 1]), 1)["y"][0]
            self.assertEqual(RP.bitdiff(one, many[i]), 0, i)

    def test_cpu_negative_controls_change_the_bits(self):
        raw = RP.layer_inputs(512)
        ref = self.cpu.layer(raw, 5)["y"]
        self.assertGreater(RP.bitdiff(self.cpu.layer(raw, 5, RP.FLAG_REVSUM)["y"], ref), 0)
        self.assertGreater(RP.bitdiff(self.cpu.layer(raw, 5, RP.FLAG_BF16_TRUNC)["y"], ref), 0)
        self.assertGreater(RP.bitdiff(self.cpu.layer(dict(raw, x=RP.flip_bit(raw["x"], (0, 0))), 5)["y"], ref), 0)
        self.assertGreater(RP.bitdiff(self.cpu.layer(dict(raw, wq=RP.flip_bit(raw["wq"], (0, 0))), 5)["y"], ref), 0)
        if platform.machine().lower() in ("arm64", "aarch64"):   # x86 without -mfma has no fma to contract into
            fast = RP.CPU("fast")
            self.assertGreater(RP.bitdiff(fast.layer(raw, 5)["y"], ref), 0)

    def test_wrong_geometry_is_refused(self):
        raw = RP.layer_inputs(128)
        with self.assertRaises(ValueError):
            self.cpu.layer(dict(raw, k=raw["k"][:100], v=raw["v"][:100]), 1)
        with self.assertRaises(ValueError):
            self.cpu.layer(dict(raw, k=np.concatenate([raw["k"]] * 3), v=np.concatenate([raw["v"]] * 3)), 1)

    def test_cli_cpu_only_and_clean_skips(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(RP.main(["--cpu-only"]), 0)
        self.assertTrue(json.loads(out.getvalue())["ok"])
        out = io.StringIO()
        with unittest.mock.patch.object(RP, "mx", None), contextlib.redirect_stdout(out):
            self.assertEqual(RP.main(["--selftest"]), 2)
        self.assertIn("skipped", out.getvalue())
        out = io.StringIO()
        with unittest.mock.patch.object(RP, "find_compiler", lambda: None), contextlib.redirect_stdout(out):
            self.assertEqual(RP.main(["--cpu-only"]), 2)
        self.assertIn("no C compiler", out.getvalue())


@unittest.skipUnless(HAVE_GPU and HAVE_C_REFERENCE, "needs MLX with a Metal GPU and a C compiler")
class ReplayProofGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = RP.selftest()

    def test_selftest_passes_and_is_fast(self):
        self.assertTrue(self.result["ok"], self.result["summary"])
        self.assertLess(self.result["summary"]["seconds"], 3.0)

    def test_operations_are_bit_identical_and_native_ones_are_not(self):
        ops = self.result["ops"]
        for name in ("exp", "rsqrt", "bf16"):
            self.assertEqual(ops[name]["n"], 1_048_576, name)
            self.assertEqual(ops[name]["bit_diffs"], 0, name)
            self.assertEqual(ops[name]["gpu_sha256"], RP.GPU_SHA256[name], name)
        self.assertGreater(ops["exp"]["native_bit_diffs"], 0)
        self.assertGreater(ops["rsqrt"]["native_bit_diffs"], 0)

    def test_layer_matches_the_full_run_and_is_batch_invariant(self):
        lay = self.result["layer"]
        self.assertEqual((lay["bit_diffs_y"], lay["bit_diffs_a"], lay["bit_diffs_yb"]), (0, 0, 0))
        self.assertEqual(lay["sha256_y_gpu"], REPLAY_REFERENCE_SHA_Y)
        self.assertEqual(lay["sha256_y_cpu"], REPLAY_REFERENCE_SHA_Y)
        self.assertEqual(lay["batch_vs_single_row_diffs"], {"cpu": 0, "gpu": 0})
        self.assertLessEqual(max(lay["rel_l2_a_vs_f64"], lay["rel_l2_y_vs_f64"]), 3.64e-7)

    def test_a_longer_context_with_split_k_merging_is_bit_identical(self):
        raw = RP.layer_inputs(512)
        cpu, gpu = RP.CPU().layer(raw, 17), RP.gpu_layer(raw, 17)
        for name in ("a", "y", "yb"):
            self.assertEqual(RP.bitdiff(cpu[name], gpu[name]), 0, name)

    def test_negative_controls_are_caught(self):
        for name, ctl in self.result["negative_controls"].items():
            self.assertTrue(ctl["caught"], name)
            self.assertGreater(ctl["bit_diffs_y"], 0, name)


# --------------------------------------------------------------------------------------
# KV-ReplayProof: integer-only Metal KV page hash == C99, NEON ULP diff, D0..D3
# --------------------------------------------------------------------------------------
try:
    from zeroulp import kv_replay as KR

    HAVE_KV_C = HAVE_C_REFERENCE
except Exception:  # pragma: no cover - machines without NumPy
    HAVE_KV_C = False

_M32 = 0xFFFFFFFF


def _py_aval(h: int) -> int:
    h ^= h >> 15
    h = (h * 0x85EBCA77) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE3D) & _M32
    return h ^ (h >> 16)


def _py_seed(meta, pass_index: int) -> int:
    h = (0x165667B1 + pass_index * 0x9E3779B1 + 28) & _M32
    for m in meta:
        h = (h + m * 0xC2B2AE3D) & _M32
        h = (((h << 17) | (h >> 15)) & _M32) * 0x27D4EB2F & _M32
    return _py_aval(h)


def py_page_hash(words, meta5) -> tuple:
    """Independent pure-Python version of the formula in `c_ref/kv_replay_cpu.h` (words in reverse order)."""
    n = len(words)
    meta = list(meta5) + [n & _M32, n >> 32]
    out = []
    for p, k in ((0, 0x9E3779B1), (1, 0x85EBCA77)):
        s = _py_seed(meta, p)
        acc = 0
        for i in reversed(range(n)):
            acc ^= _py_aval(int(words[i]) ^ ((i * k + s) & _M32))
        out.append(_py_aval(acc ^ s))
    return tuple(out)


@unittest.skipUnless(HAVE_KV_C, "needs NumPy and a C compiler")
class KVReplayCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = KR.cpu()

    def test_build_is_warning_free_and_outside_the_repository(self):
        import re

        self.assertFalse(os.path.abspath(self.cpu.path).startswith(ROOT + os.sep), self.cpu.path)
        cmd = KR.build_command("cc", "out")
        for flag in ("-std=c99", "-O3", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra", "-Werror", "-pedantic"):
            self.assertIn(flag, cmd)
        with open(KR.CPU_C, encoding="utf-8") as handle:
            source = handle.read()
        for header in re.findall(r"#include <([\w./]+)>", source):
            self.assertIn(header, {"stdint.h", "stddef.h", "string.h", "math.h", "arm_neon.h"}, header)

    def test_digest_matches_an_independent_python_formula(self):
        rng = np.random.default_rng(7)
        for n in (0, 1, 2, 3, 17, 255, 1000):
            words = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
            meta = [int(x) for x in rng.integers(0, 1 << 32, 5, dtype=np.uint64)]
            self.assertEqual(self.cpu.page_hash(words, *meta), py_page_hash(words, meta), n)

    def test_table_function_equals_single_pages_and_rejects_out_of_range(self):
        words, table, _names = KR.selftest_pages()
        digests = self.cpu.hash_table(words, table)
        for row in (0, 4, 5, 6, 7, 30):
            r = table[row]
            page = words[int(r[7]):int(r[7]) + int(r[5])]
            self.assertEqual(self.cpu.page_hash(page, *[int(x) for x in r[:5]]), tuple(int(x) for x in digests[row]))
        bad = table[:1].copy()
        bad[0, 5] = words.size + 1
        with self.assertRaises(ValueError):
            self.cpu.hash_table(words, bad)

    def test_pinned_apple_gpu_digests_on_the_cpu_alone(self):
        res = KR.cpu_only_check()
        self.assertTrue(res["ok"], {k: res[k] for k in ("cells", "inputs", "negative_controls_caught")})
        self.assertEqual(res["pages"], 70)
        self.assertEqual(res["negative_controls_caught"], len(KR.NEGATIVE_CONTROLS))

    def test_every_negative_control_changes_both_halves(self):
        words, table, pairs = KR.negative_control_pages()
        d = self.cpu.hash_table(words, table)
        self.assertEqual([p[0] for p in pairs], list(KR.NEGATIVE_CONTROLS))
        for name, a, b in pairs:
            self.assertTrue((d[a] != d[b]).all(), name)

    def test_ulp_diff_neon_equals_scalar_and_an_independent_reference(self):
        res = KR._ulp_checks(self.cpu)
        self.assertEqual(res["cases"], 48)
        self.assertEqual((res["neon_vs_scalar_diffs"], res["numpy_reference_diffs"]), (0, 0))

    def test_ulp_diff_special_values(self):
        f = np.float32
        st = self.cpu.ulp_diff(np.array([-0.0], f), np.array([0.0], f))
        self.assertEqual((st["bit_diffs"], st["sign_zero_diffs"], st["max_ulp"]), (1, 1, 0))
        one = np.array([1.0], f)
        st = self.cpu.ulp_diff(np.nextafter(one, f(2)), one)
        self.assertEqual((st["bit_diffs"], st["max_ulp"], st["first_diff_index"]), (1, 1, 0))
        st = self.cpu.ulp_diff(np.array([np.nan], f), np.array([np.inf], f))
        self.assertEqual((st["nan_mismatches"], st["n_ulp"]), (1, 0))
        same = self.cpu.ulp_diff(np.arange(1000, dtype=f), np.arange(1000, dtype=f))
        self.assertEqual((same["bit_diffs"], same["rel_l2"], same["first_diff_index"]), (0, 0.0, None))

    def test_d3_reports_drift_even_when_the_greedy_token_is_unchanged(self):
        ref = np.array([0.5, 3.0, -1.0, 2.0], np.float32)
        cand = ref.copy()
        cand[3] = np.nextafter(cand[3], np.float32(0))
        r = KR.diff_logits(cand, ref)
        self.assertTrue(r["top1_match"])
        self.assertTrue(r["drift"])
        self.assertEqual((r["bit_diffs"], r["max_ulp"]), (1, 1))

    def test_metal_source_has_no_floating_point_and_the_scan_works(self):
        for text in (KR.METAL_HEADER, KR.PASS1_BODY, KR.PASS2_BODY):
            self.assertEqual(KR.metal_source_floats(text), [])
        self.assertEqual(KR.metal_source_floats("// needs Metal >= 3.1\nuint x = 0x1e5u; /* 2.5f */"), [])
        self.assertEqual(KR.metal_source_floats("float y = 0.5f;"), ["0.5f", "float"])
        self.assertEqual(KR.metal_source_floats("half h = 1e3h;"), ["1e3h", "half"])

    def test_fp_instruction_counter(self):
        clean = "define void @k(i32 %a) {\n  %1 = mul i32 %a, 3\n  ret void\n}\n"
        dirty = ("define void @k(float %a) {\n  %1 = fmul float %a, 5.000000e-01\n"
                 "  %2 = call float @llvm.fmuladd.f32(float %a, float %a, float %1)\n  ret void\n}\n")
        self.assertEqual(KR.fp_instruction_counts(clean)["total"], 0)
        d = KR.fp_instruction_counts(dirty)
        self.assertEqual(d["fp_opcodes"], {"fmul": 1})
        self.assertEqual(d["fp_calls"], 1)

    def test_page_table_skips_unused_capacity(self):
        t = KR.buffer_table((1, 2, 512, 128), 2, 300, 4, KR.KV_V, KR.DTYPE_TAG["bfloat16"])
        self.assertEqual(t.shape, (4, KR.TABLE_ROW))                       # 2 heads x 2 pages (256 + 44 tokens)
        self.assertEqual([int(x) for x in t[:, 5]], [256 * 64, 44 * 64] * 2)
        self.assertEqual([int(x) for x in t[:, 7]], [0, 256 * 64, 512 * 64, 768 * 64])
        self.assertEqual(KR.buffer_table((1, 2, 512, 128), 2, 0, 4, KR.KV_V, 1).shape, (0, KR.TABLE_ROW))

    def test_digest_comparison_is_keyed_by_page(self):
        table = np.array([[0, 0, 0, 0, 1, 4, 0, 0], [0, 1, 0, 0, 1, 4, 0, 99]], np.uint32)
        a = KR.CacheDigest(table, np.array([[1, 2], [3, 4]], np.uint32))
        b = KR.CacheDigest(table.copy(), np.array([[1, 2], [3, 5]], np.uint32))
        self.assertTrue(KR.compare_digests(a, a)["identical"])
        res = KR.compare_digests(a, b)
        self.assertEqual((res["differing_pages"], res["only_in_a"]), (1, 0))
        moved = table.copy()
        moved[:, 7] += 1000                                               # another buffer capacity: same digest
        self.assertTrue(KR.compare_digests(a, KR.CacheDigest(moved, a.digests))["identical"])


@unittest.skipUnless(HAVE_GPU and HAVE_KV_C, "needs MLX with a Metal GPU and a C compiler")
class KVReplayGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = KR.selftest()

    def test_selftest_passes_and_is_fast(self):
        self.assertTrue(self.result["ok"], self.result["summary"])
        self.assertLess(self.result["summary"]["seconds"], 10.0)

    def test_air_has_no_floating_point_instruction(self):
        air = self.result["air"]
        if "skipped" in air:
            self.skipTest(air["skipped"])
        self.assertEqual((air["fp_instructions_safe"], air["fp_instructions_fast"]), (0, 0))
        for name, k in air["kernels"].items():
            self.assertTrue(k["air_identical_repeats"], name)
            self.assertTrue(k["instructions_identical_safe_vs_fast"], name)
            self.assertEqual(k["source_floats"], [], name)
        self.assertTrue(air["negative_control"]["caught"])

    def test_cpu_equals_gpu_for_every_threadgroup_size_and_path(self):
        grid = self.result["pages"]["cpu_vs_gpu_word_diffs"]
        self.assertEqual(len(grid), 2 * len(KR.TG_SIZES))
        self.assertEqual(sum(grid.values()), 0, grid)
        self.assertEqual(self.result["pages"]["digest_sha256_gpu"], [KR.GPU_SHA256["selftest_pages"]])
        neg = self.result["negative_controls"]
        self.assertEqual((neg["caught_cpu"], neg["caught_gpu"]), (13, 13))
        self.assertTrue(neg["cpu_eq_gpu"])

    def test_one_flipped_bit_changes_exactly_one_page(self):
        api = self.result["cache_api"]
        self.assertTrue(api["d1_append_trim_identical"])
        self.assertEqual((api["one_bit_flip_changed_bits"], api["one_bit_flip_differing_pages"]), (1, 1))
        self.assertEqual(api["one_bit_flip_page_keys"], [[1, 2, 0, KR.KV_K]])
        self.assertTrue(api["d2"]["ok"])

    @unittest.skipUnless(HAVE_MLX_LM, "needs mlx_lm")
    def test_quantized_cache_digests_equal_the_cpu_and_survive_trim(self):
        import mlx.core as mx
        from mlx_lm.models.cache import QuantizedKVCache

        rng = np.random.default_rng(3)
        layers = [QuantizedKVCache(group_size=64, bits=4) for _ in range(2)]
        for c in layers:
            k = mx.array(rng.standard_normal((1, 4, 300, 128)).astype(np.float32)).astype(mx.bfloat16)
            c.update_and_fetch(k, k * 0.5)
        cert = KR.KVReplayCertifier()
        before = cert.d0(layers)
        self.assertEqual(before.digests.tolist(), cert.d0_cpu(layers).digests.tolist())
        extra = mx.array(rng.standard_normal((1, 4, 16, 128)).astype(np.float32)).astype(mx.bfloat16)
        for c in layers:
            c.update_and_fetch(extra, extra)
            self.assertEqual(c.trim(16), 16)
        self.assertTrue(cert.d1(before, cert.d0(layers))["roundtrip_ok"])

    @unittest.skipUnless(HAVE_MLX_LM, "needs mlx_lm")
    def test_rotating_cache_that_refuses_to_trim_is_detected(self):
        import mlx.core as mx
        from mlx_lm.models.cache import RotatingKVCache, trim_prompt_cache

        rng = np.random.default_rng(4)
        layers = [RotatingKVCache(max_size=128, keep=4) for _ in range(2)]
        for c in layers:
            k = mx.array(rng.standard_normal((1, 2, 140, 64)).astype(np.float32)).astype(mx.bfloat16)
            c.update_and_fetch(k, k)
        cert = KR.KVReplayCertifier()
        before = cert.d0(layers)
        draft = mx.array(rng.standard_normal((1, 2, 16, 64)).astype(np.float32)).astype(mx.bfloat16)
        for c in layers:
            c.update_and_fetch(draft, draft)
        self.assertEqual(trim_prompt_cache(layers, 16), 0)               # silently not trimmed
        self.assertFalse(cert.d1(before, cert.d0(layers))["roundtrip_ok"])

    @unittest.skipUnless(HAVE_MLX_LM, "needs mlx_lm")
    def test_shallow_state_snapshot_is_mutated_by_a_later_write(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        rng = np.random.default_rng(5)
        cache = [KVCache()]
        k = mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32)).astype(mx.bfloat16)
        cache[0].update_and_fetch(k, k)
        cert = KR.KVReplayCertifier()
        snap, digest = cache[0].state, cert.d0(cache)
        cache[0].trim(8)
        other = mx.array(rng.standard_normal((1, 2, 16, 64)).astype(np.float32)).astype(mx.bfloat16)
        cache[0].update_and_fetch(other, other)                           # writes into the shared buffer
        cache[0].state = snap                                             # restore from the shallow snapshot
        self.assertFalse(cert.d1(digest, cert.d0(cache))["roundtrip_ok"])


# --------------------------------------------------------------------------------------
# Gate and proof audit
# --------------------------------------------------------------------------------------
class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = load_script("scripts/release_gate.py", "zeroulp_release_gate")
        cls.proofs = load_script("lean/verify_proofs.py", "zeroulp_verify_proofs")

    def test_scan_detects_every_injected_violation(self):
        bad = {
            "a.md": "see /Users" + "/someone/work\n",
            "b.md": "this is the Sch" + "icht of the model\n",
            "c.md": "project P-" + "FUE-01 wave\n",
            "d.md": "result from W6" + "9c\n",
            "h.md": "see hypothesis H7" + "0a_b\n",
            "i.md": "kv result of W8" + "0a\n",
            "j.md": "see hypothesis H8" + "0a_c\n",
            "e.md": "mail me: someone@" + "example.org\n",
            "f.md": "gr" + chr(0xFC) + chr(0xDF) + "e\n",
            "g.md": "host mac-stu" + "dio-1.frit" + "z.box\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in bad.items():
                with open(os.path.join(tmp, name), "w", encoding="utf-8") as handle:
                    handle.write(text)
            with open(os.path.join(tmp, "ok.md"), "w", encoding="utf-8") as handle:
                handle.write("Contact: security@selfhostedsi.example by Steven Kramp (@SelfHostedSI).\nAll good here.\n")
            findings = self.gate.scan_text(tmp)
        flagged = {f.split(":")[0] for f in findings}
        self.assertEqual(flagged, set(bad), findings)

    def test_step_status_maps_exit_codes(self):
        self.assertEqual(self.gate.step_status(0, False), "PASS")
        self.assertEqual(self.gate.step_status(2, True), "SKIP")      # e.g. `--skip-air` on a machine without xcrun metal
        self.assertEqual(self.gate.step_status(2, False), "FAIL")     # a skip fails the gate unless it is allowed
        self.assertEqual(self.gate.step_status(1, True), "FAIL")      # a real failure is never a skip

    def test_gate_knows_the_air_cert_step_and_flag(self):
        with open(os.path.join(ROOT, "scripts", "release_gate.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('"--skip-air"', source)
        self.assertIn('"zeroulp.air_cert", "--selftest"', source)
        self.assertIn("zeroulp/air_cert.py", self.gate.REQUIRED_FILES)

    def test_gate_knows_the_sametext_step(self):
        with open(os.path.join(ROOT, "scripts", "release_gate.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('"zeroulp.sametext", "--selftest"', source)
        for rel in ("zeroulp/sametext.py", "lean/SameText.lean", "marketing/visuals/visual_8_sametext_spec.png",
                    "marketing/visuals/visual_8_sametext_spec_mobile375.png"):
            self.assertIn(rel, self.gate.REQUIRED_FILES)
        for number in ("94", "636", "24/24", "1,000,000"):
            self.assertIn(number, self.gate.README_RECEIPTS)

    def test_gate_knows_the_replay_proof_step(self):
        with open(os.path.join(ROOT, "scripts", "release_gate.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('("replay proof selftest", py + ["-m", "zeroulp.replay_proof", "--selftest"], args.allow_no_gpu)',
                      source)
        for rel in ("zeroulp/replay_proof.py", "c_ref/replay_core.h", "c_ref/replay_cpu.h", "c_ref/replay_cpu.c",
                    "marketing/visuals/visual_9_replayproof_cpu_gpu.png",
                    "marketing/visuals/visual_9_replayproof_cpu_gpu_mobile375.png"):
            self.assertIn(rel, self.gate.REQUIRED_FILES)
        for number in ("0 / 1,048,576", "873,454", "286,519", "rel. L2 <= 3.64e-7", "x86 Linux"):
            self.assertIn(number, self.gate.README_RECEIPTS)

    def test_gate_knows_the_kv_replay_step(self):
        with open(os.path.join(ROOT, "scripts", "release_gate.py"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('("kv replay selftest", py + ["-m", "zeroulp.kv_replay", "--selftest"], args.allow_no_gpu)', source)
        for rel in ("zeroulp/kv_replay.py", "c_ref/kv_replay_cpu.h", "c_ref/kv_replay_cpu.c"):
            self.assertIn(rel, self.gate.REQUIRED_FILES)
        for number in ("zeroulp.kv_replay", "628 GiB/s", "0.053 ms", "3,872", "3.61x", "13/16", "3 of 16"):
            self.assertIn(number, self.gate.README_RECEIPTS)

    def test_bytecode_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.gate.find_bytecode(tmp), [])
            os.makedirs(os.path.join(tmp, "pkg", "__pycache__"))
            self.assertEqual(self.gate.find_bytecode(tmp), [os.path.join("pkg", "__pycache__")])

    def test_repository_text_is_clean(self):
        self.assertEqual(self.gate.scan_text(ROOT), [])
        self.assertEqual(self.gate.check_receipts(ROOT), [])

    def test_sametext_proof_file_and_its_mutants(self):
        import re

        with open(self.proofs.SAMETEXT_SOURCE, encoding="utf-8") as handle:
            source = handle.read()
        code = self.proofs.strip_comments(source)
        self.assertEqual(len(re.findall(r"^theorem\s", code, flags=re.M)), self.proofs.EXPECTED_SAMETEXT_THEOREMS)
        self.assertEqual(self.proofs.EXPECTED_THEOREMS + self.proofs.EXPECTED_SAMETEXT_THEOREMS, 94)
        for name in ("spec_loop_eq_autoreg", "spec_drafter_invariant", "ring4096_spec_loop_eq_autoreg",
                     "ring2048_rollback_breaks"):
            self.assertIn(f"theorem {name}", code)
            self.assertIn(f"#print axioms SameText.{name}", source)
        self.assertEqual(len(self.proofs.SAMETEXT_MUTANTS), 4)
        for name, edits in self.proofs.SAMETEXT_MUTANTS.items():
            mutated = self.proofs.apply_edits(source, edits)
            self.assertIsNotNone(mutated, f"{name} must match exactly once")
            self.assertNotEqual(mutated, source, name)
        self.assertIsNone(self.proofs.apply_edits(source, (("this text is not in the file", "x"),)))

    def test_kvmask_proof_file_and_its_mutants(self):
        import re

        with open(self.proofs.KVMASK_SOURCE, encoding="utf-8") as handle:
            source = handle.read()
        code = self.proofs.strip_comments(source)
        names = re.findall(r"^theorem\s+([\w.']+)", code, flags=re.M)
        self.assertEqual(len(names), self.proofs.EXPECTED_KVMASK_THEOREMS)
        self.assertGreaterEqual(len(names), 25)
        self.assertEqual(self.proofs.EXPECTED_THEOREMS + self.proofs.EXPECTED_SAMETEXT_THEOREMS
                         + self.proofs.EXPECTED_KVMASK_THEOREMS, 176)
        for name in names:
            self.assertIn(f"#print axioms KVReplayMask.{name}\n", source)
        self.assertGreaterEqual(len(self.proofs.KVMASK_MUTANTS), 8)
        for name, body in self.proofs.KVMASK_MUTANTS.items():
            if isinstance(body, tuple):
                mutated = self.proofs.apply_edits(source, body)
                self.assertIsNotNone(mutated, f"{name} must match exactly once")
                self.assertNotEqual(mutated, source, name)

    def test_strict_audit_rejects_every_standard_axiom(self):
        source = "theorem foo : True := trivial\n#print axioms foo\n"
        free = {"rc": 0, "out": "'KVReplayMask.foo' does not depend on any axioms\n", "err": ""}
        self.assertEqual(self.proofs.audit(source, free, 1, "KVReplayMask", frozenset()), [])
        for axiom in ("propext", "Classical.choice", "Quot.sound"):
            dirty = {**free, "out": f"'KVReplayMask.foo' depends on axioms: [{axiom}]\n"}
            self.assertTrue(self.proofs.audit(source, dirty, 1, "KVReplayMask", frozenset()), axiom)
            self.assertEqual(self.proofs.audit(source, dirty, 1, "KVReplayMask"), [], axiom)

    def test_proof_audit_uses_the_namespace_of_the_file(self):
        source = "theorem foo : True := trivial\n#print axioms foo\n"
        out = {"rc": 0, "out": "'SameText.foo' depends on axioms: [propext]\n", "err": ""}
        self.assertEqual(self.proofs.audit(source, out, expected_theorems=1, namespace="SameText"), [])
        self.assertTrue(self.proofs.audit(source, out, expected_theorems=1, namespace="ZeroULP"))

    def test_proof_audit_accepts_clean_and_rejects_dirty_output(self):
        source = "theorem foo : True := trivial\n#print axioms foo\n"
        clean = {"rc": 0, "out": "'ZeroULP.foo' depends on axioms: [propext, Quot.sound]\n", "err": ""}
        self.assertEqual(self.proofs.audit(source, clean, expected_theorems=1), [])
        for result, why in (
            ({**clean, "rc": 1}, "compile error"),
            ({**clean, "out": "'ZeroULP.foo' depends on axioms: [sorryAx]\n"}, "sorry axiom"),
            ({**clean, "out": "'ZeroULP.foo' depends on axioms: [Lean.ofReduceBool]\n"}, "native_decide trust"),
            ({**clean, "out": "'ZeroULP.foo' depends on axioms: [myAxiom]\n"}, "custom axiom"),
            ({**clean, "err": "f.lean:1:0: warning: declaration uses 'sorry'\n"}, "warning"),
            ({**clean, "out": ""}, "missing axiom line"),
        ):
            self.assertTrue(self.proofs.audit(source, result, expected_theorems=1), why)
        self.assertTrue(self.proofs.audit("theorem foo : True := by sorry\n", clean, expected_theorems=1))
        redefined = "local instance : Add Float32 := ⟨fun a _ => a⟩\n" + source
        self.assertTrue(self.proofs.audit(redefined, clean, expected_theorems=1), "re-defined addition")
        self.assertTrue(self.proofs.audit("set_option maxHeartbeats 0\n" + source, clean, expected_theorems=1))
        self.assertEqual(self.proofs.audit("set_option autoImplicit false\n" + source, clean, expected_theorems=1), [])
        self.assertEqual(self.proofs.strip_comments("a /- x /- y -/ z -/ b -- c\nd"), "a  b \nd")


if __name__ == "__main__":
    unittest.main()
