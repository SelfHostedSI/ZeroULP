"""Unit tests for `zeroulp.quant_audit` using an ephemeral localhost OpenAI mock server."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.test_tsa_der import build_synthetic_tsr  # noqa: E402
from zeroulp import quant_audit as QA  # noqa: E402


BOS_ID = 1
BOS_STR = "<s>"
ANSWERS = {"water": "B", "Sun": "C", "byte": "D", "7 multiplied by 6": "A"}


def _tokenize_stub(text: str) -> list[int]:
    # Deterministic non-empty integer token sequence (never starts with BOS_ID)
    return [100 + (sum(w.encode("utf-8")) % 900) for w in text.split()] or [100]


def _target_for_prompt(prompt_text: str) -> str:
    for key, letter in ANSWERS.items():
        if key in prompt_text:
            return letter
    return "A"


class _MockQuantHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))

        if self.path == "/tokenize":
            if not srv.enable_tokenize:
                self.send_response(404)
                self.end_headers()
                return
            text = body.get("content") or body.get("prompt") or ""
            add_special = bool(body.get("add_special") or body.get("add_special_tokens"))
            toks = _tokenize_stub(text)
            if add_special:
                toks = [BOS_ID] + toks
            self._send_json({"tokens": toks})
            return

        if self.path == "/v1/completions":
            prompt = body["prompt"]
            echo = bool(body.get("echo", False))
            max_tokens = int(body.get("max_tokens", 16))
            logprobs_req = body.get("logprobs")

            if isinstance(prompt, list):
                has_bos = len(prompt) > 0 and prompt[0] == BOS_ID
                tok_count = len(prompt)
                prompt_text = srv.id_to_text.get(tuple(prompt[1:] if has_bos else prompt), "")
                tokens = ([BOS_STR] if has_bos else []) + [f"t{i}" for i in range(tok_count - int(has_bos))]
            else:
                if srv.force_bos_on_text:
                    has_bos = True
                    clean = prompt[len(BOS_STR) :] if prompt.startswith(BOS_STR) else prompt
                else:
                    has_bos = prompt.startswith(BOS_STR)
                    clean = prompt[len(BOS_STR) :] if has_bos else prompt
                prompt_text = clean
                words = clean.split() or ["tok"]
                tokens = ([BOS_STR] if has_bos else []) + words

            # Determine arm collapse polarity
            arm_collapsed = (
                (srv.mode == "collapsed_with_bos" and has_bos)
                or (srv.mode == "collapsed_without_bos" and not has_bos)
            )
            mild_skew = srv.mode == "mild_skew" and has_bos

            if echo:
                nll_val = -3.2 if arm_collapsed else (-1.15 if mild_skew else -0.8)
                lps: list[float | None] = [None] + [nll_val] * (len(tokens) - 1)
                if max_tokens > 0:
                    tokens = tokens + ["next"]
                    lps = lps + [nll_val]
                self._send_json(
                    {
                        "choices": [
                            {
                                "text": prompt_text + (" next" if max_tokens > 0 else ""),
                                "logprobs": {"tokens": tokens, "token_logprobs": lps},
                            }
                        ]
                    }
                )
                return

            if max_tokens == 1 and logprobs_req:
                target = _target_for_prompt(prompt_text)
                wrong = "A" if target != "A" else "B"
                chosen = wrong if arm_collapsed else target
                top_dict = {f" {opt}": (-0.2 if opt == chosen else -4.5) for opt in ("A", "B", "C", "D")}
                self._send_json(
                    {
                        "choices": [
                            {
                                "text": f" {chosen}",
                                "logprobs": {"tokens": [f" {chosen}"], "token_logprobs": [-0.2], "top_logprobs": [top_dict]},
                            }
                        ]
                    }
                )
                return

            # Greedy max_tokens=96 generation
            if arm_collapsed:
                gen = " ".join(["repeat_tok"] * 40)
            elif "def " in prompt_text:
                if srv.mode == "indent_artifact":
                    gen = "  return items[0] if items else None\n"
                else:
                    gen = "    result = []\n    for x in items:\n        result.append(x)\n    return result\n"
            else:
                gen = "First compute the intermediate total, then apply the final step to obtain 42."
            self._send_json({"choices": [{"text": gen}]})
            return

        self.send_response(404)
        self.end_headers()

    def _send_json(self, obj: dict) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class MockQuantServer:
    def __init__(self, mode: str = "pass", *, enable_tokenize: bool = True, force_bos_on_text: bool = False):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockQuantHandler)
        self.httpd.daemon_threads = True
        self.httpd.mode = mode
        self.httpd.enable_tokenize = enable_tokenize
        self.httpd.force_bos_on_text = force_bos_on_text
        self.httpd.id_to_text = {tuple(_tokenize_stub(p["prompt"])): p["prompt"] for p in QA.PROBE_SUITE}
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _write_tok_dir(
    root_dir: str,
    *,
    model_type: str = "llama",
    bos_token_id: int | None = 1,
    bos_token: str | None = "<s>",
    add_bos_token: bool | None = True,
    chat_template: str | None = "{{ bos_token }}{{ messages[0]['content'] }}",
) -> None:
    cfg = {"model_type": model_type}
    if bos_token_id is not None:
        cfg["bos_token_id"] = bos_token_id
    with open(os.path.join(root_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(cfg, handle)
    tok_cfg: dict = {}
    if bos_token is not None:
        tok_cfg["bos_token"] = bos_token
    if add_bos_token is not None:
        tok_cfg["add_bos_token"] = add_bos_token
    with open(os.path.join(root_dir, "tokenizer_config.json"), "w", encoding="utf-8") as handle:
        json.dump(tok_cfg, handle)
    if chat_template is not None:
        with open(os.path.join(root_dir, "chat_template.jinja"), "w", encoding="utf-8") as handle:
            handle.write(chat_template)


class QuantAuditTests(unittest.TestCase):
    def test_zero_heavy_ml_imports_in_new_modules(self):
        for rel in ("zeroulp/quant_audit.py", "zeroulp/tsa_der.py"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertFalse(imported & {"mlx", "torch", "numpy", "transformers", "requests"}, (rel, imported))

    def test_pass_exit_0_and_receipt_schema(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass") as url:
            out_json = os.path.join(tmp, "audit.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = QA.main(
                    [
                        "--base-url",
                        url,
                        "--model",
                        "mock-bf16",
                        "--out",
                        out_json,
                        "--bundle-merkle-root",
                        "a" * 64,
                    ]
                )
            self.assertEqual(rc, QA.EXIT_PASS)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["schema"], "zeroulp-quant-audit/1")
            self.assertEqual(rec["probe_count"], 16)
            self.assertEqual(rec["probe_suite_sha256"], QA.PROBE_SUITE_SHA256)
            self.assertEqual(rec["bundle_merkle_root_sha256"], "a" * 64)
            self.assertEqual(rec["bos_control"]["mode"], "verified_token_id_bos")
            self.assertTrue(rec["bos_control"]["verified"])
            self.assertEqual(rec["verdict"], "PASS")
            self.assertAlmostEqual(rec["metrics"]["mean_nll_ratio"], 1.0, places=5)
            self.assertEqual(rec["metrics"]["qa_flip_count"], 0)
            self.assertEqual(rec["metrics"]["loop_rate_diff"], 0.0)
            self.assertEqual(rec["metrics"]["indent_artifact_count"], 0)

    def test_warn_indent_artifact_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("indent_artifact") as url:
            out_json = os.path.join(tmp, "audit.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = QA.main(["--base-url", url, "--model", "mock-sp", "--out", out_json])
            self.assertEqual(rc, QA.EXIT_WARN)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["verdict"], "WARN")
            self.assertEqual(rec["metrics"]["indent_artifact_count"], 4)
            self.assertIn("syntax_indent_artifact", [w["code"] for w in rec["warnings"]])

    def test_warn_unverified_bos_mode_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass", enable_tokenize=False) as url:
            out_json = os.path.join(tmp, "audit.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = QA.main(["--base-url", url, "--model", "mock-no-tok", "--out", out_json])
            self.assertEqual(rc, QA.EXIT_WARN)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["verdict"], "WARN")
            self.assertEqual(rec["bos_control"]["mode"], "text_probe_unverified_bos")
            self.assertFalse(rec["bos_control"]["verified"])
            self.assertIn("text_probe_unverified_bos", [w["code"] for w in rec["warnings"]])

        # Even with --tokenizer-dir, if the server forces BOS on text prompts, it must not claim verified BOS
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass", enable_tokenize=False, force_bos_on_text=True) as url:
            tok_dir = os.path.join(tmp, "tok")
            os.makedirs(tok_dir)
            _write_tok_dir(tok_dir)
            out_json = os.path.join(tmp, "audit.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = QA.main(["--base-url", url, "--model", "mock-forced-bos", "--tokenizer-dir", tok_dir, "--out", out_json])
            self.assertEqual(rc, QA.EXIT_WARN)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["bos_control"]["mode"], "text_probe_unverified_bos")

    def test_fail_bos_seesaw_collapsed_with_bos_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("collapsed_with_bos") as url:
            out_json = os.path.join(tmp, "audit.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = QA.main(["--base-url", url, "--model", "mock-nobos-quant", "--out", out_json])
            self.assertEqual(rc, QA.EXIT_FAIL_BOS_SEESAW)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["verdict"], "FAIL_BOS_SEESAW")
            self.assertEqual(rec["polarity_fault"], "collapsed_with_bos")
            self.assertGreater(rec["metrics"]["mean_nll_ratio"], 1.5)
            self.assertGreater(rec["metrics"]["pos0_nll_delta"], 0.0)
            self.assertEqual(rec["metrics"]["qa_flip_count"], 4)
            self.assertEqual(rec["metrics"]["loop_rate_plus_bos"], 1.0)
            self.assertEqual(rec["metrics"]["loop_rate_no_bos"], 0.0)
            self.assertIn("imatrix_lsq", rec["remediation_hint"])

    def test_fail_bos_seesaw_collapsed_without_bos_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("collapsed_without_bos") as url:
            out_json = os.path.join(tmp, "audit.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = QA.main(["--base-url", url, "--model", "mock-bos-quant", "--out", out_json])
            self.assertEqual(rc, QA.EXIT_FAIL_BOS_SEESAW)
            with open(out_json, encoding="utf-8") as handle:
                rec = json.load(handle)
            self.assertEqual(rec["verdict"], "FAIL_BOS_SEESAW")
            self.assertEqual(rec["polarity_fault"], "collapsed_without_bos")
            self.assertLess(rec["metrics"]["mean_nll_ratio"], 0.67)
            self.assertLess(rec["metrics"]["pos0_nll_delta"], 0.0)
            self.assertEqual(rec["metrics"]["qa_flip_count"], 4)
            self.assertEqual(rec["metrics"]["loop_rate_plus_bos"], 0.0)
            self.assertEqual(rec["metrics"]["loop_rate_no_bos"], 1.0)

    def test_tokenizer_config_mismatch_and_chat_template_lint(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass") as url:
            # 1. Runtime BOS mismatch (bos_token_id set, add_bos_token=false)
            bad_tok = os.path.join(tmp, "bad_bos")
            os.makedirs(bad_tok)
            _write_tok_dir(bad_tok, model_type="qwen3", bos_token_id=BOS_ID, bos_token="<|endoftext|>", add_bos_token=False, chat_template=None)
            out1 = os.path.join(tmp, "r1.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = QA.main(["--base-url", url, "--model", "m", "--tokenizer-dir", bad_tok, "--out", out1])
            self.assertEqual(rc1, QA.EXIT_WARN)
            with open(out1, encoding="utf-8") as handle:
                codes1 = [w["code"] for w in json.load(handle)["warnings"]]
            self.assertIn("bos_runtime_mismatch", codes1)

            # 2. Chat template missing BOS on BOS-anchored family
            bad_tpl = os.path.join(tmp, "bad_tpl")
            os.makedirs(bad_tpl)
            _write_tok_dir(bad_tpl, model_type="llama", bos_token_id=BOS_ID, bos_token="<|begin_of_text|>", add_bos_token=True, chat_template="{{ messages[0]['content'] }}")
            out2 = os.path.join(tmp, "r2.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = QA.main(["--base-url", url, "--model", "m", "--tokenizer-dir", bad_tpl, "--out", out2])
            self.assertEqual(rc2, QA.EXIT_WARN)
            with open(out2, encoding="utf-8") as handle:
                codes2 = [w["code"] for w in json.load(handle)["warnings"]]
            self.assertIn("chat_template_missing_bos", codes2)

            # 3. Clean tokenizer dir -> PASS (exit 0)
            good_tok = os.path.join(tmp, "good")
            os.makedirs(good_tok)
            _write_tok_dir(good_tok)
            out3 = os.path.join(tmp, "r3.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc3 = QA.main(["--base-url", url, "--model", "m", "--tokenizer-dir", good_tok, "--out", out3])
            self.assertEqual(rc3, QA.EXIT_PASS)

        # 4. Text BOS verification fallback without /tokenize when server echoes exact 0 vs 1 BOS
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass", enable_tokenize=False) as url:
            tok_dir = os.path.join(tmp, "text_bos")
            os.makedirs(tok_dir)
            _write_tok_dir(tok_dir, bos_token_id=BOS_ID, bos_token=BOS_STR, add_bos_token=True)
            out4 = os.path.join(tmp, "r4.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc4 = QA.main(["--base-url", url, "--model", "m", "--tokenizer-dir", tok_dir, "--out", out4])
            self.assertEqual(rc4, QA.EXIT_PASS)
            with open(out4, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["bos_control"]["mode"], "verified_text_bos")

    def test_timestamp_flag_and_unreachable_endpoint_error(self):
        class _Tsa(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                tsq = self.rfile.read(int(self.headers["Content-Length"]))
                idx = tsq.index(b"\x04\x20")
                tsr = build_synthetic_tsr(tsq[idx + 2 : idx + 34])
                self.send_response(200)
                self.send_header("Content-Length", str(len(tsr)))
                self.end_headers()
                self.wfile.write(tsr)

        tsa = ThreadingHTTPServer(("127.0.0.1", 0), _Tsa)
        thread = threading.Thread(target=tsa.serve_forever, daemon=True)
        thread.start()
        try:
            tsa_url = f"http://127.0.0.1:{tsa.server_address[1]}/tsr"
            with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass") as url:
                out_json = os.path.join(tmp, "audit.json")
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    rc = QA.main(["--base-url", url, "--model", "m", "--out", out_json, "--timestamp", tsa_url])
                self.assertEqual(rc, QA.EXIT_PASS)
                self.assertTrue(os.path.isfile(out_json + ".tsr"))
                self.assertIn('"tsr_verified": true', out_buf.getvalue())
                with open(out_json, "rb") as handle:
                    expected_sha = hashlib.sha256(handle.read()).hexdigest()
                self.assertIn(expected_sha, out_buf.getvalue())
        finally:
            tsa.shutdown()
            tsa.server_close()
            thread.join(timeout=5)

        with contextlib.redirect_stderr(io.StringIO()):
            rc_err = QA.main(["--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--timeout", "1"])
        self.assertEqual(rc_err, QA.EXIT_ERROR)

    def test_qa01_dual_bos_and_echo_strip_fall_back_to_warn(self):
        class _DualBosOrStripHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                srv = self.server
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    if srv.fail_tokenize_after > 0:
                        srv.tokenize_calls += 1
                        if srv.tokenize_calls >= srv.fail_tokenize_after:
                            self.send_response(500)
                            self.end_headers()
                            return
                    toks = _tokenize_stub(body.get("content") or body.get("prompt") or "")
                    if body.get("add_special") or body.get("add_special_tokens"):
                        toks = [BOS_ID] + toks
                    self._send_json({"tokens": toks})
                    return

                prompt = body["prompt"]
                echo = bool(body.get("echo", False))
                max_tokens = int(body.get("max_tokens", 16))
                if echo:
                    if srv.scenario == "ignore_echo":
                        tokens = ["next"]
                        lps: list[float | None] = [-0.5] * (2 if isinstance(prompt, list) and prompt[0] == BOS_ID else 1)
                    elif srv.scenario == "partial_echo":
                        # Shorter than prompt length (len < len(no_ids)) -> cannot verify full prompt echo
                        tokens = ["a", "b", "next"]
                        lps = [None, -0.8, -0.8]
                    elif srv.scenario == "dual_bos_token_ids":
                        # Server silently prepends an extra BOS to both [no_ids] and [bos_id] + no_ids!
                        n_tok = (len(prompt) if isinstance(prompt, list) else len(prompt.split())) + 1
                        tokens = [BOS_STR] + [f"t{i}" for i in range(n_tok - 1)] + (["next"] if max_tokens > 0 else [])
                        lps = [None] + [-0.8] * (len(tokens) - 1)
                    elif srv.scenario == "normal":
                        has_bos = isinstance(prompt, list) and len(prompt) > 0 and prompt[0] == BOS_ID
                        n_tok = len(prompt) if isinstance(prompt, list) else len(prompt.split())
                        tokens = ([BOS_STR] if has_bos else []) + [f"t{i}" for i in range(n_tok - int(has_bos))] + (["next"] if max_tokens > 0 else [])
                        lps = [None] + [-0.8] * (len(tokens) - 1)
                    else:  # dual_bos_text: echoes BOS on both arms
                        clean = prompt[len(BOS_STR) :] if isinstance(prompt, str) and prompt.startswith(BOS_STR) else str(prompt)
                        words = clean.split() or ["tok"]
                        tokens = [BOS_STR] + words + (["next"] if max_tokens > 0 else [])
                        lps = [None] + [-0.8] * (len(tokens) - 1)
                    self._send_json({"choices": [{"text": "ok", "logprobs": {"tokens": tokens, "token_logprobs": lps}}]})
                    return
                if max_tokens == 1 and body.get("logprobs"):
                    top_dict = {f" {opt}": (-0.2 if opt == "A" else -4.5) for opt in ("A", "B", "C", "D")}
                    self._send_json({"choices": [{"text": " A", "logprobs": {"tokens": [" A"], "token_logprobs": [-0.2], "top_logprobs": [top_dict]}}]})
                    return
                self._send_json({"choices": [{"text": "    return 1\n"}]})

            def _send_json(self, obj: dict) -> None:
                payload = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        for scenario, expect_rc in (("ignore_echo", QA.EXIT_ERROR), ("partial_echo", QA.EXIT_WARN), ("dual_bos_token_ids", QA.EXIT_WARN)):
            with self.subTest(scenario=scenario):
                srv = ThreadingHTTPServer(("127.0.0.1", 0), _DualBosOrStripHandler)
                srv.scenario = scenario
                srv.fail_tokenize_after = 0
                srv.tokenize_calls = 0
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
                    with tempfile.TemporaryDirectory() as tmp:
                        out_json = os.path.join(tmp, "out.json")
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            rc = QA.main(["--base-url", url, "--model", "m", "--out", out_json])
                        self.assertEqual(rc, expect_rc)
                        if expect_rc == QA.EXIT_WARN:
                            with open(out_json, encoding="utf-8") as handle:
                                rec = json.load(handle)
                            self.assertFalse(rec["bos_control"]["verified"])
                            self.assertEqual(rec["bos_control"]["mode"], "text_probe_unverified_bos")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    t.join(timeout=5)

        # Mid-run /tokenize failure after initial negotiation must error (exit 1), never fake verified=True
        srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _DualBosOrStripHandler)
        srv2.scenario = "normal"
        srv2.fail_tokenize_after = 3
        srv2.tokenize_calls = 0
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            url2 = f"http://127.0.0.1:{srv2.server_address[1]}/v1"
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
                rc_mid = QA.main(["--base-url", url2, "--model", "m", "--out", os.path.join(tmp, "mid.json")])
            self.assertEqual(rc_mid, QA.EXIT_ERROR)
        finally:
            srv2.shutdown()
            srv2.server_close()
            t2.join(timeout=5)

    def test_qa02_qa03_qa04_qa05_hardening_cases(self):
        # QA-02: invalid schemes, non-positive timeout, malformed config.json, bool tokens, empty choices, non-object JSON
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(QA.main(["--base-url", "file:///etc/passwd", "--model", "m"]), QA.EXIT_ERROR)
            self.assertEqual(QA.main(["--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--timeout", "0"]), QA.EXIT_ERROR)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as handle:
                handle.write("{broken json")
            with self.assertRaises(RuntimeError):
                QA.lint_tokenizer_dir(tmp)
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as handle:
                handle.write("[]")
            with self.assertRaises(RuntimeError):
                QA.lint_tokenizer_dir(tmp)

        with self.assertRaises(RuntimeError):
            QA._first_choice({"choices": []}, "test")
        with self.assertRaises(RuntimeError):
            QA._first_choice({"choices": [None]}, "test")

        # QA-03: _score_mcq never defaults blindly to "A" or emits NaN on +/-inf
        top1, mass, valid = QA._score_mcq(
            {"choices": [{"text": " C", "logprobs": {"top_logprobs": [{"hello": -0.1, "world": -0.2}]}}]},
            "C",
        )
        self.assertEqual((top1, mass, valid), ("C", 1.0, True))
        top_u, mass_u, valid_u = QA._score_mcq(
            {"choices": [{"text": "unknown", "logprobs": {"top_logprobs": [{"hello": -0.1}]}}]},
            "B",
        )
        self.assertEqual((top_u, mass_u, valid_u), ("?", 0.0, False))
        top_inf, mass_inf, valid_inf = QA._score_mcq(
            {"choices": [{"text": " B", "logprobs": {"top_logprobs": [{" A": float("-inf"), " B": -0.5, " C": float("nan")}]}}]},
            "B",
        )
        self.assertTrue(valid_inf)
        self.assertEqual(top_inf, "B")
        self.assertTrue(QA.math.isfinite(mass_inf))

        # QA-04: trigram_unique_ratio catches 1-long-token + 5-short-word bypass and handles Unicode words
        bypass_text = ("a" * 60) + " b c d e f"
        ratio_b, is_loop_b = QA.trigram_unique_ratio(bypass_text)
        self.assertTrue(is_loop_b)
        self.assertLess(ratio_b, 0.35)
        self.assertEqual(QA._TOKEN_RE.findall("caf\u00e9 na\u00efve \u03b1\u03b2\u03b3"), ["caf\u00e9", "na\u00efve", "\u03b1\u03b2\u03b3"])

        # QA-05: detect_indent_artifact skips col-0 comments/fences, ignores indented comments & mixed tabs
        self.assertEqual(QA.detect_indent_artifact("# helper\n  return 1\n"), 2)
        self.assertEqual(QA.detect_indent_artifact("```python\n   x = 1\n"), 3)
        self.assertIsNone(QA.detect_indent_artifact("  # comment only\n    return 1\n"))
        self.assertIsNone(QA.detect_indent_artifact(" \treturn 1\n"))


if __name__ == "__main__":
    unittest.main()
