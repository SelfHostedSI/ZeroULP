"""Unit and CLI end-to-end tests for `zeroulp.release_cert`."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.test_quant_audit import MockQuantServer, _write_tok_dir  # noqa: E402
from tests.test_tsa_der import build_synthetic_tsr  # noqa: E402
from zeroulp import quant_audit as QA  # noqa: E402
from zeroulp import release_cert as RC  # noqa: E402


def _tier_a_doc(
    *,
    leverage_warning: bool = False,
    max_abs_scale: float = 0.173828,
    scale_p999_ratio: float = 5.64365,
    neg_scale_frac: float = 0.0,
    n_nonfinite_scales: int = 0,
    n_nonfinite_biases: int = 0,
    merkle_root: str | None = "a" * 64,
    bundle_merkle_root: str | None = None,
    status: str = "OK",
) -> dict:
    doc = {
        "modelreceipt": "1.4",
        "status": status,
        "model_receipt_sha256": "b" * 64,
        "merkle_root_sha256": merkle_root,
        "quant_audit": {
            "version": "1.0.0",
            "scheme": "mr-quant-audit-v1",
            "bits": 4,
            "bits_source": "config_json",
            "pair_count": 12,
            "n_groups": 154163200,
            "n_nonfinite_scales": n_nonfinite_scales,
            "n_nonfinite_biases": n_nonfinite_biases,
            "zero_anchor_frac": 0.768515,
            "boundary_z_frac": 0.0,
            "neg_scale_frac": neg_scale_frac,
            "neg_scale_informational_lossless_relabeling": True,
            "max_abs_scale": max_abs_scale,
            "max_abs_scale_tensor": "0.k_proj.scales",
            "p999_abs_scale": 0.030801,
            "scale_p999_ratio": scale_p999_ratio,
            "leverage_warning": leverage_warning,
        },
    }
    if bundle_merkle_root is not None:
        doc["bundle_merkle_root_sha256"] = bundle_merkle_root
    return doc


def _tier_b_doc(
    *,
    verdict: str = "PASS",
    bos_verified: bool = True,
    bos_mode: str = "verified_token_id_bos",
    polarity_fault: str | None = None,
    warnings: list[dict] | None = None,
    bundle_merkle_root: str | None = "a" * 64,
) -> dict:
    return {
        "schema": QA.SCHEMA,
        "created_utc": "2026-12-09T12:00:00Z",
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "test-model",
        "probe_count": 16,
        "probe_suite_sha256": QA.PROBE_SUITE_SHA256,
        "bundle_merkle_root_sha256": bundle_merkle_root,
        "bos_control": {"mode": bos_mode, "verified": bos_verified, "bos_token_id": 1, "bos_token": "<s>"},
        "metrics": {
            "mean_nll_ratio": 1.0 if verdict != "FAIL_BOS_SEESAW" else 3.1,
            "nll_plus_bos": 0.8 if verdict != "FAIL_BOS_SEESAW" else 3.2,
            "nll_no_bos": 0.8,
            "pos0_nll_delta": 0.0,
            "qa_flip_count": 0 if verdict != "FAIL_BOS_SEESAW" else 4,
            "qa_flip_rate": 0.0 if verdict != "FAIL_BOS_SEESAW" else 1.0,
            "loop_rate_diff": 0.0 if verdict != "FAIL_BOS_SEESAW" else 1.0,
            "indent_artifact_count": 1 if warnings and any(w.get("code") == "syntax_indent_artifact" for w in warnings) else 0,
        },
        "verdict": verdict,
        "exit_code": 0 if verdict == "PASS" else (2 if verdict == "WARN" else 3),
        "polarity_fault": polarity_fault,
        "warnings": warnings or [],
    }


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = RC.main(argv)
    return rc, out.getvalue(), err.getvalue()


class ReleaseCertTests(unittest.TestCase):
    def test_pure_stdlib_imports_only(self):
        path = os.path.join(ROOT, "zeroulp", "release_cert.py")
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertFalse(imported & {"mlx", "torch", "numpy", "transformers", "requests"}, imported)

    def test_dual_tier_pass_with_lossless_negative_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path = os.path.join(tmp, "tier_a.json")
            tb_path = os.path.join(tmp, "tier_b.json")
            out_path = os.path.join(tmp, "cert.json")
            ta = _tier_a_doc(neg_scale_frac=0.504, merkle_root="c" * 64, bundle_merkle_root="c" * 64)
            tb = _tier_b_doc(bundle_merkle_root="c" * 64)
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(ta, f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(tb, f)

            rc, stdout, stderr = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--out", out_path])
            self.assertEqual(rc, 0, stderr)
            self.assertIn("verdict=PASS", stdout)
            with open(out_path, encoding="utf-8") as f:
                raw_text = f.read()
            raw_text.encode("ascii")
            cert = json.loads(raw_text)
            self.assertEqual(cert["schema"], RC.SCHEMA)
            self.assertEqual(cert["verdict"], "PASS")
            self.assertEqual(cert["exit_code"], 0)
            self.assertEqual(cert["coverage"], "dual_tier")
            self.assertFalse(cert["incomplete_coverage"])
            self.assertEqual(cert["reasons"], [])
            self.assertTrue(any("neg_scale_frac=0.504000" in n for n in cert["informational_notes"]))
            self.assertEqual(cert["cross_binding"]["bundle_merkle_root_sha256"], "c" * 64)
            self.assertTrue(cert["cross_binding"]["bound"])
            self.assertEqual(len(cert["cross_binding"]["tier_a_sha256"]), 64)
            self.assertEqual(len(cert["cross_binding"]["tier_b_sha256"]), 64)

    def test_single_tier_only_returns_warn_incomplete_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path = os.path.join(tmp, "tier_a.json")
            tb_path = os.path.join(tmp, "tier_b.json")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(), f)

            rc_a, out_a, _ = _run_main(["--tier-a-json", ta_path, "--json"])
            self.assertEqual(rc_a, 2)
            cert_a = json.loads(out_a)
            self.assertEqual(cert_a["verdict"], "WARN")
            self.assertTrue(cert_a["incomplete_coverage"])
            self.assertIn("incomplete_coverage", cert_a["reasons"])
            self.assertFalse(cert_a["tier_b"]["present"])

            rc_b, out_b, _ = _run_main(["--tier-b-json", tb_path, "--json"])
            self.assertEqual(rc_b, 2)
            cert_b = json.loads(out_b)
            self.assertEqual(cert_b["verdict"], "WARN")
            self.assertTrue(cert_b["incomplete_coverage"])
            self.assertIn("incomplete_coverage", cert_b["reasons"])
            self.assertFalse(cert_b["tier_a"]["present"])

    def test_tier_a_leverage_warning_plus_tier_b_pass_fails_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(leverage_warning=True, max_abs_scale=2144.0, scale_p999_ratio=3139.05), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(), f)

            rc, stdout, _ = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--json"])
            self.assertEqual(rc, 3)
            cert = json.loads(stdout)
            self.assertEqual(cert["verdict"], "FAIL")
            self.assertIn("tier_a_leverage_warning", cert["reasons"])

    def test_tier_a_pass_plus_tier_b_bos_seesaw_fails_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(verdict="FAIL_BOS_SEESAW", polarity_fault="collapsed_with_bos"), f)

            rc, stdout, _ = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--json"])
            self.assertEqual(rc, 3)
            cert = json.loads(stdout)
            self.assertEqual(cert["verdict"], "FAIL")
            self.assertIn("tier_b_fail:collapsed_with_bos", cert["reasons"])

    def test_tier_a_pass_plus_tier_b_warn_indent_artifact_returns_warn_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(
                    _tier_b_doc(
                        verdict="WARN",
                        warnings=[{"code": "syntax_indent_artifact", "detail": "2 spaces"}],
                    ),
                    f,
                )

            rc, stdout, _ = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--json"])
            self.assertEqual(rc, 2)
            cert = json.loads(stdout)
            self.assertEqual(cert["verdict"], "WARN")
            self.assertFalse(cert["incomplete_coverage"])
            self.assertIn("tier_b_syntax_indent_artifact", cert["reasons"])

    def test_malformed_missing_nonfinite_and_mismatch_fail_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = os.path.join(tmp, "bad.json")
            nan_json = os.path.join(tmp, "nan.json")
            missing = os.path.join(tmp, "does_not_exist.json")
            good_tb = os.path.join(tmp, "good_b.json")
            mismatch_ta = os.path.join(tmp, "mismatch_a.json")

            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{not valid json")
            with open(nan_json, "w", encoding="utf-8") as f:
                f.write('{"quant_audit": {"leverage_warning": false, "n_nonfinite_scales": 0, "n_nonfinite_biases": 0, "n_groups": 4, "max_abs_scale": NaN}}')
            with open(good_tb, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(bundle_merkle_root="a" * 64), f)
            with open(mismatch_ta, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(merkle_root="f" * 64), f)

            for argv in (
                ["--tier-a-json", bad_json],
                ["--tier-a-json", nan_json],
                ["--tier-a-json", missing],
                ["--tier-a-json", "-"],
                ["--tier-a-json", mismatch_ta, "--tier-b-json", good_tb],
                [],
            ):
                rc, _, stderr = _run_main(argv)
                self.assertEqual(rc, 3, (argv, stderr))
                self.assertNotIn("Traceback", stderr)

    def test_offline_verify_cert_dual_tsr_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            cert_path = os.path.join(tmp, "release_cert.json")
            tsr1_path = os.path.join(tmp, "tsa1.tsr")
            tsr2_path = os.path.join(tmp, "tsa2.tsr")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(), f)

            rc, _, stderr = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--out", cert_path, "--quiet"])
            self.assertEqual(rc, 0, stderr)
            with open(cert_path, "rb") as f:
                cert_bytes = f.read()
            digest = hashlib.sha256(cert_bytes).digest()
            with open(tsr1_path, "wb") as f:
                f.write(build_synthetic_tsr(digest, serial=0x1111))
            with open(tsr2_path, "wb") as f:
                f.write(build_synthetic_tsr(digest, serial=0x2222))

            rc_ok, out_ok, err_ok = _run_main(["--verify-cert", cert_path, "--tsr", tsr1_path, "--tsr", tsr2_path])
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertIn("tsr_ok      : tsa1.tsr", out_ok)
            self.assertIn("tsr_ok      : tsa2.tsr", out_ok)

            # Tamper 1 byte in certificate -> TSR digest mismatch -> exit 3
            tampered_path = os.path.join(tmp, "tampered.json")
            tampered_bytes = cert_bytes.replace(b'"test-model"', b'"Test-model"', 1)
            self.assertNotEqual(tampered_bytes, cert_bytes)
            with open(tampered_path, "wb") as f:
                f.write(tampered_bytes)
            rc_bad, _, err_bad = _run_main(["--verify-cert", tampered_path, "--tsr", tsr1_path])
            self.assertEqual(rc_bad, 3)
            self.assertIn("TSR verification failed", err_bad)
            self.assertNotIn("Traceback", err_bad)

    def test_modelreceipt_subprocess_flags_and_exit5_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = os.path.join(tmp, "-dash_bin")
            ckpt = os.path.join(tmp, "model.safetensors")
            tb_path = os.path.join(tmp, "b.json")
            with open(fake_bin, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            os.chmod(fake_bin, 0o755)
            with open(ckpt, "wb") as f:
                f.write(b"stub")
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(), f)

            nonfinite_doc = _tier_a_doc(leverage_warning=True, n_nonfinite_scales=2, status="FAIL")
            ok_proc = unittest.mock.MagicMock(returncode=5, stdout=json.dumps(nonfinite_doc), stderr="")
            with unittest.mock.patch.object(RC.subprocess, "run", return_value=ok_proc) as mocked:
                rc, stdout, _ = _run_main(
                    [
                        "--modelreceipt-bin",
                        fake_bin,
                        "--checkpoint",
                        ckpt,
                        "--quant-bits",
                        "4",
                        "--tier-b-json",
                        tb_path,
                        "--json",
                    ]
                )
            self.assertEqual(rc, 3)
            cert = json.loads(stdout)
            self.assertIn("tier_a_nonfinite_params", cert["reasons"])
            cmd = mocked.call_args[0][0]
            self.assertEqual(mocked.call_args[1]["shell"], False)
            self.assertEqual(mocked.call_args[1]["timeout"], 120)
            self.assertTrue(os.path.isabs(cmd[0]) and not cmd[0].startswith("-"))
            self.assertIn("--quant-bits", cmd)

    def test_cli_subprocess_e2e_with_live_mock_server(self):
        with tempfile.TemporaryDirectory() as tmp, MockQuantServer("pass") as url:
            tok_dir = os.path.join(tmp, "tok")
            os.makedirs(tok_dir)
            _write_tok_dir(tok_dir)
            ta_path = os.path.join(tmp, "tier_a.json")
            cert_path = os.path.join(tmp, "e2e_cert.json")
            tsr_path = os.path.join(tmp, "e2e.tsr")
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(neg_scale_frac=0.504, merkle_root="d" * 64), f)

            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "zeroulp.release_cert",
                    "--tier-a-json",
                    ta_path,
                    "--base-url",
                    url,
                    "--model",
                    "mock-q4",
                    "--tokenizer-dir",
                    tok_dir,
                    "--out",
                    cert_path,
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("verdict=PASS", proc.stdout)
            with open(cert_path, "rb") as f:
                cert_bytes = f.read()
            cert = json.loads(cert_bytes.decode("utf-8"))
            self.assertEqual(cert["verdict"], "PASS")
            self.assertEqual(cert["cross_binding"]["bundle_merkle_root_sha256"], "d" * 64)
            self.assertEqual(cert["tier_b"]["source"], "quant_audit_live")

            # Now attach synthetic TSR and verify offline via CLI subprocess
            with open(tsr_path, "wb") as f:
                f.write(build_synthetic_tsr(hashlib.sha256(cert_bytes).digest()))
            vproc = subprocess.run(
                [sys.executable, "-B", "-m", "zeroulp.release_cert", "--verify-cert", cert_path, "--tsr", tsr_path],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(vproc.returncode, 0, vproc.stderr)
            self.assertIn("tsr_ok      : e2e.tsr", vproc.stdout)

    def test_rc_aud_01_04_10_verify_cert_tsr_metadata_scheme_and_flag_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            cert_path = os.path.join(tmp, "cert.json")
            tsr_path = os.path.join(tmp, "t.tsr")
            ta = _tier_a_doc(bundle_merkle_root="a" * 64)
            ta["quant_audit"]["scheme"] = "mr-quant-audit-v2"
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(ta, f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(bundle_merkle_root="a" * 64), f)
            rc, _, err = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--out", cert_path, "--quiet"])
            self.assertEqual(rc, 0, err)
            with open(cert_path, "rb") as f:
                raw = f.read()
            with open(tsr_path, "wb") as f:
                f.write(build_synthetic_tsr(hashlib.sha256(raw).digest(), serial=0x3001))

            # RC-AUD-01: --verify-cert without --tsr fails closed (exit 3)
            rc_no_tsr, _, err_no_tsr = _run_main(["--verify-cert", cert_path])
            self.assertEqual(rc_no_tsr, 3)
            self.assertIn("--tsr", err_no_tsr)

            # RC-AUD-04: custom scheme round-trip passes with valid TSR
            rc_ok, _, err_ok = _run_main(["--verify-cert", cert_path, "--tsr", tsr_path])
            self.assertEqual(rc_ok, 0, err_ok)

            # RC-AUD-04: tampered reasons/coverage/informational_notes caught even if re-signed with fresh TSR
            obj = json.loads(raw.decode("utf-8"))
            obj["reasons"] = ["forged_reason"]
            bad_meta_path = os.path.join(tmp, "bad_meta.json")
            bad_meta_tsr = os.path.join(tmp, "bad_meta.tsr")
            bad_raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
            with open(bad_meta_path, "wb") as f:
                f.write(bad_raw)
            with open(bad_meta_tsr, "wb") as f:
                f.write(build_synthetic_tsr(hashlib.sha256(bad_raw).digest(), serial=0x3002))
            rc_meta, _, err_meta = _run_main(["--verify-cert", bad_meta_path, "--tsr", bad_meta_tsr])
            self.assertEqual(rc_meta, 3)
            self.assertIn("inconsistent", err_meta)

            # RC-AUD-10: conflicting generation / --out flags rejected under --verify-cert
            for extra in (["--out", os.path.join(tmp, "x.json")], ["--tier-a-json", ta_path]):
                rc_c, _, err_c = _run_main(["--verify-cert", cert_path, "--tsr", tsr_path, *extra])
                self.assertEqual(rc_c, 3)
                self.assertIn("--verify-cert", err_c)

    def test_rc_aud_02_05_merkle_unbound_warn_and_internal_conflict_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_set = os.path.join(tmp, "ta_set.json")
            ta_none = os.path.join(tmp, "ta_none.json")
            ta_conflict = os.path.join(tmp, "ta_conflict.json")
            tb_set = os.path.join(tmp, "tb_set.json")
            tb_none = os.path.join(tmp, "tb_none.json")
            with open(ta_set, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(merkle_root="a" * 64), f)
            with open(ta_none, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(merkle_root=None), f)
            with open(ta_conflict, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(merkle_root="a" * 64, bundle_merkle_root="b" * 64), f)
            with open(tb_set, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(bundle_merkle_root="a" * 64), f)
            with open(tb_none, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(bundle_merkle_root=None), f)

            # RC-AUD-02: one-sided merkle root downgrades dual-tier PASS -> WARN (unbound_merkle_root)
            for p_a, p_b, exp_a, exp_b in (
                (ta_set, tb_none, "a" * 64, None),
                (ta_none, tb_set, None, "a" * 64),
            ):
                rc, out, _ = _run_main(["--tier-a-json", p_a, "--tier-b-json", p_b, "--json"])
                self.assertEqual(rc, 2)
                cert = json.loads(out)
                self.assertEqual(cert["verdict"], "WARN")
                self.assertIn("unbound_merkle_root", cert["reasons"])
                self.assertFalse(cert["cross_binding"]["bound"])
                self.assertEqual(cert["cross_binding"]["tier_a_merkle_root"], exp_a)
                self.assertEqual(cert["cross_binding"]["tier_b_merkle_root"], exp_b)
                self.assertIsNone(cert["cross_binding"]["bundle_merkle_root_sha256"])

            # RC-AUD-05: Tier A internal merkle conflict fails closed (exit 3)
            rc_c, _, err_c = _run_main(["--tier-a-json", ta_conflict, "--tier-b-json", tb_set])
            self.assertEqual(rc_c, 3)
            self.assertIn("conflicts", err_c)

    def test_rc_aud_03_06_07_08_09_hardening_regressions(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta_path, tb_path = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            cert_path = os.path.join(tmp, "cert.json")
            tsr1, tsr1_copy = os.path.join(tmp, "t1.tsr"), os.path.join(tmp, "t1_copy.tsr")
            subdir = os.path.join(tmp, "subdir")
            os.makedirs(subdir)
            with open(ta_path, "w", encoding="utf-8") as f:
                json.dump(_tier_a_doc(), f)
            with open(tb_path, "w", encoding="utf-8") as f:
                json.dump(_tier_b_doc(), f)
            self.assertEqual(_run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--out", cert_path, "--quiet"])[0], 0)
            with open(cert_path, "rb") as f:
                tsr_bytes = build_synthetic_tsr(hashlib.sha256(f.read()).digest(), serial=0x4001)
            with open(tsr1, "wb") as f:
                f.write(tsr_bytes)
            with open(tsr1_copy, "wb") as f:
                f.write(tsr_bytes)

            # RC-AUD-03: duplicate TSR path and copied TSR file rejected
            for pair in ([tsr1, tsr1], [tsr1, tsr1_copy]):
                rc_d, _, err_d = _run_main(["--verify-cert", cert_path, "--tsr", pair[0], "--tsr", pair[1]])
                self.assertEqual(rc_d, 3)
                self.assertIn("duplicate", err_d.lower())

            # RC-AUD-06: Tier B PASS contradicting warnings/polarity_fault/exit_code rejected
            tb_bad = _tier_b_doc(verdict="PASS", polarity_fault="collapsed_with_bos", warnings=[{"code": "x", "detail": "y"}])
            tb_bad_path = os.path.join(tmp, "tb_bad.json")
            with open(tb_bad_path, "w", encoding="utf-8") as f:
                json.dump(tb_bad, f)
            rc_b, _, err_b = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_bad_path])
            self.assertEqual(rc_b, 3)
            self.assertIn("contradicts", err_b)

            # RC-AUD-07: --out pointing to directory returns exit 3 without traceback
            rc_out, _, err_out = _run_main(["--tier-a-json", ta_path, "--tier-b-json", tb_path, "--out", subdir])
            self.assertEqual(rc_out, 3)
            self.assertNotIn("Traceback", err_out)

            # RC-AUD-08: CLI usage error exits 4 (never collides with EXIT_WARN=2)
            with self.assertRaises(SystemExit) as cm:
                _run_main(["--unknown-flag"])
            self.assertEqual(cm.exception.code, 4)

            # RC-AUD-09: modelreceipt exit 5 with non-FAIL JSON status rejected
            fake_bin, ckpt = os.path.join(tmp, "mr_bin"), os.path.join(tmp, "m.safetensors")
            with open(fake_bin, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            os.chmod(fake_bin, 0o755)
            with open(ckpt, "wb") as f:
                f.write(b"stub")
            proc5 = unittest.mock.MagicMock(returncode=5, stdout=json.dumps(_tier_a_doc(status="OK")), stderr="")
            with unittest.mock.patch.object(RC.subprocess, "run", return_value=proc5):
                rc_5, _, err_5 = _run_main(["--modelreceipt-bin", fake_bin, "--checkpoint", ckpt, "--tier-b-json", tb_path])
            self.assertEqual(rc_5, 3)
            self.assertIn("non-FAIL status", err_5)


if __name__ == "__main__":
    unittest.main()
