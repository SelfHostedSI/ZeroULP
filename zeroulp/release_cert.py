"""Unified dual-tier quantization release-certificate CLI for ZeroULP.

Pure Python 3.10+ standard library only. Cross-binds Tier A static weight/scale
contract audits (`modelreceipt --quant-audit`) with Tier B live +/-BOS
double-dissociation probes (`zeroulp.quant_audit`), and optionally verifies one
or more RFC 3161 `.tsr` timestamp receipts structurally via `zeroulp.tsa_der`.

Exit codes:
  0  PASS (both tiers present and clean, verified BOS mode, valid TSRs if any)
  2  WARN (no failures, but incomplete_coverage, unbound_merkle_root, or Tier B warning)
  3  FAIL (leverage/non-finite failure, BOS seesaw, TSR error, or malformed input)
  4  USAGE (CLI argument parsing error)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

from . import quant_audit, tsa_der

SCHEMA = "zeroulp-quant-release-cert/1"
EXIT_PASS, EXIT_WARN, EXIT_FAIL, EXIT_USAGE = 0, 2, 3, 4
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class CertError(ValueError):
    """Raised when Tier A/B inputs, paths, or receipts fail validation."""


class _FailClosedParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"FAIL: {message}", file=sys.stderr)
        sys.exit(EXIT_USAGE)


def _reject_nonfinite(token: str) -> object:
    raise CertError(f"non-finite JSON constant {token!r} is forbidden")


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _canonical_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cert_bytes(cert: dict) -> bytes:
    return (json.dumps(cert, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _safe_path(path: str, label: str) -> str:
    if not path or path == "-" or "\x00" in path:
        raise CertError(f"invalid {label} path: {path!r}")
    resolved = os.path.abspath(path)
    if resolved.startswith("-"):
        raise CertError(f"invalid {label} path: {resolved!r}")
    return resolved


def _load_json_strict(path: str, label: str) -> dict:
    try:
        with open(_safe_path(path, label), encoding="utf-8") as handle:
            obj = json.load(handle, parse_constant=_reject_nonfinite)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, CertError) as exc:
        raise CertError(f"failed to read {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise CertError(f"{label} must be a JSON object")
    return obj


def _valid_hex64(val: object, label: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not _HEX64_RE.fullmatch(val.lower()):
        raise CertError(f"invalid 64-char hex {label}")
    return val.lower()


def _run_modelreceipt(bin_path: str, ckpt_path: str, quant_bits: int | None) -> dict:
    safe_bin, safe_ckpt = _safe_path(bin_path, "modelreceipt-bin"), _safe_path(ckpt_path, "checkpoint")
    if not os.path.isfile(safe_bin) or not os.access(safe_bin, os.X_OK):
        raise CertError(f"modelreceipt binary is not executable: {os.path.basename(safe_bin)}")
    if not os.path.exists(safe_ckpt):
        raise CertError(f"checkpoint path does not exist: {os.path.basename(safe_ckpt)}")
    cmd = [safe_bin, "--quant-audit", "--no-tensors", "--merkle"]
    if quant_bits is not None:
        if not (1 <= quant_bits <= 32):
            raise CertError(f"quant-bits must be between 1 and 32, got {quant_bits}")
        cmd.extend(["--quant-bits", str(quant_bits)])
    cmd.append(safe_ckpt)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CertError(f"modelreceipt invocation failed: {exc}") from exc
    if proc.returncode not in (0, 5):
        raise CertError(f"modelreceipt failed ({(proc.stderr or proc.stdout).strip() or f'exit {proc.returncode}'})")
    try:
        doc = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, CertError) as exc:
        raise CertError(f"malformed modelreceipt JSON output: {exc}") from exc
    if not isinstance(doc, dict):
        raise CertError("modelreceipt output must be a JSON object")
    if proc.returncode == 5 and doc.get("status") != "FAIL":
        raise CertError(f"modelreceipt exited 5 but reported non-FAIL status {doc.get('status')!r}")
    return doc


def _parse_tier_a(doc: dict, source: str) -> tuple[dict, bool, list[str], list[str], str | None]:
    qa = doc.get("quant_audit") if "quant_audit" in doc else (
        doc if (doc.get("present") is True or doc.get("scheme") == "mr-quant-audit-v1") else None
    )
    if not isinstance(qa, dict):
        raise CertError("Tier A JSON missing quant_audit object")
    lev, nf_s, nf_b, n_groups = qa.get("leverage_warning"), qa.get("n_nonfinite_scales"), qa.get("n_nonfinite_biases"), qa.get("n_groups")
    if not isinstance(lev, bool) or not _is_int(nf_s) or nf_s < 0 or not _is_int(nf_b) or nf_b < 0 or not _is_int(n_groups) or n_groups < 0:
        raise CertError("Tier A quant_audit missing or invalid core contract fields")
    for k in ("zero_anchor_frac", "boundary_z_frac", "neg_scale_frac", "max_abs_scale", "p999_abs_scale", "scale_p999_ratio"):
        if qa.get(k) is not None and not _is_finite_num(qa[k]):
            raise CertError(f"Tier A {k} must be a finite number or null")
    bm = _valid_hex64(doc.get("bundle_merkle_root_sha256"), "bundle_merkle_root_sha256")
    rm = _valid_hex64(doc.get("merkle_root_sha256"), "merkle_root_sha256")
    if bm and rm and bm != rm:
        raise CertError("Tier A bundle_merkle_root_sha256 conflicts with merkle_root_sha256")
    merkle = bm or rm
    reasons = [r for cond, r in ((doc.get("status") == "FAIL", "tier_a_status_fail"), (lev, "tier_a_leverage_warning"), (nf_s > 0 or nf_b > 0, "tier_a_nonfinite_params")) if cond]
    neg_frac = float(qa.get("neg_scale_frac") or 0.0)
    notes = [f"neg_scale_frac={neg_frac:.6f} (informational lossless gauge relabeling; non-warning)"] if neg_frac > 0.0 else []
    keys = ("bits", "bits_source", "pair_count", "zero_anchor_frac", "boundary_z_frac", "neg_scale_frac", "max_abs_scale", "max_abs_scale_tensor", "p999_abs_scale", "scale_p999_ratio")
    summary = {
        "present": True, "status": "FAIL" if reasons else "PASS", "source": source, "scheme": qa.get("scheme") or "mr-quant-audit-v1",
        "modelreceipt_version": doc.get("modelreceipt"), "model_receipt_sha256": _valid_hex64(doc.get("model_receipt_sha256"), "model_receipt_sha256"),
        "merkle_root_sha256": rm, "bundle_merkle_root_sha256": bm,
        "n_groups": n_groups, "n_nonfinite_scales": nf_s, "n_nonfinite_biases": nf_b, "leverage_warning": lev,
        "neg_scale_informational_lossless_relabeling": bool(qa.get("neg_scale_informational_lossless_relabeling", True)),
        **{k: qa.get(k) for k in keys},
    }
    return summary, bool(reasons), reasons, notes, merkle


def _parse_tier_b(doc: dict, source: str) -> tuple[dict, str, list[str], str | None]:
    if doc.get("schema") != quant_audit.SCHEMA:
        raise CertError(f"Tier B JSON schema mismatch: expected {quant_audit.SCHEMA!r}")
    verdict, bos, metrics = doc.get("verdict"), doc.get("bos_control"), doc.get("metrics")
    if verdict not in ("PASS", "WARN", "FAIL_BOS_SEESAW"):
        raise CertError(f"Tier B invalid verdict {verdict!r}")
    if not isinstance(bos, dict) or not isinstance(bos.get("verified"), bool) or not isinstance(bos.get("mode"), str):
        raise CertError("Tier B JSON missing valid bos_control")
    if not isinstance(metrics, dict) or any(v is not None and not _is_finite_num(v) for v in metrics.values()):
        raise CertError("Tier B metrics must be finite numbers")
    warnings = doc.get("warnings") if doc.get("warnings") is not None else []
    if not isinstance(warnings, list):
        raise CertError("Tier B warnings must be a list")
    if verdict == "PASS" and (warnings or doc.get("polarity_fault") is not None or doc.get("exit_code") not in (None, 0)):
        raise CertError("Tier B PASS verdict contradicts warnings, polarity_fault, or exit_code")
    merkle = _valid_hex64(doc.get("bundle_merkle_root_sha256"), "tier_b.bundle_merkle_root_sha256")
    reasons: list[str] = []
    if verdict == "FAIL_BOS_SEESAW":
        status, reasons = "FAIL", [f"tier_b_fail:{doc.get('polarity_fault') or 'bos_seesaw'}"]
    elif verdict == "WARN" or not bos["verified"]:
        status = "WARN"
        if not bos["verified"]:
            reasons.append("tier_b_unverified_bos")
        for w in warnings:
            if isinstance(w, dict) and isinstance(w.get("code"), str) and f"tier_b_{w['code']}" not in reasons:
                reasons.append(f"tier_b_{w['code']}")
        reasons = reasons or ["tier_b_warn"]
    else:
        status = "PASS"
    summary = {
        "present": True, "status": status, "source": source, "schema": quant_audit.SCHEMA, "model": doc.get("model"),
        "probe_count": doc.get("probe_count"), "probe_suite_sha256": doc.get("probe_suite_sha256"),
        "bundle_merkle_root_sha256": merkle, "bos_control": {"mode": bos["mode"], "verified": bos["verified"]},
        "metrics": metrics, "verdict": verdict, "polarity_fault": doc.get("polarity_fault"), "warnings": warnings,
    }
    return summary, status, reasons, merkle


def _classify(a_info: tuple | None, b_info: tuple | None) -> tuple[str, int, bool, list[str], list[str], dict]:
    reasons, notes, fail, warn = [], [], False, False
    merkle_a = a_info[4] if a_info else None
    merkle_b = b_info[3] if b_info else None
    if a_info and b_info:
        if merkle_a and merkle_b and merkle_a != merkle_b:
            fail = True
            reasons.append("bundle_merkle_root_mismatch")
        elif bool(merkle_a) != bool(merkle_b):
            warn = True
            reasons.append("unbound_merkle_root")
        bound = bool(merkle_a and merkle_b and merkle_a == merkle_b)
        bundle_merkle = merkle_a if bound else None
    else:
        bound = False
        bundle_merkle = merkle_a or merkle_b
    if a_info:
        fail = fail or a_info[1]
        reasons.extend(a_info[2])
        notes.extend(a_info[3])
    if b_info:
        fail = fail or (b_info[1] == "FAIL")
        warn = warn or (b_info[1] == "WARN")
        reasons.extend(b_info[2])
    incomplete = not (a_info and b_info)
    if incomplete:
        warn = True
        reasons.append("incomplete_coverage")
    binding = {
        "bound": bound,
        "tier_a_merkle_root": merkle_a,
        "tier_b_merkle_root": merkle_b,
        "bundle_merkle_root_sha256": bundle_merkle,
    }
    if fail:
        return "FAIL", EXIT_FAIL, incomplete, reasons, notes, binding
    if warn:
        return "WARN", EXIT_WARN, incomplete, reasons, notes, binding
    return "PASS", EXIT_PASS, False, reasons, notes, binding


def build_certificate(*, tier_a_doc: dict | None = None, tier_a_source: str | None = None,
                      tier_b_doc: dict | None = None, tier_b_source: str | None = None) -> dict:
    """Validate Tier A and/or Tier B payloads and build the canonical release certificate."""
    if tier_a_doc is None and tier_b_doc is None:
        raise CertError("at least one of Tier A or Tier B must be provided")
    a_info = _parse_tier_a(tier_a_doc, tier_a_source or "tier_a") if tier_a_doc is not None else None
    b_info = _parse_tier_b(tier_b_doc, tier_b_source or "tier_b") if tier_b_doc is not None else None
    verdict, exit_code, incomplete, reasons, notes, binding = _classify(a_info, b_info)
    return {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict, "exit_code": exit_code, "coverage": "dual_tier" if not incomplete else "single_tier",
        "incomplete_coverage": incomplete, "reasons": reasons, "informational_notes": notes,
        "cross_binding": {
            "tier_a_sha256": _canonical_sha256(tier_a_doc) if tier_a_doc is not None else None,
            "tier_b_sha256": _canonical_sha256(tier_b_doc) if tier_b_doc is not None else None,
            **binding,
        },
        "tier_a": a_info[0] if a_info else {"present": False},
        "tier_b": b_info[0] if b_info else {"present": False},
    }


def _verify_tsrs(tsr_paths: list[str], digest_hex: str) -> list[dict]:
    out, seen_paths, seen_hashes, seen_tokens = [], set(), set(), set()
    for path in tsr_paths:
        safe = _safe_path(path, "tsr")
        if safe in seen_paths:
            raise CertError(f"duplicate TSR path: {os.path.basename(safe)}")
        seen_paths.add(safe)
        try:
            with open(safe, "rb") as handle:
                raw_tsr = handle.read()
            tsr_hash = hashlib.sha256(raw_tsr).hexdigest()
            if tsr_hash in seen_hashes:
                raise CertError(f"duplicate TSR file content: {os.path.basename(safe)}")
            seen_hashes.add(tsr_hash)
            info = tsa_der.verify_tsr_bytes(raw_tsr, digest_hex)
        except (tsa_der.TSAVerificationError, ValueError, OSError) as exc:
            raise CertError(f"TSR verification failed for {os.path.basename(safe)}: {exc}") from exc
        tok_key = (info["serial_hex"], info["gen_time_utc"], info["policy_oid"])
        if tok_key in seen_tokens:
            raise CertError(f"duplicate TSR token: {info['serial_hex']}")
        seen_tokens.add(tok_key)
        out.append({"file": os.path.basename(safe), "serial_hex": info["serial_hex"], "gen_time_utc": info["gen_time_utc"]})
    return out


def _verify_existing_cert(cert_path: str, tsr_paths: list[str]) -> tuple[dict, str, list[dict]]:
    if not tsr_paths:
        raise CertError("--verify-cert requires at least one --tsr")
    try:
        with open(_safe_path(cert_path, "verify-cert"), "rb") as handle:
            raw = handle.read()
        cert = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, CertError) as exc:
        raise CertError(f"failed to read certificate: {exc}") from exc
    if not isinstance(cert, dict) or cert.get("schema") != SCHEMA:
        raise CertError(f"invalid certificate schema (expected {SCHEMA!r})")
    cert_sha256 = hashlib.sha256(raw).hexdigest()
    tsr_info = _verify_tsrs(tsr_paths, cert_sha256)
    ta, tb, cb = cert.get("tier_a"), cert.get("tier_b"), cert.get("cross_binding")
    if not isinstance(ta, dict) or not isinstance(tb, dict) or not isinstance(cb, dict):
        raise CertError("certificate missing tier_a, tier_b, or cross_binding")
    a_info = _parse_tier_a(ta, str(ta.get("source") or "cert")) if ta.get("present") else None
    b_info = _parse_tier_b(tb, str(tb.get("source") or "cert")) if tb.get("present") else None
    if a_info is None and b_info is None:
        raise CertError("certificate has neither Tier A nor Tier B present")
    re_verdict, re_code, re_inc, re_reasons, re_notes, re_bind = _classify(a_info, b_info)
    re_cov = "dual_tier" if not re_inc else "single_tier"
    if (cert.get("verdict") != re_verdict or cert.get("exit_code") != re_code or cert.get("incomplete_coverage") != re_inc
            or cert.get("coverage") != re_cov or cert.get("reasons") != re_reasons or cert.get("informational_notes") != re_notes):
        raise CertError("certificate metadata inconsistent with embedded tier payloads")
    if (cb.get("bound") is not re_bind["bound"]
            or _valid_hex64(cb.get("tier_a_merkle_root"), "cross_binding.tier_a_merkle_root") != re_bind["tier_a_merkle_root"]
            or _valid_hex64(cb.get("tier_b_merkle_root"), "cross_binding.tier_b_merkle_root") != re_bind["tier_b_merkle_root"]
            or _valid_hex64(cb.get("bundle_merkle_root_sha256"), "cross_binding.bundle_merkle_root_sha256") != re_bind["bundle_merkle_root_sha256"]):
        raise CertError("certificate cross_binding inconsistent")
    return cert, cert_sha256, tsr_info


def _format_table(cert: dict, cert_sha256: str, tsr_info: list[dict]) -> str:
    ta, tb, cb = cert["tier_a"], cert["tier_b"], cert["cross_binding"]
    ta_s = f"lev={ta['leverage_warning']} nf={ta['n_nonfinite_scales']}/{ta['n_nonfinite_biases']} max={ta['max_abs_scale']} neg={ta['neg_scale_frac']}" if ta.get("present") else "not supplied"
    tb_s = f"bos={tb['bos_control']['mode']} nll_ratio={tb['metrics'].get('mean_nll_ratio')} qa_flip={tb['metrics'].get('qa_flip_count')}" if tb.get("present") else "not supplied"
    lines = [
        f"ZeroULP Release Certificate  verdict={cert['verdict']} (exit={cert['exit_code']})  coverage={cert['coverage']}",
        f"  cert_sha256 : {cert_sha256}",
        f"  tier_a      : {ta.get('status', 'SKIP'):<4} | {ta_s}",
        f"  tier_b      : {tb.get('status', 'SKIP'):<4} | {tb_s}",
    ]
    if cb["bundle_merkle_root_sha256"]:
        lines.append(f"  merkle_root : {cb['bundle_merkle_root_sha256']} (bound={cb['bound']})")
    if cert["reasons"]:
        lines.append(f"  reasons     : {', '.join(cert['reasons'])}")
    lines.extend(f"  note        : {n}" for n in cert["informational_notes"])
    lines.extend(f"  tsr_ok      : {e['file']} serial={e['serial_hex']} time={e['gen_time_utc']}" for e in tsr_info)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = _FailClosedParser(prog="python -m zeroulp.release_cert", description=__doc__.splitlines()[0])
    ap.add_argument("--tier-a-json", help="pre-computed modelreceipt --quant-audit JSON file")
    ap.add_argument("--modelreceipt-bin", help="path to modelreceipt executable for live Tier A audit")
    ap.add_argument("--checkpoint", help="safetensors file or directory for --modelreceipt-bin")
    ap.add_argument("--quant-bits", type=int, help="optional bitwidth override passed to modelreceipt")
    ap.add_argument("--tier-b-json", help="pre-computed zeroulp.quant_audit JSON file")
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint URL for live Tier B audit")
    ap.add_argument("--model", help="model identifier for live Tier B audit")
    ap.add_argument("--tokenizer-dir", help="optional local tokenizer directory for Tier B lint")
    ap.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds for live Tier B audit")
    ap.add_argument("--api-key-env", help="optional environment variable holding a bearer token")
    ap.add_argument("--tsr", action="append", default=[], help="RFC 3161 .tsr file to verify (repeatable)")
    ap.add_argument("--verify-cert", help="offline mode: verify an existing release certificate JSON and --tsr")
    ap.add_argument("--out", help="optional path to write canonical release certificate JSON")
    ap.add_argument("--json", action="store_true", help="print canonical certificate JSON to stdout")
    ap.add_argument("--quiet", action="store_true", help="suppress stdout output")
    args = ap.parse_args(argv)
    try:
        if args.verify_cert:
            if any((args.tier_a_json, args.modelreceipt_bin, args.checkpoint, args.quant_bits is not None,
                    args.tier_b_json, args.base_url, args.model, args.tokenizer_dir, args.api_key_env, args.out)):
                raise CertError("--verify-cert cannot be combined with generation or --out flags")
            cert, cert_sha256, tsr_info = _verify_existing_cert(args.verify_cert, args.tsr)
            payload = _cert_bytes(cert)
        else:
            if args.tier_a_json and args.modelreceipt_bin:
                raise CertError("use either --tier-a-json or --modelreceipt-bin, not both")
            if bool(args.modelreceipt_bin) != bool(args.checkpoint):
                raise CertError("--modelreceipt-bin and --checkpoint must be provided together")
            if args.quant_bits is not None and not args.modelreceipt_bin:
                raise CertError("--quant-bits requires --modelreceipt-bin")
            if args.tier_b_json and args.base_url:
                raise CertError("use either --tier-b-json or --base-url, not both")
            if bool(args.base_url) != bool(args.model):
                raise CertError("--base-url and --model must be provided together")
            tier_a_doc = _load_json_strict(args.tier_a_json, "tier-a-json") if args.tier_a_json else (_run_modelreceipt(args.modelreceipt_bin, args.checkpoint, args.quant_bits) if args.modelreceipt_bin else None)
            tier_a_src = "tier_a_json" if args.tier_a_json else ("modelreceipt_cli" if args.modelreceipt_bin else None)
            merkle_hint = (tier_a_doc.get("bundle_merkle_root_sha256") or tier_a_doc.get("merkle_root_sha256")) if isinstance(tier_a_doc, dict) else None
            if args.tier_b_json:
                tier_b_doc, tier_b_src = _load_json_strict(args.tier_b_json, "tier-b-json"), "tier_b_json"
            elif args.base_url:
                try:
                    tier_b_doc = quant_audit.run_quant_audit(
                        args.base_url, args.model,
                        tokenizer_dir=_safe_path(args.tokenizer_dir, "tokenizer-dir") if args.tokenizer_dir else None,
                        timeout=args.timeout, bundle_merkle_root=merkle_hint if isinstance(merkle_hint, str) else None,
                        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
                    )
                except RuntimeError as exc:
                    raise CertError(f"live Tier B audit failed: {exc}") from exc
                tier_b_src = "quant_audit_live"
            else:
                tier_b_doc, tier_b_src = None, None
            cert = build_certificate(tier_a_doc=tier_a_doc, tier_a_source=tier_a_src, tier_b_doc=tier_b_doc, tier_b_source=tier_b_src)
            payload = _cert_bytes(cert)
            cert_sha256 = hashlib.sha256(payload).hexdigest()
            tsr_info = _verify_tsrs(args.tsr, cert_sha256)
            if args.out:
                out_path = _safe_path(args.out, "out")
                try:
                    if os.path.dirname(out_path):
                        os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    with open(out_path, "wb") as handle:
                        handle.write(payload)
                except OSError as exc:
                    raise CertError(f"failed to write certificate: {exc}") from exc
    except CertError as exc:
        if not args.quiet:
            print(f"FAIL: {exc}", file=sys.stderr)
        return EXIT_FAIL
    if not args.quiet:
        sys.stdout.write(payload.decode("utf-8")) if args.json else print(_format_table(cert, cert_sha256, tsr_info))
    return cert["exit_code"]


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
