"""Unit tests for `zeroulp.tsa_der` and `--timestamp` verification in `zeroulp.verify`."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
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

from zeroulp import tsa_der as TD  # noqa: E402
from zeroulp import verify as V  # noqa: E402


# --------------------------------------------------------------------------------------
# Minimal DER encoder for synthetic RFC 3161 test tokens
# --------------------------------------------------------------------------------------
def _der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _tlv(tag: int, val: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(val)) + val


def _der_int(n: int) -> bytes:
    if n == 0:
        return _tlv(0x02, b"\x00")
    raw = n.to_bytes((n.bit_length() + 8) // 8, "big", signed=True)
    while len(raw) > 1 and ((raw[0] == 0x00 and (raw[1] & 0x80) == 0) or (raw[0] == 0xFF and (raw[1] & 0x80) != 0)):
        raw = raw[1:]
    return _tlv(0x02, raw)


def _der_oid(oid: str) -> bytes:
    arcs = [int(x) for x in oid.split(".")]
    out = bytearray([40 * arcs[0] + arcs[1]])
    for arc in arcs[2:]:
        if arc == 0:
            out.append(0)
            continue
        chunks = []
        while arc:
            chunks.append(arc & 0x7F)
            arc >>= 7
        for i in range(len(chunks) - 1, -1, -1):
            out.append(chunks[i] | (0x80 if i > 0 else 0))
    return _tlv(0x06, bytes(out))


def build_synthetic_tsr(
    digest: bytes,
    *,
    status: int = 0,
    hash_oid: str = TD.OID_SHA256,
    include_null_param: bool = True,
    content_type_oid: str = TD.OID_SIGNED_DATA,
    econtent_type_oid: str = TD.OID_TST_INFO,
    serial: int = 0x1234ABCD,
    gen_time: bytes = b"20261209093854Z",
    trailing_cert_bytes: bytes = b"",
    extra_tst_bytes: bytes = b"",
    extra_param: bytes | None = None,
) -> bytes:
    """Construct a minimal synthetic RFC 3161 TimeStampResp DER token."""
    alg_inner = _der_oid(hash_oid)
    if extra_param is not None:
        alg_inner += extra_param
    elif include_null_param:
        alg_inner += b"\x05\x00"
    alg_id = _tlv(0x30, alg_inner)
    msg_imprint = _tlv(0x30, alg_id + _tlv(0x04, digest))
    tst_info = _tlv(
        0x30,
        _der_int(1)
        + _der_oid("1.2.3.4.5")
        + msg_imprint
        + _der_int(serial)
        + _tlv(0x18, gen_time)
        + extra_tst_bytes,
    )
    encap_content = _tlv(0x30, _der_oid(econtent_type_oid) + _tlv(0xA0, _tlv(0x04, tst_info)))
    signed_data_inner = _der_int(3) + _tlv(0x31, alg_id) + encap_content
    if trailing_cert_bytes:
        signed_data_inner += _tlv(0xA0, _tlv(0x04, trailing_cert_bytes))
    signed_data_inner += _tlv(0x31, b"")  # empty signerInfos SET
    content_info = _tlv(0x30, _der_oid(content_type_oid) + _tlv(0xA0, _tlv(0x30, signed_data_inner)))
    pki_status = _tlv(0x30, _der_int(status))
    return _tlv(0x30, pki_status + content_info)


class TSADerTests(unittest.TestCase):
    def test_valid_digests_including_trailing_nuls_and_spaces(self):
        vectors = [
            bytes.fromhex("9b64f97f0ca19951cbca903392faf5f63f0b6880d7c99a2df39dbb6fb9c6d100"),  # trailing 0x00
            bytes(range(31)) + b"\x20",  # trailing 0x20
            bytes(range(28)) + b"\x00\x00\x00\x00",  # trailing 4x 0x00
            b"\x00" * 32,  # all-zero 32B digest
        ]
        for idx, digest in enumerate(vectors):
            with self.subTest(idx=idx):
                tsr = build_synthetic_tsr(digest, status=(1 if idx == 1 else 0), include_null_param=(idx % 2 == 0))
                res = TD.verify_tsr_bytes(tsr, digest)
                self.assertTrue(res["ok"])
                self.assertEqual(res["digest_hex"], digest.hex())
                self.assertEqual(res["hash_oid"], TD.OID_SHA256)
                self.assertEqual(res["serial_hex"], "1234abcd")
                self.assertEqual(res["gen_time_utc"], "2026-12-09T09:38:54Z")
                # Also verify hex-string input (case-insensitive)
                res_hex = TD.verify_tsr_bytes(tsr, digest.hex().upper())
                self.assertEqual(res_hex["digest_hex"], digest.hex())

    def test_rejects_wrong_hash_oids_sha1_and_sha512(self):
        digest = hashlib.sha256(b"payload").digest()
        for bad_oid in ("1.3.14.3.2.26", "2.16.840.1.101.3.4.2.3"):  # SHA-1, SHA-512
            with self.subTest(bad_oid=bad_oid):
                tsr = build_synthetic_tsr(digest, hash_oid=bad_oid)
                with self.assertRaises(TD.TSAVerificationError):
                    TD.verify_tsr_bytes(tsr, digest)

    def test_rejects_non_null_hash_param_and_wrong_digest_length(self):
        digest = hashlib.sha256(b"payload").digest()
        tsr_bad_param = build_synthetic_tsr(digest, extra_param=_der_int(5))
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(tsr_bad_param, digest)
        for bad_len in (31, 33):
            tsr_bad_len = build_synthetic_tsr(b"\xaa" * bad_len)
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(tsr_bad_len, digest)

    def test_rejects_spoofed_digest_only_in_trailing_cert_bytes(self):
        real_digest = hashlib.sha256(b"real").digest()
        spoofed_expected = hashlib.sha256(b"attacker-target").digest()
        tsr = build_synthetic_tsr(real_digest, trailing_cert_bytes=b"\xff\xfe" + spoofed_expected + b"\x01")
        # Confirm naive substring check would have been fooled, while DER verifier rejects
        self.assertIn(spoofed_expected, tsr)
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(tsr, spoofed_expected)

    def test_rejects_rejected_pki_status(self):
        digest = hashlib.sha256(b"payload").digest()
        for bad_status in (2, 3, -1):
            tsr = build_synthetic_tsr(digest, status=bad_status)
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(tsr, digest)

    def test_rejects_wrong_content_and_econtent_oids(self):
        digest = hashlib.sha256(b"payload").digest()
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(build_synthetic_tsr(digest, content_type_oid="1.2.840.113549.1.7.1"), digest)
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(build_synthetic_tsr(digest, econtent_type_oid="1.2.840.113549.1.7.1"), digest)

    def test_rejects_truncated_tlv_and_trailing_garbage(self):
        digest = hashlib.sha256(b"payload").digest()
        valid = build_synthetic_tsr(digest)
        for cut in (0, 1, 2, 10, len(valid) // 2, len(valid) - 1):
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(valid[:cut], digest)
        for garbage in (b"\x00", b"\x00\x00", b"\x04\x20" + digest):
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(valid + garbage, digest)

    def test_rejects_indefinite_length_and_overlong_non_minimal_der_lengths(self):
        digest = hashlib.sha256(b"payload").digest()
        valid = build_synthetic_tsr(digest)
        # Indefinite-length BER outer SEQUENCE (0x30 0x80 ... 0x00 0x00)
        inner_start = 2 if valid[1] < 0x80 else 2 + (valid[1] & 0x7F)
        indef = b"\x30\x80" + valid[inner_start:] + b"\x00\x00"
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(indef, digest)

        # Overlong non-minimal short length inside PKIStatusInfo (0x81 0x03 instead of 0x03)
        overlong_pki = b"\x30\x81\x03\x02\x01\x00"
        rest = build_synthetic_tsr(digest)
        # Rebuild outer SEQUENCE with overlong PKIStatusInfo
        ci_offset = 2 + (rest[1] & 0x7F) + 5 if rest[1] >= 0x80 else 2 + 5
        bad_tsr = _tlv(0x30, overlong_pki + rest[ci_offset:])
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(bad_tsr, digest)

        # Leading-zero multi-byte length (0x82 0x00 0x80)
        mv_bad = b"\x30\x82\x00\x90" + b"\x00" * 0x90
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(mv_bad, digest)

    def test_verify_chain_invokes_openssl_safely(self):
        digest = hashlib.sha256(b"chain").digest()
        tsr = build_synthetic_tsr(digest)
        ok_proc = unittest.mock.MagicMock(returncode=0, stdout="Verification: OK\n", stderr="")
        with unittest.mock.patch.object(TD.subprocess, "run", return_value=ok_proc) as mocked:
            res = TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="ca.pem", untrusted="tsa.pem")
        self.assertTrue(res["chain_verified"])
        args, kwargs = mocked.call_args
        self.assertEqual(kwargs.get("shell"), False)
        cmd = args[0]
        self.assertEqual(cmd[:3], ["openssl", "ts", "-verify"])
        self.assertIn("-digest", cmd)
        self.assertEqual(cmd[cmd.index("-digest") + 1], digest.hex())
        self.assertEqual(cmd[cmd.index("-CAfile") + 1], os.path.abspath("ca.pem"))
        self.assertEqual(cmd[cmd.index("-untrusted") + 1], os.path.abspath("tsa.pem"))
        self.assertEqual(kwargs.get("timeout"), 15)
        self.assertFalse(cmd[cmd.index("-in") + 1].startswith("-"))

        # TSA-01: reject "-" paths, safely resolve "-prefixed" paths, ignore _tsr_path="-", handle timeout
        with unittest.mock.patch.object(TD.subprocess, "run", return_value=ok_proc) as mocked_dash:
            TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="-ca.pem", untrusted="-u.pem", _tsr_path="-")
        dash_cmd = mocked_dash.call_args[0][0]
        self.assertTrue(os.path.isabs(dash_cmd[dash_cmd.index("-in") + 1]))
        self.assertFalse(dash_cmd[dash_cmd.index("-in") + 1].startswith("-"))
        self.assertEqual(dash_cmd[dash_cmd.index("-CAfile") + 1], os.path.abspath("-ca.pem"))
        self.assertEqual(dash_cmd[dash_cmd.index("-untrusted") + 1], os.path.abspath("-u.pem"))

        with self.assertRaises(ValueError):
            TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="-")
        with self.assertRaises(ValueError):
            TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="ca.pem", untrusted="-")

        with unittest.mock.patch.object(TD.subprocess, "run", side_effect=TD.subprocess.TimeoutExpired("openssl", 15)):
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="ca.pem")

        bad_proc = unittest.mock.MagicMock(returncode=1, stdout="", stderr="verify error")
        with unittest.mock.patch.object(TD.subprocess, "run", return_value=bad_proc):
            with self.assertRaises(TD.TSAVerificationError):
                TD.verify_tsr_bytes(tsr, digest, verify_chain=True, ca_file="ca.pem")

        with self.assertRaises(ValueError):
            TD.verify_tsr_bytes(tsr, digest, verify_chain=True)

    def test_verify_cli_timestamp_wiring_verifies_tsr_end_to_end(self):
        class _ChatHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        class _ValidTsaHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                tsq = self.rfile.read(int(self.headers["Content-Length"]))
                # Extract the 32-byte digest from the last 32 bytes before nonce+certReq (fixed query layout)
                # Build query parser via suffix after 0x04 0x20
                idx = tsq.index(b"\x04\x20")
                digest = tsq[idx + 2 : idx + 34]
                tsr = b"BAD" if self.server.corrupt else build_synthetic_tsr(digest)
                self.send_response(200)
                self.send_header("Content-Length", str(len(tsr)))
                self.end_headers()
                self.wfile.write(tsr)

        chat = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        tsa = ThreadingHTTPServer(("127.0.0.1", 0), _ValidTsaHandler)
        tsa.corrupt = False
        t1 = threading.Thread(target=chat.serve_forever, daemon=True)
        t2 = threading.Thread(target=tsa.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            chat_url = f"http://127.0.0.1:{chat.server_address[1]}"
            tsa_url = f"http://127.0.0.1:{tsa.server_address[1]}/tsr"
            with tempfile.TemporaryDirectory() as tmp:
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = V.main(
                        [
                            "-e",
                            f"a={chat_url}",
                            "--model",
                            "m",
                            "--runs",
                            "2",
                            "--rounds",
                            "1",
                            "--concurrency",
                            "0",
                            "--prompt",
                            "hi",
                            "--out",
                            tmp,
                            "--timestamp",
                            tsa_url,
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertIn('"tsr_verified": true', out_buf.getvalue())
                self.assertIn('"serial_hex": "1234abcd"', out_buf.getvalue())

                tsa.corrupt = True
                out_buf2, err_buf2 = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf2), contextlib.redirect_stderr(err_buf2):
                    rc2 = V.main(
                        [
                            "-e",
                            f"a={chat_url}",
                            "--model",
                            "m",
                            "--runs",
                            "2",
                            "--rounds",
                            "1",
                            "--concurrency",
                            "0",
                            "--prompt",
                            "hi",
                            "--out",
                            tmp,
                            "--timestamp",
                            tsa_url,
                        ]
                    )
                self.assertEqual(rc2, 0)
                self.assertIn("warning: time-stamp receipt failed", err_buf2.getvalue())

                # VER-01: strict mode must not write corrupt .tsr/.tsq on failure, and rejects non-HTTP(S) schemes
                strict_prefix = os.path.join(tmp, "strict_fail.json")
                with self.assertRaises(TD.TSAVerificationError):
                    V.request_receipt(b"{}", tsa_url, strict_prefix, strict=True)
                self.assertFalse(os.path.exists(strict_prefix + ".tsr"))
                self.assertFalse(os.path.exists(strict_prefix + ".tsq"))
                with self.assertRaises(ValueError):
                    V.request_receipt(b"{}", "file:///etc/passwd", strict_prefix, strict=True)
        finally:
            chat.shutdown()
            chat.server_close()
            tsa.shutdown()
            tsa.server_close()
            t1.join(timeout=5)
            t2.join(timeout=5)

    def test_hardening_regression_cases_tsa02_to_tsa06(self):
        digest = hashlib.sha256(b"hardening").digest()
        base = build_synthetic_tsr(digest)

        # TSA-02: SignedData.digestAlgorithms SET must contain valid AlgorithmIdentifier SEQUENCE(s)
        alg_seq = _tlv(0x30, _der_oid(TD.OID_SHA256) + b"\x05\x00")
        old_da = _tlv(0x31, alg_seq)
        self.assertIn(old_da, base)
        for bad_da in (
            _tlv(0x31, b""),  # empty SET
            _tlv(0x31, b"\xff\xfe\xfd\xfc"),  # raw non-TLV junk
            _tlv(0x31, _tlv(0x04, b"\x01\x02")),  # OCTET STRING instead of AlgorithmIdentifier SEQUENCE
        ):
            # Replace only the SignedData.digestAlgorithms SET (first occurrence)
            mut = base.replace(old_da, bad_da, 1)
            # Adjust outer enclosing lengths cleanly via fresh outer rebuild:
            with self.subTest(bad_da=bad_da.hex()):
                # Check via direct SignedData rebuild
                eci = _tlv(0x30, _der_oid(TD.OID_TST_INFO) + _tlv(0xA0, _tlv(0x04, _tlv(
                    0x30, _der_int(1) + _der_oid("1.2.3.4") + _tlv(0x30, alg_seq + _tlv(0x04, digest)) + _der_int(1) + _tlv(0x18, b"20261209093854Z")
                ))))
                sd = _tlv(0x30, _der_int(3) + bad_da + eci + _tlv(0x31, b""))
                ci = _tlv(0x30, _der_oid(TD.OID_SIGNED_DATA) + _tlv(0xA0, sd))
                tsr_bad_da = _tlv(0x30, _tlv(0x30, _der_int(0)) + ci)
                with self.assertRaises(TD.TSAVerificationError):
                    TD.verify_tsr_bytes(tsr_bad_da, digest)
                del mut

        # TSA-03: GeneralizedTime trailing newline rejected (\Z vs $)
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(build_synthetic_tsr(digest, gen_time=b"20261209093854Z\n"), digest)

        # TSA-04: Non-canonical high-tag < 31 and malformed nested constructed TLV inside optional region rejected
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(build_synthetic_tsr(digest, extra_tst_bytes=b"\x1f\x02\x01\x00"), digest)
        with self.assertRaises(TD.TSAVerificationError):
            TD.verify_tsr_bytes(build_synthetic_tsr(digest, extra_tst_bytes=b"\x30\x03\x30\x02\xff"), digest)

        # TSA-05: _normalize_digest rejects internal whitespace in 64-char string
        spaced_hex = ("ab " * 20) + "cdcd"
        self.assertEqual(len(spaced_hex), 64)
        with self.assertRaises(ValueError):
            TD._normalize_digest(spaced_hex)

        # TSA-06: _decode_oid supports multi-byte first subidentifier (>= 2.48 -> arc0=2, arc1=48 -> 128 -> 0x81 0x00)
        self.assertEqual(TD._decode_oid(b"\x81\x00\x01", "test"), "2.48.1")


if __name__ == "__main__":
    unittest.main()
