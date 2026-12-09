"""Strict pure-stdlib DER verifier for RFC 3161 TimeStampResp (.tsr) receipts.

OpenSSL's `ts -reply -text` uses `BIO_dump_indent()`, which collapses trailing
`0x00` or `0x20` bytes in `Message data:` to `<SPACES/NULS>`. Text scrapers fail
on ~1/256 (trailing 0x00) to ~2/256 (0x00 or 0x20) of all SHA-256 digests.
This module walks the DER ASN.1 structure directly with bounded TLV reads and
constant-time digest comparison (`hmac.compare_digest`), without third-party
dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

OID_SIGNED_DATA = "1.2.840.113549.1.7.2"
OID_TST_INFO = "1.2.840.113549.1.9.16.1.4"
OID_SHA256 = "2.16.840.1.101.3.4.2.1"

TAG_INTEGER = b"\x02"
TAG_OCTET_STRING = b"\x04"
TAG_NULL = b"\x05"
TAG_OID = b"\x06"
TAG_GENERALIZED_TIME = b"\x18"
TAG_SEQUENCE = b"\x30"
TAG_SET = b"\x31"
TAG_CTX0_EXPLICIT = b"\xa0"

STATUS_NAMES = {
    0: "granted",
    1: "grantedWithMods",
    2: "rejection",
    3: "waiting",
    4: "revocationWarning",
    5: "revocationNotification",
}

_GENTIME_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?:\.(\d+))?Z\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MAX_SKIP_DEPTH = 32


class TSAVerificationError(ValueError):
    """Raised when a .tsr payload fails structural DER or digest verification."""


def _read_tlv(buf: memoryview, offset: int, end: int) -> tuple[bytes, int, int, int]:
    """Read one strict DER TLV element bounded inside `[offset, end)`.

    Rejects indefinite-length BER, reserved length `0xff`, non-minimal /
    overlong DER length encodings, and truncated headers or payloads.
    """
    if offset >= end:
        raise TSAVerificationError(f"truncated DER element at offset {offset}")
    first_tag = buf[offset]
    pos = offset + 1
    if (first_tag & 0x1F) == 0x1F:
        if pos >= end:
            raise TSAVerificationError(f"truncated high-tag number at offset {offset}")
        if buf[pos] == 0x80:
            raise TSAVerificationError(f"non-minimal high-tag number at offset {offset}")
        tag_num = 0
        while True:
            if pos >= end:
                raise TSAVerificationError(f"unterminated high-tag number at offset {offset}")
            octet = buf[pos]
            pos += 1
            tag_num = (tag_num << 7) | (octet & 0x7F)
            if (octet & 0x80) == 0:
                break
        if tag_num < 31:
            raise TSAVerificationError(f"non-canonical high-tag number ({tag_num} < 31) at offset {offset}")
    tag_bytes = bytes(buf[offset:pos])

    if pos >= end:
        raise TSAVerificationError(f"truncated DER length at offset {offset}")
    first_len = buf[pos]
    pos += 1
    if first_len == 0x80:
        raise TSAVerificationError(f"indefinite-length BER encoding is forbidden at offset {offset}")
    if first_len == 0xFF:
        raise TSAVerificationError(f"reserved DER length byte 0xff at offset {offset}")
    if first_len < 0x80:
        length = first_len
    else:
        num_octets = first_len & 0x7F
        if pos + num_octets > end:
            raise TSAVerificationError(f"truncated multi-byte DER length at offset {offset}")
        if buf[pos] == 0:
            raise TSAVerificationError(f"overlong DER length (leading zero) at offset {offset}")
        length = int.from_bytes(buf[pos : pos + num_octets], "big")
        pos += num_octets
        if length < 0x80:
            raise TSAVerificationError(f"non-minimal DER length ({length} < 128) at offset {offset}")

    val_start = pos
    val_end = pos + length
    if val_end > end:
        raise TSAVerificationError(
            f"truncated DER value at offset {offset}: needs {length} bytes, {end - pos} available"
        )
    return tag_bytes, val_start, val_end, val_end


def _expect_tag(buf: memoryview, offset: int, end: int, expected_tag: bytes, label: str) -> tuple[int, int, int]:
    tag, val_start, val_end, next_off = _read_tlv(buf, offset, end)
    if tag != expected_tag:
        raise TSAVerificationError(
            f"unexpected DER tag for {label}: got 0x{tag.hex()}, expected 0x{expected_tag.hex()}"
        )
    return val_start, val_end, next_off


def _expect_exact_single(buf: memoryview, start: int, end: int, expected_tag: bytes, label: str) -> tuple[int, int]:
    val_start, val_end, next_off = _expect_tag(buf, start, end, expected_tag, label)
    if next_off != end:
        raise TSAVerificationError(f"trailing bytes ({end - next_off}) after {label}")
    return val_start, val_end


def _validate_remaining_tlvs(buf: memoryview, pos: int, end: int, container: str, depth: int = 0) -> None:
    if depth > _MAX_SKIP_DEPTH:
        raise TSAVerificationError(f"DER nesting depth exceeded in {container}")
    while pos < end:
        tag, val_start, val_end, pos = _read_tlv(buf, pos, end)
        if (tag[0] & 0x20) != 0:
            _validate_remaining_tlvs(buf, val_start, val_end, container, depth + 1)
    if pos != end:
        raise TSAVerificationError(f"trailing bytes in {container}")


def _decode_integer(raw: bytes, label: str) -> int:
    if not raw:
        raise TSAVerificationError(f"empty DER INTEGER for {label}")
    if len(raw) > 1:
        if raw[0] == 0x00 and (raw[1] & 0x80) == 0:
            raise TSAVerificationError(f"non-minimal positive DER INTEGER for {label}")
        if raw[0] == 0xFF and (raw[1] & 0x80) != 0:
            raise TSAVerificationError(f"non-minimal negative DER INTEGER for {label}")
    return int.from_bytes(raw, "big", signed=True)


def _decode_oid(raw: bytes, label: str) -> str:
    if not raw:
        raise TSAVerificationError(f"empty DER OID for {label}")
    arcs: list[int] = []
    val = 0
    in_arc = False
    for byte in raw:
        if not in_arc and byte == 0x80:
            raise TSAVerificationError(f"non-minimal VLQ subidentifier in OID for {label}")
        in_arc = True
        val = (val << 7) | (byte & 0x7F)
        if (byte & 0x80) == 0:
            if not arcs:
                arc0 = min(val // 40, 2)
                arc1 = val - 40 * arc0
                arcs.extend((arc0, arc1))
            else:
                arcs.append(val)
            val = 0
            in_arc = False
    if in_arc:
        raise TSAVerificationError(f"truncated VLQ subidentifier in OID for {label}")
    return ".".join(str(x) for x in arcs)


def _decode_gen_time(raw: bytes) -> tuple[str, str]:
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise TSAVerificationError("non-ASCII GeneralizedTime in TSTInfo") from exc
    match = _GENTIME_RE.match(text)
    if not match:
        raise TSAVerificationError(f"invalid DER GeneralizedTime {text!r}")
    year, month, day, hour, minute, second, frac = match.groups()
    if frac is not None and frac.endswith("0"):
        raise TSAVerificationError(f"non-canonical GeneralizedTime trailing zero in {text!r}")
    try:
        dt = datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise TSAVerificationError(f"out-of-range GeneralizedTime {text!r}: {exc}") from exc
    return text, dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_digest(expected_sha256: bytes | str) -> bytes:
    if isinstance(expected_sha256, bytes):
        if len(expected_sha256) != 32:
            raise ValueError(f"expected_sha256 must be 32 bytes, got {len(expected_sha256)}")
        return expected_sha256
    if isinstance(expected_sha256, str):
        cleaned = expected_sha256.strip().lower()
        if cleaned.startswith("0x"):
            cleaned = cleaned[2:]
        if not _HEX64_RE.fullmatch(cleaned):
            raise ValueError("expected_sha256 hex string must be exactly 64 contiguous hex characters")
        return bytes.fromhex(cleaned)
    raise TypeError("expected_sha256 must be bytes or str")


def _safe_cert_path(path: str, label: str) -> str:
    if not path or path == "-" or "\x00" in path:
        raise ValueError(f"invalid {label} path: {path!r}")
    resolved = os.path.abspath(path)
    if resolved.startswith("-"):
        raise ValueError(f"invalid {label} path: {resolved!r}")
    return resolved


def _verify_openssl_chain(
    tsr_bytes: bytes,
    digest_hex: str,
    *,
    ca_file: str | None,
    untrusted: str | None,
) -> None:
    if not ca_file:
        raise ValueError("ca_file is required when verify_chain=True")
    safe_ca = _safe_cert_path(ca_file, "ca_file")
    safe_untrusted = _safe_cert_path(untrusted, "untrusted") if untrusted is not None else None
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".tsr", delete=False) as handle:
            handle.write(tsr_bytes)
            tmp_path = os.path.abspath(handle.name)
        cmd = ["openssl", "ts", "-verify", "-in", tmp_path, "-digest", digest_hex, "-CAfile", safe_ca]
        if safe_untrusted:
            cmd.extend(["-untrusted", safe_untrusted])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False, timeout=15)
        except subprocess.TimeoutExpired as exc:
            raise TSAVerificationError("openssl ts -verify timed out after 15s") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise TSAVerificationError(f"openssl ts -verify failed: {detail}")
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def verify_tsr_bytes(
    tsr_bytes: bytes,
    expected_sha256: bytes | str,
    *,
    verify_chain: bool = False,
    ca_file: str | None = None,
    untrusted: str | None = None,
    _tsr_path: str | None = None,
) -> dict:
    """Strictly parse and verify an RFC 3161 `.tsr` DER payload against `expected_sha256`.

    Walks `TimeStampResp` -> `PKIStatusInfo` + `ContentInfo` (`id-signedData`) ->
    `SignedData.encapContentInfo` (`id-ct-TSTInfo`) -> `TSTInfo.messageImprint`.
    Uses constant-time `hmac.compare_digest` for the SHA-256 comparison.
    """
    del _tsr_path  # Always verify the already-validated in-memory tsr_bytes (never re-read disk path)
    if not isinstance(tsr_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("tsr_bytes must be bytes-like")
    expected_bytes = _normalize_digest(expected_sha256)
    mv = memoryview(tsr_bytes)
    if len(mv) == 0:
        raise TSAVerificationError("empty TSR payload")

    # 1. TimeStampResp ::= SEQUENCE { status PKIStatusInfo, timeStampToken TimeStampToken OPTIONAL }
    resp_start, resp_end = _expect_exact_single(mv, 0, len(mv), TAG_SEQUENCE, "TimeStampResp")

    # 1a. PKIStatusInfo
    pki_start, pki_end, pos = _expect_tag(mv, resp_start, resp_end, TAG_SEQUENCE, "PKIStatusInfo")
    st_start, st_end, pki_pos = _expect_tag(mv, pki_start, pki_end, TAG_INTEGER, "PKIStatus")
    status = _decode_integer(bytes(mv[st_start:st_end]), "PKIStatus")
    _validate_remaining_tlvs(mv, pki_pos, pki_end, "PKIStatusInfo")
    if status not in (0, 1):
        status_label = STATUS_NAMES.get(status, "unknown")
        raise TSAVerificationError(f"TSA response status rejected: {status} ({status_label})")

    if pos >= resp_end:
        raise TSAVerificationError("missing timeStampToken in TimeStampResp")

    # 1b. timeStampToken ContentInfo
    ci_start, ci_end, resp_next = _expect_tag(mv, pos, resp_end, TAG_SEQUENCE, "ContentInfo")
    if resp_next != resp_end:
        raise TSAVerificationError(f"trailing bytes ({resp_end - resp_next}) in TimeStampResp")
    ctype_start, ctype_end, ci_pos = _expect_tag(mv, ci_start, ci_end, TAG_OID, "ContentInfo.contentType")
    content_type = _decode_oid(bytes(mv[ctype_start:ctype_end]), "ContentInfo.contentType")
    if content_type != OID_SIGNED_DATA:
        raise TSAVerificationError(f"unexpected ContentInfo OID {content_type} (expected {OID_SIGNED_DATA})")
    ex0_start, ex0_end, ci_next = _expect_tag(mv, ci_pos, ci_end, TAG_CTX0_EXPLICIT, "ContentInfo.content[0]")
    if ci_next != ci_end:
        raise TSAVerificationError(f"trailing bytes ({ci_end - ci_next}) in ContentInfo")

    # 2. SignedData
    sd_start, sd_end = _expect_exact_single(mv, ex0_start, ex0_end, TAG_SEQUENCE, "SignedData")
    ver_start, ver_end, sd_pos = _expect_tag(mv, sd_start, sd_end, TAG_INTEGER, "SignedData.version")
    _decode_integer(bytes(mv[ver_start:ver_end]), "SignedData.version")
    da_s, da_e, sd_pos = _expect_tag(mv, sd_pos, sd_end, TAG_SET, "SignedData.digestAlgorithms")
    if da_s == da_e:
        raise TSAVerificationError("empty SignedData.digestAlgorithms SET")
    da_pos = da_s
    while da_pos < da_e:
        da_alg_s, da_alg_e, da_pos = _expect_tag(mv, da_pos, da_e, TAG_SEQUENCE, "SignedData.digestAlgorithms[]")
        da_oid_s, da_oid_e, da_alg_pos = _expect_tag(
            mv, da_alg_s, da_alg_e, TAG_OID, "digestAlgorithms[].algorithm"
        )
        _decode_oid(bytes(mv[da_oid_s:da_oid_e]), "digestAlgorithms[].algorithm")
        _validate_remaining_tlvs(mv, da_alg_pos, da_alg_e, "digestAlgorithms[].parameters")
    eci_start, eci_end, sd_pos = _expect_tag(mv, sd_pos, sd_end, TAG_SEQUENCE, "SignedData.encapContentInfo")
    _validate_remaining_tlvs(mv, sd_pos, sd_end, "SignedData")

    # 2a. encapContentInfo
    ec_oid_start, ec_oid_end, eci_pos = _expect_tag(mv, eci_start, eci_end, TAG_OID, "encapContentInfo.eContentType")
    ec_type = _decode_oid(bytes(mv[ec_oid_start:ec_oid_end]), "encapContentInfo.eContentType")
    if ec_type != OID_TST_INFO:
        raise TSAVerificationError(f"unexpected eContentType OID {ec_type} (expected {OID_TST_INFO})")
    ec0_start, ec0_end, eci_next = _expect_tag(mv, eci_pos, eci_end, TAG_CTX0_EXPLICIT, "encapContentInfo.eContent[0]")
    if eci_next != eci_end:
        raise TSAVerificationError(f"trailing bytes ({eci_end - eci_next}) in encapContentInfo")
    oct_start, oct_end = _expect_exact_single(mv, ec0_start, ec0_end, TAG_OCTET_STRING, "eContent OCTET STRING")

    # 3. TSTInfo
    tst_start, tst_end = _expect_exact_single(mv, oct_start, oct_end, TAG_SEQUENCE, "TSTInfo")
    tver_s, tver_e, tst_pos = _expect_tag(mv, tst_start, tst_end, TAG_INTEGER, "TSTInfo.version")
    tst_version = _decode_integer(bytes(mv[tver_s:tver_e]), "TSTInfo.version")
    if tst_version != 1:
        raise TSAVerificationError(f"unsupported TSTInfo.version {tst_version} (expected 1)")
    pol_s, pol_e, tst_pos = _expect_tag(mv, tst_pos, tst_end, TAG_OID, "TSTInfo.policy")
    policy_oid = _decode_oid(bytes(mv[pol_s:pol_e]), "TSTInfo.policy")

    # 3a. messageImprint
    mi_s, mi_e, tst_pos = _expect_tag(mv, tst_pos, tst_end, TAG_SEQUENCE, "TSTInfo.messageImprint")
    alg_s, alg_e, mi_pos = _expect_tag(mv, mi_s, mi_e, TAG_SEQUENCE, "messageImprint.hashAlgorithm")
    ha_oid_s, ha_oid_e, alg_pos = _expect_tag(mv, alg_s, alg_e, TAG_OID, "hashAlgorithm.algorithm")
    hash_oid = _decode_oid(bytes(mv[ha_oid_s:ha_oid_e]), "hashAlgorithm.algorithm")
    if hash_oid != OID_SHA256:
        raise TSAVerificationError(f"unexpected hashAlgorithm OID {hash_oid} (expected SHA-256 {OID_SHA256})")
    if alg_pos < alg_e:
        null_s, null_e, alg_pos = _expect_tag(mv, alg_pos, alg_e, TAG_NULL, "hashAlgorithm.parameters")
        if null_s != null_e:
            raise TSAVerificationError("hashAlgorithm.parameters NULL must have zero length")
        if alg_pos != alg_e:
            raise TSAVerificationError(f"trailing bytes ({alg_e - alg_pos}) in hashAlgorithm")

    hm_s, hm_e, mi_next = _expect_tag(mv, mi_pos, mi_e, TAG_OCTET_STRING, "messageImprint.hashedMessage")
    if mi_next != mi_e:
        raise TSAVerificationError(f"trailing bytes ({mi_e - mi_next}) in messageImprint")
    hashed_message = bytes(mv[hm_s:hm_e])
    if len(hashed_message) != 32:
        raise TSAVerificationError(f"hashedMessage must be 32 bytes for SHA-256, got {len(hashed_message)}")

    # 3b. serialNumber + genTime
    ser_s, ser_e, tst_pos = _expect_tag(mv, tst_pos, tst_end, TAG_INTEGER, "TSTInfo.serialNumber")
    serial_int = _decode_integer(bytes(mv[ser_s:ser_e]), "TSTInfo.serialNumber")
    if serial_int < 0:
        raise TSAVerificationError("negative serialNumber in TSTInfo")
    serial_hex = format(serial_int, "x") or "0"
    if len(serial_hex) % 2:
        serial_hex = "0" + serial_hex

    gt_s, gt_e, tst_pos = _expect_tag(mv, tst_pos, tst_end, TAG_GENERALIZED_TIME, "TSTInfo.genTime")
    gen_time_raw, gen_time_utc = _decode_gen_time(bytes(mv[gt_s:gt_e]))
    _validate_remaining_tlvs(mv, tst_pos, tst_end, "TSTInfo")

    # 4. Constant-time digest comparison
    if not hmac.compare_digest(hashed_message, expected_bytes):
        raise TSAVerificationError(
            f"TSTInfo.messageImprint digest mismatch: got {hashed_message.hex()}, expected {expected_bytes.hex()}"
        )

    digest_hex = hashed_message.hex()
    if verify_chain:
        _verify_openssl_chain(tsr_bytes, digest_hex, ca_file=ca_file, untrusted=untrusted)

    return {
        "ok": True,
        "status": status,
        "status_name": STATUS_NAMES[status],
        "policy_oid": policy_oid,
        "hash_oid": hash_oid,
        "digest_hex": digest_hex,
        "serial_hex": serial_hex,
        "gen_time_raw": gen_time_raw,
        "gen_time_utc": gen_time_utc,
        "chain_verified": bool(verify_chain),
    }


def verify_tsr_file(
    tsr_path: str,
    expected_sha256: bytes | str,
    *,
    verify_chain: bool = False,
    ca_file: str | None = None,
    untrusted: str | None = None,
) -> dict:
    """Read a `.tsr` file from disk and verify it via `verify_tsr_bytes`."""
    with open(tsr_path, "rb") as handle:
        data = handle.read()
    return verify_tsr_bytes(
        data,
        expected_sha256,
        verify_chain=verify_chain,
        ca_file=ca_file,
        untrusted=untrusted,
    )


tsa_verify_der = verify_tsr_bytes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zeroulp.tsa_der", description=__doc__.splitlines()[0])
    ap.add_argument("--tsr", required=True, help="path to RFC 3161 .tsr file")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--digest", help="expected 64-char SHA-256 hex digest")
    group.add_argument("--data", help="file whose SHA-256 digest is checked against the .tsr")
    ap.add_argument("--verify-chain", action="store_true", help="also invoke openssl ts -verify")
    ap.add_argument("--ca-file", help="CA bundle PEM for --verify-chain")
    ap.add_argument("--untrusted", help="optional untrusted intermediate chain PEM for --verify-chain")
    args = ap.parse_args(argv)

    if args.data:
        h = hashlib.sha256()
        with open(args.data, "rb") as handle:
            while chunk := handle.read(65536):
                h.update(chunk)
        expected = h.digest()
    else:
        expected = args.digest

    try:
        res = verify_tsr_file(
            args.tsr,
            expected,
            verify_chain=args.verify_chain,
            ca_file=args.ca_file,
            untrusted=args.untrusted,
        )
    except (TSAVerificationError, ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
