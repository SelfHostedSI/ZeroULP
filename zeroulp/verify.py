"""ZeroULP verifier: does your local OpenAI-compatible endpoint return bit-identical text for identical requests?

One file, standard library only. Works against any server that speaks `POST /v1/chat/completions`
(`mlx_lm.server`, `llama-server`, oMLX, TensorFold, ...). It runs these checks per endpoint and prompt:

  repeat       the same request (same seed) N times           -> one single output hash
  seed         different seeds at temperature 0 (greedy)      -> one single output hash
  concurrency  the request alone vs. next to K other requests -> one single output hash (batch invariance)
and, with two or more endpoints,
  cross        the same request on every endpoint             -> one single output hash
              (only meaningful when the endpoints serve the same weights and quantization)

It writes `zeroulp_report.json` and `zeroulp_report.md`. With `--timestamp` it additionally asks a public RFC 3161
time-stamp authority (FreeTSA by default) for a receipt: only the SHA-256 digest of the JSON report is sent in the
request body (ordinary network metadata such as your IP address is visible to the authority, as with any request).

    python -m zeroulp.verify --endpoint local=http://127.0.0.1:8080 --model my-model --runs 5
    python -m zeroulp.verify -e a=http://127.0.0.1:8080 -e b=http://127.0.0.1:8081 --model my-model --timestamp

Reasoning models: with `--hash-reasoning` the `reasoning_content` (or `reasoning`) field that some servers return next to
`content` is hashed too, separately and with a domain-separated digest, so a drift that only shows up in the thinking
text is caught as well. Without the flag the hash covers `content` only, exactly as before.

Exit codes: 0 = every executed check passed, 1 = at least one check failed, 2 = endpoint or usage error.
A PASS means "identical bytes in the tested requests", not "deterministic in general".
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from . import tsa_der

SCHEMA = "zeroulp-verify/1"
DEFAULT_PROMPTS = [
    "Explain in two sentences why floating point addition is not associative.",
    "List the first twelve prime numbers, separated by commas.",
    "Write a haiku about a quiet server room.",
]
DISTRACTORS = [
    "Summarize the plot of a short detective story in three sentences.",
    "Translate 'good morning, how are you?' into French, Spanish and Italian.",
    "Write a Python function that reverses a linked list.",
    "Describe how a binary search tree is balanced.",
]
DEFAULT_TSA = "https://freetsa.org/tsr"


def sha256_hex(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def _require_http_url(url: str) -> str:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {scheme!r} (only http and https are allowed)")
    return url


def complete_parts(url: str, model: str, prompt: str, *, seed: int, max_tokens: int, temperature: float,
                   timeout: float, api_key: str | None = None) -> tuple[str, str]:
    """One chat completion; returns `(content, reasoning_content)` as strings (a missing field is the empty string).

    Raises RuntimeError on transport or format errors."""
    base = url.rstrip("/")
    target = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}], "seed": seed,
        "temperature": temperature, "max_tokens": max_tokens, "stream": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "zeroulp-verify/0.1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        _require_http_url(target)
        with urllib.request.urlopen(urllib.request.Request(target, data=body, headers=headers), timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        message = payload["choices"][0]["message"]
        reasoning = message.get("reasoning_content")
        if reasoning is None:
            reasoning = message.get("reasoning")
        return message["content"] or "", reasoning if isinstance(reasoning, str) else ""
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"request to {target} failed: {type(exc).__name__}: {exc}") from exc


def complete(url: str, model: str, prompt: str, *, seed: int, max_tokens: int, temperature: float,
             timeout: float, api_key: str | None = None) -> str:
    """One chat completion; returns the assistant text (`content`). Raises RuntimeError on transport or format errors."""
    return complete_parts(url, model, prompt, seed=seed, max_tokens=max_tokens, temperature=temperature,
                          timeout=timeout, api_key=api_key)[0]


def output_digest(content: str, reasoning: str = "", *, hash_reasoning: bool = False) -> str:
    """SHA-256 of one answer. Without `hash_reasoning` this is the plain hash of `content` (unchanged behaviour).

    With it, `content` and `reasoning_content` are hashed separately and combined under fixed labels, so moving text
    from one field to the other changes the digest and an empty reasoning field is still a defined value."""
    if not hash_reasoning:
        return sha256_hex(content)
    return sha256_hex(f"zeroulp-verify/reasoning/1\ncontent:{sha256_hex(content)}\nreasoning:{sha256_hex(reasoning)}")


def _verdict(name: str, digests: list[str], extra: dict | None = None) -> dict:
    unique = sorted(set(digests))
    return {"check": name, "ok": len(unique) == 1, "samples": len(digests), "unique_hashes": len(unique),
            "hash": unique[0][:16] if len(unique) == 1 else None, **(extra or {})}


def verify(endpoints: dict[str, str], model: str, prompts: list[str], *, runs: int = 5, seeds: list[int] | None = None,
           concurrency: int = 3, rounds: int = 3, max_tokens: int = 64, temperature: float = 0.0,
           timeout: float = 120.0, api_key: str | None = None, hash_reasoning: bool = False) -> dict:
    """Run all checks and return the report dictionary (nothing is written here)."""
    seeds = seeds or [0, 1, 42]
    def call(url: str, prompt: str, seed: int) -> str:
        """One request; returns the digest of the answer (content only, or content + reasoning with the flag)."""
        content, reasoning = complete_parts(url, model, prompt, seed=seed, max_tokens=max_tokens,
                                            temperature=temperature, timeout=timeout, api_key=api_key)
        return output_digest(content, reasoning, hash_reasoning=hash_reasoning)

    results: list[dict] = []
    first_digest: dict[tuple[str, int], str] = {}
    for name, url in endpoints.items():
        for pi, prompt in enumerate(prompts):
            tag = {"endpoint": name, "prompt_index": pi}
            outs = [call(url, prompt, seeds[0]) for _ in range(runs)]
            first_digest[(name, pi)] = outs[0]
            results.append({**tag, **_verdict("repeat", outs)})
            if temperature == 0.0:
                outs = [call(url, prompt, s) for s in seeds]
                results.append({**tag, **_verdict("seed", outs, {"seeds": seeds})})
            else:
                results.append({**tag, "check": "seed", "ok": None, "skipped": "temperature > 0 (seed changes the sample on purpose)"})
            if concurrency > 0:
                solo, together = first_digest[(name, pi)], []
                for _ in range(rounds):
                    with cf.ThreadPoolExecutor(max_workers=concurrency + 1) as pool:
                        target = pool.submit(call, url, prompt, seeds[0])
                        for k in range(concurrency):
                            pool.submit(call, url, DISTRACTORS[k % len(DISTRACTORS)], seeds[0])
                        together.append(target.result())
                results.append({**tag, **_verdict("concurrency", [solo] + together, {"parallel_requests": concurrency})})
    if len(endpoints) >= 2:
        for pi in range(len(prompts)):
            results.append({"prompt_index": pi, **_verdict("cross", [first_digest[(n, pi)] for n in endpoints],
                                                           {"endpoints": list(endpoints)})})
    executed = [r for r in results if r["ok"] is not None]
    report = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model, "endpoints": endpoints, "temperature": temperature, "max_tokens": max_tokens, "runs": runs,
        "prompts": [{"index": i, "sha256": sha256_hex(p)[:16], "text": p} for i, p in enumerate(prompts)],
        "results": results, "checks_executed": len(executed), "checks_failed": sum(1 for r in executed if not r["ok"]),
        "ok": bool(executed) and all(r["ok"] for r in executed),
        "limits": "Identical bytes in the tested requests only; says nothing about other prompts, loads, devices or software versions.",
    }
    if hash_reasoning:      # additive key: reports without the flag stay byte-for-byte what they were
        report["hash_reasoning"] = True
    return report


def to_markdown(rep: dict) -> str:
    lines = [f"# ZeroULP verification report", "", f"* created (UTC): {rep['created_utc']}", f"* model: `{rep['model']}`",
             f"* endpoints: {', '.join(f'`{n}`' for n in rep['endpoints'])}",
             f"* temperature: {rep['temperature']}, max_tokens: {rep['max_tokens']}, repeats: {rep['runs']}",
             *(["* hash scope: `content` + `reasoning_content` (separate digests)"] if rep.get("hash_reasoning") else []),
             f"* verdict: **{'PASS' if rep['ok'] else 'FAIL'}** ({rep['checks_executed'] - rep['checks_failed']}/{rep['checks_executed']} checks)", "",
             "| check | endpoint | prompt | samples | unique hashes | result |", "| --- | --- | ---: | ---: | ---: | --- |"]
    for r in rep["results"]:
        res = "skipped" if r["ok"] is None else ("PASS" if r["ok"] else "**FAIL**")
        lines.append(f"| {r['check']} | {r.get('endpoint', 'all')} | {r['prompt_index']} | {r.get('samples', '-')} | {r.get('unique_hashes', '-')} | {res} |")
    return "\n".join(lines) + "\n\n" + rep["limits"] + "\n"


def build_timestamp_query(digest: bytes, nonce: bytes | None = None) -> bytes:
    """RFC 3161 `TimeStampReq` (DER) for a SHA-256 digest; `certReq` is true so the answer is self-contained."""
    if len(digest) != 32:
        raise ValueError("a SHA-256 digest has 32 bytes")
    nonce = nonce or bytes([(secrets.token_bytes(1)[0] & 0x3F) | 0x40]) + secrets.token_bytes(7)
    algorithm = bytes.fromhex("300d06096086480165030402010500")          # AlgorithmIdentifier sha256, NULL params
    imprint = b"\x30" + bytes([len(algorithm) + 34]) + algorithm + b"\x04\x20" + digest
    body = b"\x02\x01\x01" + imprint + b"\x02\x08" + nonce + b"\x01\x01\xff"
    return b"\x30" + bytes([len(body)]) + body


def request_receipt(report_bytes: bytes, tsa_url: str, out_prefix: str, timeout: float = 30.0, *, strict: bool = False) -> dict:
    """Ask the TSA for a receipt. Only the hash digest is sent in the request body; the answer is stored next to the report."""
    _require_http_url(tsa_url)
    digest_bytes = hashlib.sha256(report_bytes).digest()
    query = build_timestamp_query(digest_bytes)
    request = urllib.request.Request(tsa_url, data=query, headers={"Content-Type": "application/timestamp-query",
                                                                   "User-Agent": "zeroulp-verify/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        answer = resp.read()
    info: dict = {
        "tsa": tsa_url,
        "sha256": digest_bytes.hex(),
        "tsr_bytes": len(answer),
        "verify_with": (
            f"openssl ts -verify -in {os.path.basename(out_prefix)}.tsr "
            f"-digest {digest_bytes.hex()} -CAfile cacert.pem -untrusted tsa.crt"
        ),
    }
    try:
        verified = tsa_der.verify_tsr_bytes(answer, digest_bytes)
    except tsa_der.TSAVerificationError as exc:
        if strict:
            raise
        info["tsr_verified"] = False
        info["tsr_error"] = str(exc)
    else:
        info["tsr_verified"] = True
        info["status"] = verified["status"]
        info["serial_hex"] = verified["serial_hex"]
        info["gen_time_utc"] = verified["gen_time_utc"]
        info["hash_oid"] = verified["hash_oid"]
        info["digest_hex"] = verified["digest_hex"]
    with open(out_prefix + ".tsq", "wb") as handle:
        handle.write(query)
    with open(out_prefix + ".tsr", "wb") as handle:
        handle.write(answer)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zeroulp.verify", description=__doc__.split("\n")[0])
    ap.add_argument("-e", "--endpoint", action="append", required=True, metavar="NAME=URL", help="repeat for cross-endpoint checks")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", action="append", help="repeatable; defaults to three built-in prompts")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,42", help="comma separated seeds for the seed check (temperature 0)")
    ap.add_argument("--concurrency", type=int, default=3, help="parallel distractor requests per round (0 disables the check)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--hash-reasoning", action="store_true",
                    help="also hash `reasoning_content` (reasoning models), separately from `content`; default: content only")
    ap.add_argument("--api-key-env", help="name of an environment variable that holds a bearer token")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--timestamp", nargs="?", const=DEFAULT_TSA, metavar="TSA_URL", help="request an RFC 3161 receipt (hash only)")
    args = ap.parse_args(argv)
    try:
        endpoints = dict(item.split("=", 1) for item in args.endpoint)
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    except ValueError:
        print("error: use --endpoint NAME=URL and numeric --seeds", file=sys.stderr)
        return 2
    try:
        rep = verify(endpoints, args.model, args.prompt or DEFAULT_PROMPTS, runs=args.runs, seeds=seeds,
                     concurrency=args.concurrency, rounds=args.rounds, max_tokens=args.max_tokens,
                     temperature=args.temperature, timeout=args.timeout, hash_reasoning=args.hash_reasoning,
                     api_key=os.environ.get(args.api_key_env) if args.api_key_env else None)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "zeroulp_report.json")
    payload = (json.dumps(rep, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(json_path, "wb") as handle:
        handle.write(payload)
    with open(os.path.join(args.out, "zeroulp_report.md"), "w", encoding="utf-8") as handle:
        handle.write(to_markdown(rep))
    if args.timestamp:
        try:
            print(json.dumps(request_receipt(payload, args.timestamp, json_path, strict=True), indent=2))
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, tsa_der.TSAVerificationError) as exc:
            print(f"warning: time-stamp receipt failed ({exc}); the report itself is complete", file=sys.stderr)
    print(f"{'PASS' if rep['ok'] else 'FAIL'}: {rep['checks_executed'] - rep['checks_failed']}/{rep['checks_executed']} checks "
          f"(report: {json_path})")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
