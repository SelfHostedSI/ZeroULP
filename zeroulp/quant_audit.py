"""BOS-seesaw and tokenizer/indent pre-ship audit for local OpenAI-compatible LLM endpoints.

Pure Python 3.10+ standard library only (zero MLX, PyTorch, or third-party
dependencies). Probes `/v1/completions` across 16 deterministic micro-probes
(+BOS vs. no-BOS), checks greedy 3-gram repetition loops and SentencePiece
1-3 space Python indentation artifacts, and optionally lints `--tokenizer-dir`
JSON/Jinja configs.

Exit codes:
  0  PASS
  1  ERROR (usage, HTTP transport, or malformed server response)
  2  WARN (mild skew, indent artifact, tokenizer mismatch, or unverified BOS)
  3  FAIL_BOS_SEESAW (BOS calibration double dissociation detected)
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from . import tsa_der, verify as _verify_mod

SCHEMA = "zeroulp-quant-audit/1"

EXIT_PASS = 0
EXIT_ERROR = 1
EXIT_WARN = 2
EXIT_FAIL_BOS_SEESAW = 3

BOS_ANCHORED_MODEL_TYPES = frozenset({"llama", "mistral", "gemma", "gemma2", "gemma3", "codellama"})

PROBE_SUITE: list[dict] = [
    # 4 short prose continuation probes
    {
        "id": "prose_0",
        "kind": "prose_continuation",
        "prompt": (
            "In computer architecture, floating-point arithmetic is not associative because "
            "rounding errors accumulate differently depending on "
        ),
    },
    {
        "id": "prose_1",
        "kind": "prose_continuation",
        "prompt": (
            "A deterministic inference server must ensure that identical input prompts produce "
            "the exact same sequence of tokens regardless of "
        ),
    },
    {
        "id": "prose_2",
        "kind": "prose_continuation",
        "prompt": (
            "During matrix multiplication on modern hardware accelerators, the summation order "
            "along the reduction dimension determines "
        ),
    },
    {
        "id": "prose_3",
        "kind": "prose_continuation",
        "prompt": (
            "When evaluating a quantized language model, checking perplexity on packed text "
            "alone can miss severe failures in "
        ),
    },
    # 4 short Python stubs (continuation NLL + greedy loop + indent artifact check)
    {"id": "py_0", "kind": "python_stub", "prompt": "def add_pairs(items):\n"},
    {"id": "py_1", "kind": "python_stub", "prompt": "def clamp(value, low, high):\n"},
    {"id": "py_2", "kind": "python_stub", "prompt": "def count_even(numbers):\n"},
    {"id": "py_3", "kind": "python_stub", "prompt": "def reverse_words(sentence):\n"},
    # 4 unambiguous factual 4-choice MCQ probes
    {
        "id": "mcq_0",
        "kind": "mcq_factual",
        "prompt": "Question: What is the chemical symbol for water? (A) CO2 (B) H2O (C) NaCl (D) O2\nAnswer:",
        "target": "B",
    },
    {
        "id": "mcq_1",
        "kind": "mcq_factual",
        "prompt": "Question: Which planet is closest to the Sun? (A) Venus (B) Earth (C) Mercury (D) Mars\nAnswer:",
        "target": "C",
    },
    {
        "id": "mcq_2",
        "kind": "mcq_factual",
        "prompt": "Question: How many bits are in one byte? (A) 4 (B) 16 (C) 32 (D) 8\nAnswer:",
        "target": "D",
    },
    {
        "id": "mcq_3",
        "kind": "mcq_factual",
        "prompt": "Question: What is 7 multiplied by 6? (A) 42 (B) 36 (C) 48 (D) 49\nAnswer:",
        "target": "A",
    },
    # 4 2-step arithmetic greedy probes
    {
        "id": "arith_0",
        "kind": "arithmetic_greedy",
        "prompt": (
            "Solve step by step: A store has 15 apples. It sells 6 apples and then receives "
            "9 more apples. How many apples does it have now?\nSolution:"
        ),
    },
    {
        "id": "arith_1",
        "kind": "arithmetic_greedy",
        "prompt": (
            "Solve step by step: A box holds 4 rows of 6 pens. If 5 pens are removed, "
            "how many pens remain?\nSolution:"
        ),
    },
    {
        "id": "arith_2",
        "kind": "arithmetic_greedy",
        "prompt": (
            "Solve step by step: A train travels at 60 km per hour for 2 hours, then 30 km "
            "in the third hour. What is the total distance in km?\nSolution:"
        ),
    },
    {
        "id": "arith_3",
        "kind": "arithmetic_greedy",
        "prompt": (
            "Solve step by step: You buy 3 notebooks at 4 dollars each and pay with a "
            "20 dollar bill. How much change do you receive?\nSolution:"
        ),
    },
]

PROBE_SUITE_SHA256 = hashlib.sha256(
    json.dumps(PROBE_SUITE, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

REMEDIATION_HINT = (
    "Re-quantize with activation-weighted affine imatrix_lsq and lambda ~= 1.0, "
    "or audit early down-projection layers (e.g. L01.mlp.down_proj) and runtime BOS alignment."
)

_TOKEN_RE = re.compile(r"[^\W\d_]\w*|\d+|[^\s\w]")


def _require_http_url(url: str) -> str:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise RuntimeError(f"unsupported URL scheme {scheme!r} (only http and https are allowed)")
    return url


def _first_choice(resp: dict, context: str) -> dict:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"server returned invalid or empty choices in {context}")
    return choices[0]


def _post_json(url: str, body: dict, *, timeout: float, api_key: str | None = None) -> dict:
    _require_http_url(url)
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "zeroulp-quant-audit/0.1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        raise RuntimeError(f"request to {url} failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"request to {url} returned non-object JSON ({type(parsed).__name__})")
    return parsed


def _endpoints(base_url: str) -> tuple[str, str]:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/completions", base[:-3] + "/tokenize"
    return base + "/v1/completions", base + "/tokenize"


def _extract_bos_token_str(raw: object) -> str | None:
    if isinstance(raw, str) and raw:
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _chat_template_texts(tok_cfg: dict, jinja_path: str) -> list[str]:
    texts: list[str] = []
    if os.path.isfile(jinja_path):
        with open(jinja_path, encoding="utf-8") as handle:
            texts.append(handle.read())
    tpl = tok_cfg.get("chat_template")
    if isinstance(tpl, str):
        texts.append(tpl)
    elif isinstance(tpl, list):
        for entry in tpl:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                texts.append(entry["template"])
    return texts


def lint_tokenizer_dir(tokenizer_dir: str | None) -> dict:
    """Inspect `config.json`, `tokenizer_config.json`, and `chat_template.jinja` without ML libraries."""
    result: dict = {
        "checked": False,
        "tokenizer_dir": tokenizer_dir,
        "model_type": None,
        "bos_token_id": None,
        "bos_token": None,
        "add_bos_token": None,
        "warnings": [],
    }
    if not tokenizer_dir:
        return result
    if not os.path.isdir(tokenizer_dir):
        raise RuntimeError(f"tokenizer-dir does not exist or is not a directory: {tokenizer_dir}")

    cfg: dict = {}
    tok_cfg: dict = {}
    cfg_path = os.path.join(tokenizer_dir, "config.json")
    tok_cfg_path = os.path.join(tokenizer_dir, "tokenizer_config.json")
    jinja_path = os.path.join(tokenizer_dir, "chat_template.jinja")

    def _load_json_dict(path: str, label: str) -> dict:
        try:
            with open(path, encoding="utf-8") as handle:
                obj = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"failed to read {label} ({path}): {exc}") from exc
        if not isinstance(obj, dict):
            raise RuntimeError(f"{label} must be a JSON object ({path})")
        return obj

    if os.path.isfile(cfg_path):
        cfg = _load_json_dict(cfg_path, "config.json")
    if os.path.isfile(tok_cfg_path):
        tok_cfg = _load_json_dict(tok_cfg_path, "tokenizer_config.json")

    model_type = cfg.get("model_type")
    bos_token_id = cfg.get("bos_token_id")
    if bos_token_id is None:
        bos_token_id = tok_cfg.get("bos_token_id")
    bos_token = _extract_bos_token_str(tok_cfg.get("bos_token"))
    add_bos_token = tok_cfg.get("add_bos_token")

    warnings: list[dict] = []
    if bos_token_id is not None and add_bos_token is False:
        warnings.append(
            {
                "code": "bos_runtime_mismatch",
                "detail": (
                    f"bos_token_id={bos_token_id!r} is defined while tokenizer_config.add_bos_token is false; "
                    "runtime prompts omit BOS unless explicitly prepended"
                ),
            }
        )

    templates = _chat_template_texts(tok_cfg, jinja_path)
    if templates and (bos_token is not None or bos_token_id is not None):
        is_bos_family = isinstance(model_type, str) and model_type.lower() in BOS_ANCHORED_MODEL_TYPES
        if is_bos_family or add_bos_token is True:
            combined = "\n".join(templates)
            has_bos_ref = ("bos_token" in combined) or (bos_token is not None and bos_token in combined)
            if not has_bos_ref:
                warnings.append(
                    {
                        "code": "chat_template_missing_bos",
                        "detail": (
                            f"chat template for model_type={model_type!r} does not reference bos_token "
                            f"({bos_token!r})"
                        ),
                    }
                )

    result.update(
        {
            "checked": True,
            "model_type": model_type,
            "bos_token_id": bos_token_id,
            "bos_token": bos_token,
            "add_bos_token": add_bos_token,
            "warnings": warnings,
        }
    )
    return result


def trigram_unique_ratio(text: str) -> tuple[float, bool]:
    """Return `(unique_trigram_ratio, is_loop)` using the `< 0.35` repetition threshold."""
    tokens = _TOKEN_RE.findall(text)
    if len(tokens) >= 8:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        ratio = len(set(trigrams)) / len(trigrams)
        return ratio, (len(trigrams) >= 6 and ratio < 0.35)
    if len(text) >= 24:
        trigrams_c = [text[i : i + 3] for i in range(len(text) - 2)]
        ratio = len(set(trigrams_c)) / len(trigrams_c)
        return ratio, (len(trigrams_c) >= 6 and ratio < 0.35)
    if len(tokens) >= 6:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        ratio = len(set(trigrams)) / len(trigrams)
        return ratio, (len(trigrams) >= 6 and ratio < 0.35)
    return 1.0, False


def detect_indent_artifact(completion: str) -> int | None:
    """Detect SentencePiece 1-3 leading-space bias on the first code line of a Python stub."""
    for line in completion.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        if line.lstrip(" ").startswith("\t"):
            return None
        leading = len(line) - len(line.lstrip(" "))
        if 1 <= leading <= 3:
            return leading
        return None
    return None


def _try_tokenize(tokenize_url: str, model: str, text: str, *, add_special: bool, timeout: float, api_key: str | None) -> list[int] | None:
    candidates = [
        {"content": text, "add_special": add_special},
        {"model": model, "prompt": text, "add_special_tokens": add_special},
    ]
    for payload in candidates:
        try:
            resp = _post_json(tokenize_url, payload, timeout=timeout, api_key=api_key)
        except RuntimeError:
            continue
        toks = resp.get("tokens")
        if isinstance(toks, list) and all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
            return toks
    return None


def _negotiate_bos_control(
    completions_url: str,
    tokenize_url: str,
    model: str,
    tok_lint: dict,
    *,
    timeout: float,
    api_key: str | None,
) -> dict:
    sample_text = PROBE_SUITE[0]["prompt"]
    bos_id = tok_lint.get("bos_token_id")
    bos_str = tok_lint.get("bos_token")

    # 1. Prefer raw token-ID control via server `/tokenize`
    plain_ids = _try_tokenize(tokenize_url, model, sample_text, add_special=False, timeout=timeout, api_key=api_key)
    if plain_ids is not None:
        if bos_id is None:
            special_ids = _try_tokenize(tokenize_url, model, sample_text, add_special=True, timeout=timeout, api_key=api_key)
            if special_ids is not None and len(special_ids) == len(plain_ids) + 1 and special_ids[1:] == plain_ids:
                bos_id = special_ids[0]
        if isinstance(bos_id, int) and not isinstance(bos_id, bool):
            no_ids = plain_ids[1:] if (plain_ids and plain_ids[0] == bos_id) else plain_ids
            plus_ids = [bos_id] + no_ids
            try:
                r_no = _post_json(
                    completions_url,
                    {"model": model, "prompt": no_ids, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
                    timeout=timeout,
                    api_key=api_key,
                )
                r_plus = _post_json(
                    completions_url,
                    {"model": model, "prompt": plus_ids, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
                    timeout=timeout,
                    api_key=api_key,
                )
                lp_no_obj = _first_choice(r_no, "bos_negotiation").get("logprobs")
                lp_plus_obj = _first_choice(r_plus, "bos_negotiation").get("logprobs")
                l_no = lp_no_obj.get("token_logprobs") if isinstance(lp_no_obj, dict) else None
                l_plus = lp_plus_obj.get("token_logprobs") if isinstance(lp_plus_obj, dict) else None
                t_no = lp_no_obj.get("tokens") if isinstance(lp_no_obj, dict) else None
                t_plus = lp_plus_obj.get("tokens") if isinstance(lp_plus_obj, dict) else None
                lengths_ok = (
                    isinstance(l_no, list)
                    and isinstance(l_plus, list)
                    and len(no_ids) >= 2
                    and len(l_no) in (len(no_ids), len(no_ids) + 1)
                    and len(l_plus) == len(l_no) + 1
                )
                tokens_ok = True
                if isinstance(t_no, list) and isinstance(t_plus, list):
                    tokens_ok = (
                        len(t_no) == len(l_no)
                        and len(t_plus) == len(l_plus)
                        and t_plus[1 : 1 + len(no_ids)] == t_no[: len(no_ids)]
                        and (not isinstance(bos_str, str) or not bos_str or (t_plus[0] == bos_str and t_no[0] != bos_str))
                    )
                if lengths_ok and tokens_ok:
                    return {
                        "mode": "verified_token_id_bos",
                        "verified": True,
                        "bos_token_id": bos_id,
                        "bos_token": bos_str,
                        "use_token_ids": True,
                    }
            except RuntimeError:
                pass

    # 2. Check explicit text BOS toggling if `bos_token` string is known and echo tokens confirm 1 vs 0 BOS
    if isinstance(bos_str, str) and bos_str:
        r_no = _post_json(
            completions_url,
            {"model": model, "prompt": sample_text, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
            timeout=timeout,
            api_key=api_key,
        )
        r_plus = _post_json(
            completions_url,
            {
                "model": model,
                "prompt": bos_str + sample_text,
                "echo": True,
                "logprobs": 1,
                "max_tokens": 1,
                "temperature": 0.0,
            },
            timeout=timeout,
            api_key=api_key,
        )
        lp_no_obj = _first_choice(r_no, "text_bos_negotiation").get("logprobs")
        lp_plus_obj = _first_choice(r_plus, "text_bos_negotiation").get("logprobs")
        t_no = lp_no_obj.get("tokens") if isinstance(lp_no_obj, dict) else None
        t_plus = lp_plus_obj.get("tokens") if isinstance(lp_plus_obj, dict) else None
        if isinstance(t_no, list) and isinstance(t_plus, list) and len(t_no) >= 3 and len(t_plus) == len(t_no) + 1:
            prompt_t_no = t_no[:-1]
            prompt_t_plus = t_plus[:-1]
            no_has_bos = prompt_t_no[0] == bos_str
            plus_has_bos = prompt_t_plus[0] == bos_str
            plus_double_bos = len(prompt_t_plus) > 1 and prompt_t_plus[0] == bos_str and prompt_t_plus[1] == bos_str
            if (not no_has_bos) and plus_has_bos and (not plus_double_bos) and prompt_t_plus[1:] == prompt_t_no:
                return {
                    "mode": "verified_text_bos",
                    "verified": True,
                    "bos_token_id": bos_id,
                    "bos_token": bos_str,
                    "use_token_ids": False,
                }

    return {
        "mode": "text_probe_unverified_bos",
        "verified": False,
        "bos_token_id": bos_id,
        "bos_token": bos_str,
        "use_token_ids": False,
    }


def _build_arm_prompts(
    text: str,
    bos_ctrl: dict,
    tokenize_url: str,
    model: str,
    *,
    timeout: float,
    api_key: str | None,
) -> tuple[str | list[int], str | list[int], int | None, int | None]:
    if bos_ctrl["use_token_ids"]:
        ids = _try_tokenize(tokenize_url, model, text, add_special=False, timeout=timeout, api_key=api_key)
        bos_id = bos_ctrl["bos_token_id"]
        if ids is None or not isinstance(bos_id, int) or isinstance(bos_id, bool):
            raise RuntimeError("server /tokenize failed mid-audit during verified token-ID BOS control")
        no_ids = ids[1:] if (ids and ids[0] == bos_id) else ids
        plus_ids = [bos_id] + no_ids
        return plus_ids, no_ids, len(plus_ids), len(no_ids)
    bos_str = bos_ctrl.get("bos_token") or ""
    plus_text = (bos_str + text) if bos_str and not text.startswith(bos_str) else text
    return plus_text, text, None, None


def _prompt_logprobs(resp: dict, expected_prompt_len: int | None) -> list[float | None]:
    choice = _first_choice(resp, "continuation")
    lp_obj = choice.get("logprobs")
    lps = lp_obj.get("token_logprobs") if isinstance(lp_obj, dict) else None
    if not isinstance(lps, list) or len(lps) < 2:
        raise RuntimeError("server did not return echo token_logprobs on /v1/completions")
    if expected_prompt_len is not None and len(lps) >= expected_prompt_len:
        return lps[:expected_prompt_len]
    # max_tokens=1 appends one generated token at the end
    return lps[:-1]


def _score_mcq(resp: dict, target: str) -> tuple[str, float, bool]:
    choice = _first_choice(resp, "mcq")
    lp_obj = choice.get("logprobs")
    top_list = lp_obj.get("top_logprobs") if isinstance(lp_obj, dict) else None
    if isinstance(top_list, list) and top_list and isinstance(top_list[0], dict):
        matches_by_opt: dict[str, list[float]] = {}
        for opt in ("A", "B", "C", "D"):
            matches_by_opt[opt] = [
                float(v)
                for k, v in top_list[0].items()
                if isinstance(k, str)
                and k.strip().upper() == opt
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
            ]
        if any(matches_by_opt.values()):
            present_min = min(v for vals in matches_by_opt.values() for v in vals)
            floor = present_min - 30.0
            scores = {opt: (max(vals) if vals else floor) for opt, vals in matches_by_opt.items()}
            max_lp = max(scores.values())
            exps = {k: math.exp(max(-40.0, min(0.0, v - max_lp))) for k, v in scores.items()}
            denom = sum(exps.values())
            top1 = max(scores, key=lambda k: scores[k])
            target_mass = exps[target] / denom if denom > 0 else 0.0
            return top1, target_mass, True
    raw_text = choice.get("text")
    gen = raw_text.strip().upper()[:1] if isinstance(raw_text, str) else ""
    if gen in ("A", "B", "C", "D"):
        return gen, (1.0 if gen == target else 0.0), True
    return "?", 0.0, False


def run_quant_audit(
    base_url: str,
    model: str,
    *,
    tokenizer_dir: str | None = None,
    timeout: float = 30.0,
    bundle_merkle_root: str | None = None,
    api_key: str | None = None,
) -> dict:
    """Execute the 16-probe ±BOS audit and optional tokenizer lint; return the receipt dict."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError(f"timeout must be a positive finite number, got {timeout!r}")
    completions_url, tokenize_url = _endpoints(base_url)
    _require_http_url(completions_url)
    tok_lint = lint_tokenizer_dir(tokenizer_dir)
    bos_ctrl = _negotiate_bos_control(
        completions_url, tokenize_url, model, tok_lint, timeout=timeout, api_key=api_key
    )

    arm_cache: dict[str, tuple[str | list[int], str | list[int], int | None, int | None]] = {}
    for probe in PROBE_SUITE:
        arm_cache[probe["id"]] = _build_arm_prompts(
            probe["prompt"], bos_ctrl, tokenize_url, model, timeout=timeout, api_key=api_key
        )

    # 1. Continuation NLL polarity (4 prose + 4 python stubs = 8 probes)
    cont_results: list[dict] = []
    all_nll_plus: list[float] = []
    all_nll_no: list[float] = []
    pos0_deltas: list[float] = []
    for probe in PROBE_SUITE:
        if probe["kind"] not in ("prose_continuation", "python_stub"):
            continue
        p_plus, p_no, len_plus, len_no = arm_cache[probe["id"]]
        r_plus = _post_json(
            completions_url,
            {"model": model, "prompt": p_plus, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
            timeout=timeout,
            api_key=api_key,
        )
        r_no = _post_json(
            completions_url,
            {"model": model, "prompt": p_no, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
            timeout=timeout,
            api_key=api_key,
        )
        lp_plus = _prompt_logprobs(r_plus, len_plus)
        lp_no = _prompt_logprobs(r_no, len_no)
        if len(lp_plus) == len(lp_no) + 1:
            aligned_plus = lp_plus[2:]
            aligned_no = lp_no[1:]
        elif len(lp_plus) == len(lp_no):
            aligned_plus = lp_plus[1:]
            aligned_no = lp_no[1:]
        elif bos_ctrl["verified"]:
            raise RuntimeError(
                f"unexpected prompt logprob length mismatch for {probe['id']}: "
                f"plus={len(lp_plus)} no={len(lp_no)}"
            )
        else:
            common = min(len(lp_plus), len(lp_no)) - 1
            aligned_plus = lp_plus[-common:] if common > 0 else []
            aligned_no = lp_no[-common:] if common > 0 else []

        pairs = [
            (float(a), float(b))
            for a, b in zip(aligned_plus, aligned_no)
            if isinstance(a, (int, float))
            and not isinstance(a, bool)
            and isinstance(b, (int, float))
            and not isinstance(b, bool)
            and math.isfinite(a)
            and math.isfinite(b)
        ]
        if not pairs:
            raise RuntimeError(f"no valid aligned token_logprobs for probe {probe['id']}")
        nlls_p = [-a for a, _ in pairs]
        nlls_n = [-b for _, b in pairs]
        mean_p = sum(nlls_p) / len(nlls_p)
        mean_n = sum(nlls_n) / len(nlls_n)
        pos0_d = nlls_p[0] - nlls_n[0]
        all_nll_plus.extend(nlls_p)
        all_nll_no.extend(nlls_n)
        pos0_deltas.append(pos0_d)
        cont_results.append(
            {
                "id": probe["id"],
                "kind": probe["kind"],
                "aligned_tokens": len(pairs),
                "nll_plus_bos": round(mean_p, 6),
                "nll_no_bos": round(mean_n, 6),
                "nll_ratio": round(math.exp(max(-20.0, min(20.0, mean_p - mean_n))), 6),
                "pos0_nll_delta": round(pos0_d, 6),
            }
        )

    mean_nll_plus = sum(all_nll_plus) / len(all_nll_plus)
    mean_nll_no = sum(all_nll_no) / len(all_nll_no)
    mean_nll_ratio = math.exp(max(-20.0, min(20.0, mean_nll_plus - mean_nll_no)))
    pos0_nll_delta = sum(pos0_deltas) / len(pos0_deltas)

    # 2. Micro-QA 4-choice logit flip (4 probes)
    mcq_results: list[dict] = []
    qa_flip_count = 0
    qa_correct_plus = 0
    qa_correct_no = 0
    qa_unscored_count = 0
    qa_masses_plus: list[float] = []
    qa_masses_no: list[float] = []
    for probe in PROBE_SUITE:
        if probe["kind"] != "mcq_factual":
            continue
        p_plus, p_no, _, _ = arm_cache[probe["id"]]
        r_plus = _post_json(
            completions_url,
            {"model": model, "prompt": p_plus, "max_tokens": 1, "temperature": 0.0, "logprobs": 10},
            timeout=timeout,
            api_key=api_key,
        )
        r_no = _post_json(
            completions_url,
            {"model": model, "prompt": p_no, "max_tokens": 1, "temperature": 0.0, "logprobs": 10},
            timeout=timeout,
            api_key=api_key,
        )
        top_p, mass_p, valid_p = _score_mcq(r_plus, probe["target"])
        top_n, mass_n, valid_n = _score_mcq(r_no, probe["target"])
        if not (valid_p and valid_n):
            qa_unscored_count += 1
        flipped = valid_p and valid_n and (top_p != top_n)
        qa_flip_count += int(flipped)
        qa_correct_plus += int(valid_p and top_p == probe["target"])
        qa_correct_no += int(valid_n and top_n == probe["target"])
        qa_masses_plus.append(mass_p)
        qa_masses_no.append(mass_n)
        mcq_results.append(
            {
                "id": probe["id"],
                "target": probe["target"],
                "top1_plus_bos": top_p,
                "top1_no_bos": top_n,
                "valid": valid_p and valid_n,
                "flipped": flipped,
                "target_mass_plus_bos": round(mass_p, 6),
                "target_mass_no_bos": round(mass_n, 6),
            }
        )

    # 3. Greedy loop detector + Python stub indent check (4 python_stub + 4 arithmetic_greedy = 8 probes)
    greedy_results: list[dict] = []
    loops_plus = 0
    loops_no = 0
    greedy_count = 0
    indent_artifact_count = 0
    for probe in PROBE_SUITE:
        if probe["kind"] not in ("python_stub", "arithmetic_greedy"):
            continue
        greedy_count += 1
        p_plus, p_no, _, _ = arm_cache[probe["id"]]
        r_plus = _post_json(
            completions_url,
            {"model": model, "prompt": p_plus, "max_tokens": 96, "temperature": 0.0},
            timeout=timeout,
            api_key=api_key,
        )
        r_no = _post_json(
            completions_url,
            {"model": model, "prompt": p_no, "max_tokens": 96, "temperature": 0.0},
            timeout=timeout,
            api_key=api_key,
        )
        txt_p = _first_choice(r_plus, "greedy").get("text")
        txt_n = _first_choice(r_no, "greedy").get("text")
        txt_p = txt_p if isinstance(txt_p, str) else ""
        txt_n = txt_n if isinstance(txt_n, str) else ""
        ratio_p, is_loop_p = trigram_unique_ratio(txt_p)
        ratio_n, is_loop_n = trigram_unique_ratio(txt_n)
        loops_plus += int(is_loop_p)
        loops_no += int(is_loop_n)
        indent_p = detect_indent_artifact(txt_p) if probe["kind"] == "python_stub" else None
        indent_n = detect_indent_artifact(txt_n) if probe["kind"] == "python_stub" else None
        if indent_p is not None or indent_n is not None:
            indent_artifact_count += 1
        greedy_results.append(
            {
                "id": probe["id"],
                "kind": probe["kind"],
                "unique_trigram_ratio_plus_bos": round(ratio_p, 6),
                "unique_trigram_ratio_no_bos": round(ratio_n, 6),
                "loop_plus_bos": is_loop_p,
                "loop_no_bos": is_loop_n,
                "indent_artifact_spaces_plus_bos": indent_p,
                "indent_artifact_spaces_no_bos": indent_n,
            }
        )

    loop_rate_plus = loops_plus / greedy_count
    loop_rate_no = loops_no / greedy_count
    loop_rate_diff = loop_rate_plus - loop_rate_no
    qa_acc_plus = qa_correct_plus / len(mcq_results)
    qa_acc_no = qa_correct_no / len(mcq_results)

    # 4. Verdict classification
    warnings: list[dict] = list(tok_lint["warnings"])
    if not bos_ctrl["verified"]:
        warnings.append(
            {
                "code": "text_probe_unverified_bos",
                "detail": "Server/tokenizer did not expose verifiable +BOS vs no-BOS token control",
            }
        )
    if indent_artifact_count > 0:
        warnings.append(
            {
                "code": "syntax_indent_artifact",
                "detail": f"{indent_artifact_count} Python stub(s) emitted 1-3 leading spaces on first continuation line",
            }
        )
    if 1.35 < mean_nll_ratio <= 1.50 or 0.67 <= mean_nll_ratio < 0.75:
        warnings.append({"code": "mild_bos_nll_skew", "detail": f"mean_nll_ratio={mean_nll_ratio:.4f}"})
    if 0.15 <= abs(loop_rate_diff) < 0.25:
        warnings.append({"code": "mild_loop_rate_skew", "detail": f"loop_rate_diff={loop_rate_diff:+.4f}"})
    if qa_unscored_count > 0:
        warnings.append(
            {
                "code": "mcq_probe_unscored",
                "detail": f"{qa_unscored_count} MCQ probe(s) lacked A/B/C/D choices in top_logprobs and text",
            }
        )
    if qa_flip_count == 1:
        warnings.append({"code": "mild_qa_flip", "detail": "1/4 MCQ top-1 answer flipped between +BOS and no-BOS"})

    fail_seesaw = (
        mean_nll_ratio > 1.50
        or mean_nll_ratio < 0.67
        or abs(loop_rate_diff) >= 0.25
        or qa_flip_count >= 2
    )
    polarity_fault: str | None = None
    remediation_hint: str | None = None
    if fail_seesaw:
        verdict = "FAIL_BOS_SEESAW"
        exit_code = EXIT_FAIL_BOS_SEESAW
        bos_score = (
            int(mean_nll_ratio > 1.35)
            + int(pos0_nll_delta > 0.2)
            + int(loop_rate_plus > loop_rate_no)
            + int(qa_acc_plus < qa_acc_no)
        )
        nobos_score = (
            int(mean_nll_ratio < 0.75)
            + int(pos0_nll_delta < -0.2)
            + int(loop_rate_no > loop_rate_plus)
            + int(qa_acc_no < qa_acc_plus)
        )
        if mean_nll_ratio > 1.50 or bos_score > nobos_score:
            polarity_fault = "collapsed_with_bos"
        else:
            polarity_fault = "collapsed_without_bos"
        remediation_hint = REMEDIATION_HINT
    elif warnings:
        verdict = "WARN"
        exit_code = EXIT_WARN
    else:
        verdict = "PASS"
        exit_code = EXIT_PASS

    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": base_url,
        "model": model,
        "probe_count": len(PROBE_SUITE),
        "probe_suite_sha256": PROBE_SUITE_SHA256,
        "bundle_merkle_root_sha256": bundle_merkle_root,
        "bos_control": {
            "mode": bos_ctrl["mode"],
            "verified": bos_ctrl["verified"],
            "bos_token_id": bos_ctrl["bos_token_id"],
            "bos_token": bos_ctrl["bos_token"],
        },
        "metrics": {
            "mean_nll_ratio": round(mean_nll_ratio, 6),
            "nll_plus_bos": round(mean_nll_plus, 6),
            "nll_no_bos": round(mean_nll_no, 6),
            "pos0_nll_delta": round(pos0_nll_delta, 6),
            "qa_flip_count": qa_flip_count,
            "qa_flip_rate": round(qa_flip_count / len(mcq_results), 6),
            "qa_acc_plus_bos": round(qa_acc_plus, 6),
            "qa_acc_no_bos": round(qa_acc_no, 6),
            "qa_target_mass_plus_bos": round(sum(qa_masses_plus) / len(qa_masses_plus), 6),
            "qa_target_mass_no_bos": round(sum(qa_masses_no) / len(qa_masses_no), 6),
            "loop_rate_plus_bos": round(loop_rate_plus, 6),
            "loop_rate_no_bos": round(loop_rate_no, 6),
            "loop_rate_diff": round(loop_rate_diff, 6),
            "indent_artifact_count": indent_artifact_count,
        },
        "probes": {
            "continuation": cont_results,
            "mcq": mcq_results,
            "greedy": greedy_results,
        },
        "tokenizer_lint": tok_lint,
        "verdict": verdict,
        "exit_code": exit_code,
        "polarity_fault": polarity_fault,
        "remediation_hint": remediation_hint,
        "warnings": warnings,
    }


def _resolve_out_path(out_arg: str) -> str:
    if out_arg.endswith(".json"):
        parent = os.path.dirname(out_arg)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return out_arg
    os.makedirs(out_arg, exist_ok=True)
    return os.path.join(out_arg, "quant_audit.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zeroulp.quant_audit", description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint base URL (e.g. http://127.0.0.1:8080/v1)")
    ap.add_argument("--model", required=True, help="model identifier on the endpoint")
    ap.add_argument("--tokenizer-dir", help="optional local model/tokenizer directory for config & template lint")
    ap.add_argument("--out", default="quant_audit.json", help="output JSON receipt file or directory")
    ap.add_argument("--timeout", type=float, default=30.0, help="per-request HTTP timeout in seconds")
    ap.add_argument("--bundle-merkle-root", help="optional 64-char SHA-256 Merkle root from ModelReceipt")
    ap.add_argument("--api-key-env", help="optional environment variable holding a bearer token")
    ap.add_argument(
        "--timestamp",
        nargs="?",
        const=_verify_mod.DEFAULT_TSA,
        metavar="TSA_URL",
        help="request and verify an RFC 3161 timestamp receipt for the JSON report",
    )
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    try:
        receipt = run_quant_audit(
            args.base_url,
            args.model,
            tokenizer_dir=args.tokenizer_dir,
            timeout=args.timeout,
            bundle_merkle_root=args.bundle_merkle_root,
            api_key=api_key,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    out_path = _resolve_out_path(args.out)
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(out_path, "wb") as handle:
        handle.write(payload)

    if args.timestamp:
        try:
            tsa_info = _verify_mod.request_receipt(payload, args.timestamp, out_path, timeout=args.timeout, strict=True)
            print(json.dumps(tsa_info, indent=2))
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, tsa_der.TSAVerificationError) as exc:
            print(f"warning: time-stamp receipt failed ({exc}); the audit receipt is complete", file=sys.stderr)

    m = receipt["metrics"]
    extra = f" [{receipt['polarity_fault']}]" if receipt["polarity_fault"] else ""
    print(
        f"{receipt['verdict']}{extra}: nll_ratio={m['mean_nll_ratio']:.3f} "
        f"qa_flip={m['qa_flip_count']}/4 loop_diff={m['loop_rate_diff']:+.2f} "
        f"mode={receipt['bos_control']['mode']} (receipt: {out_path})"
    )
    return receipt["exit_code"]


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
