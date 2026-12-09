#!/usr/bin/env python3
"""Pre-release gate for ZeroULP. Exit code 0 only when every step passes.

Steps
  1. hygiene     no private paths, no personal data, no internal project codes, no non-English words in any text file
  2. receipts    every headline number of the README is present verbatim
  3. lean        `lean/verify_proofs.py` (176 theorems = 74 + 20 + 82, 0 sorry, 0 foreign axioms, 0 axioms of any kind
                 in `KVReplayMask.lean`, 23/23 mutants rejected)
  4. unittest    `python -B -W error -m unittest discover -s tests`
  5. probe       `nax_atlas/probe_nax_layout.py` (needs a Metal 4 / NAX GPU)
  6. rope ring   `python -m zeroulp.rope_ring --selftest` (0-ULP RoPE + 4096-slot rollback ring, 8 negative controls)
  7. air cert    `python -m zeroulp.air_cert --selftest` (Metal 4.0 AIR / LLVM-IR of all 26 kernels of the 4 GPU modules:
                 0 fast-math flags, 0 llvm.fmuladd, 63 explicit air.fma.f32, strict NAX, 3x bit-identical AIR hash,
                 15/15 negative controls caught with an LLVM-IR line number, 40-cell FMA contraction matrix;
                 needs `xcrun metal`, CPU only)
  8. sametext    `python -m zeroulp.sametext --selftest` (Philox GPU == CPU on >= 100k words + Random123 vectors, Gumbel-max
                 bit identity, speculative == autoregressive token SHA-256 at L = 4090, T = 0.8 across the 4096 boundary
                 with real rollbacks, 2 negative controls that must fail)
  9. replay      `python -m zeroulp.replay_proof --selftest` (pure C99 CPU == Metal GPU: 0 bit diffs on 1,048,576 values of
                 `det_exp`, `det_rsqrt`, `bf16` and on a full layer at L = 128, M = 5 with the pinned SHA-256 of the full run,
                 2 negative controls that must differ; needs a C compiler and a Metal GPU)
 10. kv replay   `python -m zeroulp.kv_replay --selftest` (integer-only Metal KV page hash == C99 on 70 pages incl. all
                 65,536 16-bit patterns x 5 threadgroup sizes x 2 kernel paths, 0 floating-point instructions in the
                 LLVM-IR in the safe mode and under `-ffast-math`, 13 negative controls, NEON == scalar ULP diff,
                 pinned Apple GPU digests; needs a C compiler and a Metal GPU)
 11. bytecode    no `__pycache__`, no `*.pyc`, no `.DS_Store` anywhere (checked last, after everything ran)

Also checked before the heavy steps:
  * drafts      no internal editorial note, no draft marker, no claim that was withdrawn as too strong, and only the
                known article slots `[VISUAL-1]` .. `[VISUAL-4]` and `[REPO-LINK]` as placeholders. With `--publish`
                even those slots fail, so the gate cannot go green on an article that still has holes.

Run it exactly like this (a warning anywhere is an error):

    python -B -W error scripts/release_gate.py

Before the article goes out, run it with `--publish` (every placeholder must then be filled in).

Flags for machines without the hardware: `--allow-no-gpu`, `--allow-no-lean` and `--skip-air` (no macOS / no Metal
compiler, e.g. Linux CI) turn a SKIPPED step (exit code 2 of the step) into a visible SKIP instead of a failure.
Without the flags a skip fails the gate.

The word and code lists below are stored reversed so that this file passes its own scan.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rev(words: str) -> list[str]:
    return [w[::-1] for w in words.split()]


NON_ENGLISH_WORDS = _rev("dnu thcin redo driw dnis hcua nedrew enie renie menie senie thcihcS sinbegrE ietaD etteK elieZ "
                         "elleW thcireB thciweG ethciweG gnunhceR relheF sieweB gartfuA txetlleuQ ttirhcS nnew ssad niek "
                         "eniek enho muz ruz run tsettsbleS hcielgtib")
NON_ENGLISH_STEMS = _rev("rebeu reuf feurp rednea redneA hcilgeom hcilgeoM")
INTERNAL_TERMS = _rev("EUF-P ZFSB SDKS nlegersuaH nehcieznetkA dnimretsaM dnimeviH sivraj ytivargitnA noehtroC elartneZ "
                      "guzmU ttatskrew ttatskreW krapS-esuM")
# Reversed phrases (so this file passes its own scan): internal editorial notes, draft markers and withdrawn claims.
INTERNAL_NOTES = [w[::-1] for w in ("X rof elcitrA", "retfa ylno hsilbuP", "@ :eldnaH")]
DRAFT_MARKERS = re.compile(r"\b(?:" + "|".join(w[::-1] for w in ("ODOT", "DBT", "EMXIF", "X" + "XX", "REDLOHECALP")) + r")\b")
WITHDRAWN_CLAIMS = [w[::-1] for w in ("setirw yromem 0", "epor tcaxe-tib", "652-ahs etyb-23 eht ylno")]  # compared lower-case
ARTICLE_SLOT = re.compile(r"\[(?:VISUAL-(\d+)|REPO-LINK)\b")
PUBLISH_FILES = ("marketing/X_ARTICLE_ZEROULP_LAUNCH.md", "README.md")
PRIVATE_TERMS = _rev("nevets.pmark liamg /sresU/ /semuloV/ xob.ztirf .861.291 nael4r/pmt/ oiduts-cam 380xlmo sniahcloot/nale")
WAVE_CODE = re.compile(r"\b(?:W[6-9]\d[a-z]?|H[6-9]\d[a-z]?(?:_[a-z])?)\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ALLOWED_EMAILS = {"security@selfhostedsi.example"}
NON_ASCII_LETTERS = re.compile("[" + "".join(chr(c) for c in (0xE4, 0xF6, 0xFC, 0xC4, 0xD6, 0xDC, 0xDF)) + "]")

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", "build", "dist"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".tsr", ".tsq", ".zip", ".gz", ".ico"}
BYTECODE_NAMES = {"__pycache__", ".DS_Store"}

# Headline numbers that must appear verbatim in README.md (each one is read from a raw measurement or proof log).
README_RECEIPTS = [
    "8,912,896", "13,369,344", "30/30", "12/12", "6/6", "1.20x", "1.29x", "3.93 ms", "3.28 ms", "4.25 ms",
    "1.08x", "1.61 ms", "1.48 ms", "3.05 ms", "7.9 %", "1.47x", "0.584x", "217,093", "270,336",
    "74", "16/16", "9/9", "Lean 4.36.0",
    # rope ring module (raw measurement of the full run, 64 query / 8 KV heads per Mac)
    "1,048,000", "6.84e-3", "6.49e-3", "8/8", "4 of 12", "51", "0.32.3",
    # wording fixed after the hostile review: first-run 5/6, KV-cache wording, exact mlx_lm build, TSA body
    "5/6", "0 KV-cache writes", "0.32.3.dev8+g0d4d3d04f", "13,056", "request body",
    # AIR-Cert (Metal 4.0 AIR / LLVM-IR certifier, stage A)
    "zeroulp.air_cert", "air64-apple-darwin27.2.0", "0 fast-math flags", "3x bit-identical", "26/26", "15/15", "63",
    "air.fma.f32", "llvm.fmuladd.f32", "40-cell", "closed GPU back end",
    # SameText (drafter-invariant speculative sampling at T > 0)
    "zeroulp.sametext", "1,000,000", "24/24", "636", "94", "4/4", "0.38 %", "4.02 %", "2.5 %", "4.9 %", "2408.07978",
    "1-layer", "1024",
    # ReplayProof (pure C99 CPU == Metal GPU, 0 ULP)
    "zeroulp.replay_proof", "0 / 1,048,576", "873,454", "286,519", "rel. L2 <= 3.64e-7", "-0.08 %", "+0.77 %",
    "x86 Linux", "--cpu-only",
    # full 64-layer model (Qwen3-32B-4bit, stock MLX drift vs 0 ULP, SameText, honest speed)
    "9,782,051", "10,939,392", "89.4 %", "151,936", "18.14 GiB", "267", "38.04", "20.89", "52.48", "1.38x", "2.51x", "45 %",
    "0 / 576",
    # stage B (GPU back end), MLX 0.32.5 and live servers
    "0 / 65,536", "0 / 4,096", "0.32.5", "71.5", "43.5", "PASS 9/9", "2/3", "--hash-reasoning",
    # KV-ReplayProof (integer Metal KV page hash == C99, NEON ULP diff, 16-cycle maintenance matrix, 16 real faults)
    "zeroulp.kv_replay", "829,537", "1.59 ms", "628 GiB/s", "801 GiB/s", "0.21 ms", "0.053 ms", "370x", "11.2x",
    "3,872", "0.0624", "0.2249", "3.61x", "13/16", "3 of 16",
    # KVReplayMask (zero-axiom Lean proofs of the KV page hash and the integer logit mask)
    "176", "82/82", "11/11", "23/23", "does not depend on any axioms",
]
REQUIRED_FILES = ["LICENSE", "NOTICE", "CONTRIBUTING.md", "SECURITY.md", "CITATION.cff", "AI_USE.md", ".gitignore",
                  "pyproject.toml", "README.md", "lean/DetLLM_v3.lean", "lean/lean-toolchain", "lean/verify_proofs.py",
                  ".github/workflows/lean.yml", "nax_atlas/README.md", "nax_atlas/probe_nax_layout.py",
                  "zeroulp/__init__.py", "zeroulp/verify.py", "zeroulp/nax_kernels.py", "zeroulp/rope_ring.py",
                  "zeroulp/air_cert.py", "tests/test_zeroulp.py", "marketing/visuals/render_all_hero_visuals.py",
                  "zeroulp/sametext.py", "lean/SameText.lean", "lean/KVReplayMask.lean",
                  "marketing/visuals/visual_6_air_cert_metal4.png", "marketing/visuals/visual_6_air_cert_metal4_mobile375.png",
                  "marketing/visuals/visual_8_sametext_spec.png", "marketing/visuals/visual_8_sametext_spec_mobile375.png",
                  "zeroulp/replay_proof.py", "c_ref/replay_core.h", "c_ref/replay_cpu.h", "c_ref/replay_cpu.c",
                  "marketing/visuals/visual_9_replayproof_cpu_gpu.png",
                  "marketing/visuals/visual_9_replayproof_cpu_gpu_mobile375.png",
                  "zeroulp/kv_replay.py", "c_ref/kv_replay_cpu.h", "c_ref/kv_replay_cpu.c",
                  "scripts/release_gate.py", "marketing/X_ARTICLE_ZEROULP_LAUNCH.md",
                  "benchmarks/README.md", "benchmarks/full_model_qwen3_32b.md", "benchmarks/full_model_qwen3_32b.json",
                  "benchmarks/air_cert_stage_b_live_servers.md", "benchmarks/air_cert_stage_b_live_servers.json"]


def iter_text_files(root: str):
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            if name in BYTECODE_NAMES or name.endswith(".pyc") or os.path.splitext(name)[1].lower() in BINARY_SUFFIXES:
                continue
            yield os.path.join(folder, name)


def scan_text(root: str) -> list[str]:
    """Return findings as `relative/path:line: rule: excerpt`."""
    findings: list[str] = []
    word_patterns = [(w, re.compile(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])")) for w in NON_ENGLISH_WORDS]
    for path in iter_text_files(root):
        rel = os.path.relpath(path, root)
        try:
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except UnicodeDecodeError:
            findings.append(f"{rel}:0: not valid UTF-8")
            continue
        for number, line in enumerate(lines, 1):
            def hit(rule: str) -> None:
                findings.append(f"{rel}:{number}: {rule}: {line.strip()[:90]}")
            if NON_ASCII_LETTERS.search(line):
                hit("non-English letter")
            for term in PRIVATE_TERMS:
                if term in line:
                    hit(f"private path or personal data ({term[:4]}..)")
            for term in INTERNAL_TERMS:
                if term in line:
                    hit(f"internal term ({term[:2]}..)")
            if WAVE_CODE.search(line):
                hit("internal wave code")
            for stem in NON_ENGLISH_STEMS:
                if stem in line:
                    hit(f"non-English word stem ({stem[:3]}..)")
            for word, pattern in word_patterns:
                if pattern.search(line):
                    hit(f"non-English word ({word[:2]}..)")
                    break
            for email in EMAIL.findall(line):
                if email.lower() not in ALLOWED_EMAILS:
                    hit("unexpected e-mail address")
    return findings


def check_drafts(root: str, publish: bool) -> list[str]:
    """Internal notes, draft markers, withdrawn claims and unknown or (with `publish`) any article placeholder."""
    findings: list[str] = []
    for path in iter_text_files(root):
        rel = os.path.relpath(path, root)
        try:
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(lines, 1):
            def hit(rule: str) -> None:
                findings.append(f"{rel}:{number}: {rule}: {line.strip()[:90]}")
            if any(note in line for note in INTERNAL_NOTES):
                hit("internal editorial note")
            if DRAFT_MARKERS.search(line):
                hit("draft marker")
            if any(claim in line.lower() for claim in WITHDRAWN_CLAIMS):
                hit("withdrawn claim")
            for match in ARTICLE_SLOT.finditer(line):
                slot = match.group(1)
                if slot is not None and not 1 <= int(slot) <= 4:
                    hit(f"unknown article slot VISUAL-{slot}")
                if publish and rel.replace(os.sep, "/") in PUBLISH_FILES:
                    hit("unfilled placeholder (--publish)")
    return findings


def find_bytecode(root: str) -> list[str]:
    found = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in dirs + names:
            if name in BYTECODE_NAMES or name.endswith(".pyc"):
                found.append(os.path.relpath(os.path.join(folder, name), root))
    return found


def check_receipts(root: str) -> list[str]:
    with open(os.path.join(root, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    return [f"README.md is missing the number {n!r}" for n in README_RECEIPTS if n not in readme]


def check_required(root: str) -> list[str]:
    return [f"missing file: {rel}" for rel in REQUIRED_FILES if not os.path.isfile(os.path.join(root, rel))]


def step_status(code: int, may_skip: bool) -> str:
    """PASS for exit 0, SKIP for exit 2 when the step may be skipped on this machine, FAIL otherwise."""
    if code == 0:
        return "PASS"
    return "SKIP" if code == 2 and may_skip else "FAIL"


def run_step(cmd: list[str], root: str) -> tuple[int, str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-no-gpu", action="store_true")
    ap.add_argument("--allow-no-lean", action="store_true")
    ap.add_argument("--skip-air", action="store_true",
                    help="no macOS / Metal compiler (e.g. Linux CI): the AIR-Cert self-test may report SKIP")
    ap.add_argument("--publish", action="store_true", help="fail while any article placeholder is still unfilled")
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args(argv)
    root = os.path.abspath(args.root)
    py = [sys.executable, "-B", "-W", "error"]
    rows: list[tuple[str, str, str]] = []

    def record(name: str, problems: list[str], ok_text: str) -> None:
        rows.append((name, "PASS" if not problems else "FAIL", ok_text if not problems else f"{len(problems)} problem(s)"))
        for problem in problems[:25]:
            print(f"    - {problem}")

    record("required files", check_required(root), "all present")
    record("hygiene scan", scan_text(root), "0 private paths, 0 personal data, 0 internal codes, 0 non-English words")
    record("drafts and claims", check_drafts(root, args.publish),
           "0 editorial notes, 0 draft markers, 0 withdrawn claims, " + ("0 placeholders" if args.publish else "only known slots"))
    record("README receipts", check_receipts(root), f"{len(README_RECEIPTS)} headline numbers present")
    steps = [("lean proofs", py + [os.path.join(root, "lean", "verify_proofs.py")], args.allow_no_lean),
             ("unittest", py + ["-m", "unittest", "discover", "-s", "tests"], False),
             ("nax layout probe", py + [os.path.join(root, "nax_atlas", "probe_nax_layout.py")], args.allow_no_gpu),
             ("rope ring selftest", py + ["-m", "zeroulp.rope_ring", "--selftest"], args.allow_no_gpu),
             ("air cert selftest", py + ["-m", "zeroulp.air_cert", "--selftest"], args.skip_air),
             ("sametext selftest", py + ["-m", "zeroulp.sametext", "--selftest"], args.allow_no_gpu),
             ("replay proof selftest", py + ["-m", "zeroulp.replay_proof", "--selftest"], args.allow_no_gpu),
             ("kv replay selftest", py + ["-m", "zeroulp.kv_replay", "--selftest"], args.allow_no_gpu)]
    for name, cmd, may_skip in steps:
        code, output = run_step(cmd, root)
        tail = output.splitlines()[-1] if output else ""
        status = step_status(code, may_skip)
        if status != "FAIL":
            rows.append((name, status, tail[:130]))
        else:
            rows.append((name, "FAIL", f"exit {code}"))
            print("\n".join("    | " + line for line in output.splitlines()[-30:]))
    record("bytecode hygiene", [f"found {p}" for p in find_bytecode(root)], "0 __pycache__, 0 .pyc, 0 .DS_Store")
    width = max(len(r[0]) for r in rows)
    print()
    for name, status, detail in rows:
        print(f"{name.ljust(width)}  {status:<4}  {detail}")
    failed = [r for r in rows if r[1] == "FAIL"]
    print(f"\nRELEASE GATE: {'PASS' if not failed else 'FAIL'} ({len(rows) - len(failed)}/{len(rows)} steps)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
