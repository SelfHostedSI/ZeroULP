#!/usr/bin/env python3
"""Compile `DetLLM_v3.lean`, `SameText.lean` and `KVReplayMask.lean` and audit the results: 176 theorems (74 + 20 + 82),
0 sorry, 0 foreign axioms (and 0 axioms of any kind in `KVReplayMask.lean`), 23 mutants (8 standalone for
`DetLLM_v3.lean`, 4 edits of `SameText.lean`, 11 for `KVReplayMask.lean`).

Lean is looked up in this order: `--lean PATH`, `lean` on PATH, `~/.elan/bin/lean`, the `LEAN_BIN` environment variable.
The pinned toolchain is in `lean/lean-toolchain` (Lean 4.36.0). Only the Lean core library is used (no Mathlib, no Lake).

Audit rules (every violation fails the run):
  * the compiler exits with 0 and prints no `error` and no `warning`
  * the source contains exactly EXPECTED_THEOREMS theorems and a `#print axioms` line for each of them
  * every theorem depends only on `propext`, `Classical.choice`, `Quot.sound` (so: no `sorryAx`, no custom axiom,
    no `Lean.ofReduceBool` that `native_decide` would introduce)
  * stricter for `KVReplayMask.lean`: every theorem must report `does not depend on any axioms` (an empty axiom set,
    not even `propext`, `Classical.choice` or `Quot.sound`)
  * the comment-stripped source contains no `sorry`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `extern`,
    and nothing that can silently re-define what `+` or `Float32` means: no `instance`, `local`, `notation`,
    `infix`/`prefix`/`postfix`, `macro`, `syntax`, `elab`, `attribute`, `csimp`; the only allowed `set_option` is
    `autoImplicit false` (a local `Add Float32` instance proves a false "associativity" with standard axioms only,
    so neither the compiler nor the axiom check can catch it - only this token scan does)

The same audit is then applied to deliberately broken variants of each file (8 appended snippets for `DetLLM_v3.lean`,
4 in-place edits of `SameText.lean`: a position-independent sampler, a missing rollback, a `sorry`, an invented axiom;
11 edits or snippets for `KVReplayMask.lean`: a non-associative combiner, a schedule-invariance claim for a
non-associative operation, a removed position salt, a wrong C vector, a finite -1e9 instead of -inf, a fused mask that
drops layer B, a missing empty-allow-set reject, a `sorry`, `native_decide`, an invented axiom and a `propext` leak).
Every mutant must be rejected.

    python lean/verify_proofs.py            # exit 0 = PASS, 1 = FAIL, 2 = Lean not found
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "DetLLM_v3.lean")
SAMETEXT_SOURCE = os.path.join(HERE, "SameText.lean")
KVMASK_SOURCE = os.path.join(HERE, "KVReplayMask.lean")
EXPECTED_THEOREMS = 74
EXPECTED_SAMETEXT_THEOREMS = 20
EXPECTED_KVMASK_THEOREMS = 82
EXPECTED_VERSION = "4.36.0"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_TOKENS = ("sorry", "axiom", "native_decide", "unsafe", "implemented_by", "extern",
                    "instance", "local", "notation", "infix", "infixl", "infixr", "prefix", "postfix",
                    "macro", "macro_rules", "syntax", "elab", "attribute", "csimp")
ALLOWED_SET_OPTIONS = {"set_option autoImplicit false"}

# Standalone mutants appended to the real file. Each one must be rejected by `audit` (compile error, sorry,
# foreign axiom or `Lean.ofReduceBool`).
MUTANTS = {
    "swapped_tree_without_commutativity": (
        "theorem mut_tree (a : Type) (add : a -> a -> a) (zero : a) (l r : List a) (h : l.length = 4096) :\n"
        "    ZeroULP.treeSum add zero 13 (l ++ r) =\n"
        "      add (ZeroULP.treeSum add zero 12 r) (ZeroULP.treeSum add zero 12 l) := by\n"
        "  simp [ZeroULP.treeSum_append, h]\n"),
    "float32_addition_claimed_associative": (
        "theorem mut_assoc : ((16777216.0 : Float32) + 1.0) + 1.0 = (16777216.0 : Float32) + (1.0 + 1.0) := by\n"
        "  decide +kernel\n"),
    "sorry_smuggled_in": (
        "theorem mut_sorry : (1 : Nat) = 2 := by sorry\n#print axioms mut_sorry\n"),
    "hidden_axiom": (
        "axiom cheat : forall a b c : Float32, (a + b) + c = a + (b + c)\n"
        "theorem mut_axiom : ((16777216 : Float32) + 1) + 1 = (16777216 : Float32) + (1 + 1) := cheat _ _ _\n"
        "#print axioms mut_axiom\n"),
    "native_decide_hidden_trust": (
        "theorem mut_native : (2 : Nat) + 2 = 4 := by native_decide\n#print axioms mut_native\n"),
    "nax_single_chain_equals_two_halves": (
        "theorem mut_nax : ZeroULP.naxSingleChainTP1 (fun c k => c + k) [16777216, 1] [1, 1] =\n"
        "    ZeroULP.naxTwoHalvesTP1 (fun c k => c + k) [16777216, 1] [1, 1] := by decide +kernel\n"),
    "local_instance_redefines_float32_add": (
        "section\nlocal instance : Add Float32 := ⟨fun a _ => a⟩\n"
        "theorem mut_instance : ((16777216 : Float32) + 1) + 1 = (16777216 : Float32) + (1 + 1) := rfl\n"
        "end\n#print axioms mut_instance\n"),
    "moe_chunk32_rank0_off_by_one": (
        "theorem mut_chunk {e : Type} (leaf : List e -> Float32) (fl fr : List e) (h : fl.length = 2047) :\n"
        "    ZeroULP.chunkTree (· + ·) 0 leaf 32 6 fl + ZeroULP.chunkTree (· + ·) 0 leaf 32 6 fr =\n"
        "      ZeroULP.chunkTree (· + ·) 0 leaf 32 7 (fl ++ fr) :=\n"
        "  (ZeroULP.chunkTree_split (· + ·) 0 leaf 32 6 fl fr h).symm\n#print axioms mut_chunk\n"),
}


# In-place edits of `SameText.lean`: every (old, new) pair must match exactly once, so a refactor of the proof file cannot
# silently turn a mutant into a no-op.
SAMETEXT_MUTANTS = {
    "draft_dependent_noise": (
        ("  | p, _, l :: ls, d :: ds =>\n    if sample seed (p + 1) l = d then",
         "  | p, _, l :: ls, d :: ds =>\n    if sample seed (p + 1 + ds.length) l = d then"),),
    "missing_rollback": (
        ("   D.rollback (commit D.push s (x :: ds)) (ds.length - acceptCount D sample seed s x ds),",
         "   commit D.push s (x :: ds),"),),
    "sorry_instead_of_main_theorem": (
        (":=\n  spec_core D sample seed ds hds s x\n", ":= by\n  sorry\n"),),
    "invented_axiom": (
        ("/-- **Theorem `spec_step_eq_autoreg`:**",
         "axiom cheat (P : Prop) : P\n\n/-- **Theorem `spec_step_eq_autoreg`:**"),
        (":=\n  spec_core D sample seed ds hds s x\n", ":=\n  cheat _\n")),
}


# Mutants of `KVReplayMask.lean`: tuples are in-place edits (each must match exactly once), strings are appended.
KVMASK_MUTANTS = {
    "non_associative_combiner": (
        ("def xor32 (a b : UInt32) : UInt32 := ⟨⟨⟨xorN 32 a.toNat b.toNat,",
         "def xor32 (a b : UInt32) : UInt32 := ⟨⟨⟨xorN 32 (a.toNat + 1) b.toNat,"),),
    "schedule_invariance_for_non_associative_op": (
        "theorem mut_schedule : KVReplayMask.gpuSchedule (fun a b : UInt32 => a * 2 + b) 0 2\n"
        "    (.node 1 .leaf .leaf) [1, 2, 3] = KVReplayMask.foldOp (fun a b : UInt32 => a * 2 + b) 0 [1, 2, 3] := by\n"
        "  decide +kernel\n#print axioms mut_schedule\n"),
    "position_salt_removed": (
        ("aval (xor32 w (UInt32.ofNat i * K + s))", "aval (xor32 w s)"),),
    "wrong_c_vector": (
        ("(0xAD086F2E, 0xDC9E13DB) := by decide +kernel", "(0xAD086F2F, 0xDC9E13DB) := by decide +kernel"),),
    "finite_minus_1e9_sentinel": (
        ("def bf16NegInf : UInt16 := 0xFF80", "def bf16NegInf : UInt16 := 0xCE6E"),),
    "fused_mask_drops_layer_b": (
        ("applyMask negInf w (a && b)", "applyMask negInf w a"),),
    "empty_allow_set_not_rejected": (
        ("(if anyAllowed mask = true then some (maskRow negInf ws mask) else none)", "some (maskRow negInf ws mask)"),),
    "sorry_instead_of_tg_invariance": (
        (":=\n  (kv_lane_gpu_eq_cpu T1 sh1 K s words).trans (kv_lane_gpu_eq_cpu T2 sh2 K s words).symm",
         ":= by\n  sorry"),),
    "native_decide_c_vector": (
        ("aval 0xDEADBEEF = 0xA488A732 := by decide +kernel", "aval 0xDEADBEEF = 0xA488A732 := by native_decide"),),
    "invented_axiom": (
        "axiom cheat (P : Prop) : P\n"
        "theorem mut_axiom : KVReplayMask.aval 1 = 0 := cheat _\n#print axioms mut_axiom\n"),
    "standard_axiom_leak": (
        "theorem mut_propext (p q : Prop) (h : p ↔ q) : p = q := propext h\n#print axioms mut_propext\n"),
}


def apply_edits(source: str, edits: tuple) -> str | None:
    """Apply (old, new) pairs; None when a pair does not match exactly once."""
    for old, new in edits:
        if source.count(old) != 1:
            return None
        source = source.replace(old, new)
    return source


def find_lean(explicit: str | None = None) -> str | None:
    """`--lean`, then `lean` on PATH, then `~/.elan/bin/lean`, then `LEAN_BIN`. No machine-specific defaults."""
    for candidate in (explicit, shutil.which("lean"), os.path.expanduser("~/.elan/bin/lean"), os.environ.get("LEAN_BIN")):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def run_lean(lean: str, path: str, timeout: float = 600.0) -> dict:
    start = time.time()
    proc = subprocess.run([lean, os.path.basename(path)], cwd=os.path.dirname(path), capture_output=True, text=True, timeout=timeout)
    return {"rc": proc.returncode, "out": proc.stdout, "err": proc.stderr, "seconds": round(time.time() - start, 2)}


def strip_comments(src: str) -> str:
    """Remove Lean block comments (nested) and line comments."""
    out, depth, i = [], 0, 0
    while i < len(src):
        if src.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth and src.startswith("-/", i):
            depth, i = depth - 1, i + 2
        elif depth:
            i += 1
        else:
            out.append(src[i])
            i += 1
    return re.sub(r"--[^\n]*", "", "".join(out))


def audit(source: str, result: dict, expected_theorems: int | None = EXPECTED_THEOREMS, namespace: str = "ZeroULP",
          allowed_axioms: frozenset | set = frozenset(ALLOWED_AXIOMS)) -> list[str]:
    """Return the list of violations (empty = clean). `allowed_axioms` empty = every theorem must be axiom-free."""
    problems: list[str] = []
    text = result["out"] + "\n" + result["err"]
    if result["rc"] != 0:
        problems.append(f"compiler exit code {result['rc']}")
    for line in text.splitlines():
        if re.search(r":\d+:\d+: (error|warning)", line) or line.startswith(("error:", "warning:")):
            problems.append("compiler message: " + line.strip()[:160])
    code = strip_comments(source)
    for token in FORBIDDEN_TOKENS:
        if re.search(rf"(?<![\w.]){token}(?![\w'])", code):
            problems.append(f"forbidden token in source: {token}")
    for option in re.findall(r"set_option[^\n]*", code):
        if option.strip() not in ALLOWED_SET_OPTIONS:
            problems.append(f"forbidden option in source: {option.strip()[:60]}")
    theorems = re.findall(r"^theorem\s+([\w.']+)", code, flags=re.M)
    reported = dict(re.findall(r"'([\w.']+)' depends on axioms: \[(.*?)\]", text))
    reported.update({n: "" for n in re.findall(r"'([\w.']+)' does not depend on any axioms", text)})
    if expected_theorems is not None:
        if len(theorems) != expected_theorems:
            problems.append(f"{len(theorems)} theorems in source, expected {expected_theorems}")
        missing = [t for t in theorems if f"{namespace}.{t}" not in reported and t not in reported]
        if missing:
            problems.append(f"{len(missing)} theorems without a `#print axioms` line, e.g. {missing[0]}")
    for name, axioms in reported.items():
        for axiom in (a.strip() for a in axioms.split(",") if a.strip()):
            if axiom not in allowed_axioms:
                problems.append(f"{name} depends on {axiom}")
    return problems


def check_file(lean: str, path: str, expected: int, namespace: str, mutants: dict, tmp: str,
               allowed_axioms: frozenset | set = frozenset(ALLOWED_AXIOMS)) -> tuple[bool, int, int, int]:
    """Audit one proof file and its mutants. Returns (ok, theorems, violations, mutants rejected)."""
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    base = run_lean(lean, path)
    problems = audit(source, base, expected, namespace, allowed_axioms)
    n_theorems = len(re.findall(r"^theorem\s", strip_comments(source), flags=re.M))
    axiom_free = len(re.findall(r"' does not depend on any axioms", base["out"] + base["err"]))
    print(f"{name}: {n_theorems} theorems, {axiom_free} axiom-free, compile {base['seconds']} s, violations: {len(problems)}")
    for problem in problems:
        print("  -", problem)
    rejected = 0
    for mutant, body in mutants.items():
        mutated = apply_edits(source, body) if isinstance(body, tuple) else source + "\n" + body
        mpath = os.path.join(tmp, f"{namespace}_{mutant}.lean")
        found = ["mutation does not apply exactly once"] if mutated is None else []
        if mutated is not None:
            with open(mpath, "w", encoding="utf-8") as handle:
                handle.write(mutated)
            found = audit(mutated, run_lean(lean, mpath), expected_theorems=None, namespace=namespace,
                          allowed_axioms=allowed_axioms)
        rejected += bool(found)
        print(f"  mutant {mutant}: {'rejected' if found else 'NOT REJECTED'}" + (f" ({found[0][:70]})" if found else ""))
    ok = not problems and n_theorems == expected and rejected == len(mutants)
    return ok, n_theorems, len(problems), rejected


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lean", help="path to the lean executable")
    ap.add_argument("--allow-other-version", action="store_true", help="do not insist on the pinned Lean version")
    args = ap.parse_args(argv)
    lean = find_lean(args.lean)
    if not lean:
        print("SKIPPED: no `lean` found (install elan, see lean/lean-toolchain, or pass --lean)")
        return 2
    version = subprocess.run([lean, "--version"], capture_output=True, text=True).stdout.strip()
    print(f"lean: {version}")
    if EXPECTED_VERSION not in version and not args.allow_other_version:
        print(f"FAIL: expected Lean {EXPECTED_VERSION} (pass --allow-other-version to try anyway)")
        return 1
    with tempfile.TemporaryDirectory(prefix="zeroulp_mut_") as tmp:
        results = [check_file(lean, SOURCE, EXPECTED_THEOREMS, "ZeroULP", MUTANTS, tmp),
                   check_file(lean, SAMETEXT_SOURCE, EXPECTED_SAMETEXT_THEOREMS, "SameText", SAMETEXT_MUTANTS, tmp),
                   check_file(lean, KVMASK_SOURCE, EXPECTED_KVMASK_THEOREMS, "KVReplayMask", KVMASK_MUTANTS, tmp,
                              allowed_axioms=frozenset())]
    ok = all(r[0] for r in results)
    n_theorems = sum(r[1] for r in results)
    n_problems = sum(r[2] for r in results)
    n_rejected = sum(r[3] for r in results)
    n_mutants = len(MUTANTS) + len(SAMETEXT_MUTANTS) + len(KVMASK_MUTANTS)
    ok = ok and n_rejected == n_mutants
    print(f"{'PASS' if ok else 'FAIL'}: {n_theorems} theorems, {n_problems} violations, {n_rejected}/{n_mutants} mutants rejected")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
