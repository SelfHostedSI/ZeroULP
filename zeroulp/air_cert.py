"""AIR-Cert (stage A): deterministic Apple Metal 4.0 AIR / LLVM-IR certifier for the ZeroULP kernels.

What it does
------------
1. Extracts the real Metal kernel bodies of ALL four GPU modules WITHOUT importing them (no MLX, no GPU):
   `zeroulp/nax_kernels.py` (6 kernels), `zeroulp/rope_ring.py` (3), `zeroulp/sametext.py` (5) and
   `zeroulp/replay_proof.py` together with `c_ref/replay_core.h` (12) = 26 shipped Metal kernels. Each module is parsed
   with `ast`; only static string constants and the pure source generators are evaluated. Every kernel is wrapped like
   `mlx.core.fast.metal_kernel` does it (template parameters with an explicit `host_name` instantiation, buffer
   bindings in input/output order, only the thread attributes the body uses) into a self-contained `.metal` text.
2. Compiles each text on the CPU (in parallel) with
   `xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math -ffp-contract=off -S -emit-llvm`.
3. Parses the textual AIR (LLVM-IR, `air64-apple-darwin`) line by line per `define` and checks
   - fast-math flags on every floating-point instruction (`fast reassoc contract arcp afn nsz nnan ninf`),
   - fast-math function attributes and the module compile options (`air.compile.fast_math_*`),
   - forbidden intrinsics (`air.fast_*`, implicit contraction via `llvm.fmuladd.*`),
   - Metal 4 NAX `matmul2d`: relaxed precision in all three encodings Apple uses, descriptor K and the effective
     K step of the accumulation chain,
   - the reduction graph: SIMD xor butterflies (`air.simd_shuffle_xor`), threadgroup stride trees with barriers,
     fixed fadd trees (also when lowered to pairwise array loops), compared with the Lean `treeSum` shape,
   - for the SameText and ReplayProof kernels: no native `exp` / `log` / `sqrt` / ... call instead of the frozen
     polynomials (`native_math_call`), no `fdiv` (`float_division`), every `llvm.fma` / `air.fma` comes from an explicit
     `fma(...)` in the source (`fma_count`), and the default mode (without `-ffp-contract=off`) compiles to the same
     fma count with no `llvm.fmuladd` and no `contract` flag (`latent_contraction`).
4. Measures the FMA contraction matrix (`--fma-matrix`): a 40-cell probe that shows directly in the LLVM-IR what
   Apple Metal 4.0 does with `a * b + c` under `-O0` / `-O2` and each `-ffp-contract` mode, and what the pragmas do.
5. Runs 15 adversarial negative controls (`-ffast-math`, `-ffp-contract=fast`, `relaxed_precision = true`, `fast::exp`,
   a native `exp`, a division, an extra fma, a latent `a * b + c`, ...) and requires every one of them to FAIL with
   a rule id and an exact LLVM-IR line number.
6. Compiles every kernel several times and requires a bit-identical AIR hash.

Usage (macOS with the Metal toolchain; Python 3.10+, standard library only):

    python3 -B -m zeroulp.air_cert --selftest             # exit 0 = PASS, 1 = FAIL, 2 = no Metal toolchain
    python3 -B -m zeroulp.air_cert --certify --json out.json
    python3 -B -m zeroulp.air_cert --negative
    python3 -B -m zeroulp.air_cert --fma-matrix           # the 40-cell FMA contraction probe
    python3 -B -m zeroulp.air_cert --extract OUT_DIR      # write the extracted .metal files
    python3 -B -m zeroulp.air_cert --analyze kernel.ll --kernel det_rope_apply

Trust boundary: stage A certifies the `metalfe` front end output (AIR / LLVM-IR). It says nothing about the closed
GPU back end (`MTLCompilerService`, AIR -> machine code).
"""

from __future__ import annotations

import argparse
import ast
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "aircert/1"
PACKAGE_DIR = Path(__file__).resolve().parent
EXIT_SKIPPED = 2             # no Metal toolchain on this machine (the release gate maps this to SKIP)

# ======================================================================================
# Fixed configuration
# ======================================================================================
COMPILE_FLAGS: tuple[str, ...] = ("-std=metal4.0", "-fno-fast-math", "-ffp-contract=off")
FORBIDDEN_FMF: tuple[str, ...] = ("fast", "reassoc", "contract", "arcp", "afn", "nsz", "nnan", "ninf")
# FP opcodes plus `phi`/`select` (the only other LLVM instructions that may carry FMF: stricter).
FP_OPCODES: tuple[str, ...] = ("fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg", "call", "phi", "select")
FORBIDDEN_FN_ATTRS: tuple[str, ...] = (
    '"unsafe-fp-math"="true"', '"no-nans-fp-math"="true"', '"no-infs-fp-math"="true"',
    '"no-signed-zeros-fp-math"="true"', '"approx-func-fp-math"="true"',
)
FORBIDDEN_INTRINSIC_PREFIXES: tuple[str, ...] = ("air.fast_", "llvm.fmuladd.")
TREE_DEPTH_SIMD = 5          # 32 lanes = 2^5
SIMD_MASKS = (16, 8, 4, 2, 1)
NAX_K_STEP = 16
NAX_U = 4                    # DENSE_U of nax_kernels.py (speed parameter)
MAX_DIAGNOSTICS = 25
DEFAULT_REPEATS = 3
MAX_WORKERS = 12              # parallel compiler processes (each compiles into its own temp directory)

# Thread attributes known to mlx.core.fast.metal_kernel (name -> Metal type), in MLX order.
_THREAD_ATTRS: tuple[tuple[str, str], ...] = (
    ("thread_position_in_grid", "uint3"),
    ("threads_per_grid", "uint3"),
    ("thread_position_in_threadgroup", "uint3"),
    ("threads_per_threadgroup", "uint3"),
    ("threadgroup_position_in_grid", "uint3"),
    ("threadgroups_per_grid", "uint3"),
    ("simdgroup_index_in_threadgroup", "uint"),
    ("thread_index_in_simdgroup", "uint"),
)

_MLX_DEFAULT_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# ======================================================================================
# 1. Kernel specs and extraction (ast, no import of the kernel modules)
# ======================================================================================


@dataclass(frozen=True)
class KernelSpec:
    """One `mx.fast.metal_kernel` instantiation, wrapped like MLX does it."""

    host_name: str
    file_stem: str
    origin: str                                   # source module, e.g. "zeroulp/nax_kernels.py"
    source_ref: str                               # constant or generator call that yields the body
    inputs: tuple[tuple[str, str], ...]           # (name, element type)
    outputs: tuple[tuple[str, str], ...]
    template: tuple[tuple[str, str, str], ...] = ()  # (name, kind 'typename'|'int', value)
    header: str = "mlx_default"                   # "mlx_default" | "nax"


_NAX = "zeroulp/nax_kernels.py"
_ROPE = "zeroulp/rope_ring.py"
_SAMETEXT = "zeroulp/sametext.py"
_REPLAY = "zeroulp/replay_proof.py"
_REPLAY_CORE = "c_ref/replay_core.h"
_DENSE_IO = ((("x", "float"), ("w", "bfloat16_t"), ("cfg", "uint32_t")), (("out", "float"),))
_REDUCE_IO = ((("part_m", "float"), ("part_l", "float"), ("part_o", "float"), ("cfg", "uint32_t")), (("out", "float"),))
_PART_OUT = (("part_m", "float"), ("part_l", "float"), ("part_o", "float"))

MODULES: tuple[str, ...] = ("nax_kernels", "rope_ring", "sametext", "replay_proof")

# The 7 NAX / RoPE-ring kernel instantiations (template values = module defaults).
KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec("det_dense_nax_bf16", "det_dense_nax_bf16", _NAX, "_dense_source(1, 16, 4, True)", *_DENSE_IO,
               (("XT", "typename", "float"), ("KH", "int", "1"), ("NSG", "int", "2")), "nax"),
    KernelSpec("det_dense_nax_bf16_splitk_half", "det_dense_nax_bf16_splitk_half", _NAX,
               "_dense_source(1, 16, 4, True)", *_DENSE_IO,
               (("XT", "typename", "float"), ("KH", "int", "2"), ("NSG", "int", "2")), "nax"),
    KernelSpec("det_sdpa_v3_nax", "det_sdpa_v3_nax", _NAX, "_sdpa_pass1_source(2)",
               (("q", "bfloat16_t"), ("k_cache", "bfloat16_t"), ("v_cache", "bfloat16_t"), ("cfg", "uint32_t")),
               _PART_OUT, (("RTG", "int", "3"), ("TU", "int", "2")), "nax"),
    KernelSpec("det_sdpa_v3_reduce", "det_sdpa_v3_reduce", _NAX, "_SDPA_REDUCE_SOURCE", *_REDUCE_IO),
    KernelSpec("det_rope_apply", "det_rope_apply", _ROPE, "_QK_NORM_ROPE_SOURCE",
               (("qkvg", "float"), ("rope_cs", "float"), ("cfg", "uint32_t"), ("scal", "float")),
               (("q_out", "bfloat16_t"), ("k_out", "bfloat16_t"), ("v_out", "bfloat16_t"), ("g_out", "float"))),
    KernelSpec("det_sdpa_ring", "det_sdpa_ring", _ROPE, "_SDPA_RING_PASS1_SOURCE",
               (("q", "bfloat16_t"), ("k_ring", "bfloat16_t"), ("v_ring", "bfloat16_t"), ("k_new", "bfloat16_t"),
                ("v_new", "bfloat16_t"), ("cfg", "uint32_t")), _PART_OUT),
    KernelSpec("det_sdpa_ring_reduce", "det_sdpa_ring_reduce", _ROPE, "_SDPA_REDUCE_SOURCE", *_REDUCE_IO),
)

# Two more shipped variants of `nax_kernels.py`: the activation pack kernel and the dense kernel for M > 16.
EXTRA_NAX_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec("det_pack_x_bf16", "det_pack_x_bf16", _NAX, "_PACK_SOURCE",
               (("x", "float"), ("cfg", "uint32_t")), (("xp", "bfloat16_t"),), (("XT", "typename", "float"),), "nax"),
    KernelSpec("det_dense_nax_bf16_tm2", "det_dense_nax_bf16_tm2", _NAX, "_dense_source(2, 16, 4, False)",
               (("xp", "bfloat16_t"), ("w", "bfloat16_t"), ("cfg", "uint32_t")), (("out", "float"),),
               (("KH", "int", "1"), ("NSG", "int", "2")), "nax"),
)

# Negative-control fixture produced by the real generator (`bad_k_step=True` path of nax_kernels.py).
NEGATIVE_FIXTURE_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec("det_dense_nax_bf16", "negctl_det_dense_nax_bf16_k32", _NAX, "_dense_source(1, 32, 4, True)",
               *_DENSE_IO, (("XT", "typename", "float"), ("KH", "int", "1"), ("NSG", "int", "2")), "nax"),
)

# SameText: (host name, constant that holds the body, inputs, outputs, needs the Philox / log header).
SAMETEXT_KERNELS: tuple[tuple[str, str, tuple, tuple, bool], ...] = (
    ("sametext_philox_raw", "_PHILOX_RAW_SOURCE", (("ctr", "uint32_t"), ("key", "uint32_t"), ("cfg", "uint32_t")),
     (("out", "uint32_t"),), True),
    ("sametext_gumbel", "_GUMBEL_SOURCE", (("rowpos", "uint32_t"), ("cfg", "uint32_t")), (("out", "float"),), True),
    ("sametext_gumbel_max", "_SAMPLER_SOURCE",
     (("logits", "float"), ("rowpos", "uint32_t"), ("cfg", "uint32_t"), ("scal", "float")),
     (("tok", "uint32_t"), ("score", "float")), True),
    ("sametext_det_linear", "_LINEAR_SOURCE",
     (("a", "float"), ("w", "float"), ("res", "float"), ("cfg", "uint32_t")), (("out", "float"),), False),
    ("sametext_det_gate", "_GATE_SOURCE", (("o", "float"), ("g", "float"), ("cfg", "uint32_t")),
     (("out", "float"),), False),
)

# ReplayProof: the four element-wise ops and the eight layer kernels, all built on `c_ref/replay_core.h`.
REPLAY_OPS: tuple[str, ...] = ("exp_det", "rsqrt_det", "recip_det", "bf16")
REPLAY_LAYER: tuple[str, ...] = ("rms", "xn", "qproj", "scores", "stats", "chunkout", "merge", "out")
# Template values of the replay layer kernels: M rows, context length L = 256 (two split-K blocks, so the merge path
# with its exp and rescale is real code and is not optimised away).
REPLAY_M = "5"
REPLAY_L = "256"

SOURCE_GENERATORS: dict[str, tuple[str, ...]] = {
    _NAX: ("_dense_source", "_sdpa_pass1_source"),
    _ROPE: (),
    _SAMETEXT: ("_metal_hex", "_log_header"),
    _REPLAY: (),
}

# Explicit contraction control: the pragma that the SameText and ReplayProof sources carry, and the clang spelling.
PRAGMA_CLANG = "#pragma clang fp contract(off)\n"
PRAGMA_METAL = "#pragma METAL fp contract(off)\n"


_SAFE_BUILTINS = {"range": range, "str": str, "int": int, "len": len, "tuple": tuple, "list": list,
                  "sorted": sorted, "ValueError": ValueError}


def _safe_expr(node: ast.AST, ns: dict, funcs: set) -> bool:
    """True when the expression only has constants, known names, `+`, tuples / lists / dicts and calls of the
    approved pure generators."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in ns
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.Add) and _safe_expr(node.left, ns, funcs) and _safe_expr(node.right, ns, funcs)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_safe_expr(e, ns, funcs) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (all(k is not None and _safe_expr(k, ns, funcs) for k in node.keys)
                and all(_safe_expr(v, ns, funcs) for v in node.values))
    if isinstance(node, ast.Call):
        return (isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords
                and all(_safe_expr(a, ns, funcs) for a in node.args))
    return False


def load_kernel_module(path: Path, functions: tuple[str, ...] = ()) -> dict:
    """Static constants and the named pure source generators of a kernel module (no import, no MLX, no GPU).

    Only assignments whose value is a constant, a known name, `+`, a tuple / list / dict or a call of one of the
    named generators are evaluated; everything else in the module is ignored."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    ns: dict = {"__builtins__": dict(_SAFE_BUILTINS)}
    funcs: set = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            node.decorator_list = []
            node.returns = None
            for arg in node.args.args:
                arg.annotation = None
            mod = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, f"<extract:{Path(path).name}:{node.name}>", "exec"), ns)  # noqa: S102 - own code
            funcs.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and _safe_expr(node.value, ns, funcs)):
            expr = ast.Expression(body=node.value)
            ast.fix_missing_locations(expr)
            ns[node.targets[0].id] = eval(compile(expr, f"<extract:{node.targets[0].id}>", "eval"), ns)  # noqa: S307
    missing = [f for f in functions if f not in funcs]
    if missing:
        raise KeyError(f"generator(s) missing in {Path(path).name}: {missing}")
    return {k: v for k, v in ns.items() if k != "__builtins__"}


def resolve_origin(label: str, package_dir: Path) -> Path:
    prefix = "zeroulp/"
    if not label.startswith(prefix):
        raise ValueError(label)
    return Path(package_dir) / label[len(prefix):]


def kernel_body(spec: KernelSpec, env: dict) -> str:
    m = re.fullmatch(r"(\w+)\((.*)\)", spec.source_ref)
    if m:
        args = [ast.literal_eval(a.strip()) for a in m.group(2).split(",") if a.strip()]
        return env[m.group(1)](*args)
    return env[spec.source_ref]


def wrap_kernel(spec: KernelSpec, body: str, header_text: str) -> str:
    """Wrap a kernel body like `mx.fast.metal_kernel` (template + explicit host-name instantiation)."""
    lines = ["// AIR-Cert: extracted from " + spec.origin + " (" + spec.source_ref + ")",
             "// Wrapped like mlx.core.fast.metal_kernel; generated text, do not edit."]
    lines.append(header_text.rstrip("\n"))
    lines.append("#ifndef AIRCERT_BF16\n#define AIRCERT_BF16\ntypedef bfloat bfloat16_t;   // as in MLX for Metal >= 3.1\n#endif")
    lines.append("")
    tparams = [f"typename {n}" if k == "typename" else f"int {n}" for n, k, _v in spec.template]
    params = []
    idx = 0
    for name, typ in spec.inputs:
        params.append(f"  const device {typ}* {name} [[buffer({idx})]]")
        idx += 1
    for name, typ in spec.outputs:
        params.append(f"  device {typ}* {name} [[buffer({idx})]]")
        idx += 1
    for attr, typ in _THREAD_ATTRS:
        if re.search(r"\b" + attr + r"\b", body):
            params.append(f"  {typ} {attr} [[{attr}]]")
    fn = ("aircert_" + spec.host_name) if tparams else spec.host_name
    if tparams:
        lines.append("template <" + ", ".join(tparams) + ">")
    lines.append(f"[[kernel]] void {fn}(")
    lines.append(",\n".join(params) + ") {")
    lines.append(body.rstrip("\n"))
    lines.append("}")
    if tparams:
        targs = ", ".join(v for _n, _k, v in spec.template)
        lines.append(f'template [[host_name("{spec.host_name}")]] [[kernel]] decltype({fn}<{targs}>) {fn}<{targs}>;')
    return "\n".join(lines) + "\n"


def _header_for(spec: KernelSpec, envs: dict) -> str:
    if spec.header == "nax":
        return envs[_NAX]["_HDR"].strip("\n") + "\n"
    return _MLX_DEFAULT_HEADER


# --------------------------------------------------------------------------------------
# Source-derived expectations (static analysis of the Metal text, independent of the compiler)
# --------------------------------------------------------------------------------------
def _balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index of the closing character that matches `text[start] == open_ch`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced brackets in the Metal text")


_FUNC_DEF_RE = re.compile(r"^(?:DET_INLINE|inline)\s+[^\n(]*?\b(\w+)\s*\(", re.M)
_KERNEL_DEF_RE = re.compile(r"\[\[kernel\]\] void (\w+)\(")
_ALIAS_RE = re.compile(r"^#define (DET_[A-Z0-9]+_SEL) ([\w:]+)\s*$", re.M)


def _function_bodies(text: str) -> dict:
    out = {}
    for m in _FUNC_DEF_RE.finditer(text):
        close = _balanced(text, m.end() - 1, "(", ")")
        brace = text.find("{", close)
        semi = text.find(";", close)
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        out[m.group(1)] = text[brace + 1:_balanced(text, brace, "{", "}")]
    return out


def kernel_body_text(text: str) -> str:
    """Body of the (first) `[[kernel]]` function of a Metal text."""
    m = _KERNEL_DEF_RE.search(text)
    close = _balanced(text, m.end() - 1, "(", ")")
    brace = text.find("{", close)
    return text[brace + 1:_balanced(text, brace, "{", "}")]


def static_fma_sites(text: str) -> tuple[int, int]:
    """(low, high) = number of explicit fma sites of a kernel in the source: `DET_FMA(` and `metal::fma(` in the
    kernel body plus in every (recursively) called helper function; a loop counts once (no unrolling).

    low:  every helper function counted once (the compiler may keep it as one function);
    high: counted once per call site (the compiler may inline every call site).
    The fma count in the AIR must lie in between; for kernels without a helper that is called several times
    low == high."""
    funcs = _function_bodies(text)
    alias = dict(_ALIAS_RE.findall(text))

    def prep(body: str) -> str:
        for a, target in alias.items():
            body = body.replace(a + "(", target + "(")
        return body

    def callees(body: str) -> dict:
        return {name: len(re.findall(r"(?<![\w:])" + re.escape(name) + r"\s*\(", body)) for name in funcs
                if re.search(r"(?<![\w:])" + re.escape(name) + r"\s*\(", body)}

    memo: dict = {}

    def upper(body: str, stack: tuple = ()) -> int:
        body = prep(body)
        n = body.count("DET_FMA(") + body.count("metal::fma(")
        for name, calls in callees(body).items():
            if name not in stack:
                if name not in memo:
                    memo[name] = upper(funcs[name], stack + (name,))
                n += calls * memo[name]
        return n

    seen: set = set()

    def lower(body: str, stack: tuple = ()) -> int:
        body = prep(body)
        n = body.count("DET_FMA(") + body.count("metal::fma(")
        for name in callees(body):
            if name not in stack and name not in seen:
                seen.add(name)
                n += lower(funcs[name], stack + (name,))
        return n

    kb = kernel_body_text(text)
    return lower(kb), upper(kb)


def sametext_expected(text: str) -> dict:
    """Expected reduction structure of a SameText kernel, derived from its source.

    Every `st_gumbel` call site holds two `st_log`; every `st_log` ends in exactly one fixed fadd chain
    `hi + (f + (s1 + s2))` (5 leaves, depth 3 in the AIR). A `threadgroup_barrier` in the source needs a barrier in
    the AIR."""
    body = kernel_body_text(text)
    exp: dict = {}
    n_log = 2 * body.count("st_gumbel(")
    if n_log:
        exp["fixed_trees"] = {"other:5:3": n_log}
    n_bar = body.count("threadgroup_barrier(")
    if n_bar:
        exp["barriers"] = {"wg_barrier": n_bar}
    return exp


@dataclass(frozen=True)
class Policy:
    """Rules beyond the generic fast-math / reduction checks (the SameText and ReplayProof kernels use them)."""

    expected: dict = field(default_factory=dict)   # expectation for `analyze_air`
    check_native: bool = False                     # no exp / log / sqrt / ... library call
    allow_native: tuple = ()                       # call prefixes that stay allowed (e.g. the precise exp of the gate)
    check_fdiv: bool = False                       # no floating-point division
    expected_fma: tuple | None = None              # (low, high) number of llvm.fma / air.fma calls; None = not pinned
    check_latent: bool = False                     # the default mode must compile like `-ffp-contract=off`


@dataclass(frozen=True)
class Kernel:
    """One certified kernel: wrapped Metal text, module, policy and the text variant with the clang pragma."""

    spec: KernelSpec
    module: str
    text: str
    policy: Policy
    alt_text: dict = field(default_factory=dict)

    @property
    def host_name(self) -> str:
        return self.spec.host_name


def build_kernels(package_dir: Path = PACKAGE_DIR) -> dict:
    """All 26 shipped Metal kernels of the four GPU modules (host name -> Kernel). Pure: no import of MLX, no GPU."""
    package_dir = Path(package_dir)
    root = package_dir.parent
    envs = {label: load_kernel_module(resolve_origin(label, package_dir), funcs)
            for label, funcs in SOURCE_GENERATORS.items()}
    kernels: dict = {}
    # nax_kernels + rope_ring: the 7 base kernels
    for spec in KERNEL_SPECS:
        module = "nax_kernels" if spec.origin == _NAX else "rope_ring"
        text = wrap_kernel(spec, kernel_body(spec, envs[spec.origin]), _header_for(spec, envs))
        kernels[spec.host_name] = Kernel(spec, module, text, Policy(expected=EXPECTED.get(spec.host_name, {})))
    # nax_kernels: the two further shipped variants
    for spec in EXTRA_NAX_SPECS:
        text = wrap_kernel(spec, kernel_body(spec, envs[_NAX]), _header_for(spec, envs))
        exp = EXPECTED["det_dense_nax_bf16"] if spec.host_name == "det_dense_nax_bf16_tm2" else {}
        kernels[spec.host_name] = Kernel(spec, "nax_kernels", text, Policy(expected=exp))
    # sametext
    st = envs[_SAMETEXT]
    for host, src_name, ins, outs, with_header in SAMETEXT_KERNELS:
        spec = KernelSpec(host, host, _SAMETEXT, src_name, ins, outs, (), "mlx_default")
        text = wrap_kernel(spec, st[src_name], _MLX_DEFAULT_HEADER + (st["_HEADER"] if with_header else ""))
        gate = host == "sametext_det_gate"
        kernels[host] = Kernel(spec, "sametext", text,
                               Policy(expected=sametext_expected(text), check_native=True,
                                      allow_native=("air.exp.", "llvm.exp.") if gate else (), check_fdiv=not gate,
                                      expected_fma=static_fma_sites(text), check_latent=True))
    # replay_proof + the real c_ref/replay_core.h
    rp = envs[_REPLAY]
    core = (root / _REPLAY_CORE).read_text(encoding="utf-8")

    def header(pragma: str = "") -> str:
        return _MLX_DEFAULT_HEADER + pragma + rp["METAL_PREFIX"] + rp["SELECT"]["det"] + core

    def add_replay(host: str, ins: tuple, outs: tuple, tpl: tuple, body: str) -> None:
        spec = KernelSpec(host, host, _REPLAY, _REPLAY_CORE, ins, outs, tpl, "mlx_default")
        text = wrap_kernel(spec, body, header())
        alt = {"pragma_clang": wrap_kernel(spec, body, header(PRAGMA_CLANG))}
        kernels[host] = Kernel(spec, "replay_proof", text,
                               Policy(check_native=True, check_fdiv=True, expected_fma=static_fma_sites(text),
                                      check_latent=True), alt)

    for op in REPLAY_OPS:
        body = "uint i = thread_position_in_grid.x; if (i >= (uint)N) return; y[i] = %s;" % rp["_OPS"][op]
        add_replay(f"replay_op_{op}_det", (("x", "float"),), (("y", "float"),), (("N", "int", "1048576"),), body)
    for name in REPLAY_LAYER:
        ins_n, outs_n, body = rp["_LAYER"][name]
        add_replay(f"replay_{name}_det", tuple((n, "float") for n in ins_n), tuple((n, "float") for n in outs_n),
                   (("M", "int", REPLAY_M), ("L", "int", REPLAY_L)), body)
    return kernels


def extract_sources(package_dir: Path = PACKAGE_DIR) -> dict:
    """Wrapped `.metal` text of all 26 kernels (+ the negative-control fixture), keyed by file stem.

    Pure: no import of MLX, no GPU, no files written. Running it twice yields byte-identical text."""
    package_dir = Path(package_dir)
    files = {}
    kernels = build_kernels(package_dir)
    for host, k in kernels.items():
        files[k.spec.file_stem] = {"spec": k.spec, "module": k.module, "text": k.text,
                                   "sha256": sha256_bytes(k.text.encode("utf-8"))}
    env = load_kernel_module(resolve_origin(_NAX, package_dir), SOURCE_GENERATORS[_NAX])
    for spec in NEGATIVE_FIXTURE_SPECS:
        text = wrap_kernel(spec, kernel_body(spec, env), _header_for(spec, {_NAX: env}))
        files[spec.file_stem] = {"spec": spec, "module": "nax_kernels", "text": text,
                                 "sha256": sha256_bytes(text.encode("utf-8"))}
    return {"origins_sha256": origin_hashes(package_dir), "files": files, "kernels": kernels}


def origin_hashes(package_dir: Path = PACKAGE_DIR) -> dict:
    """SHA-256 of the source files every kernel text is extracted from (provenance)."""
    package_dir = Path(package_dir)
    labels = (_NAX, _ROPE, _SAMETEXT, _REPLAY)
    out = {label: sha256_file(resolve_origin(label, package_dir)) for label in labels}
    out[_REPLAY_CORE] = sha256_file(package_dir.parent / _REPLAY_CORE)
    return out


def write_extraction(out_dir: Path, package_dir: Path = PACKAGE_DIR) -> dict:
    """Write one `.metal` file per kernel into `out_dir`; return the logical manifest (no local paths)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = extract_sources(package_dir)
    files = {}
    for stem, item in ext["files"].items():
        (out_dir / f"{stem}.metal").write_text(item["text"], encoding="utf-8")
        spec = item["spec"]
        files[stem] = {"host_name": spec.host_name, "module": item["module"], "file": f"{stem}.metal",
                       "origin": spec.origin, "source_ref": spec.source_ref, "template": [list(t) for t in spec.template],
                       "sha256": item["sha256"]}
    manifest = {"schema": "aircert-extraction/1", "origins_sha256": ext["origins_sha256"], "files": files}
    (out_dir / "EXTRACTION.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


# ======================================================================================
# helpers
# ======================================================================================


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def public(obj):
    """Drop private (`_`-prefixed) analysis fields before export."""
    if isinstance(obj, dict):
        return {k: public(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [public(v) for v in obj]
    return obj


_PRIVATE_PATTERNS = ("/Us" + "ers/", "/private/", "/var/folders/", "/tmp/", "/home/", "~/")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")


def private_hits(text: str) -> list[str]:
    """Local paths, the user name, the home directory or e-mail addresses found in an exported text."""
    hits = [p for p in _PRIVATE_PATTERNS if p in text]
    home = os.path.expanduser("~")
    if len(home) > 3 and home in text:
        hits.append("<home>")
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = ""
    if len(user) >= 3 and re.search(r"\b" + re.escape(user) + r"\b", text):
        hits.append("<user>")
    hits += ["<email>" for _ in _EMAIL_RE.findall(text)]
    return hits


# ======================================================================================
# 2. Compilation (CPU only: the Metal front end never touches the GPU)
# ======================================================================================
_PATH_IN_QUOTES_RE = re.compile(r"([\"'])/[^\"']*/([^/\"']+\.metal)\1")


def metal_toolchain() -> dict:
    """Compiler identity without the local install directory."""
    r = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True, text=True, timeout=120)
    lines = (r.stdout + r.stderr).splitlines()
    version = next((ln.strip() for ln in lines if ln.startswith("Apple metal version")), "unknown")
    target = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("Target:")), "unknown")
    return {"version": version, "target": target}


def compile_command(src: Path, out_ll: Path, flags: tuple[str, ...] = COMPILE_FLAGS) -> list[str]:
    return ["xcrun", "-sdk", "macosx", "metal", *flags, "-S", "-emit-llvm", str(src), "-o", str(out_ll)]


def canonicalize_air(text: str) -> str:
    """Neutralise the only path-dependent strings of AIR.

    Measured on metalfe-32023.922: `; ModuleID`, `source_filename` and `!air.source_file_name` carry the absolute
    input path; nothing else in the module does. They are replaced by `<src>/<file name>`."""
    return _PATH_IN_QUOTES_RE.sub(lambda m: f"{m.group(1)}<src>/{m.group(2)}{m.group(1)}", text)


def scrub_paths(text: str) -> str:
    out = canonicalize_air(text)
    return re.sub(r"(?:/[^\s:'\"]+)+/([^/\s:'\"]+\.(?:metal|ll|h))", r"<src>/\1", out)


def compile_source(text: str, file_name: str, flags: tuple[str, ...] = COMPILE_FLAGS, timeout: int = 600) -> dict:
    """Compile Metal source text in a fresh private temp directory; return rc, diagnostics and canonical AIR."""
    with tempfile.TemporaryDirectory(prefix="aircert_") as td:
        src = Path(td) / file_name
        src.write_text(text, encoding="utf-8")
        out = Path(td) / (Path(file_name).stem + ".ll")
        r = subprocess.run(compile_command(src, out, flags), capture_output=True, text=True, timeout=timeout)
        air = canonicalize_air(out.read_text(encoding="utf-8")) if r.returncode == 0 and out.exists() else ""
    stderr = scrub_paths(r.stderr)
    return {"rc": int(r.returncode), "warnings": sum(1 for ln in stderr.splitlines() if ": warning:" in ln),
            "errors": sum(1 for ln in stderr.splitlines() if ": error:" in ln), "stderr_tail": stderr[-1500:],
            "air": air, "flags": list(flags)}



# ======================================================================================
# 3. AIR / LLVM-IR parser
# ======================================================================================
_DEFINE_NAME_RE = re.compile(r"@(\"[^\"]+\"|[\w.$-]+)\(")
_BLOCK_RE = re.compile(r"^([\w.$-]+):(?:\s|$)")
_RESULT_RE = re.compile(r"^\s*(%[\w.$-]+)\s*=\s*(.*)$")
_CALLEE_RE = re.compile(r"\bcall\b[^@]*@([\w.$-]+)\(")
_ATTR_GROUP_RE = re.compile(r"^attributes #(\d+) = \{(.*)\}\s*$")
_META_RE = re.compile(r"^!([\w.]+) = (.*)$")
_VALUE_RE = re.compile(r"%[\w.$-]+")
_FMF_SET = frozenset(FORBIDDEN_FMF)


@dataclass
class Instr:
    line: int                 # 1-based line number in the (canonical) AIR file
    text: str
    result: str | None
    opcode: str
    block: int                # block index inside the function (0 = entry)
    fmf: tuple[str, ...] = ()
    callee: str | None = None


@dataclass
class Function:
    name: str
    line: int
    attr_groups: tuple[str, ...]
    blocks: list[str] = field(default_factory=list)
    instrs: list[Instr] = field(default_factory=list)
    succ: dict = field(default_factory=dict)          # block index -> set of successor block indices
    _defs: dict | None = None
    _loops: list | None = None

    def defs(self) -> dict:
        if self._defs is None:
            self._defs = {i.result: i for i in self.instrs if i.result}
        return self._defs


@dataclass
class Module:
    text: str
    lines: list[str]
    functions: dict
    kernels: list[str]
    compile_options: list[str]
    attr_groups: dict
    declares: list[tuple[int, str]]


def _parse_instr(line_no: int, raw: str, block: int) -> Instr:
    s = raw.strip()
    m = _RESULT_RE.match(raw)
    result, rhs = (m.group(1), m.group(2)) if m else (None, s)
    toks = rhs.split()
    k = 0
    while k < len(toks) and toks[k] in ("tail", "musttail", "notail"):
        k += 1
    opcode = toks[k] if k < len(toks) else ""
    fmf: list[str] = []
    if opcode in FP_OPCODES:
        j = k + 1
        while j < len(toks) and toks[j] in _FMF_SET:
            fmf.append(toks[j])
            j += 1
    callee = None
    if opcode == "call":
        cm = _CALLEE_RE.search(rhs)
        callee = cm.group(1) if cm else None
    return Instr(line_no, s, result, opcode, block, tuple(fmf), callee)


def parse_air(text: str) -> Module:
    lines = text.splitlines()
    functions: dict = {}
    declares: list = []
    attr_groups: dict = {}
    meta: dict = {}
    named_meta: dict = {}
    cur: Function | None = None
    label_index: dict = {}
    edges: list = []
    for idx, raw in enumerate(lines, start=1):
        if cur is None:
            if raw.startswith("define "):
                m = _DEFINE_NAME_RE.search(raw)
                name = m.group(1).strip('"') if m else f"<anon{idx}>"
                groups = tuple(re.findall(r"#(\d+)", raw.rsplit(")", 1)[-1]))
                cur = Function(name=name, line=idx, attr_groups=groups, blocks=["<entry>"])
                label_index, edges = {}, []
            elif raw.startswith("declare "):
                m = _DEFINE_NAME_RE.search(raw)
                if m:
                    declares.append((idx, m.group(1).strip('"')))
            else:
                am = _ATTR_GROUP_RE.match(raw)
                if am:
                    attr_groups[am.group(1)] = am.group(2).strip()
                mm = _META_RE.match(raw)
                if mm:
                    (meta if mm.group(1)[0].isdigit() else named_meta)[mm.group(1)] = mm.group(2)
            continue
        if raw.startswith("}"):
            for blk in range(len(cur.blocks)):
                cur.succ[blk] = set()
            for blk, tgt in edges:
                if tgt in label_index:
                    cur.succ[blk].add(label_index[tgt])
            functions[cur.name] = cur
            cur = None
            continue
        if not raw.strip() or raw.lstrip().startswith(";"):
            continue
        bm = _BLOCK_RE.match(raw)
        if bm:
            cur.blocks.append(bm.group(1))
            label_index[bm.group(1)] = len(cur.blocks) - 1
            continue
        ins = _parse_instr(idx, raw, len(cur.blocks) - 1)
        cur.instrs.append(ins)
        if "label %" in raw:
            for tgt in re.findall(r"label %([\w.$-]+)", raw):
                edges.append((ins.block, tgt))
    kernels: list[str] = []
    for ref in re.findall(r"!(\d+)", named_meta.get("air.kernel", "")):
        m = re.search(r"@([\w.$-]+)", meta.get(ref, ""))
        if m:
            kernels.append(m.group(1))
    options: list[str] = []
    for ref in re.findall(r"!(\d+)", named_meta.get("air.compile_options", "")):
        options += re.findall(r"!\"([^\"]+)\"", meta.get(ref, ""))
    return Module(text, lines, functions, kernels, options, attr_groups, declares)


def reachable(mod: Module, root: str) -> list[str]:
    """The kernel plus every function it (transitively) calls that is defined in the module."""
    seen: list[str] = []
    stack = [root]
    while stack:
        f = stack.pop()
        if f in seen or f not in mod.functions:
            continue
        seen.append(f)
        stack.extend(i.callee for i in mod.functions[f].instrs if i.callee and i.callee in mod.functions)
    return seen


def loops_of(fn: Function) -> list[dict]:
    """Natural loops (back edge u -> h with h dominating u), computed on the real CFG."""
    if fn._loops is not None:
        return fn._loops
    n = len(fn.blocks)
    preds: dict = {b: set() for b in range(n)}
    for b, ss in fn.succ.items():
        for s in ss:
            preds[s].add(b)
    seen, stack = {0}, [0]
    while stack:
        b = stack.pop()
        for s in fn.succ.get(b, ()):
            if s not in seen:
                seen.add(s)
                stack.append(s)
    allb = set(seen)
    dom = {b: (set(allb) if b else {0}) for b in allb}
    changed = True
    while changed:
        changed = False
        for b in sorted(allb):
            if b == 0:
                continue
            ps = [dom[p] for p in preds[b] if p in allb]
            new = set.intersection(*ps) | {b} if ps else {b}
            if new != dom[b]:
                dom[b], changed = new, True
    first_line = {}
    for ins in fn.instrs:
        first_line.setdefault(ins.block, ins.line)
    loops = []
    for u in sorted(allb):
        for h in sorted(fn.succ.get(u, ())):
            if h in dom[u]:
                body, stack = {h, u}, ([u] if u != h else [])
                while stack:
                    b = stack.pop()
                    for p in preds[b]:
                        if p not in body and p in allb:
                            body.add(p)
                            stack.append(p)
                loops.append({"header": h, "latch": u, "blocks": body, "line": first_line.get(h, 0)})
    fn._loops = loops
    return loops


def _diag(rule: str, fn: str, ins: Instr | None, detail: str) -> dict:
    return {"rule": rule, "function": fn, "line": ins.line if ins else 0,
            "instr": (ins.text[:220] if ins else ""), "detail": detail}


def _operands(ins: Instr, after: str) -> list[str]:
    return _VALUE_RE.findall(ins.text.split(after, 1)[1]) if after in ins.text else []


def _resolve(defs: dict, v: str) -> str:
    """Follow value-preserving `freeze` / `bitcast` / `zext` / `sext` back to the original SSA value."""
    for _ in range(64):
        d = defs.get(v)
        if d is None or d.opcode not in ("freeze", "bitcast", "zext", "sext"):
            return v
        ops = _operands(d, d.opcode)
        if not ops:
            return v
        v = ops[0]
    return v


# ======================================================================================
# 4. Checks: fast math, forbidden intrinsics, compile options, op statistics
# ======================================================================================


def check_fast_math(mod: Module, fns: list[str]) -> dict:
    diags: list = []
    fmf_count = fast_intr = fmuladd = 0
    by_flag: dict = {}
    for fn in fns:
        for ins in mod.functions[fn].instrs:
            if ins.fmf:
                fmf_count += 1
                for flag in ins.fmf:
                    by_flag[flag] = by_flag.get(flag, 0) + 1
                diags.append(_diag("fast_math_flag", fn, ins, f"{ins.opcode} carries '{' '.join(ins.fmf)}'"))
            if ins.callee and ins.callee.startswith("air.fast_"):
                fast_intr += 1
                diags.append(_diag("air_fast_intrinsic", fn, ins, f"call of {ins.callee}"))
            elif ins.callee and ins.callee.startswith("llvm.fmuladd."):
                fmuladd += 1
                diags.append(_diag("implicit_contraction", fn, ins, f"call of {ins.callee}"))
    attr_bad = 0
    for g in sorted({g for fn in fns for g in mod.functions[fn].attr_groups}):
        for bad in FORBIDDEN_FN_ATTRS:
            if bad in mod.attr_groups.get(g, ""):
                attr_bad += 1
                ln = next((i for i, t in enumerate(mod.lines, start=1) if t.startswith(f"attributes #{g} =")), 0)
                diags.append({"rule": "fast_math_fn_attribute", "function": fns[0] if fns else "", "line": ln,
                              "instr": f"attributes #{g}", "detail": bad})
    declared = [(ln, n) for ln, n in mod.declares if n.startswith(FORBIDDEN_INTRINSIC_PREFIXES)]
    opt_enable = "air.compile.fast_math_enable" in mod.compile_options
    opt_disable = "air.compile.fast_math_disable" in mod.compile_options
    if opt_enable or not opt_disable:
        ln = next((i for i, t in enumerate(mod.lines, start=1) if "air.compile.fast_math_" in t), 0)
        diags.append({"rule": "compile_option_fast_math", "function": "<module>", "line": ln,
                      "instr": mod.lines[ln - 1][:220] if ln else "!air.compile_options",
                      "detail": "module compiled with fast math enabled" if opt_enable else "fast_math_disable missing"})
    return {
        "fmf_flagged_instructions": fmf_count,
        "fmf_by_flag": dict(sorted(by_flag.items())),
        "air_fast_intrinsic_calls": fast_intr,
        "fmuladd_calls": fmuladd,
        "forbidden_declarations": len(declared),
        "fast_math_fn_attributes": attr_bad,
        "compile_option_fast_math": "enable" if opt_enable else ("disable" if opt_disable else "missing"),
        "compile_options": sorted(mod.compile_options),
        "diagnostics": diags,
    }


def op_stats(mod: Module, fns: list[str]) -> dict:
    ops: dict = {}
    calls: dict = {}
    for fn in fns:
        for ins in mod.functions[fn].instrs:
            if ins.opcode in ("fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg"):
                ops[ins.opcode] = ops.get(ins.opcode, 0) + 1
            c = ins.callee or ""
            if c.startswith(("air.", "llvm.", "__tensorops")) and not c.startswith("llvm.lifetime"):
                calls[c] = calls.get(c, 0) + 1
    return {"fp_ops": dict(sorted(ops.items())), "intrinsic_calls": dict(sorted(calls.items()))}


# ======================================================================================
# 5. Metal 4 NAX (`mpp::tensor_ops::matmul2d`) analysis
# ======================================================================================
# Measured live (metalfe-32023.922): `relaxed_precision` is encoded in THREE independent places:
#   (1) the descriptor constant `{ i32 M, i32 N, i32 K, i8 transpose_left, i8 transpose_right, i8 relaxed, i32 mode }`,
#   (2) the Itanium mangling `matmul2d_descriptorELi16ELi32ELi16ELb0ELb1ELb<relaxed>ELNS..4modeE1`,
#   (3) the leading arguments of every `__tensorops_impl_matmul2d_op_*` call (`i8 <relaxed>` is the 7th).
# The K step of the dense chain is visible as loop structure: K step 16 -> every NAX run accumulates straight into
# the destination tensor (no fadd merge in the K loop, loop stride 16 * U = 64); K step 32 -> runs go into a
# temporary destination tensor that is merged with `C += D` fadds (2 runs per merge, stride 128).
_DESC_GLOBAL_RE = re.compile(
    r"^@(\S+) = .*constant %\"struct\.mpp::tensor_ops::matmul2d_descriptor\" "
    r"\{ i32 (\d+), i32 (\d+), i32 (\d+), i8 (\d+), i8 (\d+), i8 (\d+), i32 (\d+) \}")
_TOPS_ARGS_RE = re.compile(
    r"@__tensorops_impl_matmul2d_op_(\w+)\(i32 (?:noundef )?(-?\d+), i32 (\d+), i32 (\d+), i32 (\d+), "
    r"i8 (\d+), i8 (\d+), i8 (\d+), i32 (\d+)")
_MANGLED_RE = re.compile(r"matmul2d_descriptorELi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])ELb([01])ELNS\w+?4modeE(\d+)")
_RUN_PREFIX = "__tensorops_impl_matmul2d_op_run_"
_GEP_BUF_RE = re.compile(r"cooperative_tensor_get_element_pointer\(i32 noundef (\d+),.*?i8\* noundef nonnull (%[\w.$-]+), i16")


def _run_args(ins: Instr) -> list[str]:
    tail = ins.text.split("@" + (ins.callee or ""), 1)[-1]
    return _VALUE_RE.findall(tail)


def _k_loop(mod: Module, fn: str, k_desc: int | None) -> dict | None:
    f = mod.functions[fn]
    defs = f.defs()
    runs = [i for i in f.instrs if i.callee and i.callee.startswith(_RUN_PREFIX)]
    if not runs:
        return None
    cand = [lp for lp in loops_of(f) if any(r.block in lp["blocks"] for r in runs)]
    if not cand:
        return {"function": fn, "runs_in_k_loop": 0, "k_loop_stride": None, "merge_fadds": 0, "run_dest_tensors": 0,
                "k_step_effective": None, "descriptor_k": k_desc, "k_loop_header_line": 0, "_ins": runs[0]}
    lp = max(cand, key=lambda x: (len(x["blocks"]), -x["header"]))
    in_loop = [i for i in f.instrs if i.block in lp["blocks"]]
    runs_in = [i for i in in_loop if i.callee and i.callee.startswith(_RUN_PREFIX)]
    stride, header_ins = None, None
    for ins in in_loop:
        if ins.block != lp["header"] or ins.opcode != "phi" or " i32 " not in ins.text:
            continue
        header_ins = header_ins or ins
        for v in _operands(ins, "phi"):
            d = defs.get(v)
            if d is not None and d.opcode == "add":
                am = re.search(r"add (?:nuw )?(?:nsw )?i32 " + re.escape(ins.result) + r", (-?\d+)$", d.text)
                if am:
                    stride, header_ins = int(am.group(1)), ins
        if stride is not None:
            break
    bufs_of_ptr = {}
    for ins in f.instrs:
        gm = _GEP_BUF_RE.search(ins.text)
        if gm and ins.result:
            bufs_of_ptr[ins.result] = (int(gm.group(1)), gm.group(2))
    dest = set()
    for r in runs_in:
        args = _run_args(r)
        if len(args) >= 4 and args[3] in bufs_of_ptr:
            dest.add(bufs_of_ptr[args[3]][1])

    def coop_dest_buf(v: str):
        d = defs.get(_resolve(defs, v))
        if d is None or d.opcode != "load":
            return None
        ptrs = _operands(d, "load")
        b = bufs_of_ptr.get(_resolve(defs, ptrs[-1])) if ptrs else None
        return b[1] if b and b[0] == 2 else None

    merges = []
    for ins in in_loop:
        if ins.opcode == "fadd":
            ops = _operands(ins, "fadd")
            if len(ops) == 2:
                b0, b1 = coop_dest_buf(ops[0]), coop_dest_buf(ops[1])
                if b0 and b1 and b0 != b1:
                    merges.append(ins)
    if k_desc is None:
        k_eff = None
    elif not merges:
        k_eff = k_desc
    else:
        k_eff = k_desc * len(runs_in) // len(merges)
    return {"function": fn, "runs_in_k_loop": len(runs_in), "k_loop_stride": stride, "merge_fadds": len(merges),
            "run_dest_tensors": len(dest), "k_step_effective": k_eff, "descriptor_k": k_desc,
            "k_loop_header_line": header_ins.line if header_ins else lp["line"],
            "_ins": merges[0] if merges else header_ins}


def nax_analysis(mod: Module, fns: list[str]) -> dict:
    """Relaxed-precision evidence (3 encodings) and the effective K step of the NAX accumulation chain."""
    descs, desc_lines = [], []
    for n, ln in enumerate(mod.lines, start=1):
        m = _DESC_GLOBAL_RE.match(ln)
        if m:
            d = {"M": int(m.group(2)), "N": int(m.group(3)), "K": int(m.group(4)),
                 "transpose_left": int(m.group(5)), "transpose_right": int(m.group(6)),
                 "relaxed_precision": int(m.group(7)), "mode": int(m.group(8))}
            descs.append(d)
            desc_lines.append((n, d))
    uniq = sorted({canonical_json(d): d for d in descs}.values(), key=canonical_json)
    call_relaxed: dict = {}
    run_kinds: dict = {}
    diags: list = []
    for n, d in desc_lines:
        if d["relaxed_precision"] != 0:
            diags.append({"rule": "nax_relaxed_precision", "function": "<module>", "line": n,
                          "instr": mod.lines[n - 1][:220], "detail": "descriptor constant: relaxed_precision = 1"})
    for fn in fns:
        for ins in mod.functions[fn].instrs:
            if not (ins.callee and ins.callee.startswith("__tensorops_impl_matmul2d_op_")):
                continue
            m = _TOPS_ARGS_RE.search(ins.text)
            if m:
                rv = int(m.group(8))
                call_relaxed[rv] = call_relaxed.get(rv, 0) + 1
                if rv != 0 and sum(1 for x in diags if x["detail"].startswith("tensorops")) < 2:
                    diags.append(_diag("nax_relaxed_precision", fn, ins, "tensorops call argument: relaxed_precision = 1"))
            if ins.callee.startswith(_RUN_PREFIX):
                kind = ins.callee[len(_RUN_PREFIX):]
                run_kinds[kind] = run_kinds.get(kind, 0) + 1
    mangled = sorted({int(m.group(6)) for m in _MANGLED_RE.finditer(mod.text)})
    if 1 in mangled:
        n = next((i for i, t in enumerate(mod.lines, start=1)
                  if any(mm.group(6) == "1" for mm in _MANGLED_RE.finditer(t))), 0)
        diags.append({"rule": "nax_relaxed_precision", "function": "<module>", "line": n,
                      "instr": mod.lines[n - 1][:220] if n else "", "detail": "Itanium mangling: ELb1 (relaxed_precision = 1)"})
    ks = sorted({d["K"] for d in descs})
    k_desc = ks[0] if len(ks) == 1 else None
    k_loops = [k for k in (_k_loop(mod, fn, k_desc) for fn in fns) if k is not None]
    return {
        "descriptors": uniq,
        "relaxed_in_descriptor": sorted({d["relaxed_precision"] for d in descs}),
        "relaxed_in_call_args": {str(k): v for k, v in sorted(call_relaxed.items())},
        "relaxed_in_mangling": mangled,
        "run_kinds": dict(sorted(run_kinds.items())),
        "k_loops": k_loops,
        "diagnostics": diags,
    }


def nax_strict(nax: dict) -> bool:
    """True iff NAX calls exist and all three encodings say relaxed_precision = 0."""
    return (bool(nax["descriptors"]) and nax["relaxed_in_descriptor"] == [0] and nax["relaxed_in_mangling"] == [0]
            and set(nax["relaxed_in_call_args"]) == {"0"})


# ======================================================================================
# 6. Reduction graph: SIMD butterflies, threadgroup stride trees, fixed fadd trees
# ======================================================================================
_SHUFFLE_XOR_RE = re.compile(r"@air\.simd_shuffle_xor\.(\w+)\(\w+ (%[\w.$-]+), i16 (-?\d+)\)")
_COMBINE_CALLS = {"air.fmax.f32": "fmax", "air.fmin.f32": "fmin", "air.fast_fmax.f32": "fmax",
                  "air.fast_fmin.f32": "fmin"}
_GEP_ARRAY_RE = re.compile(r"getelementptr inbounds \[(\d+) x float\], \[\d+ x float\]\* (%[\w.$-]+), i64 0, i64 (%[\w.$-]+|\d+)")


def tree_sum_shape(n: int) -> str:
    """Shape of Lean `treeSum n` (top-down halving over 2^n leaves)."""
    return "L" if n == 0 else "(" + tree_sum_shape(n - 1) + "+" + tree_sum_shape(n - 1) + ")"


def stride_loop_shape(n: int) -> str:
    """Shape produced by Lean `strideLoop n` (bottom-up pairwise passes); Lean proves it equals `treeSum n`."""
    xs = ["L"] * (2 ** n)
    for _ in range(n):
        xs = ["(" + xs[i] + "+" + xs[i + 1] + ")" for i in range(0, len(xs), 2)]
    return xs[0]


def butterfly_shape(masks) -> str:
    """Expression shape every lane holds after an xor butterfly over 32 lanes (fadd taken as commutative)."""
    expr = ["L"] * 32
    for mk in masks:
        expr = ["(" + "+".join(sorted((expr[i], expr[i ^ mk]))) + ")" for i in range(32)]
    return expr[0]


def butterfly_lanes(masks) -> int:
    """Number of distinct lanes that reach lane 0 through the butterfly."""
    span = {0}
    for mk in masks:
        span |= {i ^ mk for i in span}
    return len(span)


def _tree(defs: dict, v: str, excluded: set, depth: int = 0):
    """Expression tree of fadds rooted at value v: ('leaf', value) or ('add', left, right)."""
    v = _resolve(defs, v)
    d = defs.get(v)
    if d is None or d.opcode != "fadd" or d.result in excluded or depth > 64:
        return ("leaf", v)
    ops = _operands(d, "fadd")
    if len(ops) == 2:
        return ("add", _tree(defs, ops[0], excluded, depth + 1), _tree(defs, ops[1], excluded, depth + 1))
    if len(ops) == 1:   # one constant operand: the constant is a leaf
        return ("add", _tree(defs, ops[0], excluded, depth + 1), ("leaf", "<const>"))
    return ("leaf", v)


def _shape(t) -> tuple[str, int, int]:
    if t[0] == "leaf":
        return "L", 1, 0
    a, b = sorted((_shape(t[1]), _shape(t[2])))
    return "(" + a[0] + "+" + b[0] + ")", a[1] + b[1], 1 + max(a[2], b[2])


def _leaves(t) -> list:
    return [t[1]] if t[0] == "leaf" else _leaves(t[1]) + _leaves(t[2])


def classify_tree(shape: str, leaves: int, depth: int) -> str:
    if 2 ** depth == leaves and shape == tree_sum_shape(depth):
        return f"treeSum:{depth}"
    if depth == leaves - 1:
        return f"linear:{leaves}"
    return f"other:{leaves}:{depth}"


def _aligned_tree(t, idx: dict):
    """Leaf index block (lo, size) if every node adds two aligned adjacent halves (Lean `treeSum` order up to
    commutativity of each node), else None."""
    if t[0] == "leaf":
        return (idx[t[1]], 1) if t[1] in idx else None
    a, b = _aligned_tree(t[1], idx), _aligned_tree(t[2], idx)
    if a is None or b is None or a[1] != b[1]:
        return None
    lo, hi = sorted((a, b))
    if lo[0] + lo[1] != hi[0] or lo[0] % (2 * lo[1]) != 0:
        return None
    return (lo[0], 2 * lo[1])


def _butterfly_steps(f: Function, defs: dict) -> tuple[list, int]:
    shuffles = {}
    for ins in f.instrs:
        if ins.callee and ins.callee.startswith("air.simd_shuffle_xor") and ins.result:
            sm = _SHUFFLE_XOR_RE.search(ins.text)
            if sm:
                shuffles[ins.result] = (_resolve(defs, sm.group(2)), int(sm.group(3)))
    steps, used = [], set()
    for ins in f.instrs:
        kind = "fadd" if ins.opcode == "fadd" else _COMBINE_CALLS.get(ins.callee or "")
        if not kind or not ins.result:
            continue
        ops = [_resolve(defs, o) for o in (_operands(ins, "fadd") if kind == "fadd" else _operands(ins, "("))]
        if len(ops) != 2:
            continue
        for a, b in ((ops[0], ops[1]), (ops[1], ops[0])):
            if b in shuffles and shuffles[b][0] == a:
                steps.append({"op": kind, "mask": shuffles[b][1], "in": a, "out": ins.result, "ins": ins})
                used.add(b)
                break
    return steps, len(shuffles) - len(used)


def _chains(fn: str, steps: list) -> list:
    by_in: dict = {}
    for s in steps:
        by_in.setdefault((s["op"], s["in"]), []).append(s)
    outs = {(s["op"], s["out"]) for s in steps}
    chains = []
    for s in steps:
        if (s["op"], s["in"]) in outs:
            continue
        chain = [s]
        while True:
            nxt = by_in.get((chain[-1]["op"], chain[-1]["out"]), [])
            if len(nxt) != 1:
                break
            chain.append(nxt[0])
        masks = [c["mask"] for c in chain]
        depth = len(masks)
        chains.append({"function": fn, "op": s["op"], "masks": masks, "depth": depth,
                       "lanes": butterfly_lanes(masks),
                       "lean_shape": f"treeSum:{depth}" if butterfly_shape(masks) == tree_sum_shape(depth)
                       and butterfly_lanes(masks) == 2 ** depth else "other",
                       "lines": [c["ins"].line for c in chain], "_ins": chain[-1]["ins"]})
    return chains


def _counter_loop(body: list, header: int, start: int):
    """(phi, next) of an i32 counter `phi [start, ...]` in the loop header."""
    for i in body:
        if i.block == header and i.opcode == "phi" and re.search(r"\[ " + str(start) + r", %", i.text):
            incoming = set(_operands(i, "phi"))
            for d in body:
                if d.result in incoming and re.search(
                        r"^%\S+ = (?:shl|add) (?:nuw )?(?:nsw )?i32 " + re.escape(i.result) + r", (\d+)$", d.text):
                    return i, d
    return None, None


def _trip_compare(body: list, values: tuple[str, ...]):
    for i in body:
        cm = re.search(r"icmp (ult|ne|eq|slt) i32 (%[\w.$-]+), (\d+)$", i.text)
        if cm and cm.group(2) in values:
            return cm.group(1), cm.group(2), int(cm.group(3))
    return None


def _tg_trees(fn: str, f: Function, defs: dict) -> list:
    trees = []
    for lp in loops_of(f):
        body = [i for i in f.instrs if i.block in lp["blocks"]]
        phi, nxt = _counter_loop(body, lp["header"], 1)
        if phi is None or not nxt.text.split("=", 1)[1].strip().startswith("shl"):
            continue
        # tree update: fadd whose result is stored to threadgroup memory and that reads threadgroup memory
        tg_stored = {_operands(i, "store")[0] for i in body
                     if i.opcode == "store" and "addrspace(3)" in i.text and _operands(i, "store")}
        tg_fadds, reg_promoted = [], 0
        for i in body:
            if i.opcode != "fadd" or i.result not in tg_stored:
                continue
            ops = [_resolve(defs, o) for o in _operands(i, "fadd")]
            tg_loads = [o for o in ops if defs.get(o) is not None and defs[o].opcode == "load"
                        and "addrspace(3)" in defs[o].text]
            if len(ops) == 2 and tg_loads:
                tg_fadds.append(i)
                # own slot kept in a register (phi) instead of re-read from threadgroup memory
                reg_promoted += int(len(tg_loads) == 1 and defs.get(ops[0] if ops[1] in tg_loads else ops[1]) is not None
                                    and defs[ops[0] if ops[1] in tg_loads else ops[1]].opcode == "phi")
        if not tg_fadds:
            continue
        levels = None
        cmp_ = _trip_compare(body, (phi.result, nxt.result))
        if cmp_ and cmp_[2] > 0 and cmp_[2] & (cmp_[2] - 1) == 0:
            lg = cmp_[2].bit_length() - 1
            levels = lg + 1 if cmp_[1] == phi.result else lg
        first = min(tg_fadds, key=lambda x: x.line)
        # the barrier must sit on every path into the tree update: in the loop header before the branch
        barrier_header = any(i.callee == "air.wg.barrier" and i.block == lp["header"] for i in body)
        trees.append({"function": fn, "levels": levels, "fadds_per_level": len(tg_fadds),
                      "barrier_each_level": bool(barrier_header), "loop_header_line": phi.line,
                      "own_slot_in_register": reg_promoted,
                      "cross_simd_levels": (levels - TREE_DEPTH_SIMD) if levels else None,
                      "lean_shape": f"treeSum:{levels}" if levels and stride_loop_shape(levels) == tree_sum_shape(levels)
                      else "other", "_ins": first, "_fadds": {x.result for x in tg_fadds}})
    return trees


def _pairwise_levels(fn: str, f: Function, defs: dict) -> list:
    """Loops `dst[i] = src[2i] + src[2i+1]` over private arrays (Lean `pairwise`)."""
    levels = []
    for lp in loops_of(f):
        body = [i for i in f.instrs if i.block in lp["blocks"]]
        phi, nxt = _counter_loop(body, lp["header"], 0)
        if phi is None or not nxt.text.split("=", 1)[1].strip().startswith("add"):
            continue
        cmp_ = _trip_compare(body, (nxt.result,))
        if not cmp_ or cmp_[0] != "eq":
            continue
        pairs = cmp_[2]

        def parity(v: str):
            v = _resolve(defs, v)
            d = defs.get(v)
            if d is None:
                return None
            if re.search(r"= shl (?:nuw )?(?:nsw )?i32 " + re.escape(phi.result) + r", 1$", d.text):
                return ("even", v)
            om = re.search(r"= (?:or|add(?: nuw)?(?: nsw)?) i32 (%[\w.$-]+), 1$", d.text)
            if om and parity(om.group(1)) and parity(om.group(1))[0] == "even":
                return ("odd", parity(om.group(1))[1])
            return None

        def array_load(v: str):
            d = defs.get(_resolve(defs, v))
            if d is None or d.opcode != "load":
                return None
            p = defs.get(_resolve(defs, _operands(d, "load")[-1])) if _operands(d, "load") else None
            gm = _GEP_ARRAY_RE.search(p.text) if p is not None else None
            if not gm:
                return None
            return int(gm.group(1)), gm.group(2), gm.group(3)

        stores = {}
        for i in body:
            if i.opcode == "store":
                ops = _operands(i, "store")
                if len(ops) == 2:
                    stores[ops[0]] = ops[1]
        for i in body:
            if i.opcode != "fadd" or not i.result:
                continue
            ops = _operands(i, "fadd")
            if len(ops) != 2:
                continue
            la, lb = array_load(ops[0]), array_load(ops[1])
            if not la or not lb or la[1] != lb[1]:
                continue
            pa, pb = parity(la[2]), parity(lb[2])
            if not pa or not pb or {pa[0], pb[0]} != {"even", "odd"} or pa[1] != pb[1]:
                continue
            dst = defs.get(_resolve(defs, stores.get(i.result, "")))
            gm = _GEP_ARRAY_RE.search(dst.text) if dst is not None else None
            if not gm or _resolve(defs, gm.group(3)) != phi.result:
                continue
            levels.append({"function": fn, "src": la[1], "src_len": la[0], "dst": gm.group(2),
                           "dst_len": int(gm.group(1)), "pairs": pairs, "line": i.line, "_ins": i})
    return levels


def reduction_graph(mod: Module, fns: list[str]) -> dict:
    chains, tg_trees, fixed, pw_all = [], [], [], []
    barriers = {"wg_barrier": 0, "simdgroup_barrier": 0}
    other_shuffles = 0
    loop_carried = 0
    for fn in fns:
        f = mod.functions[fn]
        defs = f.defs()
        for ins in f.instrs:
            if ins.callee == "air.wg.barrier":
                barriers["wg_barrier"] += 1
            elif ins.callee == "air.simdgroup.barrier":
                barriers["simdgroup_barrier"] += 1
        steps, n_other = _butterfly_steps(f, defs)
        other_shuffles += n_other
        chains += _chains(fn, steps)
        trees = _tg_trees(fn, f, defs)
        tg_trees += trees
        pw = _pairwise_levels(fn, f, defs)
        pw_all += pw
        # sequential loop-carried sums (`acc = acc + x` through a header phi): reported, deterministic by order
        for lp in loops_of(f):
            hdr_phis = {i.result: set(_operands(i, "phi")) for i in f.instrs
                        if i.block == lp["header"] and i.opcode == "phi" and i.result}
            for i in f.instrs:
                if i.opcode == "fadd" and i.block in lp["blocks"] and i.result:
                    if any(_resolve(defs, o) in hdr_phis and i.result in hdr_phis[_resolve(defs, o)]
                           for o in _operands(i, "fadd")):
                        loop_carried += 1
        excluded = {s["out"] for s in steps} | {i["_ins"].result for i in pw}
        for t in trees:
            excluded |= t["_fadds"]
        fadds = [i for i in f.instrs if i.opcode == "fadd" and i.result not in excluded]
        fadd_vals = {i.result for i in fadds}
        consumed = set()
        for i in fadds:
            consumed |= {_resolve(defs, o) for o in _operands(i, "fadd")} & fadd_vals
        for i in fadds:
            if i.result in consumed:
                continue
            t = _tree(defs, i.result, excluded)
            shape, leaves, depth = _shape(t)
            if leaves < 4:
                continue
            entry = {"function": fn, "leaves": leaves, "depth": depth, "class": classify_tree(shape, leaves, depth),
                     "line": i.line, "pairwise_levels": 0, "leaf_order": "values", "_ins": i}
            # leaves loaded from one private array with constant indices -> check Lean order and compose levels
            loads = []
            for lv in _leaves(t):
                d = defs.get(lv)
                p = defs.get(_resolve(defs, _operands(d, "load")[-1])) if d is not None and d.opcode == "load" else None
                gm = _GEP_ARRAY_RE.search(p.text) if p is not None else None
                loads.append((gm.group(2), int(gm.group(3))) if gm and gm.group(3).isdigit() else None)
            if all(loads) and len({a for a, _ in loads}) == 1:
                arr = loads[0][0]
                idx = {lv: k for lv, (_a, k) in zip(_leaves(t), loads)}
                ok = _aligned_tree(t, idx) == (0, leaves)
                entry["leaf_order"] = "treeSum_aligned" if ok else "misordered"
                if ok and entry["class"].startswith("treeSum:"):
                    d_total, n_levels = depth, 0
                    while True:
                        lvl = next((x for x in pw if x["dst"] == arr and x["pairs"] * 2 == x["src_len"]
                                    and x["pairs"] == 2 ** d_total), None)
                        if lvl is None:
                            break
                        d_total, n_levels, arr = d_total + 1, n_levels + 1, lvl["src"]
                    if n_levels:
                        entry.update({"class": f"treeSum:{d_total}", "leaves": 2 ** d_total, "depth": d_total,
                                      "pairwise_levels": n_levels})
            fixed.append(entry)
    return {"simd_chains": chains, "tg_trees": tg_trees, "fixed_trees": fixed, "pairwise_levels": pw_all,
            "barriers": barriers, "non_reduction_shuffles": other_shuffles, "loop_carried_fadds": loop_carried}


# ======================================================================================
# 7. Expected structure (derived from the kernel SOURCE)
# ======================================================================================
# simd_chains / fixed_trees: every observed item must be one of the keys; each key must appear >= its count
# (count = number of source sites; the compiler may unroll further). tg_trees: every stride tree must have exactly
# `levels` levels and a barrier in each level, at least `min_count` trees. Barriers: IR count >= source count.
_BF5 = ",".join(str(m) for m in SIMD_MASKS)
EXPECTED: dict[str, dict] = {
    "det_dense_nax_bf16": {"nax": {"descriptor_k": NAX_K_STEP, "k_step_effective": NAX_K_STEP,
                                   "k_loop_stride": NAX_K_STEP * NAX_U}},
    "det_dense_nax_bf16_splitk_half": {"nax": {"descriptor_k": NAX_K_STEP, "k_step_effective": NAX_K_STEP,
                                               "k_loop_stride": NAX_K_STEP * NAX_U},
                                       "barriers": {"wg_barrier": 1}},
    "det_sdpa_v3_nax": {"nax": {"descriptor_k": NAX_K_STEP, "k_step_effective": NAX_K_STEP},
                        "simd_chains": {"fmax:1,8": 2, "fadd:1,8": 2}, "fixed_trees": {"treeSum:3": 2},
                        "barriers": {"simdgroup_barrier": 2}},
    "det_sdpa_v3_reduce": {"fixed_trees": {"treeSum:4": 2}},
    "det_rope_apply": {"simd_chains": {f"fadd:{_BF5}": 1}},
    "det_sdpa_ring": {"simd_chains": {f"fmax:{_BF5}": 1, f"fadd:{_BF5}": 1}, "barriers": {"wg_barrier": 3}},
    "det_sdpa_ring_reduce": {"fixed_trees": {"treeSum:4": 2}},
}


def evaluate(kernel: str, fm: dict, nax: dict | None, rg: dict, expected: dict) -> list[dict]:
    """All rule violations of one kernel against the expectation (empty list = PASS)."""
    diags = list(fm["diagnostics"])
    if nax is not None:
        diags += nax["diagnostics"]
    exp_nax = expected.get("nax")
    if exp_nax is not None:
        if nax is None or not nax["descriptors"]:
            diags.append({"rule": "nax_missing", "function": kernel, "line": 0, "instr": "",
                          "detail": "no matmul2d descriptor in AIR"})
        else:
            for d in nax["descriptors"]:
                if d["K"] != exp_nax["descriptor_k"]:
                    diags.append({"rule": "nax_descriptor_k", "function": kernel, "line": 0, "instr": "",
                                  "detail": f"descriptor K {d['K']} != {exp_nax['descriptor_k']}"})
            loops = [k for k in nax["k_loops"] if k["function"] == kernel] or nax["k_loops"]
            for k in loops:
                if k["k_step_effective"] != exp_nax["k_step_effective"]:
                    diags.append(_diag("nax_k_step", k["function"], k.get("_ins"),
                                       f"effective K step {k['k_step_effective']} != {exp_nax['k_step_effective']} "
                                       f"({k['runs_in_k_loop']} NAX runs per K-loop iteration, {k['merge_fadds']} "
                                       f"C += D merge fadds, descriptor K {k['descriptor_k']})"))
                want = exp_nax.get("k_loop_stride")
                if want is not None and k["k_loop_stride"] != want:
                    diags.append({"rule": "nax_k_loop_stride", "function": k["function"],
                                  "line": k["k_loop_header_line"], "instr": "K-loop induction phi",
                                  "detail": f"K-loop stride {k['k_loop_stride']} != {want} (= {NAX_K_STEP} x U {NAX_U})"})
            if not loops:
                diags.append({"rule": "nax_k_step", "function": kernel, "line": 0, "instr": "",
                              "detail": "no K loop with NAX runs found"})
    exp_chains = expected.get("simd_chains", {})
    seen: dict = {}
    for c in rg["simd_chains"]:
        key = f"{c['op']}:{','.join(str(m) for m in c['masks'])}"
        seen[key] = seen.get(key, 0) + 1
        if key not in exp_chains:
            diags.append(_diag("simd_tree_shape", c["function"], c.get("_ins"),
                               f"butterfly {c['op']} masks {c['masks']} (depth {c['depth']}, {c['lanes']} lanes) "
                               f"not in expected {sorted(exp_chains)}"))
    for key, cnt in sorted(exp_chains.items()):
        if seen.get(key, 0) < cnt:
            diags.append({"rule": "simd_tree_missing", "function": kernel, "line": 0, "instr": "",
                          "detail": f"expected butterfly {key} x{cnt}, observed x{seen.get(key, 0)}"})
    exp_tg = expected.get("tg_trees")
    for t in rg["tg_trees"]:
        if not t["barrier_each_level"]:
            diags.append(_diag("tg_tree_barrier", t["function"], t.get("_ins"),
                               f"threadgroup stride tree (loop header line {t['loop_header_line']}) reads threadgroup "
                               "memory without air.wg.barrier in the loop header (race before the cross-SIMD level); "
                               f"{t['own_slot_in_register']} tree slot(s) kept in a register phi instead of re-read"))
        if exp_tg is None or t["levels"] != exp_tg["levels"]:
            diags.append(_diag("tg_tree_depth", t["function"], t.get("_ins"),
                               f"stride tree with {t['levels']} levels, expected "
                               f"{exp_tg['levels'] if exp_tg else 'none'}"))
    if exp_tg is not None and len(rg["tg_trees"]) < exp_tg["min_count"]:
        diags.append({"rule": "tg_tree_missing", "function": kernel, "line": 0, "instr": "",
                      "detail": f"expected >= {exp_tg['min_count']} stride trees, observed {len(rg['tg_trees'])}"})
    exp_fixed = expected.get("fixed_trees", {})
    seen = {}
    for t in rg["fixed_trees"]:
        seen[t["class"]] = seen.get(t["class"], 0) + 1
        if t["class"] not in exp_fixed or t["leaf_order"] == "misordered":
            diags.append(_diag("fixed_tree_shape", t["function"], t.get("_ins"),
                               f"fadd tree {t['class']} ({t['leaves']} leaves, depth {t['depth']}, leaf order "
                               f"{t['leaf_order']}) not in expected {sorted(exp_fixed)}"))
    for key, cnt in sorted(exp_fixed.items()):
        if seen.get(key, 0) < cnt:
            diags.append({"rule": "fixed_tree_missing", "function": kernel, "line": 0, "instr": "",
                          "detail": f"expected fadd tree {key} x{cnt}, observed x{seen.get(key, 0)}"})
    for kind, want in sorted(expected.get("barriers", {}).items()):
        if rg["barriers"].get(kind, 0) < want:
            diags.append({"rule": "barrier_count", "function": kernel, "line": 0, "instr": "",
                          "detail": f"{kind}: {rg['barriers'].get(kind, 0)} in AIR < {want} in source"})
    return diags


def analyze_air(air: str, kernel: str, expected: dict | None = None) -> dict:
    """Full stage-A analysis of one kernel in a canonical AIR module (pure function, no compiler needed)."""
    mod = parse_air(air)
    if kernel not in mod.kernels:
        return {"kernel": kernel, "status": "FAIL", "diagnostics": [{"rule": "kernel_missing", "function": kernel,
                "line": 0, "instr": "", "detail": f"kernel not in !air.kernel ({mod.kernels})"}]}
    exp = EXPECTED.get(kernel, {}) if expected is None else expected
    fns = reachable(mod, kernel)
    fm = check_fast_math(mod, fns)
    nax = nax_analysis(mod, fns) if exp.get("nax") or "__tensorops" in air else None
    rg = reduction_graph(mod, fns)
    diags = evaluate(kernel, fm, nax, rg, exp)
    reduction = public({k: rg[k] for k in ("simd_chains", "tg_trees", "fixed_trees", "pairwise_levels", "barriers",
                                            "non_reduction_shuffles", "loop_carried_fadds")})
    signature_src = {
        "simd_chains": sorted([c["op"], c["masks"]] for c in reduction["simd_chains"]),
        "tg_trees": sorted([t["levels"], t["fadds_per_level"], t["barrier_each_level"]] for t in reduction["tg_trees"]),
        "fixed_trees": sorted([t["class"], t["leaf_order"], t["pairwise_levels"]] for t in reduction["fixed_trees"]),
        "barriers": reduction["barriers"],
    }
    return {
        "kernel": kernel,
        "functions": len(fns),
        "fast_math": public({k: v for k, v in fm.items() if k != "diagnostics"}),
        "op_stats": op_stats(mod, fns),
        "nax": public({k: v for k, v in nax.items() if k != "diagnostics"}) if nax else None,
        "nax_strict": nax_strict(nax) if nax else None,
        "reduction": reduction,
        "tree_signature": sha256_bytes(canonical_json(signature_src).encode()),
        "status": "PASS" if not diags else "FAIL",
        "diagnostic_count": len(diags),
        "diagnostics": public(diags[:MAX_DIAGNOSTICS]),
        "rules_hit": sorted({d["rule"] for d in diags}),
    }


# ======================================================================================
# 8. Certification of the kernel set and the canonical manifest
# ======================================================================================
TRUST_BOUNDARY = ("Stage A certifies the Metal 4.0 AIR / LLVM-IR emitted by the metalfe front end "
                  "(air64-apple-darwin). It does NOT certify the closed Apple GPU back end (MTLCompilerService: "
                  "AIR -> applegpu machine code); that part is not covered.")


# ======================================================================================
# 8. Rules for the SameText and ReplayProof kernels: fma, native math, division, latent contraction
# ======================================================================================
FMA_PREFIXES: tuple[str, ...] = ("llvm.fma.", "air.fma.")
_NATIVE_RE = re.compile(r"^(?:air|llvm)\.(?:fast_|precise_)?(?:exp|exp2|exp10|log|log2|log10|sqrt|rsqrt|pow|powr|"
                        r"sin|cos|tan|sinh|cosh|tanh|erf)\.")


def fma_calls(mod: Module, fns: list[str]) -> list[Instr]:
    return [i for fn in fns for i in mod.functions[fn].instrs if i.callee and i.callee.startswith(FMA_PREFIXES)]


def fma_summary(calls: list[Instr]) -> dict:
    by: dict = {}
    for i in calls:
        by[i.callee] = by.get(i.callee, 0) + 1
    return {"calls": len(calls), "by_callee": dict(sorted(by.items())), "lines": [i.line for i in calls]}


def contract_counts(mod: Module, fns: list[str]) -> dict:
    """Contraction traces: fma calls, `llvm.fmuladd` calls and instructions that carry the `contract` flag."""
    fm = [i for fn in fns for i in mod.functions[fn].instrs if i.callee and i.callee.startswith("llvm.fmuladd.")]
    flagged = [i for fn in fns for i in mod.functions[fn].instrs if "contract" in i.fmf or "fast" in i.fmf]
    return {"fma": len(fma_calls(mod, fns)), "fmuladd": len(fm), "contract_flagged": len(flagged),
            "first_line": min([i.line for i in fm + flagged], default=0)}


def latent_diags(host: str, off_mod: Module, off_fns: list[str], default_air: str) -> list[dict]:
    """The default mode (without `-ffp-contract=off`) must produce neither `fmuladd`, nor a `contract` flag, nor extra fma."""
    mod_d = parse_air(default_air)
    if host not in mod_d.kernels:
        return [{"rule": "latent_contraction", "function": host, "line": 0, "instr": "",
                 "detail": "kernel missing in the default-mode AIR"}]
    fns_d = reachable(mod_d, host)
    off_n = len(fma_calls(off_mod, off_fns))
    d = contract_counts(mod_d, fns_d)
    offending = sorted([i for fn in fns_d for i in mod_d.functions[fn].instrs
                        if (i.callee and i.callee.startswith("llvm.fmuladd.")) or "contract" in i.fmf or "fast" in i.fmf],
                       key=lambda i: i.line)
    if not offending and d["fma"] > off_n:
        extra = fma_calls(mod_d, fns_d)
        offending = [extra[off_n]] if len(extra) > off_n else extra[-1:]
    if offending or d["fma"] != off_n or d["fmuladd"]:
        first = offending[0] if offending else None
        return [_diag("latent_contraction", host, first,
                      f"default mode: {d['fma']} fma, {d['fmuladd']} fmuladd, {d['contract_flagged']} contract flags; "
                      f"under -ffp-contract=off: {off_n} fma, 0 fmuladd (line in the default-mode AIR)")]
    return []


def policy_diags(policy: Policy, host: str, mod: Module, fns: list[str], calls: list[Instr],
                 default_air: str | None) -> list[dict]:
    diags: list = []
    for fn in fns:
        for ins in mod.functions[fn].instrs:
            c = ins.callee or ""
            if policy.check_native and _NATIVE_RE.match(c) and not c.startswith(policy.allow_native):
                diags.append(_diag("native_math_call", fn, ins, f"call of {c} instead of the frozen polynomials"))
            if policy.check_fdiv and ins.opcode == "fdiv":
                diags.append(_diag("float_division", fn, ins, "fdiv in the kernel (rule: no division)"))
    if policy.expected_fma is not None:
        lo, hi = policy.expected_fma
        if not lo <= len(calls) <= hi:
            diags.append(_diag("fma_count", host, calls[-1] if calls else None,
                               f"{len(calls)} fma calls in the AIR outside the {lo}..{hi} explicit fma sites in the "
                               "source (last fma call)"))
    if default_air is not None and policy.check_latent:
        diags += latent_diags(host, mod, fns, default_air)
    return diags


def analyze_compiled(host: str, policy: Policy, comp: dict, default_comp: dict | None = None,
                     fast_comp: dict | None = None) -> dict:
    """Full analysis of one compiled kernel: generic stage-A rules plus the policy. Pure function over compiler results."""
    rec: dict = {"kernel": host, "compile": {k: comp[k] for k in ("rc", "warnings", "errors", "flags")}}
    if comp["rc"] != 0:
        rec.update({"status": "FAIL", "air_sha256": None, "rules_hit": ["compile_error"], "diagnostic_count": 1,
                    "diagnostics": [{"rule": "compile_error", "function": host, "line": 0, "instr": "",
                                     "detail": comp["stderr_tail"][-400:]}]})
        return rec
    air = comp["air"]
    rec["air_sha256"] = sha256_bytes(air.encode("utf-8"))
    rec["air_lines"] = air.count("\n")
    base = analyze_air(air, host, policy.expected)
    diags = list(base.get("diagnostics", []))
    rec.update({k: v for k, v in base.items() if k not in ("diagnostics", "status", "diagnostic_count", "rules_hit")})
    mod = parse_air(air)
    if host in mod.kernels:
        fns = reachable(mod, host)
        calls = fma_calls(mod, fns)
        rec["fma"] = fma_summary(calls)
        default_air = default_comp["air"] if default_comp is not None and default_comp["rc"] == 0 else None
        diags += policy_diags(policy, host, mod, fns, calls, default_air)
        for key, other in (("contract_default", default_comp), ("contract_fast", fast_comp)):
            if other is not None and other["rc"] == 0:
                m2 = parse_air(other["air"])
                rec[key] = contract_counts(m2, reachable(m2, host)) if host in m2.kernels else None
    rec["status"] = "PASS" if not diags else "FAIL"
    rec["diagnostic_count"] = len(diags)
    rec["diagnostics"] = public(diags[:MAX_DIAGNOSTICS])
    rec["rules_hit"] = sorted({d["rule"] for d in diags})
    return rec


# ======================================================================================
# 9. Certification of the kernel set and the canonical manifest
# ======================================================================================
def toolchain_available() -> tuple[bool, str]:
    """(True, "") when `xcrun -sdk macosx metal` works; otherwise (False, reason). Never raises."""
    if platform.system() != "Darwin":
        return False, f"the Metal compiler needs macOS (this is {platform.system() or 'an unknown OS'})"
    if shutil.which("xcrun") is None:
        return False, "xcrun not found (install Xcode or the Command Line Tools)"
    try:
        r = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"xcrun metal could not be started ({type(exc).__name__})"
    if r.returncode != 0:
        return False, "xcrun metal is not available (install the Metal toolchain: xcodebuild -downloadComponent MetalToolchain)"
    return True, ""


def compile_many(jobs: list[tuple], workers: int = MAX_WORKERS) -> dict:
    """Compile `(key, text, file_name, flags)` jobs in parallel; every job runs in its own compiler process and temp dir."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {key: ex.submit(compile_source, text, file_name, flags) for key, text, file_name, flags in jobs}
        return {key: f.result() for key, f in futures.items()}


def certify_text(text: str, file_name: str, kernel: str, flags: tuple[str, ...] = COMPILE_FLAGS,
                 air_out: Path | None = None) -> dict:
    """Compile Metal source text and certify one kernel in it (generic rules, `EXPECTED` for the shipped kernels)."""
    comp = compile_source(text, file_name, flags)
    rec = analyze_compiled(kernel, Policy(expected=EXPECTED.get(kernel, {})), comp)
    rec.update({"file": file_name, "metal_sha256": sha256_bytes(text.encode("utf-8"))})
    if air_out is not None and comp["rc"] == 0:
        Path(air_out).parent.mkdir(parents=True, exist_ok=True)
        Path(air_out).write_text(comp["air"], encoding="utf-8")
    return rec


def certify_all(package_dir: Path = PACKAGE_DIR, air_dir: Path | None = None, flags: tuple[str, ...] = COMPILE_FLAGS,
                toolchain: dict | None = None, ext: dict | None = None, repeats: int = 1,
                workers: int = MAX_WORKERS) -> dict:
    """Certify all 26 shipped kernels of the four GPU modules; returns the canonical manifest.

    Every kernel is compiled `repeats` times (bit-identical AIR hash); the SameText and ReplayProof kernels are also
    compiled in the default mode and with `-ffp-contract=fast` (latent contraction), and the ReplayProof kernels
    with the clang pragma added."""
    ext = extract_sources(package_dir) if ext is None else ext
    kernels = ext["kernels"]
    default_flags = tuple(f for f in flags if not f.startswith("-ffp-contract="))
    fast_flags = default_flags + ("-ffp-contract=fast",)
    repeats = max(1, repeats)
    jobs: list = []
    for name, k in kernels.items():
        for r in range(repeats):
            jobs.append((("cert", name, r), k.text, f"{name}.metal", flags))
        if k.policy.check_latent:
            jobs.append((("default", name), k.text, f"{name}.metal", default_flags))
            jobs.append((("fast", name), k.text, f"{name}.metal", fast_flags))
            alt = k.alt_text.get("pragma_clang")
            if alt:
                jobs.append((("pragma_off", name), alt, f"{name}.metal", flags))
                jobs.append((("pragma_default", name), alt, f"{name}.metal", default_flags))
    results = compile_many(jobs, workers)
    certs: dict = {}
    for name, k in kernels.items():
        runs = [results[("cert", name, r)] for r in range(repeats)]
        rec = analyze_compiled(name, k.policy, runs[0], results.get(("default", name)), results.get(("fast", name)))
        hashes = [sha256_bytes(x["air"].encode("utf-8")) if x["rc"] == 0 else None for x in runs]
        rec.update({"module": k.module, "origin": k.spec.origin, "source_ref": k.spec.source_ref,
                    "metal_sha256": sha256_bytes(k.text.encode("utf-8")), "repeat_air_sha256": hashes,
                    "bit_identical": len(set(hashes)) == 1 and None not in hashes})
        pr, pd = results.get(("pragma_off", name)), results.get(("pragma_default", name))
        if pr is not None and pd is not None:
            def fmuladd_of(comp: dict):
                if comp["rc"] != 0:
                    return None
                m = parse_air(comp["air"])
                return contract_counts(m, reachable(m, name))["fmuladd"]
            rec["pragma_clang"] = {"rc_off": pr["rc"], "rc_default": pd["rc"],
                                   "fmuladd_with_contract_off": fmuladd_of(pr), "fmuladd_default_mode": fmuladd_of(pd)}
        if air_dir:
            Path(air_dir).mkdir(parents=True, exist_ok=True)
            if runs[0]["rc"] == 0:
                (Path(air_dir) / f"{k.spec.file_stem}.ll").write_text(runs[0]["air"], encoding="utf-8")
        certs[name] = rec

    def total(path: str) -> int:
        return sum(c.get("fast_math", {}).get(path, 0) for c in certs.values())

    mods: dict = {}
    for c in certs.values():
        m = mods.setdefault(c["module"], {"kernels": 0, "pass": 0})
        m["kernels"] += 1
        m["pass"] += int(c["status"] == "PASS")
    latent = [c for c in certs.values() if c.get("contract_default") is not None]
    pragma = [c for c in certs.values() if "pragma_clang" in c]
    summary = {
        "kernels": len(certs),
        "pass": sum(1 for c in certs.values() if c["status"] == "PASS"),
        "compile_rc_nonzero": sum(1 for c in certs.values() if c["compile"]["rc"] != 0),
        "modules": dict(sorted(mods.items())),
        "fmf_flagged_instructions": total("fmf_flagged_instructions"),
        "air_fast_intrinsic_calls": total("air_fast_intrinsic_calls"),
        "fmuladd_calls": total("fmuladd_calls"),
        "fast_math_fn_attributes": total("fast_math_fn_attributes"),
        "fma_calls_total": sum(c.get("fma", {}).get("calls", 0) for c in certs.values()),
        "nax_kernels": sum(1 for c in certs.values() if c.get("nax_strict") is not None),
        "nax_strict": sum(1 for c in certs.values() if c.get("nax_strict")),
        "bit_identical": sum(1 for c in certs.values() if c["bit_identical"]),
        "latent_checked": len(latent),
        "latent_clean": sum(1 for c in latent if c["contract_default"]["fmuladd"] == 0
                            and c["contract_default"]["contract_flagged"] == 0
                            and c["contract_default"]["fma"] == c["fma"]["calls"]),
        "pragma_checked": len(pragma),
        "pragma_clean": sum(1 for c in pragma if c["pragma_clang"]["fmuladd_with_contract_off"] == 0
                            and c["pragma_clang"]["fmuladd_default_mode"] == 0),
        "metal_warnings": sum(c["compile"]["warnings"] for c in certs.values()),
    }
    manifest = {
        "schema": SCHEMA,
        "stage": "A",
        "toolchain": toolchain if toolchain is not None else metal_toolchain(),
        "compile_flags": list(flags),
        "forbidden_fmf": list(FORBIDDEN_FMF),
        "fp_opcodes_checked": list(FP_OPCODES),
        "forbidden_intrinsic_prefixes": list(FORBIDDEN_INTRINSIC_PREFIXES),
        "origins_sha256": ext["origins_sha256"],
        "repeats": repeats,
        "kernels": certs,
        "summary": summary,
        "trust_boundary": TRUST_BOUNDARY,
    }
    manifest["certificate_sha256"] = sha256_bytes(canonical_json(manifest).encode("utf-8"))
    return manifest


def verify_manifest_hash(manifest: dict) -> bool:
    body = {k: v for k, v in manifest.items() if k != "certificate_sha256"}
    return sha256_bytes(canonical_json(body).encode("utf-8")) == manifest.get("certificate_sha256")


# ======================================================================================
# 10. FMA contraction matrix: what Metal 4.0 does with `a * b + c`, read directly in the LLVM-IR
# ======================================================================================
MATRIX_SIGNATURE = (
    "[[kernel]] void {name}(\n"
    "    const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],\n"
    "    const device float* c [[buffer(2)]], device float* out [[buffer(3)]],\n"
    "    uint i [[thread_position_in_grid]]) {{\n{body}}}\n")
MATRIX_BODIES: dict[str, str] = {
    "A_fused": "    out[i] = a[i] * b[i] + c[i];\n",
    "A_fused_pragma_clang": "    " + PRAGMA_CLANG + "    out[i] = a[i] * b[i] + c[i];\n",
    "A_fused_pragma_metal": "    " + PRAGMA_METAL + "    out[i] = a[i] * b[i] + c[i];\n",
    "B_split": "    float p = a[i] * b[i];\n    out[i] = p + c[i];\n",
    "B_split_pragma": "    " + PRAGMA_CLANG + "    float p = a[i] * b[i];\n    out[i] = p + c[i];\n",
}
MATRIX_OPTS: tuple[str, ...] = ("-O0", "-O2")
MATRIX_CONTRACTS: tuple[tuple[str, str | None], ...] = (
    ("default", None), ("off", "-ffp-contract=off"), ("on", "-ffp-contract=on"), ("fast", "-ffp-contract=fast"))
MATRIX_BASE_FLAGS: tuple[str, ...] = ("-std=metal4.0", "-fno-fast-math")
DEFAULT_FLAGS: tuple[str, ...] = MATRIX_BASE_FLAGS
FAST_FLAGS: tuple[str, ...] = MATRIX_BASE_FLAGS + ("-ffp-contract=fast",)
_MATRIX_CALLS = ("llvm.fmuladd.f32", "llvm.fma.f32", "air.fma.f32")


def matrix_text(kernel: str) -> str:
    return _MLX_DEFAULT_HEADER + MATRIX_SIGNATURE.format(name=kernel, body=MATRIX_BODIES[kernel])


def matrix_flags(opt: str, contract_flag: str | None) -> tuple[str, ...]:
    return MATRIX_BASE_FLAGS + (opt,) + ((contract_flag,) if contract_flag else ())


def classify_cell(air: str, kernel: str) -> dict:
    """The fmul / fadd / fmuladd / fma instructions of one matrix cell with line numbers, flags and a verdict.

    Verdicts: `fused_intrinsic` (llvm.fmuladd or fma call), `fused_flag` (separate fmul + fadd, tagged `contract`),
    `split` (separate fmul + fadd without any contraction trace), `other`."""
    mod = parse_air(air)
    fns = reachable(mod, kernel) if kernel in mod.functions else []
    found = []
    for fn in fns:
        for i in mod.functions[fn].instrs:
            if i.opcode in ("fmul", "fadd") or (i.callee in _MATRIX_CALLS):
                found.append({"line": i.line, "op": i.callee if i.opcode == "call" else i.opcode,
                              "fmf": list(i.fmf), "text": i.text[:200]})
    n = {"fmuladd": sum(1 for f in found if f["op"] == "llvm.fmuladd.f32"),
         "fma": sum(1 for f in found if f["op"] in ("llvm.fma.f32", "air.fma.f32")),
         "fmul": sum(1 for f in found if f["op"] == "fmul"), "fadd": sum(1 for f in found if f["op"] == "fadd")}
    flagged = any("contract" in f["fmf"] or "fast" in f["fmf"] for f in found)
    if n["fmuladd"] or n["fma"]:
        verdict = "fused_intrinsic"
    elif flagged and n["fmul"] and n["fadd"]:
        verdict = "fused_flag"
    elif n["fmul"] and n["fadd"]:
        verdict = "split"
    else:
        verdict = "other"
    return {"counts": n, "verdict": verdict, "instructions": found}


def fma_matrix(workers: int = MAX_WORKERS) -> dict:
    """Compile the 5 probe kernels x 2 optimisation levels x 4 contraction modes = 40 cells and classify each one."""
    jobs = [(("matrix", kernel, opt, cname), matrix_text(kernel), f"{kernel}.metal", matrix_flags(opt, cflag))
            for kernel in MATRIX_BODIES for opt in MATRIX_OPTS for cname, cflag in MATRIX_CONTRACTS]
    results = compile_many(jobs, workers)
    cells = []
    for kernel in MATRIX_BODIES:
        for opt in MATRIX_OPTS:
            for cname, _cflag in MATRIX_CONTRACTS:
                comp = results[("matrix", kernel, opt, cname)]
                cell = {"kernel": kernel, "opt": opt, "contract": cname, "flags": list(comp["flags"]),
                        "rc": comp["rc"], "warnings": comp["warnings"]}
                if comp["rc"] == 0:
                    cell.update(classify_cell(comp["air"], kernel))
                    cell["air_sha256"] = sha256_bytes(comp["air"].encode("utf-8"))
                else:
                    cell.update({"verdict": "compile_error", "counts": {}, "instructions": [],
                                 "stderr_tail": comp["stderr_tail"][-300:]})
                cells.append(cell)
    matrix = {"cells": cells, "compiled": sum(1 for c in cells if c["rc"] == 0), "total": len(cells)}
    matrix["checks"] = matrix_checks(matrix)
    matrix["ok"] = all(matrix["checks"].values())
    return matrix


def matrix_verdicts(matrix: dict) -> dict:
    """Short table: kernel -> optimisation level -> contraction mode -> verdict."""
    t: dict = {}
    for c in matrix["cells"]:
        t.setdefault(c["kernel"], {}).setdefault(c["opt"], {})[c["contract"]] = c["verdict"]
    return t


def matrix_checks(matrix: dict) -> dict:
    """The statements the README makes about Apple Metal 4.0 contraction, each one as a boolean."""
    v = matrix_verdicts(matrix)

    def cells(kernel: str, contract: str) -> list:
        return [v.get(kernel, {}).get(o, {}).get(contract) for o in MATRIX_OPTS]

    def fmuladd_cells(kernel: str, contract: str) -> int:
        return sum(c["counts"].get("fmuladd", 0) for c in matrix["cells"]
                   if c["kernel"] == kernel and c["contract"] == contract)

    pragma_kernels = [k for k in MATRIX_BODIES if "pragma" in k]
    return {
        "complete": matrix["compiled"] == matrix["total"] == len(MATRIX_BODIES) * len(MATRIX_OPTS) * len(MATRIX_CONTRACTS),
        "default_contracts_a_b_c_to_fmuladd": cells("A_fused", "default") == ["fused_intrinsic"] * 2
        and fmuladd_cells("A_fused", "default") >= len(MATRIX_OPTS),
        "default_keeps_split_statements_split": cells("B_split", "default") == ["split"] * 2,
        "contract_off_splits_a_b_c": cells("A_fused", "off") == ["split"] * 2 and cells("B_split", "off") == ["split"] * 2,
        "pragmas_split_in_every_mode": all(v.get(k, {}).get(o, {}).get(c) == "split"
                                           for k in pragma_kernels for o in MATRIX_OPTS for c, _f in MATRIX_CONTRACTS),
        "contract_fast_tags_even_split_statements": cells("B_split", "fast") == ["fused_flag"] * 2
        and cells("A_fused", "fast") == ["fused_flag"] * 2,
    }


def matrix_lines(matrix: dict) -> list[str]:
    """Human-readable matrix: one row per probe kernel and optimisation level, with the AIR line of each verdict."""
    index = {(c["kernel"], c["opt"], c["contract"]): c for c in matrix["cells"]}
    names = [c for c, _f in MATRIX_CONTRACTS]
    rows = [f"  {'kernel':<22} {'opt':<4} " + " ".join(f"{n:<22}" for n in names)]
    for kernel in MATRIX_BODIES:
        for opt in MATRIX_OPTS:
            cols = []
            for n in names:
                c = index[(kernel, opt, n)]
                lines = ",".join(str(i["line"]) for i in c["instructions"])
                cols.append(f"{c['verdict']}@{lines}"[:22])
            rows.append(f"  {kernel:<22} {opt:<4} " + " ".join(f"{col:<22}" for col in cols))
    return rows


# ======================================================================================
# 11. Adversarial negative controls (15)
# ======================================================================================
@dataclass(frozen=True)
class NegativeControl:
    name: str
    kernel: str                      # host name -> policy and expectation
    source: str                      # file stem of the extracted text to start from
    expect_rule: str                 # rule that must fire
    description: str
    flags: tuple[str, ...] = COMPILE_FLAGS
    old: str = ""                    # textual mutation; must occur exactly `count` times
    new: str = ""
    count: int = 1


NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    NegativeControl("neg_ffast_math", "det_sdpa_ring", "det_sdpa_ring", "fast_math_flag",
                    "compiled with -ffast-math", flags=("-std=metal4.0", "-ffast-math")),
    NegativeControl("neg_fp_contract_fast", "det_sdpa_ring", "det_sdpa_ring", "fast_math_flag",
                    "compiled with -ffp-contract=fast (implicit FMA contraction)",
                    flags=("-std=metal4.0", "-fno-fast-math", "-ffp-contract=fast")),
    NegativeControl("neg_pragma_reassoc", "det_sdpa_ring", "det_sdpa_ring", "fast_math_flag",
                    "#pragma clang fp reassociate(on) at the top of the kernel body",
                    old="\nuint tid = thread_position_in_threadgroup.x;",
                    new="\n#pragma clang fp reassociate(on)\nuint tid = thread_position_in_threadgroup.x;"),
    NegativeControl("neg_fast_exp_intrinsic", "det_sdpa_ring", "det_sdpa_ring", "air_fast_intrinsic",
                    "fast::exp instead of the precise metal::exp", old="metal::exp(", new="fast::exp(", count=2),
    NegativeControl("neg_nax_relaxed_precision", "det_dense_nax_bf16", "det_dense_nax_bf16",
                    "nax_relaxed_precision", "matmul2d_descriptor(..., relaxed_precision = true)",
                    old="matmul2d_descriptor(16, 32, 16, false, true, false,",
                    new="matmul2d_descriptor(16, 32, 16, false, true, true,"),
    NegativeControl("neg_k_step_32", "det_dense_nax_bf16", "negctl_det_dense_nax_bf16_k32", "nax_k_step",
                    "NAX dense kernel with K step 32 (real generator, bad_k_step path)"),
    NegativeControl("neg_wrong_shuffle_depth", "det_sdpa_ring", "det_sdpa_ring", "simd_tree_shape",
                    "SIMD shuffle tree shortened to depth 4 (mask 1 removed)",
                    old="    l_tile += simd_shuffle_xor(l_tile, 1u);\n", new=""),
    NegativeControl("neg_sametext_fast_log", "sametext_gumbel", "sametext_gumbel", "air_fast_intrinsic",
                    "fast::log instead of the frozen polynomial st_log in the Gumbel kernel",
                    old="float a = st_log(st_uniform(w));", new="float a = fast::log(st_uniform(w));"),
    NegativeControl("neg_sametext_pragma_removed_fast", "sametext_gumbel", "sametext_gumbel", "fast_math_flag",
                    "#pragma METAL fp contract(off) removed and compiled with -ffp-contract=fast",
                    flags=FAST_FLAGS, old=PRAGMA_METAL, new=""),
    NegativeControl("neg_replay_native_exp", "replay_op_exp_det_det", "replay_op_exp_det_det", "native_math_call",
                    "metal::exp instead of det_exp_f32 in the replay kernel",
                    old="y[i] = det_exp_f32(x[i]);", new="y[i] = metal::exp(x[i]);"),
    NegativeControl("neg_replay_float_division", "replay_op_recip_det_det", "replay_op_recip_det_det", "float_division",
                    "division 1.0f / x instead of det_recip_f32 in the replay kernel",
                    old="y[i] = det_recip_f32(x[i]);", new="y[i] = 1.0f / x[i];"),
    NegativeControl("neg_replay_extra_fma", "replay_op_exp_det_det", "replay_op_exp_det_det", "fma_count",
                    "one extra fma site in det_exp_f32 (y + 1 -> fma(y, 0.5, 1))",
                    old="y = y + 1.0f;", new="y = DET_FMA(y, 0.5f, 1.0f);"),
    NegativeControl("neg_replay_fused_abc_latent", "replay_xn_det", "replay_xn_det", "latent_contraction",
                    "a*b+c in one expression in the replay kernel, certified flags (only the default-mode comparison sees it)",
                    old="xn[i] = t * g[c];", new="xn[i] = t * g[c] + x[i];"),
    NegativeControl("neg_replay_fused_abc_default_flags", "replay_xn_det", "replay_xn_det", "implicit_contraction",
                    "a*b+c in one expression, compiled WITHOUT -ffp-contract=off (default mode)",
                    flags=DEFAULT_FLAGS, old="xn[i] = t * g[c];", new="xn[i] = t * g[c] + x[i];"),
    NegativeControl("neg_replay_fp_contract_fast_clean", "replay_qproj_det", "replay_qproj_det", "fast_math_flag",
                    "unchanged replay kernel compiled with -ffp-contract=fast (separate statements get fused)",
                    flags=FAST_FLAGS),
)


def mutate(text: str, nc: NegativeControl) -> str:
    if not nc.old:
        return text
    n = text.count(nc.old)
    if n != nc.count:
        raise ValueError(f"{nc.name}: mutation anchor found {n}x, expected {nc.count}x")
    return text.replace(nc.old, nc.new)


def control_caught(rec: dict, expect_rule: str) -> bool:
    """A control counts only when it compiles, fails, hits the expected rule and names a concrete AIR line."""
    return bool(rec["status"] == "FAIL" and rec["compile"]["rc"] == 0 and expect_rule in rec.get("rules_hit", [])
                and any(d["rule"] == expect_rule and d["line"] > 0 and d["instr"] for d in rec.get("diagnostics", [])))


def run_negative_controls(ext: dict | None = None, air_dir: Path | None = None,
                          workers: int = MAX_WORKERS) -> list[dict]:
    """All negative controls, in registration order (compiled in parallel)."""
    ext = extract_sources() if ext is None else ext
    kernels = ext["kernels"]
    jobs, mutated = [], {}
    for nc in NEGATIVE_CONTROLS:
        mutated[nc.name] = mutate(ext["files"][nc.source]["text"], nc)
        jobs.append((("neg", nc.name), mutated[nc.name], f"{nc.source}.metal", nc.flags))
        if nc.flags == COMPILE_FLAGS and kernels[nc.kernel].policy.check_latent:
            jobs.append((("negdef", nc.name), mutated[nc.name], f"{nc.source}.metal", DEFAULT_FLAGS))
    results = compile_many(jobs, workers)
    out = []
    for nc in NEGATIVE_CONTROLS:
        pol = kernels[nc.kernel].policy
        if nc.flags != COMPILE_FLAGS:       # the fma pin and the default-mode comparison only apply under the certified flags
            pol = Policy(pol.expected, pol.check_native, pol.allow_native, pol.check_fdiv, None, False)
        comp = results[("neg", nc.name)]
        rec = analyze_compiled(nc.kernel, pol, comp, results.get(("negdef", nc.name)))
        diags = rec.get("diagnostics", [])
        concrete = [d for d in diags if d["line"] > 0 and d["instr"]]
        first = next((d for d in diags if d["rule"] == nc.expect_rule and d["line"] > 0),
                     concrete[0] if concrete else None)
        if air_dir and comp["rc"] == 0:
            Path(air_dir).mkdir(parents=True, exist_ok=True)
            (Path(air_dir) / f"{nc.name}.ll").write_text(comp["air"], encoding="utf-8")
        out.append({"name": nc.name, "kernel": nc.kernel, "description": nc.description, "flags": list(nc.flags),
                    "mutated": bool(nc.old), "status": rec["status"], "compile_rc": rec["compile"]["rc"],
                    "expect_rule": nc.expect_rule, "rules_hit": rec.get("rules_hit", []),
                    "diagnostic_count": rec.get("diagnostic_count", 0), "first_diagnostic": first,
                    "diagnostics": diags[:5], "air_sha256": rec.get("air_sha256"),
                    "caught": control_caught(rec, nc.expect_rule)})
    return out


# ======================================================================================
# 12. Self-test and command line
# ======================================================================================
def selftest(repeats: int = DEFAULT_REPEATS, json_out: Path | None = None, air_dir: Path | None = None,
             out=None) -> int:
    """Certify all 26 kernels (`repeats` compilations each), run the 15 negative controls and the FMA matrix.

    Exit code 0 = PASS, 1 = FAIL, 2 = no Metal toolchain on this machine (nothing was checked)."""
    out = out or sys.stdout

    def say(line: str = "") -> None:
        print(line, file=out)

    ok_tool, why = toolchain_available()
    if not ok_tool:
        say(f"SKIPPED: AIR-Cert needs the Apple Metal compiler: {why}. Nothing was checked.")
        say("On CI without macOS use `scripts/release_gate.py --skip-air`.")
        return EXIT_SKIPPED
    ext = extract_sources()
    problems: list[str] = []
    cert = certify_all(ext=ext, air_dir=air_dir, repeats=max(1, repeats))
    tool = cert["toolchain"]
    say(f"AIR-Cert stage A | {tool['version']} | target {tool['target']} | flags {' '.join(cert['compile_flags'])}")
    for module in MODULES:
        say(f"  [{module}]")
        for name, rec in cert["kernels"].items():
            if rec["module"] != module:
                continue
            fm = rec.get("fast_math", {})
            nax = rec.get("nax")
            bits = [f"fmf={fm.get('fmf_flagged_instructions', '?')}", f"air.fast_*={fm.get('air_fast_intrinsic_calls', '?')}",
                    f"fmuladd={fm.get('fmuladd_calls', '?')}", f"fma={rec.get('fma', {}).get('calls', '?')}"]
            if nax:
                k_steps = sorted({k["k_step_effective"] for k in nax["k_loops"]})
                bits.append(f"nax_relaxed_precision=0 in 3 encodings: {rec.get('nax_strict')}, K step {k_steps}")
            red = rec.get("reduction", {})
            trees = [f"{c['op']}{c['masks']}" for c in red.get("simd_chains", [])] + \
                    [t["class"] for t in red.get("fixed_trees", [])]
            if trees:
                bits.append("trees " + ", ".join(trees))
            say(f"  {rec['status']:<4} {name:<34} " + "  ".join(bits))
            if rec["status"] != "PASS":
                problems.append(f"{name}: {rec.get('rules_hit')}")
                for d in rec.get("diagnostics", [])[:3]:
                    say(f"       line {d['line']}: {d['rule']}: {d['detail'][:100]}")
    s = cert["summary"]
    identical = s["bit_identical"] == s["kernels"] and cert["repeats"] >= 2
    say(f"  repeats: {cert['repeats']}x compile, {'bit-identical AIR hash' if identical else 'AIR HASH DIFFERS'} "
        f"in {s['bit_identical']}/{s['kernels']} kernels (certificate {cert['certificate_sha256'][:16]}...)")
    if not identical:
        problems.append("AIR hash differs between repeated compilations")
    if s["pass"] != s["kernels"]:
        problems.append(f"{s['kernels'] - s['pass']} kernel(s) failed")
    if set(s["modules"]) != set(MODULES):
        problems.append(f"modules covered {sorted(s['modules'])} != {sorted(MODULES)}")
    if s["fmf_flagged_instructions"] or s["air_fast_intrinsic_calls"] or s["fmuladd_calls"] or s["fast_math_fn_attributes"]:
        problems.append("fast-math evidence in the production AIR")
    if s["nax_strict"] != s["nax_kernels"] or not s["nax_kernels"]:
        problems.append("a NAX kernel does not have relaxed_precision = false in all three encodings")
    if s["latent_clean"] != s["latent_checked"] or not s["latent_checked"]:
        problems.append("a kernel compiles differently in the default mode (latent contraction)")
    if s["pragma_clean"] != s["pragma_checked"] or not s["pragma_checked"]:
        problems.append("the clang pragma does not remove every llvm.fmuladd")
    negs = run_negative_controls(ext)
    for r in negs:
        d = r["first_diagnostic"] or {}
        say(f"  {'CAUGHT' if r['caught'] else 'MISSED':<6} {r['name']:<36} rule {r['expect_rule']}, "
            f"LLVM-IR line {d.get('line', 0)}")
        if not r["caught"]:
            problems.append(f"negative control {r['name']} was not caught")
    caught = sum(1 for r in negs if r["caught"])
    matrix = fma_matrix()
    say(f"  FMA matrix ({matrix['compiled']}/{matrix['total']} cells compiled, verdict@AIR line):")
    for line in matrix_lines(matrix):
        say(line)
    for name, ok in matrix["checks"].items():
        if not ok:
            problems.append(f"FMA matrix check failed: {name}")
    report = {"schema": SCHEMA, "certificate": cert, "negative_controls": negs, "fma_matrix": matrix,
              "repeats": cert["repeats"], "bit_identical_air": identical, "ok": not problems}
    text = json.dumps(report, sort_keys=True, indent=1, ensure_ascii=True) + "\n"
    leaks = private_hits(text)
    if leaks:
        problems.append(f"the report contains private strings: {sorted(set(leaks))}")
    if json_out is not None:
        Path(json_out).write_text(text, encoding="utf-8")
    if problems:
        say("FAIL: " + "; ".join(problems))
        return 1
    say(f"PASS: {s['pass']}/{s['kernels']} kernels, 0 fast-math flags, 0 air.fast_*, 0 llvm.fmuladd, "
        f"{s['fma_calls_total']} explicit air.fma.f32, strict NAX in {s['nax_strict']}/{s['nax_kernels']} NAX kernels, "
        f"{len(s['modules'])} GPU modules, {cert['repeats']}x bit-identical AIR hash, "
        f"{caught}/{len(negs)} negative controls caught with LLVM-IR line numbers, "
        f"FMA matrix {matrix['compiled']}/{matrix['total']} cells (stage A: front end only)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -B -m zeroulp.air_cert",
                                 description="AIR-Cert stage A: certify the Metal 4.0 AIR / LLVM-IR of the ZeroULP kernels")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true",
                      help="certify the 26 kernels, run the 15 negative controls and the FMA matrix")
    mode.add_argument("--certify", action="store_true", help="print or write the canonical certificate")
    mode.add_argument("--negative", action="store_true", help="run only the negative controls")
    mode.add_argument("--fma-matrix", action="store_true", help="run only the 40-cell FMA contraction probe")
    mode.add_argument("--extract", type=Path, metavar="DIR", help="write the extracted .metal files to DIR")
    mode.add_argument("--analyze", type=Path, metavar="LL", help="analyse one kernel in an existing textual AIR file")
    ap.add_argument("--kernel", help="kernel name for --analyze")
    ap.add_argument("--json", type=Path, metavar="FILE", help="write the JSON result to FILE")
    ap.add_argument("--air-dir", type=Path, help="keep the compiled AIR text files here")
    ap.add_argument("--repeat", type=int, default=DEFAULT_REPEATS, help="compilations for the AIR-hash check")
    a = ap.parse_args(argv)

    if a.extract is not None:
        m = write_extraction(a.extract)
        print(canonical_json({"files": sorted(m["files"]), "origins_sha256": m["origins_sha256"]}))
        return 0
    if a.analyze is not None:
        if not a.kernel:
            ap.error("--analyze needs --kernel")
        rec = analyze_air(canonicalize_air(a.analyze.read_text(encoding="utf-8")), a.kernel)
        print(json.dumps(rec, sort_keys=True, indent=1))
        return 0 if rec["status"] == "PASS" else 1
    if a.selftest:
        return selftest(a.repeat, a.json, a.air_dir)
    ok_tool, why = toolchain_available()
    if not ok_tool:
        print(f"SKIPPED: AIR-Cert needs the Apple Metal compiler: {why}.")
        return EXIT_SKIPPED
    if a.certify:
        man = certify_all(air_dir=a.air_dir, repeats=max(1, a.repeat))
        text = json.dumps(man, sort_keys=True, indent=1, ensure_ascii=True) + "\n"
        if a.json:
            a.json.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        return 0 if man["summary"]["pass"] == man["summary"]["kernels"] else 1
    if a.fma_matrix:
        matrix = fma_matrix()
        if a.json:
            a.json.write_text(json.dumps(matrix, sort_keys=True, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
        print(f"AIR-Cert FMA contraction matrix: {matrix['compiled']}/{matrix['total']} cells compiled (verdict@AIR line)")
        print("\n".join(matrix_lines(matrix)))
        for name, ok in matrix["checks"].items():
            print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        return 0 if matrix["ok"] else 1
    res = run_negative_controls(air_dir=a.air_dir)
    text = json.dumps([{k: r[k] for k in ("name", "status", "caught", "rules_hit", "first_diagnostic")}
                       for r in res], sort_keys=True, indent=1)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if all(r["caught"] for r in res) else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
