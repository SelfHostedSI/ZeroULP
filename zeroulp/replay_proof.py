"""ReplayProof: a pure C99 CPU replays an Apple GPU transformer layer Bit for Bit (0 ULP).

One shared fp32 core, `c_ref/replay_core.h`, is compiled twice from the same source text:

* by any C99 compiler into `libreplay_cpu` (`-ffp-contract=off -fno-fast-math`, no Metal, no Apple dependency), and
* verbatim as the header of the Metal kernels below (`mx.fast.metal_kernel`, MLX default math mode).

The core contains its own `det_exp_f32` (Cody-Waite + fixed minimax polynomial + 2^k via bits), `det_rsqrt_f32` and
`det_recip_f32` (bit-level start value + fixed Newton steps, no division), `det_bf16_rne` (integer round-to-nearest-even),
and one fixed pairwise summation tree for every reduction (RMSNorm, Q projection, scores, split-K softmax blocks,
online-softmax merge, output projection). Every product that is added afterwards sits in its own statement, because
Metal contracts `a*b+c` inside one expression into an fma even in the safe math mode, while C with
`-ffp-contract=off` never does. With that, the CPU and the GPU produce the same bits for the same layer, and the
result does not depend on the batch size M.

Scope: measured on an Apple ARM64 CPU against the Apple M5 Ultra GPU. The C99 reference is portable on purpose, but
x86 / Linux have not been measured yet: `--cpu-only` prints the SHA-256 of every CPU result and compares it with the
values the Apple GPU produced (pinned below), so anyone with an x86 Linux machine can check the claim without a GPU.

Command line:
    python3 -B -m zeroulp.replay_proof --selftest    # live CPU == GPU self-test (about 1 s): JSON on stdout, PASS/FAIL on stderr
    python3 -B -m zeroulp.replay_proof --cpu-only    # no GPU needed: C99 results vs the pinned Apple GPU SHA-256

Exit codes: 0 pass, 1 fail, 2 skipped (missing NumPy, C reference files or C compiler, or no MLX / Metal GPU for `--selftest`).
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if __name__ != "__main__" or exc.name != "numpy":
        raise
    np = None

mx = None
if np is not None and not (__name__ == "__main__" and "--cpu-only" in sys.argv[1:]):
    try:
        import mlx.core as mx
    except ImportError:  # pragma: no cover - depends on the interpreter
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_REF = os.path.join(ROOT, "c_ref")
CORE_H = os.path.join(C_REF, "replay_core.h")
CPU_C = os.path.join(C_REF, "replay_cpu.c")

if __name__ == "__main__" and not all(os.path.isfile(p) for p in (CORE_H, CPU_C, os.path.join(C_REF, "replay_cpu.h"))):
    print(json.dumps({"skipped": "missing C reference files, run from the repository root with c_ref/"}))
    sys.exit(2)

# ======================================================================================
# Geometry (read from the one source, replay_core.h)
# ======================================================================================


def _read_dims() -> dict:
    out = {}
    with open(CORE_H, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "#define" and parts[1] in ("RP_D", "RP_HQ", "RP_HKV", "RP_DH", "RP_CH"):
                out[parts[1][3:]] = int(parts[2])
    return out


DIMS = _read_dims()
D, HQ, HKV, DH, CH = (DIMS[k] for k in ("D", "HQ", "HKV", "DH", "CH"))

FLAG_REVSUM = 1          # negative control: reversed linear sums instead of the fixed tree
FLAG_BF16_TRUNC = 2      # negative control: truncate to bf16 instead of RNE

SEED_WEIGHTS = 74_001    # same seeds as the full measurement, so the self-test reproduces its numbers
SEED_OPS = 74_100
FLIP_BIT = 16            # lowest bf16 mantissa bit
M_MAX = 17

SELFTEST_OPS = 1 << 20   # 1,048,576 values per operation
SELFTEST_L = 128
SELFTEST_M = 5
REL_L2_LIMIT = 1e-4
OP_REL_LIMIT = 1e-6

# SHA-256 of the results the Apple M5 Ultra GPU produced for exactly these inputs (`det` kernels, MLX 0.32.4). The
# layer values were recorded in the full measurement, the operation values were cross-checked against the original
# research kernels; a CPU on any platform must reproduce all of them.
GPU_SHA256 = {
    "exp": "9d20ed854d4c81de05785dec48ef6a803f75c20db639ed5cf1f001f9ef73aa37",
    "rsqrt": "09d5649565a82316c4f93bfc9d1eb22e55ccd792a0697b1d179dea74e552188b",
    "bf16": "9bc53ca65060de59e1335fed7e0d6c354e07b5a3db17966d20f656372c3fb4fe",
    "layer_L128_M5_y": "36f09e6206d1ed8138118c4e8653a3b3b95c422cad12d550b5281c23d32082c3",
    "layer_L128_M5_yb": "6e76195faa2e821bd097d44351f9fa187f48751fd08c1ea8175506ebee590bd7",
}
# SHA-256 of the generated inputs; if these differ on another platform, NumPy produced different inputs and an output
# mismatch says nothing about the C99 reference.
INPUT_SHA256 = {
    "exp": "73e30d544ca8df74d2e30269a361090c7242a790c1d539cfdc58226f94335356",
    "rsqrt": "cbed99f41e1059b80f7d909f01d483c6cc75f4d98672416755634ad752b15a56",
    "bf16": "10bca246fc3ea5de0dd3bedf55284b84127065c21713b4fe5a66898d17d2e737",
    "layer_L128": "3af5fc7eb8a5d04d5145ba703170b3c4a77fba71a8345049a55931ab1c22a85f",
}


def core_sha256() -> str:
    with open(CORE_H, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def bitdiff(a: np.ndarray, b: np.ndarray) -> int:
    a = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    b = np.ascontiguousarray(b, dtype=np.float32).view(np.uint32)
    return int(np.count_nonzero(a != b))


# ======================================================================================
# 1. C99 CPU reference: build (into a temporary directory) and call via ctypes
# ======================================================================================
_C_FLAGS = ("-std=c99", "-O2", "-fno-fast-math", "-Wall", "-Wextra", "-Werror", "-pedantic")
CONTRACT = {"ref": "-ffp-contract=off", "fast": "-ffp-contract=fast"}   # `fast` only for a negative control
_BUILD: dict = {}
_TMP: list = []


def find_compiler() -> str | None:
    """`CC` first, then the system compiler. Other toolchains on `PATH` (Lean, for example, ships its own `clang`
    without the platform headers) must not win over it, so the system path comes before a bare `PATH` lookup."""
    if sys.platform == "darwin":
        names = (os.environ.get("CC"), "/usr/bin/clang", "/usr/bin/cc", "clang", "cc")
    else:
        names = (os.environ.get("CC"), "/usr/bin/cc", "/usr/bin/gcc", "/usr/bin/clang", "cc", "gcc", "clang")
    for name in names:
        if name and shutil.which(name):
            return name
    return None


def compiler_version(compiler: str | None = None) -> str:
    compiler = compiler or find_compiler()
    if compiler is None:
        return "none"
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=60)
    return proc.stdout.splitlines()[0].strip() if proc.returncode == 0 and proc.stdout else "unknown"


def _build_dir() -> str:
    if not _TMP:
        tmp = tempfile.TemporaryDirectory(prefix="zeroulp_replay_")
        atexit.register(tmp.cleanup)
        _TMP.append(tmp)
    return _TMP[0].name


def build_command(compiler: str, out_path: str, variant: str = "ref") -> list[str]:
    link = ["-dynamiclib"] if sys.platform == "darwin" else ["-fPIC", "-shared"]
    cmd = [compiler, *_C_FLAGS, CONTRACT[variant], *link, CPU_C, "-o", out_path]
    return cmd if sys.platform == "darwin" else cmd + ["-lm"]


class ReferenceBuildError(RuntimeError):
    """The C reference did not build. No numerical comparison took place."""


def build_c_reference(variant: str = "ref", build_dir: str | None = None) -> str:
    """Compile `c_ref/replay_cpu.c` (warnings are errors) and return the library path. Nothing is written into the
    repository: the default build directory is a temporary directory that is removed at exit."""
    key = (variant, build_dir)
    if key in _BUILD:
        return _BUILD[key]
    compiler = find_compiler()
    if compiler is None:
        raise FileNotFoundError("no C compiler found (set CC, or install clang / gcc)")
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    out = os.path.join(build_dir or _build_dir(), f"libreplay_cpu_{variant}{suffix}")
    proc = subprocess.run(build_command(compiler, out, variant), capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or proc.stderr.strip():
        raise ReferenceBuildError(f"C99 build failed ({variant}):\n{proc.stderr.strip()}")
    _BUILD[key] = out
    return out


_F32P = ctypes.POINTER(ctypes.c_float)


class CPU:
    """ctypes wrapper around one built variant of the C99 reference."""

    def __init__(self, variant: str = "ref", build_dir: str | None = None):
        self.path = build_c_reference(variant, build_dir)
        lib = self.lib = ctypes.CDLL(self.path)
        for fn in ("rp_exp_arr", "rp_rsqrt_arr", "rp_recip_arr", "rp_native_exp_arr", "rp_native_rsqrt_arr"):
            getattr(lib, fn).argtypes = [_F32P, _F32P, ctypes.c_int64]
            getattr(lib, fn).restype = None
        lib.rp_bf16_arr.argtypes = [_F32P, _F32P, ctypes.c_int64, ctypes.c_int32]
        lib.rp_bf16_arr.restype = None
        lib.rp_tree_sum.argtypes = [_F32P, ctypes.c_int32]
        lib.rp_tree_sum.restype = ctypes.c_float
        lib.rp_dims.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        lib.rp_dims.restype = None
        lib.rp_layer.argtypes = [ctypes.c_int32, ctypes.c_int32] + [_F32P] * 9 + [ctypes.c_int32]
        lib.rp_layer.restype = ctypes.c_int32

    @staticmethod
    def _p(a: np.ndarray):
        return a.ctypes.data_as(_F32P)

    @staticmethod
    def _f32(a) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=np.float32)

    def dims(self) -> tuple:
        out = (ctypes.c_int32 * 5)()
        self.lib.rp_dims(out)
        return tuple(int(v) for v in out)

    def _elementwise(self, name: str, x) -> np.ndarray:
        x = self._f32(x).ravel()
        y = np.empty_like(x)
        getattr(self.lib, name)(self._p(x), self._p(y), x.size)
        return y

    def exp(self, x):
        return self._elementwise("rp_exp_arr", x)

    def rsqrt(self, x):
        return self._elementwise("rp_rsqrt_arr", x)

    def recip(self, x):
        return self._elementwise("rp_recip_arr", x)

    def native_exp(self, x):
        return self._elementwise("rp_native_exp_arr", x)

    def native_rsqrt(self, x):
        return self._elementwise("rp_native_rsqrt_arr", x)

    def bf16(self, x, trunc: bool = False) -> np.ndarray:
        x = self._f32(x).ravel()
        y = np.empty_like(x)
        self.lib.rp_bf16_arr(self._p(x), self._p(y), x.size, 1 if trunc else 0)
        return y

    def tree_sum(self, x) -> float:
        x = self._f32(x).ravel()
        return float(self.lib.rp_tree_sum(self._p(x), x.size))

    def layer(self, raw: dict, m_rows: int, flags: int = 0) -> dict:
        """raw: x [>= M, D], g [D], wq / wo [D, D], k / v [L, HKV, DH] (fp32 raw values, quantised to bf16 inside)."""
        x = self._f32(raw["x"][:m_rows])
        g, wq, wo, k, v = (self._f32(raw[n]) for n in ("g", "wq", "wo", "k", "v"))
        a = np.empty((m_rows, D), np.float32)
        y = np.empty_like(a)
        yb = np.empty_like(a)
        rc = self.lib.rp_layer(m_rows, int(k.shape[0]), *(self._p(t) for t in (x, g, wq, wo, k, v, a, y, yb)), flags)
        if rc != 0:
            raise ValueError(f"rp_layer returned {rc} (1 = wrong geometry, 2 = out of memory)")
        return {"a": a, "y": y, "yb": yb}


# ======================================================================================
# 2. Metal GPU kernels: the same core, verbatim, behind a few Metal macros
# ======================================================================================
VARIANTS = ("det", "native")
METAL_PREFIX = """
#define DET_FMA(a, b, c) metal::fma((a), (b), (c))
#define DET_INLINE inline
#define DET_U32 uint
#define DET_I32 int
#define DET_AS_U32(x) as_type<uint>(x)
#define DET_AS_F32(u) as_type<float>(u)
#define DET_PRIV thread
#define DET_GIN const device float *
#define DET_GOUT device float *
"""
SELECT = {
    "det": "#define DET_EXP_SEL det_exp_f32\n#define DET_RSQRT_SEL det_rsqrt_f32\n#define DET_RECIP_SEL det_recip_f32\n",
    "native": "#define DET_EXP_SEL metal::exp\n#define DET_RSQRT_SEL metal::rsqrt\n#define DET_RECIP_SEL(z) (1.0f / (z))\n",
}

_OPS = {
    "exp_det": "det_exp_f32(x[i])", "exp_native": "metal::exp(x[i])",
    "rsqrt_det": "det_rsqrt_f32(x[i])", "rsqrt_native": "metal::rsqrt(x[i])",
    "recip_det": "det_recip_f32(x[i])", "bf16": "det_bf16_rne(x[i])",
}

_LAYER = {
    "rms": (["x"], ["r"], """
        uint m = thread_position_in_grid.x; if (m >= (uint)M) return;
        r[m] = det_rms_factor(x + m * RP_D, RP_D);"""),
    "xn": (["x", "g", "r"], ["xn"], """
        uint i = thread_position_in_grid.x; if (i >= (uint)(M * RP_D)) return;
        uint m = i / RP_D; uint c = i % RP_D;
        float t = x[i] * r[m];
        xn[i] = t * g[c];"""),
    "qproj": (["xn", "wq"], ["q"], """
        uint i = thread_position_in_grid.x; if (i >= (uint)(M * RP_D)) return;
        uint m = i / RP_D; uint o = i % RP_D;
        float d = det_dot_tree(xn + m * RP_D, 1, wq + o, RP_D, RP_D);
        q[i] = d * RP_QSCALE;"""),
    "scores": (["q", "k"], ["s"], """
        uint i = thread_position_in_grid.x; if (i >= (uint)(M * RP_HQ * L)) return;
        uint j = i % L; uint mh = i / L; uint h = mh % RP_HQ; uint m = mh / RP_HQ;
        uint g = h / (RP_HQ / RP_HKV);
        s[i] = det_dot_tree(q + m * RP_D + h * RP_DH, 1, k + j * (RP_HKV * RP_DH) + g * RP_DH, 1, RP_DH);"""),
    "stats": (["s"], ["p", "cm", "cl"], """
        uint i = thread_position_in_grid.x; uint C = L / RP_CH; if (i >= (uint)(M * RP_HQ) * C) return;
        uint mh = i / C; uint c = i % C; uint base = mh * L + c * RP_CH;
        float mc;
        cl[i] = det_chunk_stats(s + base, p + base, RP_CH, &mc);
        cm[i] = mc;"""),
    "chunkout": (["p", "v"], ["oc"], """
        uint i = thread_position_in_grid.x; uint C = L / RP_CH; if (i >= (uint)(M * RP_HQ) * C * RP_DH) return;
        uint d = i % RP_DH; uint t = i / RP_DH; uint c = t % C; uint mh = t / C; uint h = mh % RP_HQ;
        uint g = h / (RP_HQ / RP_HKV);
        oc[i] = det_dot_tree(p + mh * L + c * RP_CH, 1, v + c * RP_CH * (RP_HKV * RP_DH) + g * RP_DH + d,
                             RP_HKV * RP_DH, RP_CH);"""),
    "merge": (["cm", "cl", "oc"], ["att"], """
        uint i = thread_position_in_grid.x; if (i >= (uint)(M * RP_D)) return;
        uint C = L / RP_CH; uint m = i / RP_D; uint hd = i % RP_D; uint h = hd / RP_DH; uint d = hd % RP_DH;
        det_mtree t;
        for (uint c = 0; c < C; c++) {
            uint idx = (m * RP_HQ + h) * C + c;
            det_merge_push(&t, (int)c, cm[idx], cl[idx], oc[idx * RP_DH + d]);
        }
        att[i] = det_merge_result(&t, (int)C);"""),
    "out": (["x", "att", "wo"], ["a", "y", "yb"], """
        uint i = thread_position_in_grid.x; if (i >= (uint)(M * RP_D)) return;
        uint m = i / RP_D; uint o = i % RP_D;
        float av = det_dot_tree(att + m * RP_D, 1, wo + o, RP_D, RP_D);
        float xv = x[i];
        float yv = xv + av;
        a[i] = av;
        y[i] = yv;
        yb[i] = det_bf16_rne(yv);"""),
}

_KERNELS: dict = {}


def _need_mlx() -> None:
    if mx is None:
        raise RuntimeError("MLX is not importable: GPU functions are unavailable")


def metal_header(variant: str) -> str:
    with open(CORE_H, encoding="utf-8") as handle:
        return METAL_PREFIX + SELECT[variant] + handle.read()


def _kernel(name: str, variant: str, inputs: list, outputs: list, body: str):
    key = (name, variant)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(name=f"replay_{name}_{variant}", input_names=inputs, output_names=outputs,
                                             source=body, header=metal_header(variant))
    return _KERNELS[key]


def _threadgroup(n: int) -> tuple:
    return (max(1, min(256, int(n))), 1, 1)


def gpu_op(name: str, x) -> np.ndarray:
    """Element-wise GPU operation: `exp_det`, `exp_native`, `rsqrt_det`, `rsqrt_native`, `recip_det` or `bf16`."""
    _need_mlx()
    variant = "native" if name.endswith("_native") else "det"
    body = "uint i = thread_position_in_grid.x; if (i >= (uint)N) return; y[i] = %s;" % _OPS[name]
    k = _kernel("op_" + name, variant, ["x"], ["y"], body)
    xa = mx.array(np.ascontiguousarray(x, dtype=np.float32).ravel())
    n = int(xa.size)
    (y,) = k(inputs=[xa], template=[("N", n)], grid=(n, 1, 1), threadgroup=_threadgroup(n),
             output_shapes=[(n,)], output_dtypes=[mx.float32])
    return np.array(y)


def gpu_layer(raw: dict, m_rows: int, variant: str = "det") -> dict:
    """The same layer as `CPU.layer` on the GPU: bf16 quantisation, then 8 kernels (RMSNorm .. output + residual)."""
    _need_mlx()
    q = {}
    for n in ("x", "g", "wq", "wo", "k", "v"):
        a = np.ascontiguousarray(raw[n][:m_rows] if n == "x" else raw[n], dtype=np.float32)
        q[n] = mx.array(gpu_op("bf16", a))
    L = int(np.asarray(raw["k"]).shape[0])
    C = L // CH
    if L < CH or L % CH or C & (C - 1):
        raise ValueError(f"L = {L} must be {CH} times a power of two")
    tpl = [("M", int(m_rows)), ("L", L)]

    def run(name, ins, shapes, n):
        inputs, outputs, body = _LAYER[name]
        return _kernel(name, variant, inputs, outputs, body)(
            inputs=ins, template=tpl, grid=(int(n), 1, 1), threadgroup=_threadgroup(n),
            output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes))

    (r,) = run("rms", [q["x"]], [(m_rows,)], m_rows)
    (xn,) = run("xn", [q["x"], q["g"], r], [(m_rows * D,)], m_rows * D)
    (qq,) = run("qproj", [xn, q["wq"]], [(m_rows * D,)], m_rows * D)
    (s,) = run("scores", [qq, q["k"]], [(m_rows * HQ * L,)], m_rows * HQ * L)
    p, cm, cl = run("stats", [s], [(m_rows * HQ * L,), (m_rows * HQ * C,), (m_rows * HQ * C,)], m_rows * HQ * C)
    (oc,) = run("chunkout", [p, q["v"]], [(m_rows * HQ * C * DH,)], m_rows * HQ * C * DH)
    (att,) = run("merge", [cm, cl, oc], [(m_rows * D,)], m_rows * D)
    a, y, yb = run("out", [q["x"], att, q["wo"]], [(m_rows * D,)] * 3, m_rows * D)
    mx.eval(a, y, yb)
    return {n: np.array(t).reshape(m_rows, D) for n, t in (("a", a), ("y", y), ("yb", yb))}


# ======================================================================================
# 3. Inputs (fixed seeds, synthetic) and a float64 reference
# ======================================================================================
def weights() -> dict:
    rng = np.random.default_rng(SEED_WEIGHTS)
    return {"g": (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32),
            "wq": (rng.standard_normal((D, D)) / np.sqrt(D)).astype(np.float32),
            "wo": (rng.standard_normal((D, D)) / np.sqrt(D)).astype(np.float32)}


def layer_inputs(L: int, w: dict | None = None) -> dict:
    """Raw inputs for context length L: 17 activation rows and a KV cache [L, HKV, DH]."""
    rng = np.random.default_rng(SEED_WEIGHTS + L)
    raw = dict(w if w is not None else weights())
    raw["x"] = rng.standard_normal((M_MAX, D)).astype(np.float32)
    raw["k"] = (2.0 * rng.standard_normal((L, HKV, DH))).astype(np.float32)
    raw["v"] = rng.standard_normal((L, HKV, DH)).astype(np.float32)
    return raw


def op_inputs(n: int = SELFTEST_OPS) -> dict:
    """exp in [-20, 0] (multiples of ln 2 and their neighbours, rounding midpoints of k, a dense grid, random values),
    rsqrt log-uniform in [1e-6, 1e6] plus powers of two and neighbours, bf16 random bit patterns with exact ties
    (even and odd), near-ties, subnormals, overflow, infinities and NaN."""
    rng = np.random.default_rng(SEED_OPS)
    f32 = np.float32
    ln2 = np.log(2.0)
    ks = np.arange(-29, 1, dtype=np.float64)
    core = np.concatenate([ks * ln2, (ks + 0.5) * ln2]).astype(f32)
    core = core[(core >= -20.0) & (core <= 0.0)]
    special = np.concatenate([np.array([-20.0, -0.0, 0.0, -1e-30, -1e-7], f32), core,
                              np.nextafter(core, f32(-np.inf)), np.nextafter(core, f32(np.inf))]).astype(f32)
    special = special[(special >= -20.0) & (special <= 0.0)]
    rest = n - special.size
    x_exp = np.concatenate([special, np.linspace(-20.0, 0.0, rest // 2, dtype=f32),
                            rng.uniform(-20.0, 0.0, rest - rest // 2).astype(f32)])
    p2 = np.ldexp(1.0, np.arange(-19, 20)).astype(f32)
    special_r = np.concatenate([np.array([1e-6, 1e6, 1.0, 2.0, 3.0, 0.5], f32), p2,
                                np.nextafter(p2, f32(0)), np.nextafter(p2, f32(np.inf))]).astype(f32)
    rest = n - special_r.size
    x_rsqrt = np.concatenate([special_r, np.exp(rng.uniform(np.log(1e-6), np.log(1e6), rest)).astype(f32)])
    x_rsqrt = np.clip(x_rsqrt, f32(1e-6), f32(1e6))
    quarter = n // 4
    rand = rng.integers(0, 1 << 32, quarter, dtype=np.uint64).astype(np.uint32)
    high = rng.integers(0, 1 << 16, quarter, dtype=np.uint64).astype(np.uint32) << np.uint32(16)
    ties = high | np.uint32(0x8000)
    near = high | rng.choice(np.array([0x7FFF, 0x8001, 0x0001, 0xFFFF], np.uint32), quarter)
    rest = n - 3 * quarter
    edge = np.array([0x7F7F8000, 0x7F7FFFFF, 0xFF7F8000, 0x00008000, 0x80018000, 0x00000001, 0x7F800000,
                     0xFF800000, 0x7FC00001, 0x3F808000, 0x3F818000, 0x00000000, 0x80000000], np.uint32)
    more = rng.integers(0, 1 << 32, rest - edge.size, dtype=np.uint64).astype(np.uint32)
    bits = np.concatenate([rand, ties, near, edge, more])
    return {"exp": x_exp.astype(f32), "rsqrt": x_rsqrt.astype(f32), "bf16": bits.view(f32), "bf16_ties": int(ties.size)}


def reference_f64(raw: dict, m_rows: int, cpu: CPU) -> dict:
    """float64 reference of the same layer on the same bf16 values (exact exp / sqrt, plain softmax)."""
    def qz(a) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        return cpu.bf16(a).reshape(a.shape).astype(np.float64)

    q = {n: qz(raw[n][:m_rows] if n == "x" else raw[n]) for n in ("x", "g", "wq", "wo", "k", "v")}
    x = q["x"]
    r = 1.0 / np.sqrt((x * x).mean(axis=1) + float(np.float32(1e-6)))
    xn = x * r[:, None] * q["g"][None, :]
    qh = ((xn @ q["wq"]) / np.sqrt(DH)).reshape(m_rows, HQ, DH)
    grp = np.arange(HQ) // (HQ // HKV)
    s = np.einsum("mhd,lhd->mhl", qh, q["k"][:, grp, :])
    s = s - s.max(axis=2, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=2, keepdims=True)
    att = np.einsum("mhl,lhd->mhd", p, q["v"][:, grp, :]).reshape(m_rows, D)
    a = att @ q["wo"]
    return {"a": a, "y": x + a}


def rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(got.astype(np.float64) - ref) / np.linalg.norm(ref))


def flip_bit(a: np.ndarray, idx: tuple, bit: int = FLIP_BIT) -> np.ndarray:
    b = np.array(a, dtype=np.float32, copy=True)
    b.view(np.uint32)[idx] ^= np.uint32(1 << bit)
    return b


# ======================================================================================
# 4. CPU-only check (any platform) and the live CPU == GPU self-test
# ======================================================================================
def cpu_results(n_ops: int = SELFTEST_OPS) -> dict:
    """C99 results and input hashes of the self-test cells, without any GPU."""
    cpu = CPU()
    ops = op_inputs(n_ops)
    raw = layer_inputs(SELFTEST_L)
    lay = cpu.layer(raw, SELFTEST_M)
    out = {"exp": cpu.exp(ops["exp"]), "rsqrt": cpu.rsqrt(ops["rsqrt"]), "bf16": cpu.bf16(ops["bf16"]),
           f"layer_L{SELFTEST_L}_M{SELFTEST_M}_y": lay["y"], f"layer_L{SELFTEST_L}_M{SELFTEST_M}_yb": lay["yb"]}
    layer_in = b"".join(np.ascontiguousarray(raw[n], dtype=np.float32).tobytes() for n in ("x", "g", "wq", "wo", "k", "v"))
    inputs = {"exp": sha_arr(ops["exp"]), "rsqrt": sha_arr(ops["rsqrt"]), "bf16": sha_arr(ops["bf16"]),
              f"layer_L{SELFTEST_L}": hashlib.sha256(layer_in).hexdigest()}
    return {"cpu": cpu, "ops": ops, "raw": raw, "outputs": out, "input_sha256": inputs,
            "output_sha256": {k: sha_arr(v) for k, v in out.items()}}


def cpu_only_check(n_ops: int = SELFTEST_OPS) -> dict:
    r = cpu_results(n_ops)
    cells = {}
    for name, sha in r["output_sha256"].items():
        cells[name] = {"cpu_sha256": sha, "apple_gpu_sha256": GPU_SHA256[name], "match": sha == GPU_SHA256[name]}
    inputs = {k: {"sha256": v, "expected": INPUT_SHA256[k], "match": v == INPUT_SHA256[k]}
              for k, v in r["input_sha256"].items()}
    return {"machine": platform.machine(), "system": platform.system(), "compiler": compiler_version(),
            "core_sha256": core_sha256(), "inputs": inputs, "cells": cells,
            "matches": sum(c["match"] for c in cells.values()), "cells_total": len(cells),
            "ok": all(c["match"] for c in cells.values()) and all(i["match"] for i in inputs.values())}


def selftest(n_ops: int = SELFTEST_OPS) -> dict:
    """Operations CPU == GPU (exp, rsqrt, bf16), one full layer CPU == GPU (L = 128, M = 5) incl. batch invariance and
    the pinned SHA-256 of the full measurement, accuracy vs float64, and two negative controls that must differ."""
    _need_mlx()
    t0 = time.time()
    r = cpu_results(n_ops)
    cpu, ops, raw, out = r["cpu"], r["ops"], r["raw"], r["outputs"]
    res: dict = {"device": str(mx.default_device()), "compiler": compiler_version(), "core_sha256": core_sha256(), "n_ops": n_ops,
                 "layer": {"L": SELFTEST_L, "M": SELFTEST_M}}
    o = {}
    for name in ("exp", "rsqrt"):
        x = ops[name]
        gpu = gpu_op(name + "_det", x)
        ref = np.exp(x.astype(np.float64)) if name == "exp" else 1.0 / np.sqrt(x.astype(np.float64))
        native_cpu = cpu.native_exp(x) if name == "exp" else cpu.native_rsqrt(x)
        o[name] = {"n": int(x.size), "bit_diffs": bitdiff(out[name], gpu),
                   "max_rel_error_vs_f64": float(np.max(np.abs(out[name].astype(np.float64) - ref) / ref)),
                   "native_bit_diffs": bitdiff(native_cpu, gpu_op(name + "_native", x)),
                   "gpu_sha256": sha_arr(gpu)}
    gpu_b = gpu_op("bf16", ops["bf16"])
    o["bf16"] = {"n": int(ops["bf16"].size), "exact_ties": ops["bf16_ties"], "bit_diffs": bitdiff(out["bf16"], gpu_b),
                 "gpu_sha256": sha_arr(gpu_b)}
    res["ops"] = o
    tag = f"layer_L{SELFTEST_L}_M{SELFTEST_M}"
    g = gpu_layer(raw, SELFTEST_M)
    c = {"y": out[tag + "_y"], "yb": out[tag + "_yb"], "a": cpu.layer(raw, SELFTEST_M)["a"]}
    single = {"cpu": 0, "gpu": 0}
    for i in range(SELFTEST_M):
        one = dict(raw, x=raw["x"][i:i + 1])
        single["cpu"] += bitdiff(cpu.layer(one, 1)["y"][0], c["y"][i])
        single["gpu"] += bitdiff(gpu_layer(one, 1)["y"][0], g["y"][i])
    ref = reference_f64(raw, SELFTEST_M, cpu)
    res["layer"].update({
        "bit_diffs_y": bitdiff(c["y"], g["y"]), "bit_diffs_a": bitdiff(c["a"], g["a"]), "bit_diffs_yb": bitdiff(c["yb"], g["yb"]),
        "sha256_y_cpu": sha_arr(c["y"]), "sha256_y_gpu": sha_arr(g["y"]), "sha256_yb_gpu": sha_arr(g["yb"]),
        "batch_vs_single_row_diffs": single,
        "rel_l2_a_vs_f64": max(rel_l2(c["a"], ref["a"]), rel_l2(g["a"], ref["a"])),
        "rel_l2_y_vs_f64": max(rel_l2(c["y"], ref["y"]), rel_l2(g["y"], ref["y"]))})
    neg = {"neg_native_exp": bitdiff(gpu_layer(raw, SELFTEST_M, "native")["y"], c["y"]),
           "neg_input_1bit_flip": bitdiff(cpu.layer(dict(raw, x=flip_bit(raw["x"], (0, 0))), SELFTEST_M)["y"], g["y"])}
    res["negative_controls"] = {k: {"bit_diffs_y": v, "caught": v > 0} for k, v in neg.items()}
    lay = res["layer"]
    pinned = {"exp": o["exp"]["gpu_sha256"], "rsqrt": o["rsqrt"]["gpu_sha256"], "bf16": o["bf16"]["gpu_sha256"],
              tag + "_y": lay["sha256_y_gpu"], tag + "_yb": lay["sha256_yb_gpu"]}
    res["pinned_gpu_sha256_match"] = {k: v == GPU_SHA256[k] for k, v in pinned.items()} if n_ops == SELFTEST_OPS else {}
    ops_ok = all(o[k]["bit_diffs"] == 0 for k in o) and all(o[k]["max_rel_error_vs_f64"] <= OP_REL_LIMIT for k in ("exp", "rsqrt"))
    layer_ok = (lay["bit_diffs_y"] == 0 and lay["bit_diffs_a"] == 0 and lay["bit_diffs_yb"] == 0
                and lay["sha256_y_cpu"] == lay["sha256_y_gpu"] and single == {"cpu": 0, "gpu": 0}
                and max(lay["rel_l2_a_vs_f64"], lay["rel_l2_y_vs_f64"]) <= REL_L2_LIMIT)
    res["summary"] = {"ops_ok": ops_ok, "layer_ok": layer_ok,
                      "pinned_sha256_ok": all(res["pinned_gpu_sha256_match"].values()),
                      "negative_controls_caught": sum(v["caught"] for v in res["negative_controls"].values()),
                      "seconds": round(time.time() - t0, 2)}
    res["ok"] = bool(ops_ok and layer_ok and res["summary"]["pinned_sha256_ok"]
                     and res["summary"]["negative_controls_caught"] == len(neg))
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="ReplayProof: pure C99 CPU == Metal GPU, 0 ULP (self-test)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="live CPU == GPU self-test (default)")
    mode.add_argument("--cpu-only", action="store_true", help="no GPU: compare the C99 results with the pinned Apple GPU SHA-256")
    args = ap.parse_args(argv)
    if np is None:
        print(json.dumps({"skipped": 'NumPy required. In a checkout, run python3 -m pip install -e ".[cpu]"'}))
        return 2
    if find_compiler() is None:
        print(json.dumps({"skipped": "no C compiler (set CC, or install clang / gcc)"}))
        return 2
    if args.cpu_only:
        try:
            result = cpu_only_check()
        except (ReferenceBuildError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"skipped": "C99 reference build failed"}))
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(result, indent=1))
        bad_inputs = [k for k, v in result["inputs"].items() if not v["match"]]
        sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: C99 on {result['machine']} {result['system']} matches the Apple "
                         f"GPU SHA-256 in {result['matches']}/{result['cells_total']} cells"
                         + (f" (inputs differ: {', '.join(bad_inputs)})" if bad_inputs else "") + "\n")
        return 0 if result["ok"] else 1
    if mx is None or not mx.metal.is_available():
        print(json.dumps({"skipped": "no MLX / no Metal GPU (use --cpu-only)"}))
        return 2
    result = selftest()
    print(json.dumps(result, indent=1))
    o, lay, s = result["ops"], result["layer"], result["summary"]
    sys.stderr.write(f"{'PASS' if result['ok'] else 'FAIL'}: C99 CPU == Metal GPU, exp/rsqrt/bf16 "
                     f"{o['exp']['bit_diffs']}/{o['rsqrt']['bit_diffs']}/{o['bf16']['bit_diffs']} bit diffs on "
                     f"{result['n_ops']:,} values each (native {o['exp']['native_bit_diffs']:,}/{o['rsqrt']['native_bit_diffs']:,}), "
                     f"layer L={lay['L']} M={lay['M']} {lay['bit_diffs_y']} bit diffs, SHA-256 {lay['sha256_y_gpu'][:16]}, "
                     f"{s['negative_controls_caught']}/2 negative controls caught, {s['seconds']} s\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
