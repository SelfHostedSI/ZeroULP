#!/usr/bin/env python3
"""Live probe of the `matmul2d` 16x16 cooperative-tensor fragment layout on Apple GPUs (Metal 4 / NAX).

What it does
------------
Compiles one tiny Metal kernel (through `mlx.core.fast.metal_kernel`) that asks the *public* Metal 4 cooperative
tensor API, `get_multidimensional_index(element)`, where each lane's register elements live inside the tile of a
`mpp::tensor_ops::matmul2d` (16 x 32 x 16, bf16 x bf16 -> fp32). It then checks the answer against the closed form
that `zeroulp/nax_kernels.py` relies on:

    qid = lane >> 2
    fm  = (qid & 4) | ((lane >> 1) & 3)        # row inside an 8-row half-tile
    fn  = ((qid & 2) | (lane & 1)) * 4         # first of four consecutive columns

    left  input  A (16 x 16, 8 elements/lane):   element 4*i + c  ->  (m, k) = (fm + 8*i,      fn + c)
    right input  B (32 x 16, 16 elements/lane):  element 4*i + c  ->  (n, k) = (fm + 8*i,      fn + c)
    destination  D (16 x 32, 16 elements/lane):  element 8*f + 4*i + c -> (m, n) = (fm + 8*i, 16*f + fn + c)

It also checks that every fragment covers its tile exactly once. Only public Metal 4 API is used; no Apple headers
or binaries are shipped in this repository.

Usage
-----
    python nax_atlas/probe_nax_layout.py            # human readable, exit 0 = layout confirmed
    python nax_atlas/probe_nax_layout.py --json     # machine readable report on stdout

Exit codes: 0 = layout confirmed, 1 = layout differs (please open an issue with the --json output),
2 = no Metal 4 / NAX capable GPU or MLX unavailable (skipped, nothing was measured).
"""

from __future__ import annotations

import argparse
import json
import sys

HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# Output layout (int32): per lane 5 blocks. Each block lists the two multidimensional indices of every element.
#   block 0: A  (8 elements)  -> index[0], index[1]
#   block 1: B  (16 elements) -> index[0], index[1]
#   block 2: D  (16 elements) -> index[0], index[1]
# Block b of lane l starts at (l * 3 + b) * 32; index[0] occupies slots 0..15, index[1] slots 16..31.
SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (int e = 0; e < 8; ++e) {
        auto ix = ca.get_multidimensional_index(e);
        out[(lane * 3 + 0) * 32 + e] = ix[0];
        out[(lane * 3 + 0) * 32 + 16 + e] = ix[1];
    }
    for (int e = 0; e < 16; ++e) {
        auto ix = cb.get_multidimensional_index(e);
        out[(lane * 3 + 1) * 32 + e] = ix[0];
        out[(lane * 3 + 1) * 32 + 16 + e] = ix[1];
    }
    for (int e = 0; e < 16; ++e) {
        auto ix = cc.get_multidimensional_index(e);
        out[(lane * 3 + 2) * 32 + e] = ix[0];
        out[(lane * 3 + 2) * 32 + 16 + e] = ix[1];
    }
"""


def lane_coordinates(lane: int) -> tuple[int, int]:
    """Closed form observed on `applegpu_g17d`: returns (fm, fn) for a lane."""
    qid = lane >> 2
    fm = (qid & 4) | ((lane >> 1) & 3)
    fn = ((qid & 2) | (lane & 1)) * 4
    return fm, fn


def expected_layout() -> dict[str, list[list[tuple[int, int]]]]:
    """Expected (index[0], index[1]) pairs per lane and element for the three fragments."""
    exp: dict[str, list[list[tuple[int, int]]]] = {"A": [], "B": [], "D": []}
    for lane in range(32):
        fm, fn = lane_coordinates(lane)
        # A: index[0] = k (inner), index[1] = m
        exp["A"].append([(fn + c, fm + 8 * i) for i in range(2) for c in range(4)])
        # B (transposed right input): index[0] = k (inner), index[1] = n
        exp["B"].append([(fn + c, fm + 8 * i) for i in range(4) for c in range(4)])
        # D: index[0] = n (inner), index[1] = m
        exp["D"].append([(16 * f + fn + c, fm + 8 * i) for f in range(2) for i in range(2) for c in range(4)])
    return exp


def run_probe() -> dict:
    """Run the kernel and compare. Raises ImportError / RuntimeError when no suitable GPU is present."""
    import mlx.core as mx
    import numpy as np

    kernel = mx.fast.metal_kernel(
        name="zeroulp_probe_nax_layout", input_names=["dummy"], output_names=["out"],
        source=SOURCE, header=HEADER, ensure_row_contiguous=True,
    )
    raw = kernel(
        inputs=[mx.zeros((1,), dtype=mx.float32)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(32 * 3 * 32,)], output_dtypes=[mx.int32],
    )[0]
    data = np.array(raw).reshape(32, 3, 32)
    sizes = {"A": 8, "B": 16, "D": 16}
    tiles = {"A": (16, 16), "B": (16, 32), "D": (32, 16)}  # (extent of index[0], extent of index[1])
    expected = expected_layout()
    report: dict = {"fragments": {}}
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        report["architecture"] = str(info.get("architecture", "unknown"))
        report["device_name"] = str(info.get("device_name", "unknown"))
    except Exception:  # pragma: no cover - informational only
        report["architecture"] = "unknown"
    all_ok = True
    for block, name in enumerate(("A", "B", "D")):
        n = sizes[name]
        mismatches = 0
        seen: set[tuple[int, int]] = set()
        for lane in range(32):
            got = [(int(data[lane, block, e]), int(data[lane, block, 16 + e])) for e in range(n)]
            mismatches += sum(1 for g, w in zip(got, expected[name][lane]) if g != w)
            seen.update(got)
        covers = len(seen) == tiles[name][0] * tiles[name][1] and all(
            0 <= a < tiles[name][0] and 0 <= b < tiles[name][1] for a, b in seen
        )
        ok = mismatches == 0 and covers
        all_ok = all_ok and ok
        report["fragments"][name] = {"elements_per_lane": n, "mismatches": mismatches, "covers_tile_exactly_once": covers, "ok": ok}
    report["ok"] = all_ok
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", action="store_true", help="print a machine readable report")
    args = parser.parse_args(argv)
    try:
        report = run_probe()
    except Exception as exc:  # no MLX, no Metal 4, or no NAX in the SDK: nothing was measured
        msg = {"ok": None, "skipped": True, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
        print(json.dumps(msg, indent=2) if args.json else f"SKIPPED (nothing measured): {msg['reason']}")
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"device architecture: {report['architecture']}")
        for name, frag in report["fragments"].items():
            print(f"  fragment {name}: {'OK' if frag['ok'] else 'DIFFERS'} "
                  f"(mismatches={frag['mismatches']}, covers tile exactly once={frag['covers_tile_exactly_once']})")
        print("PASS: layout matches the closed form" if report["ok"] else "FAIL: layout differs from the closed form")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
