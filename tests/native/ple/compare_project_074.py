"""Offline comparison of synthetic PLE projections with the scalar v0.7.4 reference kernels."""

import argparse
import hashlib
import json
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
READ = runpy.run_path(str(HERE / "compare_read_074.py"))
FILES = (*READ["FILES"], "src/ggml-cpu/vec.cpp", "src/ggml-cpu/vec.h", "src/ggml-cpu/simd-mappings.h")
SOURCE = "5e48071bf9a18c1e89951293c1603e5a3c6e816c179b35cbbee0d3b084321fe1"
CASES = ((0,), (1, 4), (0, 1, 3), (4, 2, 1), (2, 2, 2), (1, 4, 0), (3, 1, 2), (4, 3, 1))
HARNESS = b"""#include <cstdio>
#include "ggml-quants.h"
#include "ggml-cpu/vec.h"
#ifdef GGML_SIMD
#error Expected the scalar ggml_vec_dot_f32 reference
#endif
int main() {
    block_q5_1 embed[64];
    block_q5_K row[8];
    float x[2048], w[2048], y[10240];
    if (fread(embed, sizeof(embed), 1, stdin)!=1) return 2;
    dequantize_row_q5_1(embed, x, 2048);
    for (auto& result:y) {
        if (fread(row, sizeof(row), 1, stdin)!=1) return 3;
        dequantize_row_q5_K(row, w, 2048);
        ggml_vec_dot_f32(2048, &result, 0, w, 0, x, 0, 1);
    }
    if (fgetc(stdin)!=EOF) return 4;
    return fwrite(y,sizeof(y),1,stdout)==1 ? 0 : 5;
}
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required(ok, message):
    if not ok:
        raise ValueError(message)


def reference(source, root):
    fingerprint = hashlib.sha256()
    for rel in sorted(FILES):
        data = (source / rel).read_bytes()
        fingerprint.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    required(fingerprint.hexdigest() == SOURCE, "not the pinned 0.7.4 source tree")
    (root / "harness.cpp").write_bytes(HARNESS)
    flags = [
        "-O2",
        "-ffunction-sections",
        "-fdata-sections",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-march=x86-64",
        "-mno-sse3",
        "-Iinclude",
        "-Isrc",
    ]
    for cmd in (
        ["/usr/bin/gcc", "-std=c11", *flags, "-c", "src/ggml-quants.c", "-o", "quants.o"],
        [
            "/usr/bin/g++",
            "-std=c++17",
            *flags,
            "harness.cpp",
            "src/ggml-cpu/vec.cpp",
            "quants.o",
            "-Wl,--gc-sections",
            "-lm",
            "-o",
            "baseline",
        ],
    ):
        subprocess.run(cmd, cwd=root, check=True, timeout=120)
    return root / "baseline"


def scalar_oracle(selected, patterns, order):
    """0.7.4 rounds products before adding to a double; also return per-row sums of magnitudes."""
    x = struct.unpack("<2048f", selected)
    words, bounds = [], []
    for _, weights in patterns:
        products = [a * b for a, b in zip(x, weights, strict=True)]
        rounded = struct.unpack("<2048f", struct.pack("<2048f", *products))
        total = 0.0
        for product in rounded:
            total += product
        words.append(struct.pack("<f", total))
        bounds.append(sum(map(abs, products)))
    return b"".join(words[i] for i in order), [bounds[i] for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-source", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    required(sys.byteorder == "little", "requires little-endian float32 host")
    worker = args.worker.resolve(strict=True)
    required(digest(worker.read_bytes()) == args.sha256, "worker mismatch")
    tests = HERE / "process.py"
    contract = runpy.run_path(str(tests))
    prefix, table, decoded, matrices, patterns, order = contract["projection_data"]()
    fixture = prefix + table + matrices
    expected, candidate = hashlib.sha256(), hashlib.sha256()
    scalar = hashlib.sha256()
    exact = 0
    peak_abs = peak_normalized = 0.0
    windows = (1407, 1 << 20)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        baseline = reference(args.ggml_source, path)
        reference_sha = digest(baseline.read_bytes())
        model = path / "synthetic.gguf"
        model.write_bytes(fixture)
        for i, tokens in enumerate(CASES):
            rows = contract["oracle"](tokens)[-1]
            blocks = contract["select"](table, rows, 96)
            selected = contract["select"](decoded, rows, 512)
            legacy, bounds = scalar_oracle(selected, patterns, order)
            actual = subprocess.run(
                [baseline], input=blocks + matrices, capture_output=True, check=True, timeout=30
            ).stdout
            required(actual == legacy, f"0.7.4 vs FP32-product formula at case {i}")
            target = contract["projection_oracle"](tokens, decoded, patterns, order)
            for window in windows:
                data = contract["project_frame"](
                    worker, model, tokens, window, bits=True, arithmetic="ordered64"
                )
                compat = contract["project_frame"](
                    worker, model, tokens, window, bits=True, arithmetic="scalar074"
                )
                required(compat == actual, f"scalar074 vs 0.7.4 at case {i}, window {window}")
                required(data == target, f"candidate vs FP64-product formula at case {i}, window {window}")
            expected.update(actual)
            candidate.update(data)
            scalar.update(compat)
            for j, (a, b, scale) in enumerate(
                zip(struct.unpack("<10240f", actual), struct.unpack("<10240f", data), bounds, strict=True)
            ):
                exact += actual[j * 4 : j * 4 + 4] == data[j * 4 : j * 4 + 4]
                delta = abs(a - b)
                required(delta <= 4 * (2**-24) * scale, f"diagnostic error limit at case {i}, row {j}")
                peak_abs = max(peak_abs, delta)
                peak_normalized = max(peak_normalized, delta / scale if scale else 0.0)
        required(0 < exact < len(CASES) * 10240, "fixture must distinguish arithmetic modes")
        required(model.read_bytes() == fixture, "fixture changed")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    print(
        json.dumps(
            {
                "scope": "raw synthetic PLE projections; 29 repeating matrix rows; no full 0.7.4 application",
                "reference_commit": READ["BASE"],
                "reference_files_sha256": SOURCE,
                "reference_functions": [
                    "dequantize_row_q5_1",
                    "dequantize_row_q5_K",
                    "ggml_vec_dot_f32 (scalar)",
                ],
                "reference_executable_sha256": reference_sha,
                "harness_sha256": digest(HARNESS),
                "worker_sha256": args.sha256,
                "fixture_gguf_sha256": digest(fixture),
                "fixture_generator_sha256": digest(tests.read_bytes()),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "cases": CASES,
                "window_bytes": windows,
                "payload_bytes_per_case": len(matrices) + 1536,
                "key_and_value_words_per_window": len(CASES) * 10240,
                "ordered64_exact_words_vs_074_per_window": exact,
                "scalar074_exact_words_vs_074_per_window": len(CASES) * 10240,
                "scalar074_f32le_sha256": scalar.hexdigest(),
                "ordered64_max_abs_delta": peak_abs,
                "ordered64_max_delta_over_sum_abs_products": peak_normalized,
                "diagnostic_limit": 4 * (2**-24),
                "reference_f32le_sha256": expected.hexdigest(),
                "ordered64_f32le_sha256": candidate.hexdigest(),
                "ordered64_vs_fp64_product_formula": True,
                "scalar074_and_reference_vs_fp32_product_formula": True,
                "generation": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
