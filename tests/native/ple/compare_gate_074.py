"""Offline one-position PLE gate vs pinned scalar 0.7.4 CPU operations, not a model benchmark."""

import argparse
import hashlib
import json
import math
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = runpy.run_path(str(HERE / "compare_project_074.py"))
required = PROJECT["required"]
digest = PROJECT["digest"]
OPS = "e4fce0bfb912579803d83e27cb6d15f7e9620ef649caccfefcd5ba2939f0ae14"
UNARY = "57a73a81b91473945040054a03bd921f1f77656d217e205cf8fd7f1e0acae7ad"
HARNESS = b"""#include <cstdio>
#include <cmath>
#include "ggml-cpu/vec.h"
#ifdef GGML_SIMD
#error Expected scalar CPU
#endif
// @UNARY@
static void norm(const float* x, const float* w, float* y) {
    constexpr int64_t ne00 = 2048;
    constexpr float eps = 1.0e-6F;
    // @RMS@
}
int main() {
    float keys[8192], values[2048], hidden[8192], weights[3][8192];
    float gates[4], gated[8192], normalized[8192];
    if (fread(keys, sizeof(keys), 1, stdin)!=1 || fread(values, sizeof(values), 1, stdin)!=1 ||
        fread(hidden, sizeof(hidden), 1, stdin)!=1 || fread(weights, sizeof(weights), 1, stdin)!=1 ||
        fgetc(stdin)!=EOF) return 2;
    for (int stream=0; stream<4; ++stream) {
        const int base=stream*2048;
        float key[2048], query[2048], products[2048], score;
        norm(keys+base, weights[0]+base, key);
        norm(hidden+base, weights[1]+base, query);
        for (int j=0; j<2048; ++j) products[j]=key[j]*query[j];
        ggml_vec_sum_f32(2048, &score, products);
        score*=1.F/sqrtf(2048.F);
        gates[stream]=op_sigmoid(op_sgn(score)*sqrtf(fmaxf(op_abs(score), 1.0e-6F)));
        for (int j=0; j<2048; ++j) gated[base+j]=values[j]*gates[stream];
        norm(gated+base, weights[2]+base, normalized+base);
    }
    return fwrite(gates,sizeof(gates),1,stdout)==1 && fwrite(gated,sizeof(gated),1,stdout)==1 &&
           fwrite(normalized,sizeof(normalized),1,stdout)==1 ? 0 : 3;
}
"""


def reference(source, root):
    def checked(filename, sha256):
        data = (source / "src/ggml-cpu" / filename).read_bytes()
        required(digest(data) == sha256, f"not the pinned 0.7.4 {filename}")
        return data.splitlines(keepends=True)

    # Only compile bytes verified against the pinned source. The projection
    # harness also verifies and copies vec.h and all transitive local includes.
    ops = checked("ops.cpp", OPS)
    unary = checked("unary-ops.cpp", UNARY)
    rms = b"".join(ops[4264:4272] + ops[4284:4287])
    functions = b"".join(unary[2:9] + unary[30:33])
    harness = HARNESS.replace(b"// @RMS@", rms).replace(b"// @UNARY@", functions)
    projection = PROJECT["reference"](source, root)
    (root / "gate.cpp").write_bytes(harness)
    subprocess.run(
        [
            "/usr/bin/g++",
            "-std=c++17",
            "-O2",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-march=x86-64",
            "-mno-sse3",
            "-Iinclude",
            "-Isrc",
            "gate.cpp",
            "-lm",
            "-o",
            "gate",
        ],
        cwd=root,
        check=True,
        timeout=120,
    )
    return projection, root / "gate", digest(harness)


def run(binary, data, size):
    result = subprocess.run([binary], input=data, capture_output=True, check=True, timeout=30)
    required(len(result.stdout) == size and not result.stderr, "reference output")
    return result.stdout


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
    prefix, table, decoded, matrices, patterns, order = contract["projection_data"](gate=True)
    norms = contract["norm_data"]()
    fixture = prefix + table + matrices + norms
    cases = PROJECT["CASES"]
    windows = (1407, 1 << 20)
    hidden_sha = hashlib.sha256()
    outputs = {key: hashlib.sha256() for key in ("reference", "ordered64", "scalar074")}
    groups = {"gates": slice(0, 4), "gated": slice(4, 8196), "normalized": slice(8196, 16388)}
    stats = {
        key: {"words": 0, "ordered64_exact": 0, "scalar074_exact": 0, "ordered64_max_abs_delta": 0}
        for key in groups
    }
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        projection, gate, harness_sha = reference(args.ggml_source, path)
        executable_sha = [digest(exe.read_bytes()) for exe in (projection, gate)]
        model = path / "synthetic.gguf"
        model.write_bytes(fixture)
        for i, tokens in enumerate(cases):
            rows = contract["oracle"](tokens)[-1]
            blocks = contract["select"](table, rows, 96)
            hidden = contract["hidden_data"](i)
            hidden_sha.update(hidden)
            baseline = run(projection, blocks + matrices, 40960)
            reference_output = run(gate, baseline + hidden + norms, 65552)
            expected = struct.unpack("<16388f", reference_output)
            outputs["reference"].update(reference_output)
            for mode in ("ordered64", "scalar074"):
                legacy = mode == "scalar074"
                projected = contract["projection_oracle"](tokens, decoded, patterns, order, scalar=legacy)
                if legacy:
                    required(projected == baseline, f"projection formula at case {i}")
                target = contract["gate_oracle"](projected, hidden, norms)
                first = None
                for window in windows:
                    data = contract["gate_frame"](
                        worker, model, tokens, hidden, window, bits=True, arithmetic=mode
                    )
                    required(first is None or first == data, f"window dependence: {mode}, case {i}")
                    first = data
                    if legacy:
                        required(data == reference_output, f"0.7.4 mismatch: case {i}, window {window}")
                outputs[mode].update(data)
                actual = struct.unpack("<16388f", data)
                required(
                    all(
                        math.isclose(x, y, rel_tol=1.0e-6, abs_tol=1.0e-7)
                        for x, y in zip(actual, target, strict=True)
                    ),
                    f"independent formula: {mode}, case {i}",
                )
                for key, part in groups.items():
                    group = stats[key]
                    if legacy:
                        group["words"] += part.stop - part.start
                    for j in range(part.start, part.stop):
                        word = slice(4 * j, 4 * (j + 1))
                        group[mode + "_exact"] += data[word] == reference_output[word]
                        if not legacy:
                            group["ordered64_max_abs_delta"] = max(
                                group["ordered64_max_abs_delta"], abs(actual[j] - expected[j])
                            )
        required(model.read_bytes() == fixture, "fixture changed")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    print(
        json.dumps(
            {
                "scope": "synthetic PLE, explicit hidden; scalar kernels plus graph harness, not full 0.7.4",
                "reference_commit": PROJECT["READ"]["BASE"],
                "projection_source_sha256": PROJECT["SOURCE"],
                "ops_cpp_sha256": OPS,
                "unary_ops_cpp_sha256": UNARY,
                "reference_executables_sha256": executable_sha,
                "gate_harness_sha256": harness_sha,
                "worker_sha256": args.sha256,
                "fixture_gguf_sha256": digest(fixture),
                "hidden_f32le_sha256": hidden_sha.hexdigest(),
                "fixture_generator_sha256": digest(tests.read_bytes()),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "cases": cases,
                "repeating_matrix_rows": 29,
                "window_bytes": windows,
                "weight_payload_bytes_per_case": contract["GATE_BYTES"],
                "per_window_vs_scalar_074": stats,
                "output_f32le_sha256": {key: value.hexdigest() for key, value in outputs.items()},
                "independent_formula": {"rel_tol": 1.0e-6, "abs_tol": 1.0e-7, "both_modes": True},
                "generation": "NOT RUN",
                "model_quality": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
