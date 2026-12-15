"""One-position native PLE convolution vs pinned 0.7.4 CPU WHCN and scalar SiLU, offline."""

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
PROJECT = runpy.run_path(str(HERE / "compare_project_074.py"))
GATE = runpy.run_path(str(HERE / "compare_gate_074.py"))
required = PROJECT["required"]
digest = PROJECT["digest"]
HARNESS = b"""#include <cstdio>
#include <vector>
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/vec.h"
// @WHCN@
int main() {
    constexpr int64_t channels=8192, steps=9;
    uint32_t n=0;
    float weights[channels*4];
    if (fread(&n, sizeof(n), 1, stdin)!=1 || n<1 || n>64 ||
        fread(weights, sizeof(weights), 1, stdin)!=1) return 2;
    const int64_t width=n+steps;
    std::vector<float> positions(width*channels), padded(positions.size()), output(n*channels);
    if (fread(positions.data(),sizeof(float),positions.size(),stdin)!=positions.size() ||
        fgetc(stdin)!=EOF) return 3;
    // The pinned WHCN routine consumes columns of time within each channel.
    for (int64_t c=0;c<channels;++c)
        for (int64_t t=0;t<width;++t) padded[c*width+t]=positions[t*channels+c];
    ggml_tensor src{}, kernel{}, dst{};
    src.data=padded.data(); kernel.data=weights; kernel.type=GGML_TYPE_F32; dst.data=output.data();
    const ggml_conv_2d_dw_params p{channels,1,width,1,n,1,4,1,1,1,0,0,3,1};
    ggml_compute_params params{};
    params.nth=1;
    ggml_compute_forward_conv_2d_dw_whcn(&params,&src,&kernel,&dst,p);
    std::vector<float> row(channels);
    for (int64_t t=0;t<n;++t) {
        for (int64_t c=0;c<channels;++c) row[c]=ggml_silu_f32(output[c*n+t]);
        if (fwrite(row.data(),sizeof(float),row.size(),stdout)!=row.size()) return 4;
    }
    // Same channel-major tail the v0.7.4 graph keeps, repacked for our wire.
    for (int64_t t=n;t<width;++t) {
        for (int64_t c=0;c<channels;++c) row[c]=padded[c*width+t];
        if (fwrite(row.data(),sizeof(float),row.size(),stdout)!=row.size()) return 5;
    }
}
"""


def reference(source, root):
    fingerprint = hashlib.sha256()
    for rel in sorted(PROJECT["FILES"]):
        data = (source / rel).read_bytes()
        fingerprint.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    required(fingerprint.hexdigest() == PROJECT["SOURCE"], "not the pinned 0.7.4 source tree")
    ops = (source / "src/ggml-cpu/ops.cpp").read_bytes()
    required(digest(ops) == GATE["OPS"], "not the pinned 0.7.4 ops.cpp")
    lines = ops.splitlines(keepends=True)
    snippet = b"".join(lines[7846:7872] + lines[7956:7998])
    harness = HARNESS.replace(b"// @WHCN@", snippet)
    (root / "reference.cpp").write_bytes(harness)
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
            "reference.cpp",
            "-lm",
            "-o",
            "baseline",
        ],
        cwd=root,
        check=True,
        timeout=120,
    )
    return root / "baseline", digest(harness)


def baseline(exe, weights, state, inputs):
    p = subprocess.run(
        [exe],
        input=struct.pack("<I", len(inputs)) + weights + state + b"".join(inputs),
        capture_output=True,
        check=True,
        timeout=15,
    )
    required(not p.stderr and len(p.stdout) == (len(inputs) + 9) * 32768, "baseline frame")
    return p.stdout[: len(inputs) * 32768], p.stdout[-9 * 32768 :]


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
    blob, coeffs = contract["convolution_fixture"]()
    weights = struct.pack("<32768f", *coeffs)
    pos = contract["CONV_POSITION_BYTES"]
    state_bytes = contract["CONV_STATE_BYTES"]
    windows = (63, 1 << 20)
    partitions = (1, 2, 1, 4, 5)
    expected_activations, expected_states, fixture_inputs = (hashlib.sha256() for _ in range(3))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        exe, harness_sha = reference(args.ggml_source, path)
        ref_sha = digest(exe.read_bytes())
        model = path / "synthetic.gguf"
        model.write_bytes(blob)
        for case in range(2):
            start = contract["conv_seed_history"]() if case else bytes(state_bytes)
            inputs = [contract["conv_position"](j + case * j) for j in range(13)]
            fixture_inputs.update(start + b"".join(inputs))
            output, tail = baseline(exe, weights, start, inputs)
            if case:
                first = struct.unpack_from("<f", output)[0]
                required(0.73 < first < 0.74, "fixture must distinguish scalar FP32 from double accumulation")
            expected_activations.update(output)
            cursor = 0
            carried = start
            for n in partitions:
                actual, carried = baseline(exe, weights, carried, inputs[cursor : cursor + n])
                required(actual == output[cursor * pos : (cursor + n) * pos], "0.7.4 partition activation")
                cursor += n
                required(
                    carried == (start + b"".join(inputs[:cursor]))[-state_bytes:], "0.7.4 partition tail"
                )
            required(carried == tail, "0.7.4 partition final history")
            mutated, _ = baseline(exe, weights, start, inputs[:-1] + [contract["conv_position"](97)])
            required(mutated[:-pos] == output[:-pos] and mutated[-pos:] != output[-pos:], "causality")
            history = start + b"".join(inputs)
            for i in range(len(inputs)):
                expected_states.update(history[(i + 1) * pos : (i + 10) * pos])
            for window in windows:
                state = start if case else None
                for j, current in enumerate(inputs):
                    out, next_state = contract["conv_frame"](worker, model, current, state, window, bits=True)
                    required(out == output[j * pos : (j + 1) * pos], f"activation {case}, {j}, {window}")
                    required(next_state == history[(j + 1) * pos : (j + 10) * pos], "state mismatch")
                    contract["conv_values"](out, coeffs, current, state if state is not None else start)
                    state = next_state
                required(state == tail, "candidate final history")
        required(model.read_bytes() == blob, "fixture changed")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    print(
        json.dumps(
            {
                "scope": "direct F32 PLE convolution and scalar SiLU on synthetic inputs, no trained weights",
                "reference_commit": PROJECT["READ"]["BASE"],
                "reference_files_sha256": PROJECT["SOURCE"],
                "ops_cpp_sha256": GATE["OPS"],
                "reference_executable_sha256": ref_sha,
                "reference_harness_sha256": harness_sha,
                "reference_functions": ["ggml_compute_forward_conv_2d_dw_whcn", "ggml_silu_f32"],
                "worker_sha256": args.sha256,
                "fixture_gguf_sha256": digest(blob),
                "fixture_inputs_f32le_sha256": fixture_inputs.hexdigest(),
                "fixture_generator_sha256": digest(tests.read_bytes()),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "sequences": 2,
                "positions_per_sequence": 13,
                "partitions_vs_one_batch": partitions,
                "window_bytes": windows,
                "weight_payload_bytes_per_position": contract["CONV_WEIGHT_BYTES"],
                "activation_exact_words_per_window": 2 * 13 * 8192,
                "history_exact_words_per_window": 2 * 13 * 73728,
                "activation_f32le_sha256": expected_activations.hexdigest(),
                "history_f32le_sha256": expected_states.hexdigest(),
                "nonzero_and_zero_initial_state": True,
                "future_step_mutation": "earlier outputs unchanged",
                "independent_formula": {"rel_tol": 1.0e-6, "abs_tol": 1.0e-7},
                "generation": "NOT RUN",
                "model_quality": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
