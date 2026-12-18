"""Offline selected Q5_1 parity: synthetic formula, v0.7.4 dequantizer and installed CLI."""

import argparse
import hashlib
import itertools
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
SOURCE = "20fca9313c5c89c687fe2a2dc53009f2aad510542709ecf34f887fa7f2ee201f"
FILES = (
    "include/ggml-alloc.h",
    "include/ggml-backend.h",
    "include/ggml-cpu.h",
    "include/ggml.h",
    "include/gguf.h",
    "src/ggml-common.h",
    "src/ggml-cpu/ggml-cpu-impl.h",
    "src/ggml-impl.h",
    "src/ggml-quants.c",
    "src/ggml-quants.h",
)
HARNESS = b"""#include <stdio.h>
#include "ggml-quants.h"
int main(void) {
    block_q5_1 input[64];
    float result[2048];
    if (fread(input, sizeof(input), 1, stdin)!=1 || fgetc(stdin)!=EOF) return 2;
    dequantize_row_q5_1(input, result, 2048);
    return fwrite(result,sizeof(result),1,stdout)==1 ? 0 : 3;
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
    (root / "harness.c").write_bytes(HARNESS)
    # No libraries or additional includes from the supplied source checkout.
    subprocess.run(
        [
            "/usr/bin/gcc",
            "-std=c11",
            "-O2",
            "-ffunction-sections",
            "-fdata-sections",
            "-fno-fast-math",
            "-Iinclude",
            "-Isrc",
            "harness.c",
            "src/ggml-quants.c",
            "-Wl,--gc-sections",
            "-lm",
            "-o",
            "baseline",
        ],
        cwd=root,
        check=True,
        timeout=120,
    )
    return root / "baseline"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-source", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    required(sys.byteorder == "little", "requires little-endian float32 host")
    worker = args.worker.resolve(strict=True)
    required(digest(worker.read_bytes()) == args.sha256, "worker mismatch")
    tests = Path(__file__).with_name("process.py")
    contract = runpy.run_path(str(tests))
    prefix, size = contract["fixture"]()
    raw, decoded = contract["payload"]()
    required(len(raw) == size and len(decoded) == 208 * 512, "payload dimensions")
    cases = [(0,), (4,), (1, 3), *itertools.product(range(5), repeat=3)]
    inputs = hashlib.sha256()
    expected = hashlib.sha256()
    actual = {24: hashlib.sha256(), 96: hashlib.sha256()}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        baseline = reference(args.ggml_source, path)
        reference_sha = digest(baseline.read_bytes())
        model = path / "synthetic.gguf"
        model.write_bytes(prefix + raw)
        for i, tokens in enumerate(cases):
            rows = contract["oracle"](tokens)[-1]
            blocks = contract["select"](raw, rows, 96)
            oracle = contract["select"](decoded, rows, 512)
            inputs.update(blocks)
            output = subprocess.run([baseline], input=blocks, capture_output=True, check=True, timeout=20)
            required(output.stdout == oracle and len(oracle) == 8192, f"formula vs 0.7.4 at case {i}")
            expected.update(output.stdout)
            for window, state in actual.items():
                data = contract["read_frame"](worker, model, tokens, window, bits=True)
                required(data == output.stdout, f"candidate vs 0.7.4 at case {i}, window {window}")
                state.update(data)
        required(digest(model.read_bytes()) == digest(prefix + raw), "fixture changed")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    print(
        json.dumps(
            {
                "scope": "Q5_1 dequantization of selected synthetic PLE rows only; no full 0.7.4 app or model",
                "reference_commit": BASE,
                "reference_files_sha256": SOURCE,
                "reference_function": "dequantize_row_q5_1",
                "reference_executable_sha256": reference_sha,
                "harness_sha256": digest(HARNESS),
                "worker_sha256": args.sha256,
                "fixture_gguf_sha256": digest(prefix + raw),
                "fixture_generator_sha256": digest(tests.read_bytes()),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "cases": len(cases),
                "input_q5_1_sha256": inputs.hexdigest(),
                "reference_f32le_sha256": expected.hexdigest(),
                "independent_formula_match": True,
                "payload_bytes_per_case": 1536,
                "candidate": [
                    {
                        "window_bytes": window,
                        "windows_per_case": 1536 // window,
                        "f32le_sha256": state.hexdigest(),
                        "exact_float32_words": len(cases) * 2048,
                    }
                    for window, state in actual.items()
                ],
                "generation": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
