"""One-position PLE residual vs the pinned 0.7.4 contiguous F32 ADD, offline."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
OPS = "2df261aadce36a20f5e3bf6961d4ca27b8c2d461afc41488361ee6ad09c1730d"
COMMON = "930571eeed494c868a3b8feee79d6364278f22ac27d2586c9278663c393d5c21"
WORDS = 8192
CASES = 8
HARNESS = b"""#include <cstdint>
#include <cstdio>
#include <initializer_list>
// @F32_TYPE@
// @ADD@
int main() {
    constexpr int n=8192;
    float hidden[n], gated[n], activated[n], added[n], result[n];
    for (auto * x:{hidden,gated,activated})
        if (fread(x,sizeof(float),n,stdin)!=n) return 2;
    if (fgetc(stdin)!=EOF || ferror(stdin)) return 3;
    vec_binary_op_contiguous<op_add>(n,added,gated,activated);
    vec_binary_op_contiguous<op_add>(n,result,hidden,added);
    return fwrite(result,sizeof(float),n,stdout)==n && fflush(stdout)==0 ? 0 : 4;
}
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required(ok, why):
    if not ok:
        raise ValueError(why)


def reference(source, root):
    def checked(filename, sha256):
        data = (source / "src/ggml-cpu" / filename).read_bytes()
        required(digest(data) == sha256, f"not the pinned 0.7.4 {filename}")
        return data.splitlines(keepends=True)

    ops = checked("binary-ops.cpp", OPS)
    common = checked("common.h", COMMON)
    add = b"".join(ops[8:11] + ops[24:34])
    types = b"".join(common[41:44] + common[54:56] + common[63:68])
    harness = HARNESS.replace(b"// @F32_TYPE@", types).replace(b"// @ADD@", add)
    (root / "reference.cpp").write_bytes(harness)
    subprocess.run(
        [
            "/usr/bin/g++",
            "-std=c++17",
            "-O2",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-march=x86-64",
            "reference.cpp",
            "-o",
            "baseline",
        ],
        cwd=root,
        check=True,
        timeout=120,
    )
    return root / "baseline", digest(harness)


def fixture(case):
    small = 2.0**-149
    edge = 2.0**24
    big = float.fromhex("0x1.fffffep+127")
    corner = (
        (1.0, edge, -edge),
        (-edge, edge, 1.0),
        (-0.0, -0.0, -0.0),
        (0.0, -0.0, -0.0),
        (-small, -small, small),
        (small, small, small),
        (big, -big, 0.0),
        (-big, 0.0, big),
        (1.0, 3.0, small),
    )
    rows = []
    for i in range(WORDS):
        kind = (i + 11 * case) % 79
        if kind < len(corner):
            rows.append(corner[kind])
        else:
            h, g, a = ((i * k + case * (k + 3) + i // 43) % 511 - 255 for k in (3, 5, 17))
            rows.append(
                (
                    math.ldexp(h, (i + case) % 39 - 20),
                    math.ldexp(g, (i + case * 2) % 23 - 13),
                    math.ldexp(a, (i + case * 5) % 43 - 24),
                )
            )
    return b"".join(struct.pack("<8192f", *column) for column in zip(*rows, strict=True))


def compare(binary, args, data):
    p = subprocess.run([binary, *args], input=data, capture_output=True, check=True, timeout=15)
    required(not p.stderr and len(p.stdout) == WORDS * 4, "unexpected reply")
    return p.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-source", required=True, type=Path)
    parser.add_argument(
        "--candidate", required=True, type=Path, help="test_ple_residual, not the native worker"
    )
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    required(sys.byteorder == "little", "requires little-endian float32 host")
    candidate = args.candidate.resolve(strict=True)
    required(digest(candidate.read_bytes()) == args.sha256, "candidate mismatch")
    inputs, want, output = (hashlib.sha256() for _ in range(3))
    reassociated_different = 0

    def f(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    with tempfile.TemporaryDirectory() as temp:
        exe, harness_sha = reference(args.ggml_source, Path(temp))
        reference_sha = digest(exe.read_bytes())
        for case in range(CASES):
            data = fixture(case)
            inputs.update(data)
            h, g, a = (struct.unpack_from("<8192f", data, j * WORDS * 4) for j in range(3))
            expected = struct.pack("<8192f", *(f(x + f(y + z)) for x, y, z in zip(h, g, a, strict=True)))
            wrong = struct.pack("<8192f", *(f(f(x + y) + z) for x, y, z in zip(h, g, a, strict=True)))
            reassociated_different += sum(
                expected[i : i + 4] != wrong[i : i + 4] for i in range(0, len(wrong), 4)
            )
            old = compare(exe, [], data)
            new = compare(candidate, ["--compare-074"], data)
            required(old == expected == new, f"case {case}: F32 order or output mismatch")
            want.update(old)
            output.update(new)
    required(reassociated_different > 0, "fixture must detect reassociation")
    required(digest(candidate.read_bytes()) == args.sha256, "candidate changed")
    print(
        json.dumps(
            {
                "scope": "one-position PLE residual on three synthetic F32 vectors; not the native worker",
                "reference_commit": BASE,
                "reference_binary_ops_sha256": OPS,
                "reference_common_sha256": COMMON,
                "reference_harness_sha256": harness_sha,
                "reference_executable_sha256": reference_sha,
                "candidate_test_executable_sha256": args.sha256,
                "fixture_inputs_f32le_sha256": inputs.hexdigest(),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "cases": CASES,
                "streams": 4,
                "width_per_stream": 2048,
                "exact_float32_words": CASES * WORDS,
                "reassociated_different_words": reassociated_different,
                "reference_f32le_sha256": want.hexdigest(),
                "candidate_f32le_sha256": output.hexdigest(),
                "matches_independent_formula": True,
                "generation": "NOT RUN",
                "model_quality": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
