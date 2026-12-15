"""Offline parity of address arithmetic only, using the exact loop from a pinned 0.7.4 checkout."""

import argparse
import hashlib
import itertools
import json
import struct
import subprocess
import tempfile
from pathlib import Path

BASE = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
SOURCE = "1aab3acced6a2e2d5edb5187e101b2e9fb66a21360d20966cd4f0fc737a10620"
PREFIX = "4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672"
LENGTH = 11_007_328

# Only the fixed, verified source slice is compiled. No model loader, inference, cache or weight data.
PROLOGUE = """
#include <cstdint>
#include <iostream>
#include <vector>
using llama_token = int32_t;
constexpr llama_token LLAMA_TOKEN_NULL=-1;
int main() {
    struct {
        uint64_t ple_layer_multipliers[3];
        uint32_t ple_head_offsets[16], ple_head_vocab_sizes[16];
    } hparams{};
    for(auto& n:hparams.ple_layer_multipliers) if(!(std::cin>>n)) return 1;
    for(auto& n:hparams.ple_head_offsets) if(!(std::cin>>n)) return 1;
    for(auto& n:hparams.ple_head_vocab_sizes) if(!(std::cin>>n)) return 1;
    constexpr int64_t n_heads=16,n_gram=3,per_gram=8,n_prev=2;
    int64_t eos,n_tokens;
    if(!(std::cin>>eos>>n_tokens) || n_tokens<1 || n_tokens>256) return 1;
    std::vector<llama_token> ids(n_tokens),prev(n_prev*n_tokens,LLAMA_TOKEN_NULL);
    for(int64_t i=0;i<n_tokens;++i) {
        if(!(std::cin>>ids[i])) return 1;
        if(i>0) prev[n_prev*i+1]=ids[i-1];
        if(i>1) prev[n_prev*i]=ids[i-2];
    }
    auto tok_of=[&](int64_t i){return ids[i];};
    std::vector<int32_t> idx(n_heads*n_tokens);
"""
EPILOGUE = """
    for(auto n:idx) std::cout << n << ' ';
}
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required(ok, message):
    if not ok:
        raise ValueError(message)


def vector(header, key, count):
    name = b"qwen4exp.ple." + key
    start = header.index(name) + len(name)
    required(struct.unpack_from("<IIQ", header, start) == (9, 10, count), "array type or length")
    return struct.unpack_from("<" + "Q" * count, header, start + 16)


def checked(path, size, sha):
    required(path.stat().st_size == size, "unexpected size")
    data = path.read_bytes()
    required(digest(data) == sha, "digest mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--reference-source", required=True, type=Path)
    args = parser.parse_args()
    header = checked(args.prefix, LENGTH, PREFIX)
    source = args.reference_source.read_bytes()
    required(digest(source) == SOURCE, "not the pinned 0.7.4 source")
    loop = source.decode().splitlines(keepends=True)[1460:1487]
    multipliers = vector(header, b"layer_multipliers", 3)
    offsets = vector(header, b"head_offsets", 16)
    sizes = vector(header, b"head_vocab_sizes", 16)
    marker = b"qwen4exp.ple.eos_token_id"
    kind, eos = struct.unpack_from("<II", header, header.index(marker) + len(marker))
    required(kind == 4 and eos == 248044, "PLE EOS")
    tokens = [248045, 0, 1, 248046, 248044, 248044, 248319, 248056, 248068, 248069]
    tokens.extend((i * 104729 + 12345) % 248320 for i in range(256 - len(tokens)))
    args_in = [*multipliers, *offsets, *sizes, eos, len(tokens), *tokens]
    worker = args.worker.resolve(strict=True)
    required(digest(worker.read_bytes()) == args.sha256, "worker mismatch")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        cpp = path / "baseline.cpp"
        cpp.write_text(PROLOGUE + "".join(loop) + EPILOGUE, encoding="utf-8")
        exe = path / "baseline"
        subprocess.run(["/usr/bin/c++", "-std=c++23", "-O3", cpp, "-o", exe], check=True, timeout=60)
        ref = subprocess.run(
            [exe], input=" ".join(map(str, args_in)).encode(), capture_output=True, check=True, timeout=20
        )
        expected = list(map(int, ref.stdout.split()))
        reference_sha = digest(exe.read_bytes())
        harness_sha = digest(cpp.read_bytes())

    def candidate(begin, end):
        cmd = [
            worker,
            "--qwen4-ple-index",
            args.prefix.resolve(),
            "--prefix-file-bytes",
            "40877348704",
            "--ids",
            ",".join(map(str, tokens[begin:end])),
        ]
        if begin:
            cmd.extend(["--history", ",".join(map(str, tokens[max(0, begin - 2) : begin]))])
        p = subprocess.run(cmd, input=b"", capture_output=True, check=True, timeout=45)
        frame = json.loads(p.stdout)
        required(
            frame["protocol"] == "titan-qwen4-ple/1"
            and frame["source"] == "prefix"
            and frame["generation"] is False
            and frame["positions"] == end - begin
            and frame["heads"] == 16
            and len(frame["rows"]) == end - begin
            and all(len(row) == 16 for row in frame["rows"]),
            "frame",
        )
        return [v for row in frame["rows"] for v in row]

    full = candidate(0, len(tokens))
    cuts = (0, 1, 3, 5, 6, 9, 65, 161, 256)
    split = [v for lo, hi in itertools.pairwise(cuts) for v in candidate(lo, hi)]
    required(len(expected) == 4096 and expected == full == split, "address mismatch")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    print(
        json.dumps(
            {
                "scope": "PLE address arithmetic only; supplied predecessor IDs; no full 0.7.4 worker or weights",
                "reference_commit": BASE,
                "reference_source_sha256": SOURCE,
                "reference_lines": "1461:1487",
                "harness_sha256": harness_sha,
                "reference_executable_sha256": reference_sha,
                "worker_sha256": args.sha256,
                "prefix_sha256": PREFIX,
                "positions": len(tokens),
                "token_ids_le32_sha256": digest(struct.pack("<256I", *tokens)),
                "rows_le32_sha256": digest(struct.pack("<4096I", *full)),
                "exact_addresses": len(full),
                "partitions": len(cuts) - 1,
                "partition_parity": True,
                "generation": "NOT RUN",
                "performance": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
