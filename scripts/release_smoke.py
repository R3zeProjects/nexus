"""Blocking release checks for a NON-EDITABLE install; invoke with python -I.

The micro GGUF has no trained weights. It checks loading, tokenization, arithmetic
and the native response schema, not model quality, latency, or GPU behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import nexus_simple
from nexus_simple.cpu_isa import detect_cpu_capabilities

ROOT = Path(__file__).resolve().parents[1]


def fixture(path: Path) -> None:
    """One llama block, F32 + BF16. Constant hidden state selects the token X."""

    def string(value):
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def item(name, kind, value):
        return string(name) + struct.pack("<I", kind) + value

    def array(name, kind, cells):
        return item(name, 9, struct.pack("<IQ", kind, len(cells)) + b"".join(cells))

    tokens = ["<unk>", "<s>", "</s>", "X"] + [f"<0x{i:02X}>" for i in range(256)]
    width, count = 64, len(tokens)
    keys = [
        item("general.architecture", 8, string("llama")),
        item("general.name", 8, string("Nexus release smoke")),
        item("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        item("tokenizer.ggml.model", 8, string("llama")),
        item("tokenizer.chat_template", 8, string("chatml")),
        array("tokenizer.ggml.tokens", 8, [string(t) for t in tokens]),
        array("tokenizer.ggml.scores", 6, [struct.pack("<f", 0)] * count),
        array("tokenizer.ggml.token_type", 5, [struct.pack("<i", t) for t in [2, 3, 3, 1] + [6] * 256]),
    ]
    for name, value in {
        "llama.context_length": 512,
        "llama.block_count": 1,
        "llama.embedding_length": width,
        "llama.feed_forward_length": width,
        "llama.attention.head_count": 1,
        "llama.attention.head_count_kv": 1,
        "llama.rope.dimension_count": width,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unknown_token_id": 0,
    }.items():
        keys.append(item(name, 4, struct.pack("<I", value)))

    infos, data = [], bytearray()

    def tensor(name, dims, payload, dtype=0):
        info = string(name + ".weight") + struct.pack("<I", len(dims))
        info += b"".join(struct.pack("<Q", d) for d in dims)
        infos.append(info + struct.pack("<IQ", dtype, len(data)))
        data.extend(payload)
        data.extend(bytes(-len(data) % 32))

    row = struct.pack("<f", 1.0) * width
    tensor("token_embd", [width, count], row * count)
    tensor("output_norm", [width], row)
    output = bytearray(count * width * 2)
    output[3 * width * 2 : 4 * width * 2] = struct.pack("<H", 0x3F80) * width
    tensor("output", [width, count], output, 30)  # BF16
    for name in ("attn_norm", "ffn_norm"):
        tensor("blk.0." + name, [width], row)
    for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        tensor("blk.0." + name, [width, width], bytes(4 * width * width))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(infos), len(keys)) + b"".join(keys + infos)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def cli(folder, *args):
    exe = shutil.which("nexus")
    if not exe:
        raise RuntimeError("installed nexus console script missing")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [exe, *args],
        cwd=folder,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    return result.stdout.strip()


def contracts(folder):
    # Imports are required even if a test would otherwise skip an optional package.
    import nexus_image.api  # noqa: F401
    import nexus_studio  # noqa: F401

    if cli(folder, "--version") != f"nexus {nexus_simple.__version__}":
        raise RuntimeError("console script has the wrong version")
    info = json.loads(cli(folder, "doctor", "--json"))
    if info.get("nexus_version") != nexus_simple.__version__:
        raise RuntimeError("doctor version mismatch")
    for command in ("draw", "edit", "studio", "native", "download-engine"):
        cli(folder, command, "--help")
    args = ("memory", "--no-bpcn", "--save-dir", "smoke-data")
    cli(folder, *args, "ingest", "--text", "remember Lamp|color|amber")
    result = json.loads(cli(folder, *args, "ask-context", "lookup Lamp|color"))
    if result.get("retrieved_value") != "amber":
        raise RuntimeError("installed memory roundtrip failed")

    # Run the API boundary tests against the installed package, not the checkout.
    for name in ("test_nexus_cli.py", "test_cpu_isa.py", "test_nexus_studio_contract.py"):
        shutil.copyfile(ROOT / "tests" / name, folder / name)
    subprocess.run(
        [sys.executable, "-I", "-m", "pytest", "-q", "--import-mode=importlib"],
        check=True,
        cwd=folder,
        timeout=300,
    )
    print("Installed CLI, memory roundtrip and API contract tests passed (diffusion backend simulated).")


def gate(tier, build_dir, engine, folder):
    caps = detect_cpu_capabilities()
    if caps.arch != "x86_64" or not caps.sse42 or not engine.is_file():
        raise RuntimeError("x86-64 SSE4.2 runner and a built engine are required")
    # Windows IsProcessorFeaturePresent exposes AVX-512F but not all required subsets.
    # Do not claim execution if we cannot establish support on this runner.
    if tier == "avx512" and (caps.os_name != "linux" or not caps.avx512_full):
        return "build-only"
    if tier not in caps.fallback_chain:
        raise RuntimeError(f"runner cannot validate {tier}")
    subprocess.run(
        ["ctest", "--test-dir", build_dir, "-C", "Release", "--output-on-failure", "--no-tests=error"],
        check=True,
        timeout=600,
    )
    found = json.loads(subprocess.check_output([engine, "--list-devices"], timeout=30))
    if found.get("event") != "devices" or not any(d.get("backend") == "CPU" for d in found["devices"]):
        raise RuntimeError("CPU device not found")
    model = folder / "release-smoke.gguf"
    fixture(model)
    text = cli(folder, "native", "--engine", str(engine), "--model", str(model), "--max-tokens", "2", "X")
    if text != "XX":
        raise RuntimeError(f"unexpected synthetic decode: {text!r}")
    return "ctest+devices+synthetic-decode"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contracts", action="store_true")
    parser.add_argument("--tier", choices=("sse42", "avx", "avx2", "avx512"))
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()
    if Path(nexus_simple.__file__).resolve().parent == ROOT / "src" / "nexus_simple":
        raise RuntimeError("use a non-editable installation outside the checkout")
    with tempfile.TemporaryDirectory() as work:
        if args.contracts:
            contracts(Path(work))
            return
        if not (args.engine and args.build_dir and args.tier):
            parser.error("supply --contracts or --engine, --build-dir and --tier")
        engine = args.engine.resolve()
        runtime = gate(args.tier, args.build_dir.resolve(), engine, Path(work))
        sha256 = hashlib.sha256(engine.read_bytes()).hexdigest()
        report = {"tier": args.tier, "asset": engine.name, "sha256": sha256, "runtime": runtime}
        engine.with_name(engine.name + ".gate.json").write_text(json.dumps(report), encoding="utf-8")
        print(f"{engine.name}: {runtime}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
                print(f"- {engine.name}: {runtime}", file=out)


if __name__ == "__main__":
    main()
