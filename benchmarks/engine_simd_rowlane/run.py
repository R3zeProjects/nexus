"""Paired A/A & A/B benchmark for titan_native SSE2 row-lane matvec kernels.

Measures end-to-end single-core Qwen2-width inference (`dim=1024, ffn=3072,
heads=16, kv_heads=4, head_dim=64, layers=4`) across Q4_0, Q8_0, Q4_K, Q5_K,
and Q6_K quantized weights using alternating AB/BA rounds pinned to a single
physical CPU core, while verifying bit-exact token IDs and JSON stdout digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import runpy
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QWEN2_PROC = ROOT / "titan_native" / "tests" / "qwen2" / "process.py"

DIM = 1024
FFN = 3072
HEADS = 16
KV_HEADS = 4
HEAD_DIM = 64
KV_DIM = KV_HEADS * HEAD_DIM  # 256
LAYERS = 4
VOCAB = 265
CTX = 64

QUANT_SPECS = {
    "q4_0": (2, 32, 18),
    "q8_0": (8, 32, 34),
    "q4_k": (12, 256, 144),
    "q5_k": (13, 256, 176),
    "q6_k": (14, 256, 210),
}


def gguf_str(s: str) -> bytes:
    raw = s.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def make_f32_vec(n: int, seed: int, scale: float = 0.25) -> bytes:
    out = bytearray(n * 4)
    x = seed & 0xFFFFFFFF
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((x >> 16) / 32768.0 - 1.0) * scale
        struct.pack_into("<f", out, i * 4, v)
    return bytes(out)


def make_quant_matrix(quant: str, cols: int, rows: int, seed: int) -> bytes:
    _code, block_cols, block_bytes = QUANT_SPECS[quant]
    assert cols % block_cols == 0
    total_blocks = rows * (cols // block_cols)
    cycle = 64
    buf = bytearray(cycle * block_bytes)
    x = seed & 0xFFFFFFFF

    def nxt() -> int:
        nonlocal x
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        return (x >> 16) & 0xFFFF

    for b in range(cycle):
        base = b * block_bytes
        if quant == "q4_0":
            d = (0.01 + (nxt() % 30) * 0.001) * (-1.0 if (b & 1) else 1.0)
            struct.pack_into("<e", buf, base, d)
            for j in range(16):
                buf[base + 2 + j] = nxt() & 0xFF
        elif quant == "q8_0":
            d = (0.001 + (nxt() % 20) * 0.0002) * (-1.0 if (b & 1) else 1.0)
            struct.pack_into("<e", buf, base, d)
            for j in range(32):
                buf[base + 2 + j] = nxt() & 0xFF
        elif quant in ("q4_k", "q5_k"):
            d = 0.004 + (nxt() % 20) * 0.0004
            dmin = 0.002 + (nxt() % 15) * 0.0003
            struct.pack_into("<ee", buf, base, d, dmin)
            for j in range(4, block_bytes):
                buf[base + j] = nxt() & 0xFF
        elif quant == "q6_k":
            for j in range(208):
                buf[base + j] = nxt() & 0xFF
            d = (0.002 + (nxt() % 20) * 0.0003) * (-1.0 if (b & 1) else 1.0)
            struct.pack_into("<e", buf, base + 208, d)
        else:
            raise ValueError(f"Unsupported quant: {quant}")

    reps, rem = divmod(total_blocks, cycle)
    return bytes(buf) * reps + bytes(buf[: rem * block_bytes])


def build_llama_gguf(path: Path, quant: str) -> None:
    code, _block_cols, _block_bytes = QUANT_SPECS[quant]
    tokens_payload = bytearray()
    for i in range(VOCAB):
        tokens_payload.extend(gguf_str(f"t{i}"))
    fields = [
        gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str("llama"),
        gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, VOCAB) + bytes(tokens_payload),
        gguf_str("llama.block_count") + struct.pack("<II", 4, LAYERS),
        gguf_str("llama.context_length") + struct.pack("<II", 4, CTX),
        gguf_str("llama.embedding_length") + struct.pack("<II", 4, DIM),
        gguf_str("llama.feed_forward_length") + struct.pack("<II", 4, FFN),
        gguf_str("llama.attention.head_count") + struct.pack("<II", 4, HEADS),
        gguf_str("llama.attention.head_count_kv") + struct.pack("<II", 4, KV_HEADS),
        gguf_str("llama.rope.dimension_count") + struct.pack("<II", 4, HEAD_DIM),
        gguf_str("llama.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1.0e-5),
        gguf_str("llama.rope.freq_base") + struct.pack("<If", 6, 10000.0),
    ]
    meta_bytes = b"".join(fields)

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (DIM, VOCAB), code, make_quant_matrix(quant, DIM, VOCAB, 101)),
        ("output_norm.weight", (DIM,), 0, make_f32_vec(DIM, 102, 1.0)),
        ("output.weight", (DIM, VOCAB), code, make_quant_matrix(quant, DIM, VOCAB, 103)),
    ]
    for l in range(LAYERS):
        s = 1000 + l * 31
        tensors.extend([
            (f"blk.{l}.attn_norm.weight", (DIM,), 0, make_f32_vec(DIM, s + 1, 1.0)),
            (f"blk.{l}.attn_q.weight", (DIM, DIM), code, make_quant_matrix(quant, DIM, DIM, s + 2)),
            (f"blk.{l}.attn_k.weight", (DIM, KV_DIM), code, make_quant_matrix(quant, DIM, KV_DIM, s + 4)),
            (f"blk.{l}.attn_v.weight", (DIM, KV_DIM), code, make_quant_matrix(quant, DIM, KV_DIM, s + 6)),
            (f"blk.{l}.attn_output.weight", (DIM, DIM), code, make_quant_matrix(quant, DIM, DIM, s + 8)),
            (f"blk.{l}.ffn_norm.weight", (DIM,), 0, make_f32_vec(DIM, s + 9, 1.0)),
            (f"blk.{l}.ffn_gate.weight", (DIM, FFN), code, make_quant_matrix(quant, DIM, FFN, s + 10)),
            (f"blk.{l}.ffn_up.weight", (DIM, FFN), code, make_quant_matrix(quant, DIM, FFN, s + 11)),
            (f"blk.{l}.ffn_down.weight", (FFN, DIM), code, make_quant_matrix(quant, FFN, DIM, s + 12)),
        ])

    offset = 0
    infos = []
    payload = bytearray()
    for name, dims, tcode, raw in tensors:
        pad = (-offset) % 32
        if pad:
            payload.extend(b"\0" * pad)
            offset += pad
        info = gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<IQ", tcode, offset)
        infos.append(info)
        payload.extend(raw)
        offset += len(raw)

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)) + meta_bytes + b"".join(infos)
    pad = (-len(header)) % 32
    path.write_bytes(header + b"\0" * pad + bytes(payload))


def build_qwen2_gguf(path: Path, quant: str) -> None:
    code, _block_cols, _block_bytes = QUANT_SPECS[quant]
    bpe = runpy.run_path(str(QWEN2_PROC))
    base_data = bpe["fixture"](pre="qwen2")
    end = base_data.index(gguf_str("w") + struct.pack("<IQIQ", 1, 1, 0, 0))
    base_meta = base_data[24:end]
    base_kv_count = struct.unpack_from("<Q", base_data, 16)[0]

    extra_fields = [
        gguf_str("qwen2.block_count") + struct.pack("<II", 4, LAYERS),
        gguf_str("qwen2.context_length") + struct.pack("<II", 4, CTX),
        gguf_str("qwen2.embedding_length") + struct.pack("<II", 4, DIM),
        gguf_str("qwen2.feed_forward_length") + struct.pack("<II", 4, FFN),
        gguf_str("qwen2.attention.head_count") + struct.pack("<II", 4, HEADS),
        gguf_str("qwen2.attention.head_count_kv") + struct.pack("<II", 4, KV_HEADS),
        gguf_str("qwen2.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1.0e-6),
        gguf_str("qwen2.rope.freq_base") + struct.pack("<If", 6, 1000000.0),
    ]
    total_fields = base_kv_count + len(extra_fields)
    meta_bytes = base_meta + b"".join(extra_fields)

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (DIM, VOCAB), code, make_quant_matrix(quant, DIM, VOCAB, 101)),
        ("output_norm.weight", (DIM,), 0, make_f32_vec(DIM, 102, 1.0)),
        ("output.weight", (DIM, VOCAB), code, make_quant_matrix(quant, DIM, VOCAB, 103)),
    ]
    for l in range(LAYERS):
        s = 1000 + l * 31
        tensors.extend([
            (f"blk.{l}.attn_norm.weight", (DIM,), 0, make_f32_vec(DIM, s + 1, 1.0)),
            (f"blk.{l}.attn_q.weight", (DIM, DIM), code, make_quant_matrix(quant, DIM, DIM, s + 2)),
            (f"blk.{l}.attn_q.bias", (DIM,), 0, make_f32_vec(DIM, s + 3, 0.05)),
            (f"blk.{l}.attn_k.weight", (DIM, KV_DIM), code, make_quant_matrix(quant, DIM, KV_DIM, s + 4)),
            (f"blk.{l}.attn_k.bias", (KV_DIM,), 0, make_f32_vec(KV_DIM, s + 5, 0.05)),
            (f"blk.{l}.attn_v.weight", (DIM, KV_DIM), code, make_quant_matrix(quant, DIM, KV_DIM, s + 6)),
            (f"blk.{l}.attn_v.bias", (KV_DIM,), 0, make_f32_vec(KV_DIM, s + 7, 0.05)),
            (f"blk.{l}.attn_output.weight", (DIM, DIM), code, make_quant_matrix(quant, DIM, DIM, s + 8)),
            (f"blk.{l}.ffn_norm.weight", (DIM,), 0, make_f32_vec(DIM, s + 9, 1.0)),
            (f"blk.{l}.ffn_gate.weight", (DIM, FFN), code, make_quant_matrix(quant, DIM, FFN, s + 10)),
            (f"blk.{l}.ffn_up.weight", (DIM, FFN), code, make_quant_matrix(quant, DIM, FFN, s + 11)),
            (f"blk.{l}.ffn_down.weight", (FFN, DIM), code, make_quant_matrix(quant, FFN, DIM, s + 12)),
        ])

    offset = 0
    infos = []
    payload = bytearray()
    for name, dims, tcode, raw in tensors:
        pad = (-offset) % 32
        if pad:
            payload.extend(b"\0" * pad)
            offset += pad
        info = gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<IQ", tcode, offset)
        infos.append(info)
        payload.extend(raw)
        offset += len(raw)

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), total_fields) + meta_bytes + b"".join(infos)
    pad = (-len(header)) % 32
    path.write_bytes(header + b"\0" * pad + bytes(payload))


def run_worker(
    worker: Path,
    arch: str,
    model: Path,
    ids: str,
    steps: int,
    window_bytes: int,
    cpu: int | None,
) -> dict:
    if arch == "llama":
        cmd = [str(worker), "--decode-ids", str(model), "--ids", ids, "--steps", str(steps)]
    else:
        cmd = [
            str(worker),
            "--qwen2-decode-ids",
            str(model),
            "--ids",
            ids,
            "--steps",
            str(steps),
            "--window-bytes",
            str(window_bytes),
        ]
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu), *cmd]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate(timeout=180)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({proc.returncode}): stdout={out[:300]!r} stderr={err[:300]!r}")
    frame = json.loads(out.decode("utf-8"))
    if frame.get("event") not in ("result", "decoded"):
        raise RuntimeError(f"Unexpected frame: {frame}")
    return {
        "wall_ms": elapsed_ms,
        "ids": frame["ids"],
        "digest": hashlib.sha256(out).hexdigest(),
    }


def benchmark_pair(
    a_bin: Path,
    b_bin: Path,
    arch: str,
    model: Path,
    ids: str,
    steps: int,
    window_bytes: int,
    cpu: int | None,
    rounds: int,
) -> dict:
    for _ in range(2):
        wa = run_worker(a_bin, arch, model, ids, steps, window_bytes, cpu)
        wb = run_worker(b_bin, arch, model, ids, steps, window_bytes, cpu)
    if wa["ids"] != wb["ids"] or wa["digest"] != wb["digest"]:
        raise RuntimeError(f"Bitwise mismatch: A={wa['ids']} vs B={wb['ids']}")

    times_a, times_b, ratios = [], [], []
    for r in range(rounds):
        if r % 2 == 0:
            ra = run_worker(a_bin, arch, model, ids, steps, window_bytes, cpu)
            rb = run_worker(b_bin, arch, model, ids, steps, window_bytes, cpu)
        else:
            rb = run_worker(b_bin, arch, model, ids, steps, window_bytes, cpu)
            ra = run_worker(a_bin, arch, model, ids, steps, window_bytes, cpu)
        if ra["digest"] != wa["digest"] or rb["digest"] != wa["digest"]:
            raise RuntimeError("Bitwise digest drift during benchmark!")
        times_a.append(ra["wall_ms"])
        times_b.append(rb["wall_ms"])
        ratios.append(ra["wall_ms"] / rb["wall_ms"])

    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    return {
        "arch": arch,
        "rounds": rounds,
        "ids_equal": True,
        "stdout_digest_exact": True,
        "tokens": wa["ids"],
        "baseline_median_ms": round(med_a, 2),
        "optimized_median_ms": round(med_b, 2),
        "speedup": round(med_a / med_b, 3),
        "wall_reduction_pct": round((1.0 - med_b / med_a) * 100.0, 2),
        "paired_ratio_min": round(min(ratios), 3),
        "paired_ratio_max": round(max(ratios), 3),
        "baseline_ms": [round(x, 2) for x in times_a],
        "optimized_ms": [round(x, 2) for x in times_b],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument(
        "--cases",
        default="llama:q4_k,llama:q5_k,llama:q6_k,llama:q4_0,llama:q8_0,qwen2:q4_0,qwen2:q8_0",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--ids", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--window-bytes", type=int, default=1 << 20)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cases = [tuple(c.strip().split(":")) for c in args.cases.split(",") if c.strip()]
    report: dict = {
        "schema": "titan.engine.simd_rowlane.ab.v1",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_pin": args.cpu,
        "topology": {
            "dim": DIM,
            "ffn": FFN,
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "layers": LAYERS,
            "vocab": VOCAB,
            "prompt_ids": args.ids,
            "decode_steps": args.steps,
            "window_bytes": args.window_bytes,
        },
        "aa_control": {},
        "ab_results": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, (arch, q) in enumerate(cases):
            key = f"{arch}_{q}"
            model = tmp_path / f"{key}.gguf"
            if arch == "llama":
                build_llama_gguf(model, q)
            else:
                build_qwen2_gguf(model, q)
            size_mib = round(model.stat().st_size / (1024 * 1024), 2)
            if idx == 0:
                aa = benchmark_pair(
                    args.optimized,
                    args.optimized,
                    arch,
                    model,
                    args.ids,
                    args.steps,
                    args.window_bytes,
                    args.cpu,
                    args.rounds,
                )
                report["aa_control"] = {
                    "case": key,
                    "model_mib": size_mib,
                    "ratio": aa["speedup"],
                    "a_median_ms": aa["baseline_median_ms"],
                    "b_median_ms": aa["optimized_median_ms"],
                    "stdout_digest_exact": aa["stdout_digest_exact"],
                }
            res = benchmark_pair(
                args.baseline,
                args.optimized,
                arch,
                model,
                args.ids,
                args.steps,
                args.window_bytes,
                args.cpu,
                args.rounds,
            )
            res["model_mib"] = size_mib
            report["ab_results"][key] = res
            print(
                f"[{key}] {size_mib} MiB | baseline={res['baseline_median_ms']} ms -> "
                f"optimized={res['optimized_median_ms']} ms | speedup={res['speedup']}x "
                f"(-{res['wall_reduction_pct']}%) | exact={res['stdout_digest_exact']}",
                flush=True,
            )

    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
