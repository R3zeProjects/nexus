"""Test fixture only: deterministic min/max packing of *six* natural 768-wide projections.
No production quantizer, no model download, no dependency on external runtimes.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.standalone import TitanProcessError, TitanRequestError, TitanSession

TRAINED = "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a"


def quantize(block):
    xs = struct.unpack("<256f", block)
    assert all(math.isfinite(x) and abs(x) < 1000 for x in xs)
    groups = [xs[i : i + 32] for i in range(0, 256, 32)]
    offsets = [max(0.0, -min(group)) for group in groups]
    steps = [(max(0.0, max(group)) + m) / 15 for group, m in zip(groups, offsets, strict=True)]
    coeffs = struct.pack("<ee", max(steps) / 63, max(offsets) / 63)
    d, dm = struct.unpack("<ee", coeffs)

    def factors(values, scale):
        return [min(63, round(x / scale)) if scale else 0 for x in values]

    s = factors(steps, d)
    t = factors(offsets, dm)
    fields = bytes(
        [s[i] + 64 * (s[i + 4] // 16) for i in range(4)]
        + [t[i] + 64 * (t[i + 4] // 16) for i in range(4)]
        + [s[i] % 16 + 16 * (t[i] % 16) for i in range(4, 8)]
    )
    codes = []
    dense = []
    for group, scale, minimum in zip(groups, s, t, strict=True):
        a = d * scale
        b = dm * minimum
        for x in group:
            v = min(15, max(0, round((x + b) / a))) if a else 0
            codes.append(v)
            dense.append(v * a - b)
    pairs = bytes(codes[i + j] + 16 * codes[i + j + 32] for i in range(0, 256, 64) for j in range(32))
    return coeffs + fields + pairs, struct.pack("<256f", *dense)


def explicit(raw):
    """Make the implied 6 KV heads explicit for S16. Payload is unchanged."""
    key = b"llama.attention.head_count_kv"
    extra = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 6)
    header = raw[:16] + struct.pack("<Q", 19) + extra + raw[24:727058]
    return header + bytes(-len(header) % 32) + raw[727072:]


def transform(data, check=None):
    if not __debug__ or hashlib.sha256(data).hexdigest() != TRAINED:
        raise ValueError("requires the pinned 15M F32 test image")
    offset = 723724
    start = 727072
    index = bytearray(data[:start])
    dense = bytearray(data)
    packed = bytearray()
    names = []
    count = 0
    for _ in range(57):
        (size,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        name = data[offset : offset + size].decode("ascii")
        offset += size
        (rank,) = struct.unpack_from("<I", data, offset)
        offset += 4
        dims = struct.unpack_from("<" + "Q" * rank, data, offset)
        offset += 8 * rank
        kind, at = struct.unpack_from("<IQ", data, offset)
        assert kind == 0 and rank in (1, 2) and at % 32 == 0
        origin = start + at
        length = 4 * math.prod(dims)
        assert len(packed) % 32 == 0
        convert = name.endswith(".ffn_down.weight")
        struct.pack_into("<IQ", index, offset, 12 if convert else 0, len(packed))
        offset += 12
        if not convert:
            packed += data[origin : origin + length]
            continue
        assert dims == (768, 288)
        names.append(name)
        for pos in range(origin, origin + length, 1024):
            block = data[pos : pos + 1024]
            payload, expanded = quantize(block)
            if check:
                check(block, payload, expanded)
            packed += payload
            dense[pos : pos + 1024] = expanded
            count += 1
    assert offset == 727058 and count == 5184
    assert names == [f"blk.{i}.ffn_down.weight" for i in range(6)]
    assert start + len(packed) == len(data) - count * (1024 - 144)
    return bytes(index + packed), bytes(dense)


PACKED = "216883981d8546b3cbdceecd8c0b10dac4d314860887786ea5b21e491ce4dd89"
EXPANDED = "eff73929db30c4a88b86765030113590b495bb2241acf6488cc57629a9e665da"
# S16 on explicit-MHA F32 expansion, also v0.7.4 CPU on these packed rows.
CASES = {"Once": (2501, 263), "The little girl": (471, 1407)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(session, worker, pin):
    pid = session.pid
    assert pid and session.worker_sha256 == pin and os.path.samefile(f"/proc/{pid}/exe", worker)
    assert session.ready.context == 128 and session.ready.vocabulary == 32000
    assert session.ready.protocol == "titan-session/2"
    return pid


def verify(worker, pin, profile, model, packed, *, cases=CASES):
    outputs = []
    with TitanSession(worker=worker, model=model, sha256=pin, profile=profile) as client:
        pid = identity(client, worker, pin)
        for prompt, ids in cases.items():
            for n in (1, 2):
                parts = []
                answer = client.generate(prompt, max_tokens=n, on_bytes=parts.append)
                assert answer.finish_reason == "length" and answer.token_ids == ids[:n]
                assert answer.generator_calls == 1 and client.pid == pid
                assert b"".join(parts) == answer.output.encode()
                pos = answer.input_tokens + n - 1
                assert answer.kv_bytes == 8 * 6 * pos * 288
                assert answer.workspace_bound_bytes == 4 * (
                    16 * 288 + 6 * 768 + 2 * 32000 + 256
                ) + 8 * pos + (128 if packed else 0)
                assert answer.snapshot.peak_payload_bytes == 1048576
                outputs.append((answer.input_tokens, answer.output, answer.token_ids))
        assert client.status().completed == 4
        if packed:
            seen = []

            def stop(chunk):
                if not seen:
                    assert client.cancel()
                seen.append(chunk)

            try:
                client.generate("Once", max_tokens=100, on_bytes=stop)
            except TitanRequestError as error:
                assert error.code == "cancelled" and seen
            else:
                raise AssertionError("expected cancellation after a real token")
            assert client.status().completed == 4 and not client.cancel()
            assert client.generate("Once", max_tokens=2).token_ids == cases["Once"] and pid == client.pid
        assert client.reset().completed == 0
    assert client.pid is None
    return outputs


def previous(worker, pin, source, packed):
    assert worker.is_absolute() and digest(worker) == pin
    try:
        with TitanSession(worker=worker, sha256=pin, model=packed):
            raise AssertionError("a previous worker must reject the unsupported layout")
    except TitanProcessError as error:
        assert error.code == "unsupported_layout"
    with TitanSession(worker=worker, sha256=pin, model=source) as client:
        identity(client, worker, pin)
        assert client.generate("Once", max_tokens=2).token_ids == CASES["Once"]
    assert client.pid is None and digest(worker) == pin


def main():
    label, rollback = "Q4_K", "rollback_s16"
    if not (__debug__ and sys.flags.isolated and sys.platform == "linux" and "PYTHONPATH" not in os.environ):
        raise RuntimeError("requires an isolated Linux python -I outside the checkout without PYTHONPATH")
    root = Path(__file__).resolve().parents[1]
    assert not Path.cwd().resolve().is_relative_to(root)
    assert Path(nexus_simple.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--previous-worker", type=Path)
    parser.add_argument("--previous-sha256")
    args = parser.parse_args()
    assert (args.previous_worker is None) == (args.previous_sha256 is None)
    assert args.worker.is_absolute() and args.model.is_absolute()
    assert args.model.stat().st_size == 98357920 and digest(args.worker) == args.sha256
    assert version("nexus_simple") == nexus_simple.__version__
    with tempfile.TemporaryDirectory() as folder:
        packed = Path(folder) / f"{label}.gguf"
        dense = Path(folder) / f"{label} expanded.gguf"
        a, b = transform(args.model.read_bytes())
        packed.write_bytes(a)
        dense.write_bytes(b)
        assert digest(packed) == PACKED and digest(dense) == EXPANDED
        if args.previous_worker:
            old_input = Path(folder) / "MHA explicit F32.gguf"
            old_packed = Path(folder) / "MHA explicit Q4_K.gguf"
            old_input.write_bytes(explicit(args.model.read_bytes()))
            old_packed.write_bytes(explicit(a))
            previous(args.previous_worker, args.previous_sha256, old_input, old_packed)
        del a, b
        for mode in ("direct", "staged"):
            candidate = verify(args.worker, args.sha256, mode, packed, True, cases=CASES)
            assert candidate == verify(args.worker, args.sha256, mode, dense, False, cases=CASES)
            print(json.dumps({"profile": mode, "matched": len(candidate), "cancel_next": "PASS"}))
        if args.previous_worker:
            previous(args.previous_worker, args.previous_sha256, old_input, old_packed)
        assert digest(packed) == PACKED and digest(dense) == EXPANDED
    assert "nexus_simple.native_engine" not in sys.modules
    assert digest(args.model) == TRAINED and digest(args.worker) == args.sha256
    print(
        json.dumps(
            {
                "version": nexus_simple.__version__,
                "worker": args.sha256,
                label.lower(): PACKED,
                rollback: "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
