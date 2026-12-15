"""Test fixture transform for exactly one pinned, finite stories260K image. Not a general converter."""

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

TRAINED = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def f32(value):
    return struct.unpack("<f", pack("f", value))[0]


def quantize(block):
    # ggml's *reference file* rule: reciprocal of the unrounded binary32 scale,
    # nearest with ties away from zero; weights carry the rounded binary16 scale.
    values = struct.unpack("<32f", block)
    assert all(math.isfinite(value) and abs(value) <= 1000 for value in values)
    scale = f32(max(map(abs, values)) / 127.0)
    inverse = f32(1 / scale) if scale else 0
    signed = [f32(x * inverse) for x in values]
    codes = [math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5) for x in signed]
    half = pack("e", scale)
    (stored,) = struct.unpack("<e", half)
    return half + pack("32b", *codes), pack("32f", *(stored * x for x in codes))


def transform(data, *, code=8, encode=quantize):
    if not __debug__ or hashlib.sha256(data).hexdigest() != TRAINED:
        raise ValueError("requires the pinned trained F32 test fixture")
    offset = 11347
    start = 14176
    index = bytearray(data[:start])
    dense = bytearray(data)
    packed = bytearray()
    counts = {"packed": 0, "down": 0, "norm": 0, "blocks": 0}
    for _ in range(48):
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
        packed += b"\0" * (-len(packed) % 32)
        convert = rank == 2 and dims[0] % 32 == 0
        struct.pack_into("<IQ", index, offset, code if convert else 0, len(packed))
        offset += 12
        if not convert:
            if rank == 1:
                assert name.endswith("norm.weight")
                counts["norm"] += 1
            else:
                assert dims == (172, 64) and name.endswith("ffn_down.weight")
                counts["down"] += 1
            packed += data[origin : origin + length]
            continue
        counts["packed"] += 1
        for pos in range(origin, origin + length, 128):
            block = data[pos : pos + 128]
            payload, expanded = encode(block)
            packed += payload
            dense[pos : pos + 128] = expanded
            counts["blocks"] += 1
    assert offset == 14152
    assert counts == {"packed": 32, "down": 5, "norm": 11, "blocks": 7408}
    return bytes(index + packed), bytes(dense)


PACKED = "423b78a1d7816c609dc8e1570d8059495247cb015e6eeca1b98f08f78c5fdd7b"
EXPANDED = "2c324fa6124312f118cbbd0853374e1c991a135e70abad0ff81a922b0ea2655d"
CASES = {
    "Once upon a time": (432, 383, 286, 261, 376, 298, 315, 421),
    "Once": (407, 261, 378, 432, 383, 286, 261, 376),
    "X": (286, 261, 376, 298, 315, 421, 395, 317),
    "The little girl": (395, 317, 263, 377, 267, 265, 282, 295),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(session, worker, pin):
    pid = session.pid
    assert pid and session.worker_sha256 == pin and os.path.samefile(f"/proc/{pid}/exe", worker)
    assert session.ready.context == 128 and session.ready.vocabulary == 512
    assert session.ready.protocol == "titan-session/2"
    return pid


def verify(worker, pin, profile, model, packed, *, cases=CASES):
    outputs = []
    with TitanSession(worker=worker, model=model, sha256=pin, profile=profile) as client:
        pid = identity(client, worker, pin)
        for prompt, ids in cases.items():
            for n in (1, 2, 4, 8):
                parts = []
                answer = client.generate(prompt, max_tokens=n, on_bytes=parts.append)
                assert answer.finish_reason == "length" and answer.token_ids == ids[:n]
                assert answer.generator_calls == 1 and client.pid == pid
                assert b"".join(parts) == answer.output.encode()
                pos = answer.input_tokens + n - 1
                assert answer.kv_bytes == 8 * 5 * pos * 32
                assert answer.workspace_bound_bytes == 4 * (16 * 64 + 6 * 172 + 2 * 512 + 256) + 8 * pos + (
                    128 if packed else 0
                )
                assert answer.snapshot.peak_payload_bytes == (44032 if packed else 131072)
                outputs.append((answer.input_tokens, answer.output, answer.token_ids))
        assert client.status().completed == 16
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
            assert client.status().completed == 16 and not client.cancel()
            assert client.generate("Once", max_tokens=8).token_ids == cases["Once"] and pid == client.pid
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
        assert client.generate("Once", max_tokens=8).token_ids == CASES["Once"]
    assert client.pid is None and digest(worker) == pin


def main(*, code=8, encode=quantize, packed_sha=PACKED, dense_sha=EXPANDED, cases=CASES):
    label, rollback = {
        8: ("Q8_0", "rollback_s11"),
        2: ("Q4_0", "rollback_s12"),
        3: ("Q4_1", "rollback_s13"),
        6: ("Q5_0", "rollback_s14"),
        7: ("Q5_1", "rollback_s15"),
    }[code]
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
    assert args.model.stat().st_size == 1185376 and digest(args.worker) == args.sha256
    assert version("nexus_simple") == nexus_simple.__version__
    with tempfile.TemporaryDirectory() as folder:
        packed = Path(folder) / f"{label}.gguf"
        dense = Path(folder) / f"{label} expanded.gguf"
        a, b = transform(args.model.read_bytes(), code=code, encode=encode)
        packed.write_bytes(a)
        dense.write_bytes(b)
        assert digest(packed) == packed_sha and digest(dense) == dense_sha
        if args.previous_worker:
            previous(args.previous_worker, args.previous_sha256, args.model, packed)
        for mode in ("direct", "staged"):
            candidate = verify(args.worker, args.sha256, mode, packed, True, cases=cases)
            assert candidate == verify(args.worker, args.sha256, mode, dense, False, cases=cases)
            print(json.dumps({"profile": mode, "matched": len(candidate), "cancel_next": "PASS"}))
        if args.previous_worker:
            previous(args.previous_worker, args.previous_sha256, args.model, packed)
        assert digest(packed) == packed_sha and digest(dense) == dense_sha
    assert "nexus_simple.native_engine" not in sys.modules
    assert digest(args.model) == TRAINED and digest(args.worker) == args.sha256
    print(
        json.dumps(
            {
                "version": nexus_simple.__version__,
                "worker": args.sha256,
                label.lower(): packed_sha,
                rollback: "PASS" if args.previous_worker else "NOT RUN",
            }
        )
    )


if __name__ == "__main__":
    main()
