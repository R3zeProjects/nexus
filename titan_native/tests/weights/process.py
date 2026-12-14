"""Black-box payload reads with independent Python CRC-32 and exact lengths."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fixture():
    def pack(fmt, *v):
        return struct.pack("<" + fmt, *v)

    def text(s):
        return pack("Q", len(s)) + s

    # Q4_K, BF16 and a 3-byte I8 tail. Nonzero padding must not enter the checksum.
    header = b"GGUF" + pack("IQQ", 3, 3, 2)
    header += text(b"general.architecture") + pack("I", 8) + text(b"llama")
    header += text(b"general.name") + pack("I", 8) + text(b"HIDDEN_MARKER")
    header += text(b"HIDDEN_TENSOR") + pack("IQQIQ", 2, 256, 3, 12, 0)
    header += text(b"output.weight") + pack("IQQIQ", 2, 32, 3, 30, 448)
    header += text(b"tail") + pack("IQIQ", 1, 3, 24, 640)
    pieces = [bytes((i * 7) % 251 for i in range(432)), bytes(range(192)), b"xyz"]
    raw = header + b"!" * (-len(header) % 32) + pieces[0] + b"+" * 16 + pieces[1] + pieces[2]
    return raw, pieces


def ask(exe, flags, code=0):
    proc = subprocess.run([exe, *flags], capture_output=True, input=b"", timeout=10, check=False)
    require(proc.returncode == code and not proc.stderr, (str(flags[0]), proc.returncode, code))
    require(proc.stdout.count(b"\n") == 1 and proc.stdout.endswith(b"\n"), "not a single frame")
    require(not any(x in proc.stdout for x in (b".gguf", b"HIDDEN", b"xyz")), "private data")
    return json.loads(proc.stdout)


def verify(exe, path, parts, size=None):
    options = ["--scan-weights", path]
    if size is not None:
        options.extend(["--window-bytes", str(size)])
    row = ask(exe, options)
    window = size if size is not None else 1048576
    expected = {
        "event": "weights",
        "scope": "weights_only",
        "protocol": "titan-weights/1",
        "backend": "none",
        "generation": False,
        "tensor_count": len(parts),
        "tensor_bytes": sum(map(len, parts)),
        "window_bytes": window,
        "windows": sum((len(x) + window - 1) // window for x in parts),
        "peak_payload_bytes": min(max(map(len, parts)), window),
        "live_payload_bytes": 0,
        "crc32": zlib.crc32(b"".join(parts)),
    }
    require(json.dumps(row, sort_keys=True) == json.dumps(expected, sort_keys=True), row)


def content(exe, path, raw, parts):
    for size in (None, 1, 3, 7, 16, 143, 144, 431, 432, 67108864):
        verify(exe, path, parts, size)
    old = ask(exe, ["--inspect-gguf", path])
    adjusted = raw[:-1] + b"Z"
    path.write_bytes(adjusted)
    require(ask(exe, ["--inspect-gguf", path]) == old, "catalog should not check payload")
    verify(exe, path, [*parts[:-1], b"xyZ"], 11)
    require(ask(exe, ["--model", path], 3)["reason"] == "not_implemented", "inference route")


def arguments(exe, path, raw, parts):
    prefix = ["--scan-weights", path, "--window-bytes"]
    for spelling in (
        "",
        "0",
        "-0",
        "-1",
        "+1",
        "01",
        "1.0",
        "1e2",
        "0xff",
        "0b11",
        " 1",
        "1 ",
        "1MiB",
        "а",
        "1,2",
        "67108865",
        str(2**64 - 1),
        str(2**64),
        "5" * 999,
    ):
        require(ask(exe, [*prefix, spelling], 2)["reason"] == "invalid_arguments", spelling)
    for flags in (prefix[:1], prefix, [*prefix, "1", "extra"], [*prefix[:2], "--device", "cpu"]):
        require(ask(exe, flags, 2)["reason"] == "invalid_arguments", "syntax")
    verify(exe, path, parts)


def errors(exe, path, raw, parts):
    path.unlink()
    for value, why in ((path, "model_not_found"), (path.parent, "model_not_regular")):
        require(ask(exe, ["--scan-weights", value], 6)["reason"] == why, why)
    for data, why in (
        (raw[:-1], "truncated_gguf_weights"),
        (b"", "truncated_header"),
        (b"none", "bad_magic"),
    ):
        path.write_bytes(data)
        row = ask(exe, ["--scan-weights", path], 6)
        require(row["event"] == "error" and row["reason"] == why and "offset" in row, why)
        require("crc32" not in row and "tensor_bytes" not in row, "no partial results")
    path.write_bytes(raw)
    verify(exe, path, parts)


def pipe(exe, path, raw, parts):
    reader, writer = os.pipe()
    os.close(reader)
    try:
        p = subprocess.run(
            [exe, "--scan-weights", path],
            input=b"",
            stdout=writer,
            stderr=subprocess.PIPE,
            check=False,
            timeout=10,
        )
        require(p.returncode == 4 and not p.stderr, "closed output")
    finally:
        os.close(writer)
    for op in ("--control-v1", "--catalog-v1"):
        args = [exe, op] if op == "--control-v1" else [exe, op, path]
        response = subprocess.run(
            args, input=b'{"op":"scan"}\n{"op":"quit"}\n', capture_output=True, check=False, timeout=10
        )
        require(response.returncode == 0 and not response.stderr, "scope")
        service, err = map(json.loads, response.stdout.splitlines())
        require(not service["generation"] and err["reason"] == "unknown_operation", "scope leak")
    verify(exe, path, parts)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "проверка чтения.gguf"
        document, pieces = fixture()
        model.write_bytes(document)
        {"content": content, "arguments": arguments, "errors": errors, "pipe": pipe}[group](
            binary, model, document, pieces
        )
    print("S2", group, "PASS")
