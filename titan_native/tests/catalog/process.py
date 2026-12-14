"""Black-box catalog-only gates; the old executable is never imported or invoked."""

from __future__ import annotations

import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check(ok, where):
    if not ok:
        raise AssertionError(where)


def fixture():
    # Defined independently, not derived from a production file or a model download.
    def raw(fmt, *data):
        return struct.pack("<" + fmt, *data)

    def label(s):
        return raw("Q", len(s)) + s

    def entry(key, code, payload):
        return label(key) + raw("I", code) + payload

    keys = [
        entry(b"general.architecture", 8, label(b"qwen35moe")),
        entry(b"general.name", 8, label(b"PRIVATE_DO_NOT_ECHO")),
        entry(b"qwen35moe.context_length", 4, raw("I", 8192)),
        entry(b"qwen35moe.block_count", 4, raw("I", 2)),
        entry(b"qwen35moe.expert_count", 4, raw("I", 32)),
        entry(b"qwen35moe.expert_used_count", 4, raw("I", 4)),
        entry(b"tokenizer.ggml.tokens", 9, raw("IQ", 8, 2) + label(b"abc") + label(b"def")),
    ]
    table = label(b"layer.weight") + raw("IQQIQ", 2, 256, 16, 12, 0)
    table += label(b"output.weight") + raw("IQQIQ", 2, 64, 2, 30, 2304)
    header = b"GGUF" + raw("IQQ", 3, 2, len(keys)) + b"".join(keys) + table
    return header + bytes(-len(header) % 32 + 2560)


def decode(line):
    check(line.endswith(b"\n") and line.count(b"\n") == 1, "framing")
    check(b"PRIVATE_DO_NOT_ECHO" not in line and b".gguf" not in line, "data leaked")
    return json.loads(line)


def query(exe, args, code):
    p = subprocess.run([exe, *args], input=b"", capture_output=True, check=False, timeout=10)
    check(p.returncode == code and not p.stderr, "exit " + repr(args[:1]))
    return decode(p.stdout)


def valid(row, content):
    check(row["event"] == "catalog" and not row["generation"], "false generation")
    check(row["variant"] == "qwen" and row["backend"] == "none", "wrong route")
    check(row["version"] == 3 and row["alignment"] == 32 and row["metadata_count"] == 7, "header")
    check(row["data_offset"] == len(content) - 2560 and row["file_bytes"] == len(content), "extent")
    check(row["tensor_count"] == 2, "wrong descriptors")
    expected = {
        "architecture": "qwen35moe",
        "block_count": 2,
        "bytes_by_type": {"bf16": 256, "q4_K": 2304},
        "chat_template": False,
        "context_length": 8192,
        "dominant_type_by_bytes": "q4_K",
        "embedding_length": 0,
        "excluded_quantized_layouts": 0,
        "expert_count": 32,
        "expert_used": 4,
        "f16_matrices": 0,
        "file_type": None,
        "fp16_or_fp32_only": False,
        "hybrid": True,
        "kind": "model",
        "matvec_candidates": {"q4_K": 1},
        "output_bytes": 256,
        "output_type": "bf16",
        "payload_complete": True,
        "quantized": True,
        "recurrent": False,
        "rollback_capable": True,
        "tensor_bytes": 2560,
    }
    check(row["metadata"] == expected, "wrong metadata")


def inspect_cli(exe, model, content):
    valid(query(exe, ["--inspect-gguf", model], 0), content)
    for args in (["--inspect-gguf"], ["--catalog-v1"], ["--inspect-gguf", model, "extra"]):
        check(query(exe, args, 2)["reason"] == "invalid_arguments", "argument checking")
    check(query(exe, ["--model", model], 3)["reason"] == "not_implemented", "old model mode")
    check(query(exe, ["--inspect-gguf", model.parent], 6)["reason"] == "model_not_regular", "directory")
    model.unlink()
    check(query(exe, ["--inspect-gguf", model], 6)["reason"] == "model_not_found", "missing")
    for data, why in ((b"none", "bad_magic"), (content[:-1], "truncated_gguf_weights")):
        model.write_bytes(data)
        check(query(exe, ["--inspect-gguf", model], 6)["reason"] == why, "wrong diagnostic")
    model.write_bytes(content)
    valid(query(exe, ["--inspect-gguf", model], 0), content)


def read(proc):
    check(select.select([proc.stdout], [], [], 5)[0], "no response")
    return decode(proc.stdout.readline())


def exchange(proc, payload):
    if isinstance(payload, dict):
        payload = json.dumps(payload).encode()
    proc.stdin.write(payload + b"\n")
    proc.stdin.flush()
    return read(proc)


def integrity(exe, model, content):
    with subprocess.Popen(
        [exe, "--catalog-v1", model],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as p:
        try:
            hello = read(p)
            check(
                hello
                == {
                    "event": "service",
                    "protocol": "titan-catalog/1",
                    "scope": "catalog_only",
                    "inspection": True,
                    "generation": False,
                    "backend": "none",
                },
                "invalid service",
            )
            root = Path("/proc") / str(p.pid)
            check(
                hashlib.sha256((root / "exe").read_bytes()).digest()
                == hashlib.sha256(exe.read_bytes()).digest(),
                "image",
            )
            maps = (root / "maps").read_text(encoding="utf-8").lower()
            check(
                not any(k in maps for k in ("libllama", "libggml", "libgguf", "libpython")),
                "external runtime",
            )
            before = len(list((root / "fd").iterdir()))
            for i in range(8):
                request = {"op": "inspect", "id": i}
                row = exchange(p, request)
                valid(row, content)
                check(row["id"] == i, "id mismatch")
                model.write_bytes(b"GG")
                bad = exchange(p, request)
                check(
                    bad["reason"] == "truncated_header" and bad["id"] == i and "metadata" not in bad,
                    "invalid header",
                )
                model.unlink()
                check(exchange(p, request)["reason"] == "model_not_found", "stale catalog")
                model.write_bytes(content)
            valid(exchange(p, {"op": "inspect"}), content)
            check(len(list((root / "fd").iterdir())) == before and p.poll() is None, "file leaked")
            p.stdin.write(b'{"op":"quit"}\n')
            p.stdin.close()
            check(p.wait(timeout=5) == 0 and not p.stdout.read() and not p.stderr.read(), "shutdown")
        finally:
            if p.poll() is None:
                p.kill()


def requests(exe, model, content):
    items = [
        (b'{"op":"quit","id":-1}', "invalid_id"),
        (b'{"op":"inspect","model":"other"}', "invalid_json"),
        (b'{"op":"inspect","prompt":"abc"}', "invalid_json"),
        (b'{"op":"inspect","op":"quit"}', "invalid_json"),
        (b'{"op":"unknown"}', "unknown_operation"),
        (b'{"op":"generate","prompt":"PRIVATE_DO_NOT_ECHO"}', "not_implemented"),
        (b'{"op":"open_gguf","model":"other"}', "not_implemented"),
        (b'{"op":"load_model"}', "not_implemented"),
        (b'{"op":"audit_snapshots"}', "not_implemented"),
        (b"!" * (2**20 + 1), "line_too_large"),
    ]
    last = b'{"id":18446744073709551615,"op":"inspect"}'.ljust(1 << 20)
    p = subprocess.run(
        [exe, "--catalog-v1", model],
        input=b"\n".join([raw for raw, _ in items] + [last]),
        capture_output=True,
        check=False,
        timeout=10,
    )
    lines = p.stdout.splitlines(keepends=True)
    check(p.returncode == 0 and not p.stderr and len(lines) == len(items) + 2, "service count")
    for line, (_, why) in zip(lines[1:-1], items, strict=True):
        row = decode(line)
        check(row["event"] == "error" and row["reason"] == why, "service rejection " + why)
    row = decode(lines[-1])
    check(row["id"] == 2**64 - 1, "maximum id")
    valid(row, content)


def closed(exe, model, content):
    for args in (["--catalog-v1", model], ["--inspect-gguf", model]):
        reader, writer = os.pipe()
        os.close(reader)
        try:
            p = subprocess.run(
                [exe, *args], input=b"", stdout=writer, check=False, stderr=subprocess.PIPE, timeout=5
            )
        finally:
            os.close(writer)
        check(p.returncode == 4 and not p.stderr, "broken pipe")
    valid(query(exe, ["--inspect-gguf", model], 0), content)
    old = subprocess.run(
        [exe, "--control-v1"],
        input=b'{"op":"status"}\n{"op":"quit"}\n',
        capture_output=True,
        check=False,
        timeout=5,
    )
    check(old.returncode == 0 and not old.stderr, "control")
    service, response = map(json.loads, old.stdout.splitlines())
    check(not service["gguf"] and response["statuses"] == 1, "control version changed")


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    group = sys.argv[2]
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "маленькая модель.gguf"
        content = fixture()
        path.write_bytes(content)
        {"cli": inspect_cli, "live": integrity, "requests": requests, "closed": closed}[group](
            exe, path, content
        )
    print("S1", group, "PASS")
