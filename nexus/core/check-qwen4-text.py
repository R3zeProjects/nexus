"""Verify the target's text framing from a pinned, read-only GGUF prefix.

The only output file created is a temporary vocabulary fixture, without
tensors. No model is downloaded, converted or run. Requires Jinja2 for an
independent render of the pinned, text-only cases. JSON on stdout.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

SIZE = 11_007_328
SHA256 = "4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672"
TENSOR_DIRECTORY = 10_948_801


class Message(ctypes.Structure):
    _fields_ = [("role", ctypes.c_char_p), ("content", ctypes.c_char_p)]


def check(prefix: Path, binary: Path, library: Path):
    with prefix.open("rb") as f:
        header = f.read(SIZE)
    if len(header) != SIZE or hashlib.sha256(header).hexdigest() != SHA256:
        raise ValueError("unexpected GGUF header")
    key = b"tokenizer.chat_template"
    pos = header.index(key) + len(key)
    kind, length = struct.unpack_from("<IQ", header, pos)
    if (kind, length) != (8, 11670):
        raise ValueError("unexpected template")
    template = header[pos + 12 : pos + 12 + length]
    # The assistant-training block is not entered by these text-only cases.
    literal = template.decode().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(literal)
    if os.name == "nt":
        _search_dir = os.add_dll_directory(str(library.resolve().parent))
    lib = ctypes.CDLL(str(library.resolve()))
    fmt = lib.llama_chat_apply_template
    fmt.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(Message),
        ctypes.c_size_t,
        ctypes.c_bool,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    fmt.restype = ctypes.c_int32
    cases = []
    for system in ("", "Be brief."):
        text = [{"role": "system", "content": system}] if system else []
        text += [{"role": "user", "content": "Test"}]
        raw = (Message * len(text))(*(Message(t["role"].encode(), t["content"].encode()) for t in text))
        buf = ctypes.create_string_buffer(1024)
        n = fmt(template, raw, len(raw), True, buf, len(buf))
        if not 0 < n < len(buf):
            raise ValueError("unexpected library response")
        before = buf.raw[:n].decode()
        for effort in (None, "off", "low", "xhigh"):
            kw = {} if effort is None else {"reasoning_effort": effort}
            expected = render.render(messages=text, add_generation_prompt=True, **kw)
            framing = (
                "<|im_start|>system\nReasoning effort is set to "
                + (effort or "high")
                + ".<|im_end|>\n"
                + ("<|im_start|>system\nBe brief.<|im_end|>\n" if system else "")
                + "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>"
                + ("</think>" if effort == "off" else "")
            )
            if expected != framing:
                raise ValueError("unexpected Jinja render")
            cases.append(
                {
                    "effort": effort or "default",
                    "gguf_jinja": expected,
                    "legacy_llama_chat_apply_template": before,
                    "legacy_matches": before == expected,
                }
            )
    # Copy only the metadata; empty the tensor directory count in the new
    # fixture. No tensor bytes are written, and vocab_only skips inference.
    meta = header[:8] + bytes(8) + header[16:TENSOR_DIRECTORY] + bytes((-TENSOR_DIRECTORY) % 32)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "vocab-fixture.bin"
        path.write_bytes(meta)
        p = subprocess.run([binary.resolve(), path], check=True, stdout=subprocess.PIPE, timeout=90)
    return {
        "scope": "text-only Jinja vs legacy library and native regression test with actual vocabulary, no inference",
        "prefix_sha256": SHA256,
        "template_sha256": hashlib.sha256(template).hexdigest(),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "vocab_fixture_bytes": len(meta),
        "native_test": p.stdout.decode().splitlines(),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="exact Q5_K_M GGUF or its first 11007328+ bytes")
    parser.add_argument("--binary", type=Path, required=True, help="test-nexus-qwen4-chat executable")
    parser.add_argument("--lib", type=Path, required=True, help="same build's libllama.so or llama.dll")
    options = parser.parse_args()
    print(json.dumps(check(options.model, options.binary, options.lib), indent=2))
