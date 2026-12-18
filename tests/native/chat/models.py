"""S11 fixtures: add only catalog fields, retain every tensor byte, no downloads."""

from __future__ import annotations

import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def replace_once(data, old, new):
    if len(old) != len(new) or data.count(old) != 1:
        raise ValueError("unexpected fixture layout")
    return data.replace(old, new)


def field(data, value):
    def string(blob):
        return struct.pack("<Q", len(blob)) + blob

    def pair(name, raw):
        return string(name) + struct.pack("<I", 8) + string(raw)

    if value is None:
        return data
    chat = (
        pair(b"tokenizer.chat_template", value)
        if isinstance(value, bytes)
        else string(b"tokenizer.chat_template") + struct.pack("<II", 4, value)
    )
    name = b"titan.tests.padding"
    add = chat + pair(name, b" " * (-(len(chat) + len(pair(name, b""))) % 32))
    count = struct.unpack_from("<Q", data, 16)[0]
    return data[:16] + struct.pack("<Q", count + 2) + add + data[24:]


def fixture(alias=b"chatml", *, context=128, kind="llama", architecture=b"llama", token_type=1):
    make = runpy.run_path(str(Path(__file__).parents[1] / "completion/process.py"))["fixture"]
    data = make(kind=kind)
    data = replace_once(
        data,
        b"llama.context_length" + struct.pack("<II", 4, 8),
        b"llama.context_length" + struct.pack("<II", 4, context),
    )
    data = replace_once(
        data,
        b"general.architecture" + struct.pack("<IQ", 8, 5) + b"llama",
        b"general.architecture" + struct.pack("<IQ", 8, 5) + architecture,
    )
    tail = struct.pack("<iiiii", 6, 6, 6, 1, 1)
    data = replace_once(data, tail, struct.pack("<iiiii", 6, 6, 6, 1, token_type))
    return field(data, alias)


def fixtures(root):
    models = {
        "yes": fixture(),
        "no": fixture(None),
        "unknown": fixture(b"{{ private_label }}"),
        "nul": fixture(b"chatml\0"),
        "blank": fixture(b""),
        "type": fixture(1),
        "yandex": fixture(b"yandex"),
        "control": fixture(token_type=3),
        "user": fixture(token_type=4),
        "arch": fixture(architecture=b"qwen2"),
        "dict": fixture(kind="other"),
    }
    for name, data in models.items():
        (root / (name + ".gguf")).write_bytes(data)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        fixtures(Path(folder))
        subprocess.run([sys.argv[1], folder, *sys.argv[2:]], check=True, timeout=90)
