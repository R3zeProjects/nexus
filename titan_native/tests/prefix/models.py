"""Materialize fixed, tiny synthetic GGUF inputs only; no downloads or external runtime."""

import runpy
import subprocess
import sys
import tempfile
from pathlib import Path


def fixtures(root):
    base = Path(__file__).parents[1]
    numeric = runpy.run_path(str(base / "decoder/process.py"))["fixture"]
    text = runpy.run_path(str(base / "completion/process.py"))["fixture"]
    split = runpy.run_path(str(base / "stream/process.py"))["multibyte"]
    for name, data in {
        "gqa": numeric(),
        "text": text(),
        "split": split(),
        "eos": text(2),
        "late": text(260, stop_after_one=True),
    }.items():
        (root / (name + ".gguf")).write_bytes(data)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        fixtures(Path(folder))
        subprocess.run([sys.argv[1], folder, *sys.argv[2:]], check=True, timeout=60)
