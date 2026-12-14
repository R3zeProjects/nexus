"""Exercise one C++ caller linked to stock, mixed, and Titan C/control paths."""

from __future__ import annotations

import runpy
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def main():
    directory, stock, mixed, titan = map(Path, sys.argv[1:])
    root = Path(__file__).resolve().parents[4]
    # scripts/release_smoke.py imports the package; the fixture must belong to this checkout.
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory(prefix="Titan C ABI ") as tmp:
        path = Path(tmp) / "probe.gguf"
        runpy.run_path(str(root / "scripts/release_smoke.py"))["fixture"](path)
        check(
            sha256(path.read_bytes()).hexdigest()
            == "fa38dab7d8c6757fd809cd23c68f8363a21e3ff66a7d99e0569eb523eb9008cb",
            "The expected one-block synthetic GGUF changed",
        )
        expected = [
            f"cap={cap} tier={tier} rows=0:115200,1:33536 actual=CPU" for cap in (0, 1) for tier in (0, 1, 2)
        ]
        for exe in (stock, mixed, titan, stock):
            map_name = exe.stem + ".map" if exe.suffix.lower() == ".exe" else exe.name + ".map"
            mapping = (directory / map_name).read_text(encoding="utf-8", errors="replace")
            if exe.suffix.lower() == ".exe":
                check(("nexus-titan:" in mapping) == (exe != stock), exe.name)
                check(("llama:llama-model.cpp.obj" in mapping) == (exe != titan), exe.name)
                check(("next_layers:" in mapping) == (exe == titan), exe.name)
                if exe != stock:
                    for unit in ("nexus-offload.c.obj", "nexus.c.obj", "nexus-integration.c.obj"):
                        check(f":{unit}" not in mapping, f"{exe.name}: extracted stock member {unit}")
            else:
                check(("libnexus-titan.a(" in mapping) == (exe != stock), exe.name)
                check(("titan-model.dir/" in mapping) == (exe == titan), exe.name)
                if exe != stock:
                    for unit in ("nexus-offload.c.o", "nexus.c.o", "nexus-integration.c.o"):
                        check(f"({unit})" not in mapping, f"{exe.name}: extracted stock member {unit}")
            proc = subprocess.run(
                [exe, path], cwd=tmp, capture_output=True, timeout=30, check=False, encoding="utf-8"
            )
            check(proc.returncode == 0, (exe.name, proc.stderr[-800:]))
            check(proc.stdout.splitlines() == expected, (exe.name, proc.stdout))
            print(exe.name, "6 CPU loads: C callbacks observed the block and the output head")


if __name__ == "__main__":
    main()
