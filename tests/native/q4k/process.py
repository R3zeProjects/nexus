"""S17. Reuse all installed S12 conditions with the independent Q4_K fixture."""

import runpy
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    gate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "quant/process.py"))
    worker = Path(sys.argv[1]).resolve(strict=True)
    checks = {name: gate[name] for name in ("behavior", "rejection", "active")}
    with tempfile.TemporaryDirectory() as folder:
        checks[sys.argv[2]](worker, Path(folder) / "HIDDEN модель.gguf", storage=12)
    print("S17", sys.argv[2], "PASS")
