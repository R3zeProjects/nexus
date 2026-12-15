"""Independent bitwise parity verifier for E-QWEN4-HC-ATTN-PRENORM against Hero v0.7.4 ggml CPU."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "titan_native" / "tests" / "qwen4_hc"))
import prenorm_process as pp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--hero-ref", type=Path, required=True)
    args = parser.parse_args()

    hidden_bytes, gamma_bytes, _ = pp.make_inputs()
    ref_proc = subprocess.run(
        [str(args.hero_ref)],
        input=hidden_bytes + gamma_bytes,
        capture_output=True,
        timeout=30,
        check=True,
    )
    hero_u32 = list(struct.unpack(f"<{pp.CHANNELS}I", ref_proc.stdout))

    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "prenorm.gguf"
        model.write_bytes(pp.document(gamma_bytes))
        windows = {}
        for win in (4096, 8192, 1 << 20):
            frame = pp.call(
                str(args.worker),
                str(model),
                ["--hidden-f32le", "--window-bytes", str(win), "--bits"],
                hidden_bytes,
            )
            got_u32 = frame["normalized_u32"]
            exact = sum(1 for a, b in zip(got_u32, hero_u32) if a == b)
            if exact != pp.CHANNELS:
                raise SystemExit(f"Bitwise mismatch at window={win}: {exact}/{pp.CHANNELS}")
            windows[str(win)] = {"exact_words": exact, "total_words": pp.CHANNELS}

    print(json.dumps({"status": "PASS", "windows": windows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
