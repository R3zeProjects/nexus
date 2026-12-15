"""Independent bitwise parity verifier for E-QWEN4-HC-COMBINE against Hero v0.7.4 ggml CPU."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "titan_native" / "tests" / "qwen4_hc"))
import combine_process as cp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--hero-ref", type=Path, required=True)
    args = parser.parse_args()

    payload, _ = cp.make_inputs()
    ref_proc = subprocess.run(
        [str(args.hero_ref)],
        input=payload,
        capture_output=True,
        timeout=30,
        check=True,
    )
    hero_u32 = list(struct.unpack(f"<{cp.CHANNELS}I", ref_proc.stdout))
    frame = cp.call(str(args.worker), ["--input-f32le", "--bits"], payload)
    got_u32 = frame["hidden_u32"]
    exact = sum(1 for a, b in zip(got_u32, hero_u32) if a == b)
    if exact != cp.CHANNELS:
        raise SystemExit(f"Bitwise mismatch: {exact}/{cp.CHANNELS}")
    print(json.dumps({"status": "PASS", "exact_words": exact, "total_words": cp.CHANNELS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
