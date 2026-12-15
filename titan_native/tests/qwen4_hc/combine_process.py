"""Smoke the installed Qwen4Exp HC scatter-combine worker."""

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

WIDTH = 2048
STREAMS = 4
CHANNELS = WIDTH * STREAMS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def make_inputs():
    residual = [f32(float(((s * 31 + c * 13) % 97) - 48) * 0.0625) for s in range(STREAMS) for c in range(WIDTH)]
    block_out = [f32(float(((c * 23) % 89) - 44) * 0.125) for c in range(WIDTH)]
    inject = [f32(-1.5 + s * 0.875) for s in range(STREAMS)]
    payload = struct.pack(f"<{CHANNELS}f", *residual) + struct.pack(f"<{WIDTH}f", *block_out) + struct.pack(f"<{STREAMS}f", *inject)
    expected = []
    for s in range(STREAMS):
        w = f32(f32(1.0 / f32(1.0 + f32(math.exp(-inject[s])))) * 2.0)
        for c in range(WIDTH):
            prod = f32(block_out[c] * w)
            val = f32(residual[s * WIDTH + c] + prod)
            expected.append(struct.unpack("<I", struct.pack("<f", val))[0])
    return payload, expected


def call(worker, args, stdin_bytes, *, status=0):
    p = subprocess.run(
        [worker, "--qwen4-hc-combine", *args],
        input=stdin_bytes,
        capture_output=True,
        timeout=15,
        check=False,
    )
    require(
        p.returncode == status and not p.stderr and p.stdout.count(b"\n") == 1 and len(p.stdout) < 1 << 20,
        (p.returncode, p.stdout[:256], p.stderr),
    )
    return json.loads(p.stdout)


def main():
    require(len(sys.argv) == 3 and sys.argv[2] in {"behavior", "rejects"}, "WORKER behavior|rejects")
    worker = Path(sys.argv[1]).resolve(strict=True)
    payload, expected = make_inputs()
    if sys.argv[2] == "behavior":
        frame = call(worker, ["--input-f32le", "--bits"], payload)
        vals = frame.pop("hidden_u32")
        require(vals == expected, "combine bit mismatch")
        require(
            frame == {
                "event": "result",
                "protocol": "titan-qwen4-hc-combine/1",
                "generation": False,
                "backend": "cpu",
                "layout": "stream_major",
                "streams": STREAMS,
                "width": WIDTH,
            },
            frame,
        )
    else:
        for opts in ([], ["--bits"], ["--input-f32le", "--unknown"]):
            require(call(worker, opts, payload, status=2) == {"event": "fatal", "reason": "invalid_arguments"}, opts)
        for bad in (b"", payload[:-4], payload + b"\0"):
            require(call(worker, ["--input-f32le", "--bits"], bad, status=6) == {"event": "error", "reason": "invalid_hc_combine_input"}, len(bad))


if __name__ == "__main__":
    main()
