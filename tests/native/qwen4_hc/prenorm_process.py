"""Smoke the installed Qwen4Exp layer 0 HC attention prenorm worker."""

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH = 2048
STREAMS = 4
CHANNELS = WIDTH * STREAMS
PAYLOAD = CHANNELS * 4
EPS = 1.0e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(text):
    raw = text.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def make_inputs():
    hidden = []
    gamma = []
    for s in range(STREAMS):
        for c in range(WIDTH):
            h = float(((s * 53 + c * 19) % 101) - 50) * 0.0625 * float(s + 1)
            g = 0.75 + 0.125 * float(s) + float((c * 17 + s * 5) % 31) * 0.03125
            if (c + s) % 7 == 0:
                g = -g
            hidden.append(struct.unpack("<f", struct.pack("<f", h))[0])
            gamma.append(struct.unpack("<f", struct.pack("<f", g))[0])
    hidden[0] = -0.0
    hidden_bytes = struct.pack(f"<{CHANNELS}f", *hidden)
    gamma_bytes = struct.pack(f"<{CHANNELS}f", *gamma)

    expected = []
    for s in range(STREAMS):
        acc = 0.0
        for c in range(WIDTH):
            x = hidden[s * WIDTH + c]
            sq = struct.unpack("<f", struct.pack("<f", x * x))[0]
            acc += float(sq)
        mean = struct.unpack("<f", struct.pack("<f", acc / float(WIDTH)))[0]
        denom = struct.unpack("<f", struct.pack("<f", math.sqrt(struct.unpack("<f", struct.pack("<f", mean + EPS))[0])))[0]
        scale = struct.unpack("<f", struct.pack("<f", 1.0 / denom))[0]
        for c in range(WIDTH):
            x = hidden[s * WIDTH + c]
            g = gamma[s * WIDTH + c]
            t = struct.unpack("<f", struct.pack("<f", x * scale))[0]
            y = struct.unpack("<f", struct.pack("<f", t * g))[0]
            expected.append(struct.unpack("<I", struct.pack("<f", y))[0])
    return hidden_bytes, gamma_bytes, expected


def document(gamma_bytes, *, name="blk.0.hc_attn_norm.weight", hc=4, eps=EPS):
    fields = [
        string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp"),
        string("qwen4exp.embedding_length") + struct.pack("<II", 4, WIDTH),
        string("qwen4exp.hyper_connection.count") + struct.pack("<II", 4, hc),
        string("qwen4exp.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, eps),
    ]
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields))
        + b"".join(fields)
        + string(name)
        + struct.pack("<IQIQ", 1, CHANNELS, 0, 0)
    )
    return header + bytes(-len(header) % 32) + gamma_bytes


def call(worker, model, args, stdin_bytes, *, status=0):
    p = subprocess.run(
        [worker, "--qwen4-hc-attn-prenorm", model, *args],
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


def good(worker, model, hidden_bytes, gamma_bytes, expected):
    model.write_bytes(document(gamma_bytes))
    for window in (4096, 8192, 1 << 20):
        frame = call(worker, model, ["--hidden-f32le", "--window-bytes", str(window), "--bits"], hidden_bytes)
        vals = frame.pop("normalized_u32")
        require(vals == expected, f"bit mismatch at window={window}")
        peak = min(PAYLOAD, window // 4 * 4)
        require(
            frame == {
                "event": "result",
                "protocol": "titan-qwen4-hc-attn-prenorm/1",
                "generation": False,
                "backend": "cpu",
                "layer": 0,
                "hidden_scope": "layer_0_attn_prenorm",
                "layout": "stream_major",
                "streams": STREAMS,
                "width": WIDTH,
                "weight_bytes": PAYLOAD,
                "window_bytes": window,
                "payload_bytes": PAYLOAD,
                "windows": (PAYLOAD + peak - 1) // peak,
                "peak_payload_bytes": peak,
                "live_payload_bytes": 0,
            },
            frame,
        )


def invalid(worker, model, hidden_bytes, gamma_bytes):
    model.write_bytes(document(gamma_bytes))
    for opts in (
        [],
        ["--bits"],
        ["--hidden-f32le", "--hidden-f32le"],
        ["--hidden-f32le", "--window-bytes", "0"],
        ["--hidden-f32le", "--weight-bytes", "0"],
        ["--hidden-f32le", "--unknown", "1"],
    ):
        require(call(worker, model, opts, hidden_bytes, status=2) == {
            "event": "fatal",
            "reason": "invalid_arguments",
        }, opts)

    for bad_in in (b"", hidden_bytes[:-4], hidden_bytes + b"\0"):
        require(call(worker, model, ["--hidden-f32le", "--bits"], bad_in, status=6) == {
            "event": "error",
            "reason": "invalid_hc_hidden",
        }, len(bad_in))

    for opts, reason in (
        (["--hidden-f32le", "--window-bytes", "3"], "window_too_small"),
        (["--hidden-f32le", "--weight-bytes", str(PAYLOAD - 1)], "weight_limit"),
    ):
        require(call(worker, model, opts, hidden_bytes, status=6) == {
            "event": "error",
            "reason": reason,
        }, reason)

    nan_gamma = bytearray(gamma_bytes)
    struct.pack_into("<I", nan_gamma, 0, 0x7FC00000)
    for raw, reason in (
        (document(gamma_bytes, hc=2), "unsupported_qwen4_hc_profile"),
        (document(gamma_bytes, eps=1.0e-5), "unsupported_qwen4_hc_profile"),
        (document(gamma_bytes, name="blk.1.hc_attn_norm.weight"), "invalid_qwen4_hc_norm"),
        (document(bytes(nan_gamma)), "nonfinite_weight"),
    ):
        model.write_bytes(raw)
        require(call(worker, model, ["--hidden-f32le", "--bits"], hidden_bytes, status=6) == {
            "event": "error",
            "reason": reason,
        }, reason)


def main():
    require(len(sys.argv) == 3 and sys.argv[2] in {"behavior", "rejects"}, "WORKER behavior|rejects")
    worker = Path(sys.argv[1]).resolve(strict=True)
    hidden_bytes, gamma_bytes, expected = make_inputs()
    with tempfile.TemporaryDirectory() as temp:
        model = Path(temp) / "hc prenorm.gguf"
        if sys.argv[2] == "behavior":
            good(worker, model, hidden_bytes, gamma_bytes, expected)
        else:
            invalid(worker, model, hidden_bytes, gamma_bytes)


if __name__ == "__main__":
    main()
