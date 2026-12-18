"""Smoke the installed one-position HC-init worker with a tiny real-layout GGUF."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROWS = 7
WIDTH = 2048
STREAMS = 4
BLOCK = 176
PAYLOAD = 8 * BLOCK
IDS = (0, 3, 5, 6)
WINDOWS = (176, 1 << 20)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(text):
    raw = text.encode("ascii")
    return struct.pack("<Q", len(raw)) + raw


def table(rows=ROWS):
    packed, expected = bytearray(), []
    for row in range(rows):
        values = bytearray()
        for block in range(8):
            # Include signed zero, finite half subnormal, and both scale signs.
            d = -0.0 if (row, block) == (0, 0) else (2.0**-24 if (row, block) == (6, 7) else 0.125)
            if (row + block) % 3 == 2:
                d = -d
            m = 0.0 if (row, block) == (0, 0) else 0.25
            scales, hi, low = bytearray(12), bytearray(32), bytearray(128)
            for group in range(8):
                scale = 1 + (row * 47 + block * 3 + group * 11) % 63
                minimum = (row * 19 + block * 7 + group * 23) % 64
                if group < 4:
                    scales[group] |= scale
                    scales[group + 4] |= minimum
                else:
                    scales[group + 4] = scale % 16 + 16 * (minimum % 16)
                    scales[group - 4] |= (scale // 16) * 64
                    scales[group] |= (minimum // 16) * 64
                for pos in range(32):
                    code = (row * 5 + block * 7 + group * 23 + pos * 13) % 32
                    hi[pos] |= (code // 16) << group
                    low[group // 2 * 32 + pos] |= (code % 16) << (4 * (group % 2))
                    values.extend(struct.pack("<f", d * scale * code - m * minimum))
            packed.extend(struct.pack("<ee", d, m) + scales + hi + low)
        expected.append(bytes(values) * STREAMS)
    require(len(packed) == rows * PAYLOAD, "synthetic weight size")
    return bytes(packed), expected


def document(weights, rows=ROWS, *, name="token_embd.weight", hc=4, vocab=ROWS, transform=None):
    fields = [
        string(k) + struct.pack("<I", 8) + string(v)
        for k, v in (
            ("general.architecture", "qwen4exp"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "qwen4"),
        )
    ]
    fields += [
        string(k) + struct.pack("<II", 4, v)
        for k, v in (("qwen4exp.embedding_length", WIDTH), ("qwen4exp.hyper_connection.count", hc))
    ]
    fields.append(
        string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab)
        + b"".join(string(str(t)) for t in range(vocab))
    )
    if transform == "folded":
        fields.append(string("prism.hadamard.version") + struct.pack("<II", 4, 1))
    if transform == "scale":
        fields.append(string("qwen4exp.embedding_scale") + struct.pack("<If", 6, 2.0))
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields)) + b"".join(fields)
        + string(name) + struct.pack("<IQQIQ", 2, WIDTH, rows, 13, 0)
    )
    return header + bytes(-len(header) % 32) + weights


def call(worker, model, args, *, status=0):
    p = subprocess.run(
        [worker, "--qwen4-hc-init", model, *args], input=b"", capture_output=True, timeout=15, check=False
    )
    require(
        p.returncode == status and not p.stderr and p.stdout.count(b"\n") == 1 and len(p.stdout) < 1 << 20,
        (p.returncode, p.stdout[:256], p.stderr),
    )
    return json.loads(p.stdout)


def frame_bits(worker, model, token, window):
    frame = call(worker, model, ["--id", str(token), "--window-bytes", str(window), "--bits"])
    require("hidden_u32" in frame, "missing bits")
    values = frame.pop("hidden_u32")
    require(len(values) == WIDTH * STREAMS, "width and streams")
    description(frame, token, window)
    return struct.pack(f"<{WIDTH*STREAMS}I", *values)


def description(frame, token, window):
    peak = min(PAYLOAD, window // BLOCK * BLOCK)
    require(frame == {
        "event": "result", "protocol": "titan-qwen4-hc-init/1", "generation": False,
        "backend": "cpu", "hidden_scope": "before_layer_0", "layout": "stream_major",
        "id": token, "streams": STREAMS, "width": WIDTH, "weight_bytes": PAYLOAD,
        "window_bytes": window, "payload_bytes": PAYLOAD, "windows": (PAYLOAD + peak - 1) // peak,
        "peak_payload_bytes": peak, "live_payload_bytes": 0,
    }, frame)


def good(worker, model, weights, expected):
    model.write_bytes(document(weights))
    description(call(worker, model, ["--id", "3"]), 3, 1 << 20)
    for window in (*WINDOWS, 351, 528, 1407, PAYLOAD):
        for token in IDS:
            require(frame_bits(worker, model, token, window) == expected[token], (token, window))
    require(len({expected[i] for i in IDS}) == len(IDS), "synthetic rows distinguish the token index")
    require(expected[0][:4] == b"\0\0\0\x80", "negative zero is not normalized")


def invalid(worker, model, weights):
    model.write_bytes(document(weights))
    for options in (
        [], ["--id"], ["--bits"], ["--id", "-1"], ["--id", "01"], ["--id", "4294967296"],
        ["--id", "0", "--bits", "--bits"], ["--id", "0", "--id", "1"],
        ["--id", "0", "--window-bytes", str((64 << 20) + 1)],
        ["--id", "0", "--window-bytes", "0"], ["--id", "0", "--weight-bytes", "0"],
        ["--id", "0", "--unknown", "1"],
    ):
        require(call(worker, model, options, status=2) == {
            "event": "fatal", "reason": "invalid_arguments",
        }, options)

    for options, reason in (
        (["--id", str(ROWS)], "invalid_id"),
        (["--id", "1", "--window-bytes", str(BLOCK - 1)], "window_too_small"),
        (["--id", "1", "--weight-bytes", str(PAYLOAD - 1)], "weight_limit"),
    ):
        require(call(worker, model, [*options, "--bits"], status=6) == {"event": "error", "reason": reason}, reason)

    corrupted = bytearray(weights)
    struct.pack_into("<H", corrupted, 4 * PAYLOAD + 7 * BLOCK, 0x7C00)
    for raw, token, reason in (
        (document(weights, name="output.weight"), 1, "invalid_qwen4_embedding"),
        (document(weights, hc=3), 1, "unsupported_qwen4_hc_profile"),
        (document(weights, vocab=ROWS - 1), 1, "invalid_qwen4_embedding"),
        (document(weights, transform="folded"), 1, "unsupported_qwen4_embedding_transform"),
        (document(weights, transform="scale"), 1, "unsupported_qwen4_embedding_transform"),
        (document(weights)[:-1], 0, "truncated_gguf_weights"),
        (document(corrupted), 4, "nonfinite_weight"),
    ):
        model.write_bytes(raw)
        got = call(worker, model, ["--id", str(token), "--window-bytes", str(BLOCK), "--bits"], status=6)
        require(got == {"event": "error", "reason": reason}, got)
    # Corruption in another row must not cause a scan of all embedding weights.
    model.write_bytes(document(corrupted))
    description(call(worker, model, ["--id", "1"]), 1, 1 << 20)


def main():
    require(len(sys.argv) == 3 and sys.argv[2] in {"behavior", "rejects"}, "WORKER behavior|rejects")
    worker = Path(sys.argv[1]).resolve(strict=True)
    weights, expected = table()
    with tempfile.TemporaryDirectory() as temp:
        model = Path(temp) / "hc init.gguf"
        if sys.argv[2] == "behavior":
            good(worker, model, weights, expected)
        else:
            invalid(worker, model, weights)


if __name__ == "__main__":
    main()
