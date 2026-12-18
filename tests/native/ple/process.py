"""Public PLE contracts on deterministic, synthetic GGUF inputs."""

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MODE = "--qwen4-ple-index"
READ = "--qwen4-ple-read"
PROJECT = "--qwen4-ple-project"
GATE = "--qwen4-ple-gate"
PROJECTION_BYTES = 14_419_456
GATE_BYTES = PROJECTION_BYTES + 3 * 8192 * 4
CONV = "--qwen4-ple-conv"
CONV_CHANNELS = 8192
CONV_POSITION_BYTES = CONV_CHANNELS * 4
CONV_STATE_BYTES = 9 * CONV_POSITION_BYTES
CONV_WEIGHT_BYTES = CONV_CHANNELS * 4 * 4
STEP = "--qwen4-ple-step"
STEP_BYTES = GATE_BYTES + CONV_WEIGHT_BYTES
MULTIPLIERS = (2**64 - 17, 211, 37)


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def fixture(*, pre=b"qwen4", sizes=(13,) * 16, projection=False, gate=False, convolution=False):
    def raw(fmt, *data):
        return struct.pack("<" + fmt, *data)

    def label(s):
        return raw("Q", len(s)) + s

    def entry(key, code, payload):
        return label(key) + raw("I", code) + payload

    def array(key, seq):
        return entry(key, 9, raw("IQ", 10, len(seq)) + raw("Q" * len(seq), *seq))

    names = (b"a", b"b", b"<|endoftext|>", b"<|im_end|>", b"d")
    keys = [
        entry(b"general.architecture", 8, label(b"qwen4exp")),
        entry(b"tokenizer.ggml.model", 8, label(b"gpt2")),
        entry(b"tokenizer.ggml.pre", 8, label(pre)),
        entry(b"tokenizer.ggml.tokens", 9, raw("IQ", 8, len(names)) + b"".join(map(label, names))),
        entry(b"tokenizer.ggml.eos_token_id", 4, raw("I", 3)),
        entry(b"qwen4exp.block_count", 4, raw("I", 2)),
        entry(b"qwen4exp.attention.recurrent_layers", 9, raw("IQBB", 7, 2, 0, 1)),
        entry(b"qwen4exp.ple.layers", 9, raw("IQi", 5, 1, 1)),
        entry(b"qwen4exp.ple.ngram_size", 4, raw("I", 3)),
        entry(b"qwen4exp.ple.heads_per_ngram", 4, raw("I", 8)),
        entry(b"qwen4exp.embedding_length_per_layer_input", 4, raw("I", 128)),
        entry(b"qwen4exp.ple.eos_token_id", 4, raw("I", 2)),
        array(b"qwen4exp.ple.layer_multipliers", MULTIPLIERS),
        array(b"qwen4exp.ple.head_offsets", range(0, 208, 13)),
        array(b"qwen4exp.ple.head_vocab_sizes", sizes),
    ]
    table = label(b"per_layer_token_embd.weight") + raw("IQQIQ", 2, 128, 208, 7, 0)
    if projection or convolution:
        keys.append(entry(b"qwen4exp.embedding_length", 4, raw("I", 2048)))
        keys.append(entry(b"qwen4exp.hyper_connection.count", 4, raw("I", 4)))
    if projection:
        table += label(b"blk.1.ple_key.weight") + raw("IQQIQ", 2, 2048, 8192, 13, 208 * 96)
        table += label(b"blk.1.ple_value.weight") + raw("IQQIQ", 2, 2048, 2048, 13, 208 * 96 + 8192 * 1408)
    if gate:
        keys.append(entry(b"qwen4exp.attention.layer_norm_rms_epsilon", 6, raw("f", 1.0e-6)))
        for i, role in enumerate((b"key", b"query", b"conv")):
            table += label(b"blk.1.ple_norm_" + role + b".weight")
            table += raw("IQIQ", 1, 8192, 0, 208 * 96 + 10240 * 1408 + i * 32768)
    count = 6 if gate else 3 if projection else 1
    if convolution:
        keys.append(entry(b"qwen4exp.ple.conv_kernel", 4, raw("I", 4)))
        offset = 208 * 96 + (10240 * 1408 if projection else 0) + (3 * 32768 if gate else 0)
        table += label(b"blk.1.ple_conv1d.weight") + raw("IQQIQ", 2, 4, 8192, 0, offset)
        count += 1
    prefix = b"GGUF" + raw("IQQ", 3, count, len(keys)) + b"".join(keys) + table
    return prefix + bytes(-len(prefix) % 32), 208 * 96


def invoke(exe, model, args, code=0, reason=None, *, mode=MODE, stdin=b""):
    p = subprocess.run([exe, mode, model, *args], input=stdin, capture_output=True, timeout=20, check=False)
    require(p.returncode == code and not p.stderr, f"exit status {p.returncode}, expected {code}")
    require(p.stdout.endswith(b"\n") and p.stdout.count(b"\n") == 1 and b"PRIVATE" not in p.stdout, "frame")
    if mode == STEP:
        require(len(p.stdout) <= 1 << 20, "bounded step reply")
    frame = json.loads(p.stdout)
    if code:
        require(frame == {"event": "fatal" if code == 2 else "error", "reason": reason}, "rejection")
    return frame


def oracle(tokens):
    rows = []
    for i, current in enumerate(tokens):
        seq = [current]
        for j in (i - 1, i - 2):
            seq.append(2 if j < 0 or (len(seq) == 2 and seq[1] == 2) else tokens[j])
        heads = []
        for h in range(16):
            value = 0
            for token, mult in zip(seq[: 2 + h // 8], MULTIPLIERS):
                value ^= token * mult
            heads.append(13 * h + (value % (1 << 64)) % 13)
        rows.append(heads)
    return rows


def csv(ids):
    return ",".join(map(str, ids))


def behavior(exe, model):
    prefix, size = fixture()
    model.write_bytes(prefix + bytes(size))
    tokens = [1, 4, 3, 2, 0, 2, 2, 1] * 32
    expected = {
        "event": "result",
        "protocol": "titan-qwen4-ple/1",
        "backend": "none",
        "generation": False,
        "source": "file",
        "heads": 16,
        "positions": 256,
        "rows": oracle(tokens),
    }
    args = ["--ids", csv(tokens)]
    require(invoke(exe, model, args) == expected, "independent address oracle")
    model.write_bytes(prefix + b"\xff" * size)
    require(invoke(exe, model, args) == expected, "no tensor dependency")
    for start in (1, 2, 3, 4, 7, 129, 255):
        tail = invoke(
            exe, model, ["--ids", csv(tokens[start:]), "--history", csv(tokens[max(0, start - 2) : start])]
        )
        require(tail["rows"] == expected["rows"][start:], "partition continuity")


def header(exe, model):
    prefix, size = fixture()
    total = len(prefix) + size
    args = ["--prefix-file-bytes", str(total), "--ids", "1,4,0"]
    model.write_bytes(prefix)
    answer = invoke(exe, model, args)
    require(answer["source"] == "prefix" and answer["rows"] == oracle([1, 4, 0]), "prefix only")
    invoke(exe, model, args[2:], 6, "truncated_gguf_weights")
    invoke(exe, model, [args[0], str(total + 32), *args[2:]], 6, "invalid_prefix_extent")
    invoke(exe, model, [args[0], str(total - 1), *args[2:]], 6, "truncated_gguf_weights")
    for data in (prefix[:-1], prefix + b"x", prefix + bytes(size)):
        model.write_bytes(data)
        invoke(exe, model, args, 6, "invalid_prefix_extent")


def reject(exe, model):
    for changes, reason in (
        ({"pre": b"qwen2"}, "unsupported_ple_profile"),
        ({"sizes": (13,) * 15}, "invalid_ple_metadata"),
        ({"sizes": (13,) * 15 + (14,)}, "invalid_ple_range"),
    ):
        prefix, size = fixture(**changes)
        model.write_bytes(prefix + bytes(size))
        invoke(exe, model, ["--ids", "1"], 6, reason)
    prefix, size = fixture()
    model.write_bytes(prefix + bytes(size))
    base = ["--ids", "1"]
    for args in (
        [],
        ["--ids"],
        [*base, *base],
        [*base, "--other", "1"],
        [*base, "--history", "0,1,2"],
        [*base, "--prefix-file-bytes", "0"],
        [*base, "--prefix-file-bytes", "-1"],
        [*base, "--history", "1", "--history", "2"],
        ["--ids", csv([0] * 257)],
    ):
        invoke(exe, model, args, 2, "invalid_arguments")
    for ids in ("", "1,", ",0", "00", "1,-1", " 2", "4294967296", "0,+1"):
        invoke(exe, model, ["--ids", ids], 2, "invalid_arguments")
    for args in (["--ids", "1,5"], [*base, "--history", "5,2"]):
        invoke(exe, model, args, 6, "invalid_id")
    require(invoke(exe, model, base)["rows"] == oracle([1]), "recovery")


def payload(*, bounded=False):
    """Generate Q5_1 blocks and a separate little-endian float32 oracle before packing."""
    raw, decoded = bytearray(), bytearray()
    scales = (
        (0.5, -1.0),
        (-1.75, 0.25),
        (2**-24, -0.5),
        (1.0, 1.0),
        (0.25, 16.0),
        (0.0, -2.5),
        (-0.0, -0.0),
        (0.03125, -0.0625) if bounded else (65504.0, -2048.0),
    )
    for block in range(208 * 4):
        step, offset = scales[(block + block // 4) % len(scales)]
        codes = [(j * 19 + block * 13 + block // 17 + 3) % 32 for j in range(32)]
        decoded.extend(struct.pack("<32f", *(step * code + offset for code in codes)))
        high = sum((code >> 4) << j for j, code in enumerate(codes))
        raw.extend(struct.pack("<eeI", step, offset, high))
        raw.extend((codes[j] & 15) | ((codes[j + 16] & 15) << 4) for j in range(16))
    return bytes(raw), bytes(decoded)


def select(data, rows, width):
    return b"".join(data[row * width : (row + 1) * width] for row in rows)


def read_frame(exe, model, tokens, window=None, *, bits=False):
    args = ["--id", str(tokens[-1])]
    if tokens[:-1]:
        args.extend(["--history", csv(tokens[:-1])])
    if window is not None:
        args.extend(["--window-bytes", str(window)])
    if bits:
        args.insert(0, "--bits")
    frame = invoke(exe, model, args, mode=READ)
    values = frame.pop("values_u32") if bits else []
    size = 96 if window is None else window
    blocks = min(4, size // 24)
    require(
        frame
        == {
            "event": "result",
            "protocol": "titan-qwen4-ple-read/1",
            "backend": "cpu",
            "type": "q5_1",
            "generation": False,
            "heads": 16,
            "width": 128,
            "window_bytes": size,
            "windows": 16 * ((4 + blocks - 1) // blocks),
            "payload_bytes": 1536,
            "peak_payload_bytes": 24 * blocks,
            "live_payload_bytes": 0,
            "rows": oracle(tokens)[-1],
        },
        "selected row contract",
    )
    return struct.pack("<2048I", *values) if bits else None


def read(exe, model):
    prefix, size = fixture()
    raw, decoded = payload()
    require(len(raw) == size and len(decoded) == 208 * 512, "payload dimensions")
    model.write_bytes(prefix + raw)
    for tokens in ((0,), (1, 4), (0, 1, 3), (4, 2, 1), (2, 2, 2)):
        read_frame(exe, model, tokens)
        expected = select(decoded, oracle(tokens)[-1], 512)
        for window in (24, 47, 48, 72, 95, 96, 1 << 20, 1 << 26):
            actual = read_frame(exe, model, tokens, window, bits=True)
            require(actual == expected, "independent dequantization oracle")


def errors(exe, model):
    prefix, size = fixture()
    raw, decoded = payload()
    model.write_bytes(prefix + raw)
    base = ["--id", "3"]
    for args in (
        [],
        ["--id"],
        ["--bits"],
        ["--ids", "1"],
        ["--id", "00"],
        ["--id", "-1"],
        ["--id", "0,1"],
        ["--id", "4294967296"],
        ["--id", ""],
        [*base, *base],
        [*base, "--bits", "--bits"],
        [*base, "--history", "1,2,3"],
        [*base, "--history", "1", "--history", "2"],
        [*base, "--history", "0,"],
        [*base, "--prefix-file-bytes", str(len(prefix) + size)],
        [*base, "--window-bytes", "24", "--window-bytes", "48"],
        *([*base, "--window-bytes", n] for n in ("0", "024", "-1", "67108865", "abcdef")),
    ):
        invoke(exe, model, args, 2, "invalid_arguments", mode=READ)
    invoke(exe, model, [*base, "--window-bytes", "23"], 6, "window_too_small", mode=READ)
    for args in (["--id", "5"], [*base, "--history", "5,2"]):
        invoke(exe, model, args, 6, "invalid_id", mode=READ)
    for data in (prefix, prefix + raw[:-1]):
        model.write_bytes(data)
        invoke(exe, model, base, 6, "truncated_gguf_weights", mode=READ)
    rows = oracle([3])[-1]
    expected = select(decoded, rows, 512)
    # NaN in an unselected block cannot affect a read. Inf/NaN in the final
    # selected block must produce a single rejection, not a partial vector.
    changed = bytearray(raw)
    unselected = next(i for i in range(208) if i not in rows)
    struct.pack_into("<H", changed, unselected * 96, 0x7E01)
    model.write_bytes(prefix + changed)
    require(read_frame(exe, model, (3,), bits=True) == expected, "unselected rows ignored")
    for d, m in ((0x7C00, 0), (0, 0xFE01)):
        struct.pack_into("<HH", changed, rows[-1] * 96 + 72, d, m)
        model.write_bytes(prefix + changed)
        invoke(exe, model, [*base, "--bits"], 6, "nonfinite_weight", mode=READ)
    model.write_bytes(prefix + raw)
    require(read_frame(exe, model, (3,), bits=True) == expected, "read recovery")


def q5k_pattern(seed, *, bounded=False):
    """Eight superblocks; keep the exact pre-pack coefficients and codes as the oracle."""
    packed = bytearray()
    original = []
    for block in range(8):
        n = seed * 8 + block
        attenuate = 2**-13 if bounded else 1.0
        params = struct.pack("<ee", attenuate * (n % 11 + 0.125) / 37, attenuate * (n % 17 + 0.25) / 53)
        step, bias = struct.unpack("<ee", params)
        scales = [(n * 17 + g * 37 + 13) % 64 for g in range(8)]
        mins = [(n * 31 + g * 23 + 1) % 64 for g in range(8)]
        codes = [[(n * 3 + j * 7 + g * 19 + (n + j * g) // 5) % 32 for j in range(32)] for g in range(8)]
        for g in range(8):
            values = [step * scales[g] * code - bias * mins[g] for code in codes[g]]
            original.extend(struct.unpack("<32f", struct.pack("<32f", *values)))
        fields = bytearray(12)
        for g in range(4):
            fields[g] = scales[g] | ((scales[g + 4] >> 4) << 6)
            fields[g + 4] = mins[g] | ((mins[g + 4] >> 4) << 6)
            fields[g + 8] = (scales[g + 4] & 15) | ((mins[g + 4] & 15) << 4)
        packed.extend(params + fields)
        packed.extend(sum((codes[g][j] >> 4) << g for g in range(8)) for j in range(32))
        for g in range(0, 8, 2):
            packed.extend((codes[g][j] & 15) | ((codes[g + 1][j] & 15) << 4) for j in range(32))
    return bytes(packed), original


def projection_data(*, gate=False, convolution=False, bounded=False):
    prefix, size = fixture(projection=True, gate=gate, convolution=convolution)
    table, decoded = payload(bounded=bounded)
    patterns = [q5k_pattern(i, bounded=bounded) for i in range(29)]
    order = [(i * 37 + i // 31 + (7 if i >= 8192 else 0)) % len(patterns) for i in range(10240)]
    matrices = b"".join(patterns[i][0] for i in order)
    require(len(table) == size and len(matrices) == 10240 * 1408, "Q5_K dimensions")
    return prefix, table, decoded, matrices, patterns, order


def projection_oracle(tokens, decoded, patterns, order, *, scalar=False):
    selected = select(decoded, oracle(tokens)[-1], 512)
    input_values = struct.unpack("<2048f", selected)
    words = []
    for _, weights in patterns:
        total = 0.0
        # Explicit order: not a vectorized or compensated sum.
        for x, w in zip(input_values, weights, strict=True):
            product = x * w
            total += struct.unpack("<f", struct.pack("<f", product))[0] if scalar else product
        words.append(struct.pack("<f", total))
    return b"".join(words[i] for i in order)


def project_frame(exe, model, tokens, window=None, *, bits=False, arithmetic=None):
    args = ["--id", str(tokens[-1])]
    if tokens[:-1]:
        args.extend(["--history", csv(tokens[:-1])])
    if window is not None:
        args.extend(["--window-bytes", str(window), "--weight-bytes", str(PROJECTION_BYTES)])
    if bits:
        args.insert(0, "--bits")
    if arithmetic is not None:
        args.extend(["--arithmetic", arithmetic])
    frame = invoke(exe, model, args, mode=PROJECT)
    if bits:
        key = struct.pack("<8192I", *frame.pop("key_u32"))
        value = struct.pack("<2048I", *frame.pop("value_u32"))
    limit = (1 << 20) if window is None else window
    require(
        frame
        == {
            "event": "result",
            "protocol": "titan-qwen4-ple-project/1",
            "backend": "cpu",
            "type": "q5_k",
            "arithmetic": arithmetic or "ordered64",
            "generation": False,
            "streams": 4,
            "key_width": 8192,
            "value_width": 2048,
            "weight_bytes": PROJECTION_BYTES,
            "window_bytes": limit,
            "payload_bytes": PROJECTION_BYTES,
            "peak_payload_bytes": min(limit // 176, 8192 * 8) * 176,
            "live_payload_bytes": 0,
            "rows": oracle(tokens)[-1],
        },
        "projection frame",
    )
    return key + value if bits else None


def project(exe, model):
    prefix, table, decoded, matrices, patterns, order = projection_data()
    model.write_bytes(prefix + table + matrices)
    project_frame(exe, model, (3,))
    for tokens, limit in (((0,), 1 << 20), ((1, 4), 1407), ((4, 2, 1), 1 << 26), ((1, 4, 0), 176)):
        actual = project_frame(exe, model, tokens, limit, bits=True)
        require(actual == projection_oracle(tokens, decoded, patterns, order), "projection formula")


def limits(exe, model):
    prefix, table, _, matrices, _, _ = projection_data()
    model.write_bytes(prefix + table + matrices)
    base = ["--id", "3"]
    for args in (
        [],
        ["--ids", "3"],
        [*base, "--prefix-file-bytes", "1000"],
        [*base, "--bits", "--bits"],
        [*base, "--weight-bytes", "1", "--weight-bytes", "2"],
        *([*base, "--weight-bytes", n] for n in ("0", "012", "-1", "18446744073709551616")),
    ):
        invoke(exe, model, args, 2, "invalid_arguments", mode=PROJECT)
    invoke(exe, model, [*base, "--weight-bytes", "1"], 2, "invalid_arguments", mode=READ)
    invoke(exe, model, [*base, "--window-bytes", "175"], 6, "window_too_small", mode=PROJECT)
    invoke(exe, model, [*base, "--weight-bytes", str(PROJECTION_BYTES - 1)], 6, "weight_limit", mode=PROJECT)
    invoke(exe, model, [*base, "--history", "5"], 6, "invalid_id", mode=PROJECT)
    model.write_bytes(prefix.replace(b"blk.1.ple_value.weight", b"blk.1.ple_value.result") + table + matrices)
    invoke(exe, model, base, 6, "invalid_ple_projection", mode=PROJECT)
    model.write_bytes(prefix + table + matrices[:-1])
    invoke(exe, model, base, 6, "truncated_gguf_weights", mode=PROJECT)
    # A nonfinite scale in the last value block must not disclose a computed key.
    bad = matrices[:-176] + struct.pack("<H", 0x7C00) + matrices[-174:]
    model.write_bytes(prefix + table + bad)
    invoke(exe, model, [*base, "--bits"], 6, "nonfinite_weight", mode=PROJECT)
    model.write_bytes(prefix + table + matrices)
    project_frame(exe, model, (3,))


def arithmetic(exe, model):
    prefix, table, decoded, matrices, patterns, order = projection_data()
    model.write_bytes(prefix + table + matrices)
    tokens = (1, 4, 0)
    ordered = projection_oracle(tokens, decoded, patterns, order)
    scalar = projection_oracle(tokens, decoded, patterns, order, scalar=True)
    require(ordered != scalar, "fixture must distinguish product rounding")
    for mode, expected in ((None, ordered), ("ordered64", ordered), ("scalar074", scalar)):
        actual = project_frame(exe, model, tokens, 1407, bits=True, arithmetic=mode)
        require(actual == expected, "explicit arithmetic and reported mode")
    project_frame(exe, model, tokens, arithmetic="scalar074")
    base = ["--id", "3", "--arithmetic"]
    for rest in ([], [""], ["automatic"], ["SCALAR074"], ["scalar074", "--arithmetic", "ordered64"]):
        invoke(exe, model, [*base, *rest], 2, "invalid_arguments", mode=PROJECT)
    invoke(exe, model, [*base, "scalar074"], 2, "invalid_arguments", mode=READ)
    invoke(exe, model, ["--ids", "3", "--arithmetic", "scalar074"], 2, "invalid_arguments")
    for flag, limit, why in (
        ("--window-bytes", "175", "window_too_small"),
        ("--weight-bytes", "1", "weight_limit"),
    ):
        invoke(exe, model, [*base, "scalar074", flag, limit], 6, why, mode=PROJECT)


def norm_data():
    values = [(i % 23 + 1) / 32 for i in range(8192)]
    values.extend((i % 31 + 1) / 16 for i in range(8192))
    values.extend(((17 * i + i // 43) % 191 - 95) / 64 for i in range(8192))
    return struct.pack("<24576f", *values)


def hidden_data(seed):
    if not seed:
        return struct.pack("<8192f", *([0.0] * 2048 + [1.0e-14] * 2048 + [-1.0e-14] * 2048 + [-1.0] * 2048))
    return struct.pack(
        "<8192f", *((((i + seed) * (31 + seed) + i // 43) % 277 - 138) / 64 for i in range(8192))
    )


def gate_oracle(projection, hidden, norms):
    """Separate elementary formula, not a byte-exact libm reference."""

    def f(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def reduce_row(row):
        total = 0.0
        for val in row:
            total += val
        return total

    eps = f(1.0e-6)

    def norm(x, w):
        mean = f(reduce_row(f(v * v) for v in x) / 2048)
        scale = f(1.0 / f(math.sqrt(f(mean + eps))))
        return [f(f(v * scale) * a) for v, a in zip(x, w, strict=True)]

    projected = struct.unpack("<10240f", projection)
    h = struct.unpack("<8192f", hidden)
    weights = struct.unpack("<24576f", norms)
    gates, gated, normalized = [], [], []
    for i in range(0, 8192, 2048):
        k = norm(projected[i : i + 2048], weights[i : i + 2048])
        q = norm(h[i : i + 2048], weights[8192 + i : 10240 + i])
        dot = f(reduce_row(f(a * b) for a, b in zip(k, q, strict=True)))
        score = f(dot * f(1 / f(math.sqrt(2048))))
        arg = ((score > 0) - (score < 0)) * f(math.sqrt(max(abs(score), eps)))
        factor = f(1 / f(1 + f(math.exp(-arg))))
        gates.append(factor)
        stream = [f(value * factor) for value in projected[8192:]]
        gated.extend(stream)
        normalized.extend(norm(stream, weights[16384 + i : 18432 + i]))
    return gates + gated + normalized


def gate_frame(exe, model, tokens, hidden, window=None, *, bits=False, arithmetic=None):
    args = ["--hidden-f32le", "--id", str(tokens[-1])]
    if tokens[:-1]:
        args.extend(["--history", csv(tokens[:-1])])
    if window is not None:
        args.extend(["--window-bytes", str(window), "--weight-bytes", str(GATE_BYTES)])
    if bits:
        args.insert(0, "--bits")
    if arithmetic is not None:
        args.extend(["--arithmetic", arithmetic])
    frame = invoke(exe, model, args, mode=GATE, stdin=hidden)
    if bits:
        gates = struct.pack("<4I", *frame.pop("gates_u32"))
        gated = struct.pack("<8192I", *frame.pop("gated_u32"))
        normalized = struct.pack("<8192I", *frame.pop("normalized_u32"))
    limit = (1 << 20) if window is None else window
    require(
        frame
        == {
            "event": "result",
            "protocol": "titan-qwen4-ple-gate/1",
            "backend": "cpu",
            "hidden": "f32le",
            "arithmetic": arithmetic or "ordered64",
            "generation": False,
            "streams": 4,
            "width": 2048,
            "weight_bytes": GATE_BYTES,
            "window_bytes": limit,
            "payload_bytes": GATE_BYTES,
            "peak_payload_bytes": max(min(limit // 176, 8192 * 8) * 176, min(limit // 4, 8192) * 4),
            "live_payload_bytes": 0,
            "rows": oracle(tokens)[-1],
        },
        "gate frame",
    )
    return gates + gated + normalized if bits else None


def gate(exe, model):
    prefix, table, decoded, matrices, patterns, order = projection_data(gate=True)
    norms = norm_data()
    model.write_bytes(prefix + table + matrices + norms)
    gate_frame(exe, model, (3,), hidden_data(0))
    for i, (tokens, window, mode) in enumerate(
        (((0,), 176, None), ((1, 4), 1407, "ordered64"), ((1, 4, 0), 1 << 20, "scalar074"))
    ):
        hidden = hidden_data(i)
        actual = gate_frame(exe, model, tokens, hidden, window, bits=True, arithmetic=mode)
        projection = projection_oracle(tokens, decoded, patterns, order, scalar=mode == "scalar074")
        expected = gate_oracle(projection, hidden, norms)
        if i == 0:
            require(expected[0] == 0.5 and expected[1] > 0.5 > expected[2], "clamp and zero")
        require(
            all(
                math.isclose(x, y, rel_tol=1.0e-6, abs_tol=1.0e-7)
                for x, y in zip(expected, struct.unpack("<16388f", actual), strict=True)
            ),
            "independent gate formula",
        )


def gate_errors(exe, model):
    prefix, table, _, matrices, _, _ = projection_data(gate=True)
    norms = norm_data()
    hidden = hidden_data(1)
    model.write_bytes(prefix + table + matrices + norms)
    args = ["--id", "3", "--hidden-f32le"]
    for invalid in (
        args[:2],
        [*args, "--hidden-f32le"],
        [*args, "--bits", "--bits"],
        [*args, "--arithmetic", "auto"],
        [*args, "--prefix-file-bytes", "1"],
        [*args, "--hidden-f32le", "PRIVATE"],
    ):
        invoke(exe, model, invalid, 2, "invalid_arguments", mode=GATE, stdin=hidden)
    for mode in (PROJECT, READ):
        invoke(exe, model, args, 2, "invalid_arguments", mode=mode)
    invoke(exe, model, ["--ids", "1", "--hidden-f32le"], 2, "invalid_arguments")
    for value in (b"", hidden[:-1], hidden + b"\x00", hidden + b"\n"):
        invoke(exe, model, args, 6, "invalid_ple_hidden", mode=GATE, stdin=value)
    for value in (float("nan"), float("inf"), -float("inf")):
        bad = hidden[:-4] + struct.pack("<f", value)
        invoke(exe, model, args, 6, "nonfinite_input", mode=GATE, stdin=bad)
    for flag, limit, why in (
        ("--window-bytes", "175", "window_too_small"),
        ("--weight-bytes", str(GATE_BYTES - 1), "weight_limit"),
        ("--history", "5", "invalid_id"),
    ):
        invoke(exe, model, [*args, flag, limit], 6, why, mode=GATE, stdin=hidden)
    for header in (
        prefix.replace(b"ple_norm_key", b"ple_norm_bad"),
        prefix.replace(struct.pack("<f", 1.0e-6), struct.pack("<f", 1.0e-4)),
    ):
        model.write_bytes(header + table + matrices + norms)
        invoke(exe, model, args, 6, "invalid_ple_norm", mode=GATE, stdin=hidden)
    model.write_bytes(prefix + table + matrices + norms[:-4] + struct.pack("<f", float("nan")))
    invoke(exe, model, [*args, "--bits"], 6, "nonfinite_weight", mode=GATE, stdin=hidden)
    model.write_bytes(prefix + table + matrices + norms)
    gate_frame(exe, model, (3,), hidden, arithmetic="scalar074")


def convolution_fixture(*, full=False, bounded=False):
    """F32 tap codes in file order. Keep the unpacked coefficients independently."""
    weights = [
        1.0 if c % 31 == 0 else (((k * 17 + c * 3 + c // 71) % 29) - 14) / 8
        for c in range(CONV_CHANNELS)
        for k in range(4)
    ]
    packed = struct.pack("<32768f", *weights)
    if full:
        header, table, _, matrices, _, _ = projection_data(gate=True, convolution=True, bounded=bounded)
        return header + table + matrices + norm_data() + packed, weights
    header, size = fixture(convolution=True)
    # Invalid Q5_1 content would fail on a gather; the isolated convolution never reads it.
    return header + bytes([255]) * size + packed, weights


def conv_position(seed):
    x = [(((seed + 1) * (c % 71 + 1) + c // 17) % 193 - 96) / 32 for c in range(CONV_CHANNELS)]
    x[0] = 1.0
    x[2048] = -0.0
    return struct.pack("<8192f", *x)


def conv_seed_history():
    state = bytearray(b"".join(conv_position(j + 197) for j in range(9)))
    for i, value in ((0, float(2**24)), (3, 1.0), (6, -float(2**24))):
        struct.pack_into("<f", state, i * CONV_POSITION_BYTES, value)
    return bytes(state)


def conv_oracle(weights, normalized, history):
    def f(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    rows = struct.unpack("<81920f", history + normalized)
    outputs = []
    for c in range(CONV_CHANNELS):
        total = 0.0
        for j, t in enumerate((0, 3, 6, 9)):
            total = f(total + f(weights[c * 4 + j] * rows[t * CONV_CHANNELS + c]))
        if total < -89:
            outputs.append(-0.0)  # expf overflows positively for these finite scores
        else:
            try:
                exponential = f(math.exp(-total))
                outputs.append(f(total / f(1 + exponential)))
            except OverflowError:
                outputs.append(-0.0)
    return outputs


def conv_frame(exe, model, normalized, history=None, window=None, *, bits=False):
    selector = "zero-history" if history is None else "history"
    cmd = ["--input-f32le", selector]
    if window is not None:
        cmd.extend(["--window-bytes", str(window), "--weight-bytes", str(CONV_WEIGHT_BYTES)])
    if bits:
        cmd.insert(0, "--bits")
    frame = invoke(exe, model, cmd, mode=CONV, stdin=normalized if history is None else history + normalized)
    if bits:
        activated = struct.pack("<8192I", *frame.pop("activated_u32"))
        next_state = struct.pack("<73728I", *frame.pop("history_u32"))
        require(
            next_state
            == ((history if history is not None else bytes(CONV_STATE_BYTES)) + normalized)[
                -CONV_STATE_BYTES:
            ],
            "explicit tail",
        )
    limit = (1 << 20) if window is None else window
    blocks = min(limit // 16, CONV_CHANNELS)
    require(
        frame
        == {
            "event": "result",
            "protocol": "titan-qwen4-ple-conv/1",
            "generation": False,
            "backend": "cpu",
            "input_f32le": selector,
            "history_order": "oldest_first",
            "streams": 4,
            "width": 2048,
            "taps": 4,
            "dilation": 3,
            "history_positions": 9,
            "arithmetic": "direct-f32",
            "activation": "silu",
            "weight_bytes": CONV_WEIGHT_BYTES,
            "window_bytes": limit,
            "windows": (CONV_CHANNELS + blocks - 1) // blocks,
            "payload_bytes": CONV_WEIGHT_BYTES,
            "peak_payload_bytes": blocks * 16,
            "live_payload_bytes": 0,
        },
        "conv frame",
    )
    return (activated, next_state) if bits else None


def conv_values(outputs, weights, normalized, state):
    expected = conv_oracle(weights, normalized, state)
    require(
        all(
            math.isclose(x, y, rel_tol=1.0e-6, abs_tol=1.0e-7)
            for x, y in zip(expected, struct.unpack("<8192f", outputs), strict=True)
        ),
        "conv independent formula",
    )


def conv(exe, model):
    blob, weights = convolution_fixture()
    model.write_bytes(blob)
    current = conv_position(0)
    state = conv_seed_history()
    conv_frame(exe, model, current)
    for history, window in ((None, 16), (state, 63), (state, 1 << 20)):
        out, _ = conv_frame(exe, model, current, history, window, bits=True)
        conv_values(out, weights, current, history if history is not None else bytes(CONV_STATE_BYTES))
        if history is not None:
            # 2**24 + 1 - 2**24 + 1 = 1 with F32 accumulation, not 2 as in F64.
            require(0.73 < struct.unpack_from("<f", out)[0] < 0.74, "no double accumulation")
    blob, weights = convolution_fixture(full=True)
    model.write_bytes(blob)
    before_conv = gate_frame(exe, model, (4, 2, 1), hidden_data(17), bits=True, arithmetic="scalar074")
    normalized = before_conv[-CONV_POSITION_BYTES:]
    out, _ = conv_frame(exe, model, normalized, bits=True)
    conv_values(out, weights, normalized, bytes(CONV_STATE_BYTES))


def conv_errors(exe, model):
    blob, _ = convolution_fixture()
    model.write_bytes(blob)
    one = conv_position(0)
    start = ["--input-f32le", "zero-history"]
    resume = ["--input-f32le", "history"]

    def reject(args, code, why, data=one):
        invoke(exe, model, args, code, why, mode=CONV, stdin=data)

    for args in (
        [],
        start[:-1],
        [*start, *resume],
        ["--input-f32le", "auto"],
        [*start, "--arithmetic", "scalar074"],
        [*start, "--bits", "--bits"],
        [*start, "--history", "1,2"],
        [*start, "--weight-bytes", "0"],
        [*start, "--window-bytes", "67108865"],
        [*start, "--prefix-file-bytes", "128"],
    ):
        reject(args, 2, "invalid_arguments")
    for args, data in (
        (start, b""),
        (start, one[:-1]),
        (start, one + bytes(1)),
        (resume, one),
        (resume, bytes(CONV_STATE_BYTES) + one[:-1]),
        (resume, bytes(CONV_STATE_BYTES) + one + bytes(1)),
    ):
        reject(args, 6, "invalid_ple_conv_input", data)
    reject(start, 6, "nonfinite_input", one[:-4] + struct.pack("<f", float("inf")))
    state = bytearray(CONV_STATE_BYTES)
    struct.pack_into("<f", state, CONV_POSITION_BYTES, float("nan"))
    reject(resume, 6, "nonfinite_input", state + one)
    reject([*start, "--weight-bytes", str(CONV_WEIGHT_BYTES - 1)], 6, "weight_limit")
    reject([*start, "--window-bytes", "15"], 6, "window_too_small")
    model.write_bytes(blob.replace(b"blk.1.ple_conv1d.weight", b"blk.1.ple_conv1d.bogus!"))
    reject(start, 6, "invalid_ple_conv")
    model.write_bytes(blob[:-1])
    reject(start, 6, "truncated_gguf_weights")
    model.write_bytes(blob[:-4] + struct.pack("<f", float("nan")))
    reject([*start, "--bits"], 6, "nonfinite_weight")
    model.write_bytes(blob)
    conv_frame(exe, model, one, bytes(CONV_STATE_BYTES), bits=True)


def step_frame(exe, model, tokens, hidden, history=None, window=None, *, bits=False, arithmetic=None):
    selector = "zero-history" if history is None else "history"
    args = ["--input-f32le", selector, "--id", str(tokens[-1])]
    if tokens[:-1]:
        args.extend(["--history-ids", csv(tokens[:-1])])
    if window is not None:
        args.extend(["--window-bytes", str(window), "--weight-bytes", str(STEP_BYTES)])
    if bits:
        args.insert(0, "--bits")
    if arithmetic is not None:
        args.extend(["--arithmetic", arithmetic])
    frame = invoke(exe, model, args, mode=STEP, stdin=hidden if history is None else history + hidden)
    if bits:
        hidden_out = struct.pack("<8192I", *frame.pop("updated_hidden_u32"))
        state_out = struct.pack("<73728I", *frame.pop("conv_history_u32"))
        gates = struct.pack("<4I", *frame.pop("gates_u32"))
    limit = (1 << 20) if window is None else window
    require(
        frame
        == {
            "event": "result",
            "protocol": "titan-qwen4-ple-step/1",
            "generation": False,
            "backend": "cpu",
            "hidden_scope": "current_position",
            "history_order": "oldest_first",
            "input_f32le": selector,
            "streams": 4,
            "width": 2048,
            "history_positions": 9,
            "arithmetic": arithmetic or "ordered64",
            "weight_bytes": STEP_BYTES,
            "window_bytes": limit,
            "payload_bytes": STEP_BYTES,
            "peak_payload_bytes": max(
                min(limit // 176, 8192 * 8) * 176,
                min(limit // 4, 8192) * 4,
                min(limit // 16, 8192) * 16,
            ),
            "live_payload_bytes": 0,
            "rows": oracle(tokens)[-1],
        },
        "step frame",
    )
    return (gates, hidden_out, state_out) if bits else None


def residual_oracle(hidden, gated, activated):
    def f(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    rows = zip(*(struct.unpack("<8192f", data) for data in (hidden, gated, activated)), strict=True)
    return struct.pack("<8192f", *(f(h + f(g + a)) for h, g, a in rows))


def step(exe, model):
    blob, _ = convolution_fixture(full=True, bounded=True)
    model.write_bytes(blob)
    hidden = hidden_data(17)
    history = conv_seed_history()
    step_frame(exe, model, (3,), hidden)
    for indices, state, window, mode in (
        ((1,), None, 176, None),
        ((0, 2, 1), history, 1407, "scalar074"),
        ((4, 2, 1), history, 1 << 20, "ordered64"),
    ):
        intermediate = gate_frame(exe, model, indices, hidden, window, bits=True, arithmetic=mode)
        gates, gated, normalized = intermediate[:16], intermediate[16:32784], intermediate[32784:]
        activated, next_history = conv_frame(exe, model, normalized, state, window, bits=True)
        expected = (gates, residual_oracle(hidden, gated, activated), next_history)
        zero = bytes(CONV_POSITION_BYTES)
        for missing in (
            residual_oracle(zero, gated, activated),
            residual_oracle(hidden, zero, activated),
            residual_oracle(hidden, gated, zero),
        ):
            require(expected[1] != missing, "each residual term must be observable in the fixture")
        actual = step_frame(exe, model, indices, hidden, state, window, bits=True, arithmetic=mode)
        require(actual == expected, "explicit step stages")
        if mode is None:
            require(
                actual
                == step_frame(exe, model, indices, hidden, state, window, bits=True, arithmetic="ordered64"),
                "default is stable",
            )
        else:
            require(
                next_history[: 8 * CONV_POSITION_BYTES] == state[CONV_POSITION_BYTES:],
                "EOS does not reset conv history",
            )
        require(
            next_history[-CONV_POSITION_BYTES:] == normalized,
            "history is normalized, not the residual output",
        )


def step_errors(exe, model):
    blob, _ = convolution_fixture(full=True, bounded=True)
    model.write_bytes(blob)
    hidden = hidden_data(1)
    args = ["--id", "3", "--input-f32le", "zero-history"]
    history = ["--id", "3", "--input-f32le", "history"]

    def reject(cmd, code, why, data=hidden):
        invoke(exe, model, cmd, code, why, mode=STEP, stdin=data)

    for cmd in (
        args[:2],
        args[2:],
        [*args, "--id", "0"],
        [*args, "--input-f32le", "history"],
        [*args, "--history-ids", "1,2,3"],
        [*args, "--history-ids", "1", "--history-ids", "2"],
        [*args, "--history", "1,2"],
        [*args, "--arithmetic", "auto"],
        [*args, "--arithmetic", "scalar074", "--arithmetic", "ordered64"],
        [*args, "--bits", "--bits"],
        [*args, "--weight-bytes", "18446744073709551616"],
        [*args, "--window-bytes", "67108865"],
        [*args, "--prefix-file-bytes", "1"],
    ):
        reject(cmd, 2, "invalid_arguments")
    for cmd, data in (
        (args, b""),
        (args, hidden[:-1]),
        (args, hidden + bytes(1)),
        (history, hidden),
        (history, bytes(CONV_STATE_BYTES) + hidden + bytes(1)),
    ):
        reject(cmd, 6, "invalid_ple_step_input", data)
    reject([*args, "--weight-bytes", str(STEP_BYTES - 1)], 6, "weight_limit")
    reject([*args, "--window-bytes", "175"], 6, "window_too_small")
    reject([*args, "--history-ids", "5"], 6, "invalid_id")
    reject(args, 6, "nonfinite_input", hidden[:-4] + struct.pack("<f", float("inf")))
    state = bytearray(CONV_STATE_BYTES)
    struct.pack_into("<f", state, CONV_POSITION_BYTES, float("nan"))
    reject(history, 6, "nonfinite_input", state + hidden)
    model.write_bytes(blob.replace(b"blk.1.ple_conv1d.weight", b"blk.1.ple_conv1d.bogus!"))
    reject(args, 6, "invalid_ple_conv")
    model.write_bytes(blob[:-1])
    reject(args, 6, "truncated_gguf_weights")
    model.write_bytes(blob[:-4] + struct.pack("<f", float("nan")))
    reject([*args, "--bits"], 6, "nonfinite_weight")
    model.write_bytes(blob)
    step_frame(exe, model, (3,), hidden, bytes(CONV_STATE_BYTES), bits=True, arithmetic="scalar074")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(sys.argv[1]).resolve(strict=True)
        group = sys.argv[2]
        {
            "behavior": behavior,
            "header": header,
            "reject": reject,
            "read": read,
            "errors": errors,
            "project": project,
            "limits": limits,
            "arithmetic": arithmetic,
            "gate": gate,
            "gate_errors": gate_errors,
            "conv": conv,
            "conv_errors": conv_errors,
            "step": step,
            "step_errors": step_errors,
        }[group](binary, Path(tmp) / "PRIVATE модель.gguf")
    print("PLE", group, "PASS")
