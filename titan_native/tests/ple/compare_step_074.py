"""Offline STEP and individual CLI stage parity with pinned 0.7.4 CPU operations."""

import argparse
import hashlib
import json
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = runpy.run_path(str(HERE / "compare_074.py"))
GATE = runpy.run_path(str(HERE / "compare_gate_074.py"))
CONV = runpy.run_path(str(HERE / "compare_conv_074.py"))
RESIDUAL = runpy.run_path(str(HERE / "compare_residual_074.py"))
PROJECT = GATE["PROJECT"]
READ = PROJECT["READ"]
digest = GATE["digest"]
required = GATE["required"]
SEQUENCES = ((0, 1, 4, 0, 2, 3), (4, 2, 1, 0, 3, 2))
WINDOWS = (1407, 1 << 20)


def reference_index(source, root):
    data = source.read_bytes()
    required(digest(data) == INDEX["SOURCE"], "not the pinned 0.7.4 Qwen4Exp source")
    loop = data.decode().splitlines(keepends=True)[1460:1487]
    cpp = root / "index.cpp"
    cpp.write_text(INDEX["PROLOGUE"] + "".join(loop) + INDEX["EPILOGUE"], encoding="utf-8")
    exe = root / "index"
    subprocess.run(["/usr/bin/g++", "-std=c++23", "-O2", cpp, "-o", exe], cwd=root, check=True, timeout=120)
    return exe


def addresses(exe, header, tokens):
    role = ((b"layer_multipliers", 3), (b"head_offsets", 16), (b"head_vocab_sizes", 16))
    args = [v for field, n in role for v in INDEX["vector"](header, field, n)]
    label = b"qwen4exp.ple.eos_token_id"
    kind, eos = struct.unpack_from("<II", header, header.index(label) + len(label))
    required(kind == 4 and eos == 2, "pinned fixture EOS")
    args.extend([eos, len(tokens), *tokens])
    out = subprocess.run(
        [exe],
        input=" ".join(map(str, args)).encode(),
        capture_output=True,
        check=True,
        timeout=15,
    )
    values = list(map(int, out.stdout.split()))
    required(not out.stderr and len(values) == 16 * len(tokens), "address response")
    return [values[i : i + 16] for i in range(0, len(values), 16)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-source", required=True, type=Path)
    parser.add_argument("--qwen4-source", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    required(sys.byteorder == "little", "requires little-endian float32 host")
    worker = args.worker.resolve(strict=True)
    required(digest(worker.read_bytes()) == args.sha256, "worker mismatch")
    tests = HERE / "process.py"
    c = runpy.run_path(str(tests))
    header, table, decoded, matrices, patterns, order = c["projection_data"](
        gate=True, convolution=True, bounded=True
    )
    norms = c["norm_data"]()
    fixture, coeffs = c["convolution_fixture"](full=True, bounded=True)
    weights = struct.pack("<32768f", *coeffs)
    required(fixture == header + table + matrices + norms + weights, "fixture ABI")
    fields = {
        "addresses_u32": 16,
        "embedding_f32": 2048,
        "projection_f32": 10240,
        "gates_f32": 4,
        "gated_f32": 8192,
        "normalized_f32": 8192,
        "convolution_f32": 8192,
        "conv_history_f32": 73728,
        "updated_hidden_f32": 8192,
    }
    hashed = {k: hashlib.sha256() for k in fields}
    inputs = hashlib.sha256()
    omitted = {"hidden": 0, "gated": 0, "convolution": 0}
    pos = c["CONV_POSITION_BYTES"]
    state_bytes = c["CONV_STATE_BYTES"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        for folder in ("embedding", "gate", "convolution", "residual"):
            (path / folder).mkdir()
        index = reference_index(args.qwen4_source, path)
        embedding = READ["reference"](args.ggml_source, path / "embedding")
        projection, gate, gate_harness = GATE["reference"](args.ggml_source, path / "gate")
        conv, conv_harness = CONV["reference"](args.ggml_source, path / "convolution")
        residual, residual_harness = RESIDUAL["reference"](args.ggml_source, path / "residual")
        exes = {
            "index": index,
            "embedding": embedding,
            "projection": projection,
            "gate": gate,
            "conv": conv,
            "residual": residual,
        }
        reference_sha = {k: digest(v.read_bytes()) for k, v in exes.items()}
        model = path / "synthetic.gguf"
        model.write_bytes(fixture)
        for case, ids in enumerate(SEQUENCES):
            rows_for_positions = addresses(index, header, ids)
            index_frame = c["invoke"](worker, model, ["--ids", c["csv"](ids)])
            required(index_frame.get("rows") == rows_for_positions == c["oracle"](ids), "address parity")
            state = c["conv_seed_history"]() if case else bytes(state_bytes)
            state_for_cli = {w: state if case else None for w in WINDOWS}
            inputs.update(state)
            for i, rows in enumerate(rows_for_positions):
                tokens = ids[max(0, i - 2) : i + 1]
                hidden = c["hidden_data"](i + case * len(ids))
                inputs.update(hidden)
                blocks = c["select"](table, rows, 96)
                gather = GATE["run"](embedding, blocks, 8192)
                require_gather = c["select"](decoded, rows, 512)
                required(gather == require_gather, "gather formula")
                projected = GATE["run"](projection, blocks + matrices, 40960)
                required(
                    projected == c["projection_oracle"](tokens, decoded, patterns, order, scalar=True),
                    "projection formula",
                )
                gated_full = GATE["run"](gate, projected + hidden + norms, 65552)
                gates, gated, normalized = gated_full[:16], gated_full[16 : 16 + pos], gated_full[16 + pos :]
                activated, next_state = CONV["baseline"](conv, weights, state, [normalized])
                updated = RESIDUAL["compare"](residual, [], hidden + gated + activated)
                required(updated == c["residual_oracle"](hidden, gated, activated), "residual formula")
                zero = bytes(pos)
                for key, wrong in zip(
                    omitted,
                    (
                        c["residual_oracle"](zero, gated, activated),
                        c["residual_oracle"](hidden, zero, activated),
                        c["residual_oracle"](hidden, gated, zero),
                    ),
                    strict=True,
                ):
                    omitted[key] += sum(updated[j : j + 4] != wrong[j : j + 4] for j in range(0, pos, 4))
                for w in WINDOWS:
                    selected = c["read_frame"](worker, model, tokens, w, bits=True)
                    required(selected == gather, f"gather case {case}, t={i}, window {w}")
                    raw = c["project_frame"](worker, model, tokens, w, bits=True, arithmetic="scalar074")
                    required(raw == projected, f"projection case {case}, t={i}, window {w}")
                    mid = c["gate_frame"](worker, model, tokens, hidden, w, bits=True, arithmetic="scalar074")
                    required(mid == gated_full, f"gate case {case}, t={i}, window {w}")
                    act, history = c["conv_frame"](worker, model, normalized, state_for_cli[w], w, bits=True)
                    required(
                        act == activated and history == next_state, f"conv case {case}, t={i}, window {w}"
                    )
                    actual = c["step_frame"](
                        worker, model, tokens, hidden, state_for_cli[w], w, bits=True, arithmetic="scalar074"
                    )
                    required(actual == (gates, updated, next_state), f"step case {case}, t={i}, window {w}")
                    state_for_cli[w] = actual[2]
                for key, data in zip(
                    fields,
                    (
                        struct.pack("<16I", *rows),
                        gather,
                        projected,
                        gates,
                        gated,
                        normalized,
                        activated,
                        next_state,
                        updated,
                    ),
                    strict=True,
                ):
                    required(len(data) == 4 * fields[key], "stage size")
                    hashed[key].update(data)
                state = next_state
        required(model.read_bytes() == fixture, "fixture changed")
    required(digest(worker.read_bytes()) == args.sha256, "worker changed")
    required(all(omitted.values()), "fixture must detect loss of every residual term")
    positions = sum(map(len, SEQUENCES))
    print(
        json.dumps(
            {
                "scope": "scalar074 PLE only; individual installed CLI stages and composed step on the same sequences",
                "reference_commit": INDEX["BASE"],
                "reference_index_source_sha256": INDEX["SOURCE"],
                "reference_embedding_source_sha256": READ["SOURCE"],
                "reference_quant_and_vec_sha256": PROJECT["SOURCE"],
                "reference_conv_norm_ops_sha256": GATE["OPS"],
                "reference_unary_ops_sha256": GATE["UNARY"],
                "reference_binary_ops_sha256": RESIDUAL["OPS"],
                "reference_binary_common_sha256": RESIDUAL["COMMON"],
                "reference_harnesses_sha256": {
                    "gate": gate_harness,
                    "conv": conv_harness,
                    "residual": residual_harness,
                },
                "reference_executables_sha256": reference_sha,
                "worker_sha256": args.sha256,
                "fixture_gguf_sha256": digest(fixture),
                "fixture_hidden_and_initial_state_sha256": inputs.hexdigest(),
                "fixture_generator_sha256": digest(tests.read_bytes()),
                "comparison_script_sha256": digest(Path(__file__).read_bytes()),
                "token_sequences": SEQUENCES,
                "positions": positions,
                "window_bytes": WINDOWS,
                "weight_payload_bytes_per_position": c["STEP_BYTES"],
                "exact_words_per_window": {k: n * positions for k, n in fields.items()},
                "residual_words_changed_when_term_missing": omitted,
                "stage_output_sha256": {k: h.hexdigest() for k, h in hashed.items()},
                "ordered64_full_reference_comparison": "NOT RUN; separate composed public test validates forwarding",
                "generation": "NOT RUN",
                "performance": "NOT RUN",
                "model_quality": "NOT RUN",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
