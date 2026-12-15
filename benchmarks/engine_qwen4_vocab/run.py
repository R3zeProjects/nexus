"""Exact Qwen4Exp pinned-header parity and post-load vocabulary-only timings."""

import argparse
import hashlib
import json
import statistics
import struct
import subprocess
from collections import Counter
from pathlib import Path

SIZE = 11_007_328
DIRECTORY = 10_948_801
SHA = "4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672"
CASES = (
    "",
    "Hello, world!",
    "café cafe\u0301, we're not 124.",
    "e\u0301\u0308 a\u0301b \u0301x",
    "नमस्ते दुनिया",
    "বাংলা ভাষা",
    "வணக்கம், தமிழ்.",
    "การทดสอบภาษาไทย",
    "  你好、世界。\r\n さようなら\n",
    "x<|im_end|><|im_start|><think></think>y",
    "<|endoftext|><|video_pad|><|vision_start|>",
    "emoji 😀👋🏽 and ✈️ ٣٢次 — 124",
    "  We're fine.\r\n x's!",
    "anjutnya yarakat вляем вляться",
    "abc\0end",
    " {\t42}\r\n\n  a",
    "a\u200db U+200D   e\u0301ß \u202f",
    "བོད་ཡིག ཚོད་ལྟ",
    "ḍḥṡ \u0301a 1979",
    "٣٢ فارسی، العربية!",
    " \n\n ",
)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def call(probe, fixture, data, cpu):
    command = [str(probe), str(fixture)]
    if cpu is not None:
        command = ["taskset", "-c", str(cpu), *command]
    p = subprocess.run(command, input=data, capture_output=True, timeout=90, check=False)
    require(p.returncode == 0, f"probe returned {p.returncode}: {p.stderr.decode()[:250]}")
    return [json.loads(row) for row in p.stdout.splitlines()]


def body(rows):
    return [{k: v for k, v in row.items() if k != "elapsed_ns"} for row in rows]


def cases_data(cases):
    return b"".join(mode.encode() + b" " + text.encode().hex().encode() + b"\n" for mode, text in cases)


def compare(args):
    require(not args.out.exists(), "preserve existing report")
    header = args.header.read_bytes()
    require(len(header) == SIZE and hashlib.sha256(header).hexdigest() == SHA, "expected exact header only")
    require(struct.unpack_from("<IQ", header, 4) == (3, 912), "wrong header format")
    vocab_fixture = args.out.parent / "reference_VOCAB_ONLY.gguf"
    metadata = header[:8] + bytes(8) + header[16:DIRECTORY]
    vocab_fixture.write_bytes(metadata + bytes(-len(metadata) % 32))
    corpus = [(mode, text) for mode in ("L", "A") for text in CASES]
    # Pure text corpus only. Repetitions are for post-load timing, not added parity cases.
    if args.repeats > 1:
        corpus = corpus * args.repeats
    payload = cases_data(corpus)
    samples = {}
    ready = {}
    for trial, order in enumerate((("new", "stock"), ("stock", "new")) if args.repeats > 1 else (("new", "stock"),)):
        for name in order:
            probe, fixture = (args.candidate, args.header) if name == "new" else (args.stock, vocab_fixture)
            info, *rows = call(probe, fixture, payload, args.cpu)
            require(info["vocab_size"] == 248_320 and info["generation"] is False, "wrong vocabulary/scope")
            if name == "new":
                require(info["read_end"] == 11_007_308 and info["old_qwen2_refuses"] is True, "header/profile limit")
                require((info["text_eos"], info["padding"]) == (248046, 248044), "text EOS and padding")
            ready[name] = info
            require(len(rows) == len(corpus), "missing rows")
            samples[name, trial] = rows
        current = body(samples["new", trial])
        stock = body(samples["stock", trial])
        for (mode, text), a, b in zip(corpus, current, stock, strict=True):
            require(a == b, f"{mode} mismatch for {text!r}: new={a!r}; stock={b!r}")
            require(a["shown"] == text.encode().hex(), f"bad byte roundtrip for {text!r}")
    results = {
        "scope": "exact pinned Qwen4Exp vocabulary only; no tensor blobs, graph, response generation or full model timing",
        "reference_source": "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b",
        "header_sha256": SHA,
        "candidate_sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(args.stock.read_bytes()).hexdigest(),
        "vocab_fixture_sha256": hashlib.sha256(vocab_fixture.read_bytes()).hexdigest(),
        "source": ready,
        "unique_inputs": len(CASES),
        "comparisons_by_mode": dict(Counter(mode for mode, _ in corpus[: 2 * len(CASES)])),
        "parity_id_count": sum(len(row["ids"]) for row in samples["new", 0][: 2 * len(CASES)]),
        "cases": [
            {"mode": mode, "text": text, **row}
            for (mode, text), row in zip(corpus[: 2 * len(CASES)],
                                         body(samples["new", 0][: 2 * len(CASES)]), strict=True)
        ],
    }
    if args.repeats > 1:
        results["timing"] = {
            "scope": "after vocabulary load: encode and both renders only, excluding I/O and JSON",
            "cpu": args.cpu,
            "samples_per_side": 2 * len(corpus),
            "median_ns": {
                name: statistics.median(row["elapsed_ns"] for t in (0, 1) for row in samples[name, t])
                for name in ("new", "stock")
            },
        }
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in results.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("header", "candidate", "stock", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--repeats", type=int, choices=range(1, 101), default=1)
    args = parser.parse_args()
    require(args.repeats == 1 or args.cpu is not None, "pin CPU for timed repetitions")
    compare(args)
