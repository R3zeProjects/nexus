"""Run with python -IB after installing the engine wheel in a separate venv. No third-party deps."""

import argparse
import hashlib
import json
import runpy
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from nexus_simple import qwen2_cpu
from nexus_simple.qwen2_cpu import Qwen2CPU
from nexus_simple.standalone import TitanError, TitanProcessError, TitanRequestError


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def refused(client, expected, code, **kwargs):
    try:
        client.generate("abc", **kwargs)
    except TitanError as exc:
        require(type(exc) is expected and exc.code == code, f"expected {code}, got {exc.code}")
        return
    raise AssertionError(f"expected {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--previous-worker", type=Path, required=True)
    parser.add_argument("--previous-sha256", required=True)
    args = parser.parse_args()
    require(sys.flags.isolated and sys.prefix != sys.base_prefix, "use a venv and python -I")
    source = Path(qwen2_cpu.__file__).resolve()
    require(source.is_relative_to(Path(sys.prefix).resolve()), "expected the installed engine wheel")
    for path, digest in ((args.worker, args.sha256), (args.previous_worker, args.previous_sha256)):
        require(path.is_absolute() and hashlib.sha256(path.read_bytes()).hexdigest() == digest, "worker pin")
    fixture = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "titan_native/tests/qcpu_text/process.py")
    )["fixture"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Вес 1.gguf"
        path.write_bytes(fixture(65, then_eos=True))
        plain = Qwen2CPU(worker=args.worker, model=path)
        out = plain.generate("abc")
        require(out.worker_sha256 == args.sha256, "launched worker")
        require((out.output, out.token_ids, out.finish_reason) == ("A", (65, 262), "eos"), "default result")
        cli = replace(plain, sha256=args.sha256, window_bytes=256, work_bytes=7264)
        out = cli.generate("abc", max_tokens=3)
        require((out.prefill, out.decode, out.history) == (1, 1, 4), "actual positions")
        require(out.work_bytes == 7264 and out.window_bytes == 256, "reserved budgets")
        exact = cli.generate("abc", max_tokens=3, stop="length", output="bytes")
        require(
            (exact.output, exact.token_ids, exact.finish_reason) == (b"AA", (65, 262, 65), "length"),
            "exact steps",
        )
        for options, code in (
            ({"window_bytes": 1}, "window_too_small"),
            ({"work_bytes": 7263}, "budget_exhausted"),
            ({"weight_bytes": 1}, "weight_limit"),
        ):
            refused(replace(cli, **options), TitanRequestError, code, max_tokens=3)
        refused(plain, TitanRequestError, "context_exceeded", max_tokens=38)
        refused(replace(plain, sha256="0" * 64), TitanProcessError, "worker_hash_mismatch")
        refused(
            replace(plain, worker=args.previous_worker, sha256=args.previous_sha256),
            TitanProcessError,
            "unsupported_qwen2_text",
        )
        path.write_bytes(fixture(195))
        refused(cli, TitanRequestError, "invalid_output_utf8", max_tokens=1)
        require(cli.generate("abc", max_tokens=1, output="bytes").output == b"\xc3", "explicit raw retry")
        path.write_bytes(fixture())
        out = plain.generate("abc<|im_end|><tool>Ж\0\n", max_tokens=3)
        require(out.output == "\0" * 3 and out.finish_reason == "length" and out.prefill > 3, "literal")
    print(
        json.dumps(
            {
                "gate": "S25-API",
                "result": "PASS",
                "worker": args.sha256,
                "previous_rejected": args.previous_sha256,
                "model": "synthetic",
            }
        )
    )


if __name__ == "__main__":
    main()
