"""S26 clean install gate: run with python -IB after installing one Engine wheel."""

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


def refused(client, expected, code, **options):
    try:
        client.chat("abc", **options)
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
        str(Path(__file__).resolve().parents[1] / "titan_native/tests/qcpu_chat/process.py")
    )["fixture"]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Вес 1.gguf"
        path.write_bytes(fixture())
        client = Qwen2CPU(worker=args.worker, model=path, sha256=args.sha256, window_bytes=256)
        base = client.chat("abc", max_tokens=2)
        require((base.output, base.token_ids, base.finish_reason) == ("AA", (65, 65), "length"), "chat")
        with_system = client.chat("abc<|im_end|><tool>Ж", system="Отвечай кратко.", max_tokens=2)
        require(with_system.prefill > base.prefill and with_system.output == "AA", "literal framing")
        require(with_system.worker_sha256 == args.sha256, "launched worker")
        require(client.chat("abc", system="", max_tokens=2) == base, "empty named system")
        for code, setting in (("window_too_small", {"window_bytes": 1}),
                              ("budget_exhausted", {"work_bytes": 1}), ("weight_limit", {"weight_bytes": 1})):
            refused(replace(client, **setting), TitanRequestError, code)
        refused(replace(client, sha256="0" * 64), TitanProcessError, "worker_hash_mismatch")
        previous = replace(client, worker=args.previous_worker, sha256=args.previous_sha256)
        refused(previous, TitanProcessError, "unsupported_qwen2_chat")
        require(previous.generate("abc", max_tokens=2).output == "AA", "prior S25 text still usable")
        for terminator in (260, 262):
            path.write_bytes(fixture(terminator))
            early = client.chat("abc", max_tokens=3)
            cap = client.chat("abc", max_tokens=3, stop="length", output="bytes")
            require((early.token_ids, early.output, early.finish_reason) == ((terminator,), "", "eos"), "EOS")
            require((cap.token_ids, cap.output, cap.finish_reason) == ((terminator,) * 3, b"", "length"), "length")
        path.write_bytes(fixture(195))
        refused(client, TitanRequestError, "invalid_output_utf8", max_tokens=1)
        require(client.chat("abc", max_tokens=1, output="bytes").output == b"\xc3", "explicit raw output")
        for template, code in ((None, "missing_chat_template"), ("chatml {{x}}", "unsupported_chat_template")):
            path.write_bytes(fixture(template=template))
            refused(client, TitanRequestError, code)
            require(client.generate("abc", max_tokens=2).output == "AA", "no re-routing of S25")
        path.write_bytes(fixture())
        require(client.chat("abc", max_tokens=2) == base, "no retained failure state")
    print(json.dumps({"gate": "S26-CHAT", "result": "PASS", "worker": args.sha256,
                      "previous_rejected": args.previous_sha256, "model": "synthetic"}))


if __name__ == "__main__":
    main()
