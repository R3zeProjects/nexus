"""Installed S26 checks for the explicit gate/up pair; no hardware claim without --real-model."""

import argparse
import hashlib
import json
import os
import runpy
import select
import subprocess
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from nexus_simple import qwen2_cpu
from nexus_simple.qwen2_cpu import Qwen2CPU
from nexus_simple.standalone import TitanError

MODEL = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
BASELINE = "23eed53aee1b1651d3f25c9e20f5b12e1fd7926fd1690e3b2c37f75cd74cbc87"
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refuse(client, why, **kw):
    try:
        client.chat("abc", **kw)
    except TitanError as error:
        assert error.code == why, (error.code, why)
    else:
        raise AssertionError(f"expected {why}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--baseline-worker", type=Path, required=True)
    parser.add_argument("--real-model", type=Path, help="Optional exact public Qwen2.5 Q4_0")
    args = parser.parse_args()
    assert __debug__ and sys.flags.isolated and sys.platform == "linux" and "PYTHONPATH" not in os.environ
    pkg = Path(qwen2_cpu.__file__).resolve()
    assert pkg.is_relative_to(Path(sys.prefix).resolve()) and not pkg.is_relative_to(ROOT)
    assert args.worker.is_absolute() and args.baseline_worker.is_absolute()
    assert digest(args.worker) == args.sha256 and digest(args.baseline_worker) == BASELINE
    source = runpy.run_path(str(ROOT / "titan_native/tests/qcpu_chat/process.py"))["fixture"]
    eligible = os.sched_getaffinity(0)
    assert len(eligible) >= 2, "need two available CPUs for this gate"
    pair = set(sorted(eligible)[:2])
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "projection fixture.gguf"
        model.write_bytes(source())
        current = Qwen2CPU(worker=args.worker, model=model, sha256=args.sha256, window_bytes=512)
        pair_worker = replace(current, projection_workers=2)
        old = replace(current, worker=args.baseline_worker, sha256=BASELINE)
        try:
            os.sched_setaffinity(0, {min(pair)})
            exchange = qwen2_cpu._exchange

            def delayed_exchange(child, *args):
                # If a refusal arrives before the parent sends stdin, wait
                # for the premature exit and let the real transport diagnose it.
                if select.select((child.stdout,), (), (), 0.1)[0]:
                    try:
                        child.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
                return exchange(child, *args)

            with patch.object(qwen2_cpu, "_exchange", delayed_exchange):
                refuse(pair_worker, "projection_affinity")
            assert current.chat("abc", max_tokens=2).output == "AA"
            os.sched_setaffinity(0, pair)
            serial = current.chat("abc<|im_end|>Ж", system="Guide", max_tokens=2)
            parallel = pair_worker.chat("abc<|im_end|>Ж", system="Guide", max_tokens=2)
            assert parallel.peak_payload_bytes <= 512
            assert serial == replace(parallel, peak_payload_bytes=serial.peak_payload_bytes)
            assert serial.output == "AA"
            literal = current.generate("abc", max_tokens=2)
            assert literal.output == "AA"
            try:
                pair_worker.generate("abc", max_tokens=2)
            except ValueError as error:
                assert str(error) == "projection_workers is only supported by chat"
            else:
                raise AssertionError("parallel option must not alter S25")
            refuse(replace(old, projection_workers=2), "unsupported_qwen2_chat")
            refuse(replace(pair_worker, sha256="0" * 64), "worker_hash_mismatch")
            real = "NOT RUN"
            if args.real_model:
                model = args.real_model.resolve(strict=True)
                assert digest(model) == MODEL and model.stat().st_size == 428_730_208
                times = {}
                for label, saved in (("engine_054_serial", old), ("current_serial", current),
                                     ("current_pair", pair_worker)):
                    client = replace(saved, model=model, window_bytes=1 << 20)
                    tick = perf_counter()
                    answer = client.chat("2 + 2 =", system="Answer briefly.", max_tokens=1)
                    times[label] = perf_counter() - tick
                    assert (answer.output, answer.token_ids, answer.prefill, answer.finish_reason) == (
                        "4", (19,), 21, "length"
                    )
                    assert answer.window_bytes == 1 << 20 and answer.peak_payload_bytes <= 1 << 20
                assert digest(model) == MODEL
                real = {"same_output": "4", "token_ids": [19], "prefill": 21,
                        "wall_s_one_sample": times, "model_sha256": MODEL}
        finally:
            os.sched_setaffinity(0, eligible)
    print(json.dumps({
        "result": "PASS", "version": version("nexus_simple"), "worker_sha256": args.sha256,
        "baseline_worker_sha256": BASELINE, "cpu_affinity": sorted(pair),
        "one_core_refused": True, "synthetic_equal": True, "real": real,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
