"""S6 installed gate. Run using an isolated client's python -I -B, outside the checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import nexus_simple
from nexus_simple.standalone import TitanProcessError, TitanRequestError, TitanSession

ROOT = Path(__file__).resolve().parents[1]
MODEL = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b"
ONCE = " upon a time, there was a little"
IDS = (407, 261, 378, 432, 383, 286, 261, 376)


def reaped(pid):
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return
    raise AssertionError("uncollected worker")


def exercise(worker, pin, weights, profile, folder):
    options = {"worker": worker, "model": weights, "profile": profile, "sha256": pin}
    with TitanSession(**options) as client:
        pid = client.pid
        assert pid and client.worker_sha256 == pin and os.path.samefile(f"/proc/{pid}/exe", worker)
        assert (
            client.ready.profile == profile and client.ready.context == 128 and client.ready.vocabulary == 512
        )
        assert client.status().completed == 0 and not client.cancel()
        chunks = []
        output = client.generate("Once", max_tokens=8, on_bytes=chunks.append)
        assert output.output == ONCE and output.token_ids == IDS and output.finish_reason == "length"
        assert b"".join(chunks) == ONCE.encode() and len(chunks) == 8

        def stop_when_started(chunk):
            if not observed:
                assert chunk == chunks[0] and client.cancel()
            observed.append(chunk)

        for i in range(3):
            observed = []
            for reason, request in (
                ("cancelled", {"on_bytes": stop_when_started}),
                ("deadline", {"timeout_ms": 1}),
            ):
                try:
                    client.generate("Once", max_tokens=100, **request)
                except TitanRequestError as error:
                    assert error.code == reason
                else:
                    raise AssertionError(reason)
                assert client.pid == pid and not client.cancel() and client.status().completed == i + 1
            assert observed
            assert client.generate("Once", max_tokens=8).token_ids == IDS
        assert client.status().completed == 4 and client.reset().epoch == 1
        assert client.generate("Once", max_tokens=8).output == ONCE
    reaped(pid)
    assert client.pid is None
    client.close()
    try:
        client.status()
    except TitanProcessError:
        pass
    else:
        raise AssertionError("a closed client must never restart")

    data = runpy.run_path(str(ROOT / "titan_native/tests/stream/process.py"))
    sample = folder / "fixture.gguf"
    sample.write_bytes(data["multibyte"]())
    options["model"] = sample
    with TitanSession(**options) as client:
        pid = client.pid
        pieces = []
        try:
            client.generate("X", max_tokens=1, on_bytes=pieces.append)
        except TitanRequestError as error:
            assert error.code == "invalid_output_utf8"
        else:
            raise AssertionError("missing terminal error")
        assert pieces == [b"\xc3"] and client.status().completed == 0
        pieces.clear()
        assert client.generate("X", max_tokens=2, on_bytes=pieces.append).output == "é"
        assert pieces == [b"\xc3", b"\xa9"] and client.pid == pid
        sample.write_bytes(sample.read_bytes() + b"\x00")
        try:
            client.generate("X", max_tokens=2)
        except TitanRequestError as error:
            assert error.code == "model_source_changed"
        else:
            raise AssertionError("source change was ignored")
        assert client.pid is None
    reaped(pid)

    sample.write_bytes(data["fixture"]())
    with TitanSession(**options) as client:
        pid = client.pid
        assert client.generate("X", max_tokens=3).output == "AAA"
        try:
            client.generate("X", max_tokens=6)
        except TitanRequestError as error:
            assert error.code == "context_exceeded"
        else:
            raise AssertionError("worker must enforce the actual model context")
        assert client.generate("X", max_tokens=3).output == "AAA"
    reaped(pid)
    print(
        json.dumps(
            {
                "profile": profile,
                "active_cycles": 3,
                "token_ids": IDS,
                "split_utf8": True,
                "retire_changed_source": True,
                "reaped": 3,
            },
            sort_keys=True,
        )
    )


def main():
    if not __debug__ or not sys.flags.isolated or sys.platform != "linux" or "PYTHONPATH" in os.environ:
        raise RuntimeError("requires isolated Linux python -I with assertions and no PYTHONPATH")
    if Path(nexus_simple.__file__).resolve().is_relative_to(ROOT) or Path.cwd().is_relative_to(ROOT):
        raise RuntimeError("run from an installed package outside the checkout")
    if not Path(nexus_simple.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("the package must be installed into the active interpreter prefix")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    assert args.worker.is_absolute() and args.model.is_absolute()
    assert hashlib.sha256(args.worker.read_bytes()).hexdigest() == args.sha256
    assert (
        args.model.stat().st_size == 1185376 and hashlib.sha256(args.model.read_bytes()).hexdigest() == MODEL
    )
    assert version("nexus_simple") == nexus_simple.__version__
    assert "nexus_simple.native_engine" not in sys.modules
    with tempfile.TemporaryDirectory() as folder:
        for profile in ("direct", "staged"):
            exercise(args.worker, args.sha256, args.model, profile, Path(folder))
    assert "nexus_simple.native_engine" not in sys.modules
    assert hashlib.sha256(args.model.read_bytes()).hexdigest() == MODEL
    print(
        json.dumps(
            {
                "worker_sha256": args.sha256,
                "model_sha256": MODEL,
                "version": version("nexus_simple"),
                "standalone": "PASS",
                "python": sys.version.split()[0],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
