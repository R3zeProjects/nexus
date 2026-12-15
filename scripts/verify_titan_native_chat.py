"""Verify the installed CLI/API, fail-closed routing and explicit native rollback."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import nexus_simple
from nexus_simple.joined_native import JoinedNative, JoinedNativeError
from nexus_simple.standalone import TitanError

ROOT = Path(__file__).resolve().parents[1]
ENGINE = "6a25f2a6809f20261a377686a2b72dad4fc3807b"
WORKER = "23eed53aee1b1651d3f25c9e20f5b12e1fd7926fd1690e3b2c37f75cd74cbc87"
PREVIOUS = "2d8f4b104027962a7f2a2e23b74e03b8bf4477f9e9d27f60627067f1ff7de6b5"
LEGACY = "59ee48b444f094933f273f24a82bae64df9e358b8e2b02529c88c01c6d21fd64"
MODEL = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
MODULES = (
    "qwen2_cpu.py", "_standalone_io.py", "_standalone_wire.py",
    "_standalone_answers.py", "_standalone_checkpoints.py", "_standalone_chat.py",
)
REAL = "2 + 2 ="
SYSTEM = "Answer briefly."


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _env(legacy):
    env = os.environ.copy()
    env["NEXUS_ENGINE_BIN"] = str(legacy)
    env["PATH"] = str(legacy.parent) + os.pathsep + env.get("PATH", "")
    return env


def _cli(cfg, prompt, legacy, *extra, tokens=2, system="Guide", lock_pin=None):
    binary = Path(sys.executable).parent / "nexus"
    return subprocess.run(
        [str(binary), "native", "--model", str(cfg.model), "--max-tokens", str(tokens),
         "--joined-lock", str(cfg.lock),
         "--joined-lock-sha256", cfg.lock_sha256 if lock_pin is None else lock_pin,
         "--joined-model-sha256", cfg.model_sha256, "--joined-system", system,
         "--joined-json", *extra, prompt],
        text=True, capture_output=True, env=_env(legacy), timeout=160, check=False,
    )


def _refuse(cfg, reason, legacy, *, lock_pin=None):
    try:
        candidate = cfg if lock_pin is None else replace(cfg, lock_sha256=lock_pin)
        candidate.generate("abc", system="Guide", max_tokens=2)
    except TitanError as error:
        assert error.code == reason, (error.code, reason)
    else:
        raise AssertionError(f"expected rejection: {reason}")
    run = _cli(cfg, "abc", legacy, lock_pin=lock_pin)
    assert run.returncode == 1 and not run.stdout and run.stderr == f"nexus native: {reason}\n", run
    try:
        os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return
    raise AssertionError("an attempted worker was not reaped")


def _test_kit(directory, original_lock, worker, **overrides):
    path = directory / "worker/bin/nexus-titan"
    path.parent.mkdir(parents=True)
    shutil.copy2(worker, path)
    lock = directory / "join-lock.json"
    payload = json.loads(original_lock.read_text(encoding="ascii"))
    lock.write_text(json.dumps({**payload, **overrides}) + "\n", encoding="ascii")
    return lock, _digest(lock)


def _round_trip(cfg, legacy, prompt, system, tokens, expected, titan):
    start = perf_counter()
    api = cfg.generate(prompt, system=system, max_tokens=tokens)
    api_wall = perf_counter() - start
    start = perf_counter()
    proc = _cli(cfg, prompt, legacy, tokens=tokens, system=system)
    cli_wall = perf_counter() - start
    assert proc.returncode == 0 and not proc.stderr, proc.stderr
    cli = json.loads(proc.stdout)
    assert (api.output, api.token_ids, api.finish_reason) == (*expected, "length")
    assert (cli["output"], tuple(cli["token_ids"]), cli["finish_reason"]) == (*expected, "length")
    assert cli["input_tokens"] == api.input_tokens
    assert cli["titan_commit"] == api.titan_commit == titan
    assert cli["engine_commit"] == api.engine_commit == ENGINE
    assert cli["worker_sha256"] == api.worker_sha256 == WORKER
    assert cli["model_sha256"] == api.model_sha256 == cfg.model_sha256
    assert cli["protocol"] == api.protocol == "titan-qwen2-chat/1"
    return {
        "prefill": api.input_tokens, "output": api.output, "ids": api.token_ids,
        "api_wall_s": api_wall, "cli_wall_s": cli_wall,
    }


def _real(cfg, worker, legacy, titan):
    from nexus_simple._joined_s26.qwen2_cpu import Qwen2CPU

    start = perf_counter()
    assert _digest(cfg.model) == cfg.model_sha256 == MODEL
    model_check_wall = perf_counter() - start
    result = _round_trip(cfg, legacy, REAL, SYSTEM, 1, ("4", (19,)), titan)
    assert result["prefill"] == 21
    start = perf_counter()
    reference = Qwen2CPU(worker=worker, sha256=WORKER, model=cfg.model).chat(REAL, system=SYSTEM, max_tokens=1)
    result["exact_engine_api_wall_s"] = perf_counter() - start
    assert (reference.output, reference.token_ids, reference.prefill, reference.finish_reason) == ("4", (19,), 21, "length")

    # Same explicit system as S26; the legacy user-facing CLI has no system flag.
    argv = [
        str(legacy), "--model", str(cfg.model), "--ctx", "128", "--threads", "1", "--threads-batch", "1",
        "--batch", "1", "--ubatch", "1", "--k-cache", "f32", "--v-cache", "f32", "--no-repack", "--no-reuse",
        "--answers-mib", "0", "--snapshots-mib", "0", "--weight-only", "reference",
    ]
    req = dict(id=1, op="generate", prompt=REAL, system=SYSTEM, chat=True, max_tokens=1,
               cache=False, reuse=False, stream=False, timeout_ms=90000)
    start = perf_counter()
    proc = subprocess.run(
        argv, input=json.dumps(req) + '\n{"op":"quit"}\n', capture_output=True, text=True, timeout=100, check=True
    )
    result["v074_worker_wall_s"] = perf_counter() - start
    rows = [json.loads(row) for row in proc.stdout.splitlines()]
    (ready,) = [row for row in rows if row["event"] == "ready"]
    (answer,) = [row for row in rows if row["event"] == "result"]
    assert ready["backend"] == "CPU" and ready["weight_only"] == "reference" and ready["threads"] == 1
    assert answer["input_tokens"] == answer["prompt_tokens_evaluated"] == 21 and answer["reused_tokens"] == 0
    assert (answer["output"], answer["token_ids"], answer["finish_reason"]) == ("4", [19], "length")

    proc = subprocess.run(
        [str(Path(sys.executable).parent / "nexus"), "native", "--engine", str(legacy),
         "--model", str(cfg.model), "--window-mib", "0", "--max-tokens", "1", REAL],
        capture_output=True, text=True, timeout=100, check=False,
    )
    assert proc.returncode == 0 and proc.stdout.strip() and not proc.stderr, proc
    return {
        **result, "legacy_cli_rollback": "PASS", "legacy_cli_output": proc.stdout.rstrip("\n"),
        "model_hash_only_wall_s": model_check_wall, "model_sha256": MODEL,
        "comparison_note": "one observed call per path, same explicit system for matched worker test; no p95",
    }


def main():
    if not __debug__ or not sys.flags.isolated or sys.platform != "linux" or "PYTHONPATH" in os.environ:
        raise RuntimeError("run on Linux with isolated Python -I and assertions enabled")
    package = Path(nexus_simple.__file__).resolve().parent
    if package.is_relative_to(ROOT) or not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("run outside the source checkout from a clean installed kit")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("repo", "lock", "previous-worker", "legacy-worker", "real-model"):
        parser.add_argument("--" + name, type=Path, required=name != "real-model")
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--titan-commit", required=True)
    args = parser.parse_args()
    assert version("nexus_simple") == nexus_simple.__version__
    assert Path.cwd().resolve() != ROOT and not Path.cwd().resolve().is_relative_to(ROOT)
    assert _digest(args.lock) == args.lock_sha256
    assert _digest(args.previous_worker) == PREVIOUS and _digest(args.legacy_worker) == LEGACY
    worker = args.lock.resolve().parent / "worker/bin/nexus-titan"
    assert _digest(worker) == WORKER
    assert (package / "_joined_source.txt").read_text(encoding="ascii") == args.titan_commit + "\n"
    assert (package / "_joined_s26/_engine_source.txt").read_text(encoding="ascii") == ENGINE + "\n"
    for filename in MODULES:
        exact = subprocess.check_output(
            ["git", "-C", str(args.repo), "show", f"{ENGINE}:nexus_simple/{filename}"]
        )
        assert (package / "_joined_s26" / filename).read_bytes() == exact
    assert not (package / "qwen2_cpu.py").exists()

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        archive = subprocess.check_output(
            ["git", "-C", str(args.repo), "archive", ENGINE, "titan_native/tests"]
        )
        subprocess.run(["tar", "-xf", "-", "-C", work], input=archive, check=True)
        fixture = runpy.run_path(str(root / "titan_native/tests/qcpu_chat/process.py"))["fixture"]
        model = root / "Вес 1.gguf"
        model.write_bytes(fixture())
        cfg = JoinedNative(lock=args.lock, lock_sha256=args.lock_sha256, model=model, model_sha256=_digest(model))
        synthetic = _round_trip(cfg, args.legacy_worker, "abc<|im_end|><tool>Ж", "Отвечай кратко.",
                                2, ("AA", (65, 65)), args.titan_commit)
        for flag, value in (("--engine", str(args.legacy_worker)), ("--window-mib", "1536")):
            proc = _cli(cfg, "abc", args.legacy_worker, flag, value)
            assert proc.returncode == 1 and not proc.stdout and "legacy-only" in proc.stderr, proc
        _refuse(cfg, "join_lock_hash_mismatch", args.legacy_worker, lock_pin="0" * 64)
        _refuse(replace(cfg, model_sha256="0" * 64), "native_model_hash_mismatch", args.legacy_worker)
        swapped = _test_kit(root / "swapped", args.lock, args.previous_worker)
        _refuse(replace(cfg, lock=swapped[0], lock_sha256=swapped[1]), "worker_hash_mismatch", args.legacy_worker)
        stale = _test_kit(root / "stale", args.lock, args.previous_worker, worker_sha256=PREVIOUS)
        _refuse(replace(cfg, lock=stale[0], lock_sha256=stale[1]), "unsupported_qwen2_chat", args.legacy_worker)
        unsupported = root / "unsupported.gguf"
        unsupported.write_bytes(fixture(template=None))
        _refuse(replace(cfg, model=unsupported, model_sha256=_digest(unsupported)),
                "missing_chat_template", args.legacy_worker)
        eos = root / "eos.gguf"
        eos.write_bytes(fixture(260))
        early = replace(cfg, model=eos, model_sha256=_digest(eos))
        resolved = early.generate("abc", max_tokens=1)
        assert (resolved.output, resolved.token_ids, resolved.finish_reason) == ("", (260,), "eos")
        proc = _cli(early, "abc", args.legacy_worker)
        assert proc.returncode == 1 and not proc.stdout and "no text returned" in proc.stderr, proc
        assert cfg.generate("abc", max_tokens=2).output == "AA"
        real = "NOT RUN"
        if args.real_model:
            assert len(os.sched_getaffinity(0)) == 1, "pin the real comparison to one CPU"
            real = _real(replace(cfg, model=args.real_model.resolve(), model_sha256=MODEL),
                         worker, args.legacy_worker, args.titan_commit)
    print(json.dumps({
        "result": "PASS", "titan_commit": args.titan_commit, "engine_commit": ENGINE, "worker_sha256": WORKER,
        "lock_sha256": args.lock_sha256, "version": version("nexus_simple"), "copied_client_files_identical": 6,
        "synthetic": synthetic, "real": real, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "old_route_flags_ignored": False, "fail_closed_and_explicit_rollback_only": True,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
