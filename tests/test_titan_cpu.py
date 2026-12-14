"""The opt-in build keeps the original executable and never retries on a different worker."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_titan_requires_explicit_isa(tmp_path):
    build = runpy.run_path(str(ROOT / "start.py"))["build"]
    # The four canonical explicit tiers have a separate host admission matrix.
    for isa in ("auto", "native", "avx512f", "unknown"):
        args = SimpleNamespace(isa=isa, jobs=1, build_dir=tmp_path / "out", titan_cpu=True)
        with pytest.raises(ValueError, match="requires --isa sse42"):
            build(args)
        assert not args.build_dir.exists()


def test_selection_does_not_prefer_titan(tmp_path):
    worker_path = runpy.run_path(str(ROOT / "start.py"))["worker_path"]
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    stock = binary_dir / ("nexus-engine.exe" if os.name == "nt" else "nexus-engine")
    candidate = binary_dir / ("nexus-engine-titan.exe" if os.name == "nt" else "nexus-engine-titan")
    stock.touch()
    candidate.touch()
    assert worker_path(tmp_path) == stock.resolve()
    assert worker_path(tmp_path, candidate) == candidate.resolve()
    with pytest.raises(ValueError, match="Worker not found"):
        worker_path(tmp_path, binary_dir / "missing")


@pytest.fixture
def cpu_build():
    path = os.getenv("TITAN_CPU_BUILD")
    if not path:
        pytest.skip("set TITAN_CPU_BUILD to a tested --titan-cpu build directory")
    return Path(path).resolve(strict=True)


def test_titan_link_ownership(cpu_build):
    # The driver is not proof of replacement: check the four private static-link boundaries.
    target = cpu_build / "nexus/core/titan"
    report = (target / "nexus-engine-titan.map").read_text(encoding="utf-8", errors="replace")
    if os.name == "nt":
        for _group, archive, source in (
            ("model", "llama", "llama-model"),
            ("batch", "llama", "llama-batch"),
            ("pages", "ggml-base", "ggml-backend"),
            ("graph", "ggml-cpu", "ops"),
        ):
            assert f"{archive}:{source}.cpp.obj" not in report
            assert f" {source}.cpp.obj" in report
        for module in ("admission", "flow", "guard", "history", "pages", "session", "transport", "wire"):
            assert f"next_{module}:" in report
    else:
        for group, archive, source in (
            ("model", "llama", "llama-model"),
            ("batch", "llama", "llama-batch"),
            ("pages", "ggml-base", "ggml-backend"),
            ("graph", "ggml-cpu", "ops"),
        ):
            assert f"lib{archive}.a({source}.cpp.o)" not in report
            assert any(
                f"titan-{group}.dir/" in line and f"/{source}.cpp.o" in line for line in report.splitlines()
            )
        for module in ("admission", "flow", "guard", "history", "pages", "session", "transport", "wire"):
            assert f"libnext_{module}.a(" in report


def test_titan_start_select_and_roll_back(cpu_build, tmp_path):
    model = tmp_path / "tiny модель.gguf"
    runpy.run_path(str(ROOT / "scripts/release_smoke.py"))["fixture"](model)
    assert (
        sha256(model.read_bytes()).hexdigest()
        == "fa38dab7d8c6757fd809cd23c68f8363a21e3ff66a7d99e0569eb523eb9008cb"
    )
    suffix = ".exe" if os.name == "nt" else ""
    stock = cpu_build / f"bin/nexus-engine{suffix}"
    candidate = cpu_build / f"bin/nexus-engine-titan{suffix}"
    assert not stock.samefile(candidate)
    assert sha256(stock.read_bytes()).digest() != sha256(candidate.read_bytes()).digest()

    def run(action, *extra, code=0):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                ROOT / "start.py",
                action,
                "--build-dir",
                cpu_build,
                "--model",
                model,
                "--context",
                "128",
                "--threads",
                "1",
                *extra,
            ],
            cwd=tmp_path,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == code, (proc.stdout, proc.stderr)
        return proc.stdout.strip(), proc.stderr

    for choice in ((), ("--worker", candidate), ("--worker", stock)):
        plan = json.loads(run("doctor", *choice)[0])
        assert plan["selection"]["backend"] == "CPU" and plan["gpu_admission"] == "BLOCKED"
        request = (*choice, "--max-tokens", "2", "--raw", "--prompt", "X")
        assert run("ask", *request)[0] == "XX"
        check = json.loads(run("verify", *request)[0])
        assert check["equal_ids_and_text"] and check["one_worker"] and not check["cached"]
        assert [row["flow"] for row in check["runs"]] == [0, 1, 2, "auto"]
        assert [row["generated"] for row in check["runs"]] == [2] * 4

    stdout, stderr = run("doctor", "--worker", tmp_path / "not-installed", code=2)
    assert not stdout and "Worker not found" in stderr
