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


def test_start_fast_preset_and_thread_topology(tmp_path):
    ns = runpy.run_path(str(ROOT / "start.py"))
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    stock = binary_dir / ("nexus-engine.exe" if os.name == "nt" else "nexus-engine")
    stock.touch()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    base = SimpleNamespace(
        cmd="ask",
        build_dir=tmp_path,
        worker=stock,
        model=model,
        profile="balanced",
        context=256,
        batch=64,
        ubatch=32,
        events=32,
        threads=None,
        threads_batch=None,
        timeout=60,
        max_tokens=16,
        working_mib=0,
        reserve_mib=0,
        expert_window_mib=0,
        dense_window_mib=0,
        dense_policy="legacy",
        decode_policy="legacy",
        residual="baseline",
        flow="auto",
        fast=True,
        weight_only=None,
        repack=None,
        verify_window=None,
        draft_min=None,
        reuse=False,
    )
    cfg = ns["make_config"](base)
    assert cfg.weight_only == "off"
    assert cfg.repack is False
    assert cfg.verify_window == 4
    assert cfg.draft_min == 4
    assert cfg.decode_policy == "legacy"
    assert cfg.prefill_ring == 0
    assert cfg.kv_pages == "auto"
    assert cfg.threads_batch >= cfg.threads >= 1
    base.weight_only = "fused"
    fused_fast = ns["make_config"](base)
    assert fused_fast.decode_policy == "bands"
    base.weight_only = None
    base.cmd = "chat"
    assert ns["make_config"](base).reuse is True
    base.fast = False
    base.threads = 2
    strict_cfg = ns["make_config"](base)
    assert strict_cfg.weight_only == "fused"
    assert strict_cfg.threads == 2 and strict_cfg.threads_batch == 2
    assert strict_cfg.verify_window == 0 and strict_cfg.reuse is False


def test_start_gpu_config_and_auto_detection(tmp_path, monkeypatch):
    ns = runpy.run_path(str(ROOT / "start.py"))
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    worker = binary_dir / ("nexus-engine-titan.exe" if os.name == "nt" else "nexus-engine-titan")
    worker.touch()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")

    fake_devices = json.dumps({
        "event": "devices",
        "devices": [
            {"backend": "Vulkan", "name": "Vulkan0", "free": 16 * 1024 * 1024 * 1024, "total": 16 * 1024 * 1024 * 1024},
            {"backend": "CPU", "name": "CPU", "free": 32 * 1024 * 1024 * 1024, "total": 32 * 1024 * 1024 * 1024},
        ],
    })

    def fake_run(cmd, **kwargs):
        assert cmd == [str(worker), "--list-devices"]
        return SimpleNamespace(returncode=0, stdout="ggml_vulkan: Found 1 Vulkan devices:\n" + fake_devices + "\n", stderr="")

    monkeypatch.setattr(ns["subprocess"], "run", fake_run)
    dev, budget = ns["detect_gpu_budget"](worker)
    assert dev == "Vulkan0" and budget == 14336

    args = SimpleNamespace(
        cmd="ask", build_dir=tmp_path, worker=worker, model=model,
        profile="balanced", context=2048, batch=None, ubatch=None, events=32,
        threads=None, threads_batch=None, timeout=60, max_tokens=16,
        working_mib=0, reserve_mib=0, expert_window_mib=0, dense_window_mib=0,
        dense_policy="legacy", decode_policy="legacy", residual="baseline",
        flow="auto", fast=True, weight_only=None, repack=None,
        verify_window=None, draft_min=None, reuse=False,
        gpu_mib=0, gpu_auto=True, device=None, vk_tile_head=True,
    )
    ask_cfg = ns["make_config"](args)
    assert ask_cfg.device == "Vulkan0" and ask_cfg.gpu_mib == 14336
    assert ask_cfg.graph_top1 is True and ask_cfg.vk_tile_head is True
    assert ask_cfg.weight_only == "off" and ask_cfg.repack is False
    assert ask_cfg.verify_window == 0 and ask_cfg.batch == 64 and ask_cfg.ubatch == 32

    args.cmd = "chat"
    chat_cfg = ns["make_config"](args)
    assert chat_cfg.batch == 512 and chat_cfg.ubatch == 512 and chat_cfg.reuse is True


def test_start_build_gpu_vulkan_flags(tmp_path, monkeypatch):
    ns = runpy.run_path(str(ROOT / "start.py"))
    commands = []
    build_dir = tmp_path / "build-vk"
    bin_dir = build_dir / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("nexus-engine", "nexus-engine-titan"):
        (bin_dir / (name + (".exe" if os.name == "nt" else ""))).touch()

    def fake_run(cmd, **kwargs):
        commands.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(ns["subprocess"], "run", fake_run)
    monkeypatch.setitem(ns["build"].__globals__, "_windows_msvc_env", lambda: None)
    args = SimpleNamespace(
        build_dir=build_dir, jobs=4, isa="avx2", titan_cpu=True, gpu="vulkan", skip_tests=True,
    )
    ns["build"](args)
    cfg_cmd = commands[0]
    assert "-DGGML_VULKAN=ON" in cfg_cmd and "-DGGML_CUDA=OFF" in cfg_cmd
    assert "-DNEXUS_TITAN_CPU=ON" in cfg_cmd and "-DNEXUS_TITAN_GPU=ON" in cfg_cmd

    commands.clear()
    args.gpu = "off"
    ns["build"](args)
    cpu_cmd = commands[0]
    assert "-DGGML_VULKAN=OFF" in cpu_cmd and "-DNEXUS_TITAN_GPU=ON" not in cpu_cmd
