"""Tests for Qwen4-35B-A3B budget presets (no weight re-quantization)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from nexus_simple.native_engine import NativeConfig


def test_qwen4_budget_presets_build_expected_cli(tmp_path: Path) -> None:
    exe = tmp_path / "nexus-engine-titan.exe"
    model = tmp_path / "Qwen4-35B-A3B-Q5_K_M.gguf"
    exe.write_bytes(b"")
    model.write_bytes(b"")

    exact = NativeConfig.for_qwen4_budget(exe, model, preset="exact")
    argv_exact = exact.command(tmp_path / "cancel.flag")
    assert "--split-experts" in argv_exact
    assert "--experts-active" not in argv_exact
    assert "--experts-active-mid" not in argv_exact
    assert "--ram-cap-mib" in argv_exact
    assert exact.gpu_mib == 2750
    assert exact.vk_local_mib == 3070
    assert exact.map_policy == "demand"

    bal = NativeConfig.for_qwen4_budget(exe, model, preset="balanced")
    argv_bal = bal.command(tmp_path / "cancel.flag")
    assert "--experts-active" not in argv_bal
    assert "--experts-active-mid" in argv_bal
    assert argv_bal[argv_bal.index("--experts-active-mid") + 1] == "4"
    assert bal.gpu_mib == 2750

    turbo = NativeConfig.for_qwen4_budget(exe, model, preset="turbo")
    assert turbo.experts_active == 6
    assert turbo.experts_active_mid == 4
    assert turbo.gpu_mib == 2750

    with patch("nexus_simple.native_metrics.nvidia", return_value=None):
        perf = NativeConfig.for_qwen4_budget(exe, model, preset="performance")
    assert perf.experts_active == 0
    assert perf.experts_active_mid == 4
    assert perf.gpu_mib == 12200

    with patch("nexus_simple.native_metrics.nvidia", return_value={"free_mib": 14000}):
        perf_16k = NativeConfig.for_qwen4_budget(exe, model, preset="performance", context=16384)
    assert perf_16k.gpu_mib < 11000
    assert (perf_16k.vk_local_mib - perf_16k.gpu_mib) >= 1500


def test_qwen4_budget_preset_rejects_unknown(tmp_path: Path) -> None:
    exe = tmp_path / "worker"
    model = tmp_path / "m.gguf"
    exe.write_bytes(b"")
    model.write_bytes(b"")
    with pytest.raises(ValueError, match="Unknown Qwen4 preset"):
        NativeConfig.for_qwen4_budget(exe, model, preset="invalid_mode")
