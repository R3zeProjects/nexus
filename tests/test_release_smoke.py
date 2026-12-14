"""CPU admission for release checks. No external weights, downloads or runner assumptions."""

from types import SimpleNamespace

import pytest

from scripts import release_smoke


@pytest.mark.parametrize("os_name,full", [("windows", True), ("linux", False)])
def test_avx512_build_only_without_confirmed_support(tmp_path, monkeypatch, os_name, full):
    caps = SimpleNamespace(arch="x86_64", sse42=True, os_name=os_name, avx512_full=full)
    monkeypatch.setattr(release_smoke, "detect_cpu_capabilities", lambda: caps)
    monkeypatch.setattr(release_smoke.subprocess, "run", lambda *a, **k: pytest.fail("unexpected execution"))
    stub = tmp_path / "engine"
    stub.touch()
    assert release_smoke.gate("avx512", tmp_path, stub, tmp_path) == "build-only"


def test_required_tier_never_passes_on_incompatible_runner(tmp_path, monkeypatch):
    caps = SimpleNamespace(arch="x86_64", sse42=True, fallback_chain=("avx", "sse42"))
    monkeypatch.setattr(release_smoke, "detect_cpu_capabilities", lambda: caps)
    stub = tmp_path / "engine"
    stub.touch()
    with pytest.raises(RuntimeError, match="cannot validate"):
        release_smoke.gate("avx2", tmp_path, stub, tmp_path)
