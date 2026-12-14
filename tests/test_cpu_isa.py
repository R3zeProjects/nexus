"""Offline unit tests for automatic CPU ISA detection and release fallback dispatch."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from pathlib import Path

import pytest

from nexus_simple import CpuCapabilities, detect_cpu_capabilities
from nexus_simple.cpu_isa import (
    cmake_flags_for_isa,
    download_engine_for_host,
    isa_fallback_chain,
    parse_linux_cpuinfo_flags,
    parse_macos_sysctl_flags,
    parse_sha256sums,
    release_asset_name,
    select_isa_tier,
)


def test_select_isa_tier_hierarchy():
    assert select_isa_tier("AMD64", {"sse42": True}) == "sse42"
    assert select_isa_tier("x86_64", {"sse42": True, "avx": True}) == "avx"
    assert (
        select_isa_tier("x86_64", {"sse42": True, "avx": True, "avx2": True, "fma": True, "f16c": True})
        == "avx2"
    )
    # AVX2 without FMA must step back to AVX
    assert select_isa_tier("x86_64", {"sse42": True, "avx": True, "avx2": True, "fma": False}) == "avx"
    # Full AVX-512 selects avx512
    assert (
        select_isa_tier(
            "x86_64",
            {
                "sse42": True,
                "avx": True,
                "avx2": True,
                "fma": True,
                "f16c": True,
                "avx512f": True,
                "avx512_full": True,
            },
        )
        == "avx512"
    )
    # Partial AVX-512F without BW/DQ/VL must stay on avx2
    assert (
        select_isa_tier(
            "x86_64",
            {
                "sse42": True,
                "avx": True,
                "avx2": True,
                "fma": True,
                "f16c": True,
                "avx512f": True,
                "avx512_full": False,
            },
        )
        == "avx2"
    )
    assert select_isa_tier("arm64", {}) == "arm64"
    assert select_isa_tier("aarch64", {}) == "arm64"


def test_fallback_chains_and_assets():
    assert isa_fallback_chain("avx512") == ("avx512", "avx2", "avx", "sse42")
    assert isa_fallback_chain("avx2") == ("avx2", "avx", "sse42")
    assert isa_fallback_chain("avx") == ("avx", "sse42")
    assert isa_fallback_chain("sse42") == ("sse42",)
    assert isa_fallback_chain("arm64") == ("arm64",)
    with pytest.raises(ValueError):
        isa_fallback_chain("unknown_isa")

    assert release_asset_name("avx512", "Windows") == "nexus-engine-win64-avx512.exe"
    assert release_asset_name("avx2", "Windows") == "nexus-engine-win64-avx2.exe"
    assert release_asset_name("sse42", "Windows") == "nexus-engine-win64-sse42.exe"
    assert release_asset_name("avx512", "Linux") == "nexus-engine-linux-x86_64-avx512"
    assert release_asset_name("avx2", "Linux") == "nexus-engine-linux-x86_64-avx2"
    assert release_asset_name("avx", "Linux") == "nexus-engine-linux-x86_64-avx"
    assert release_asset_name("sse42", "Linux") == "nexus-engine-linux-x86_64-sse42"
    assert release_asset_name("avx2", "Linux", "arm64") is None
    assert release_asset_name("avx2", "Darwin") is None


def test_parse_linux_and_macos_cpu_flags():
    linux_sample = """processor\t: 0
model name\t: AMD Ryzen 9 7950X
flags\t\t: fpu sse2 pni ssse3 sse4_1 sse4_2 avx f16c fma avx2 avx512f avx512dq avx512cd avx512bw avx512vl
"""
    lflags = parse_linux_cpuinfo_flags(linux_sample)
    assert {"sse4_2", "avx2", "fma", "f16c", "avx512f", "avx512vl"}.issubset(lflags)

    mac_flags = parse_macos_sysctl_flags("FPU SSE2 SSE4.1 SSE4.2 AVX1.0 FMA F16C AVX2")
    assert {"sse4.2", "avx1.0", "avx2", "fma"}.issubset(mac_flags)


def test_cmake_flags_for_isa():
    assert cmake_flags_for_isa("native") == ["-DGGML_NATIVE=ON"]

    f512 = cmake_flags_for_isa("avx512")
    assert "-DGGML_NATIVE=OFF" in f512
    assert "-DGGML_AVX512=ON" in f512
    assert "-DGGML_AVX2=ON" in f512

    f2 = cmake_flags_for_isa("avx2")
    assert "-DGGML_AVX2=ON" in f2
    assert "-DGGML_AVX512=OFF" in f2
    assert "-DGGML_FMA=ON" in f2

    favx = cmake_flags_for_isa("avx")
    assert "-DGGML_AVX=ON" in favx
    assert "-DGGML_AVX2=OFF" in favx
    assert "-DGGML_BMI2=OFF" in favx

    fsse = cmake_flags_for_isa("sse42")
    assert "-DGGML_SSE42=ON" in fsse
    assert "-DGGML_AVX=OFF" in fsse
    assert "-DGGML_AVX2=OFF" in fsse
    assert "-DGGML_BMI2=OFF" in fsse


def test_detect_cpu_capabilities_override_and_live():
    caps = detect_cpu_capabilities(
        os_name="Windows",
        machine="AMD64",
        flags_override={"sse42": True, "avx": True, "avx2": True, "fma": True, "f16c": True},
    )
    assert isinstance(caps, CpuCapabilities)
    assert caps.tier == "avx2"
    assert caps.fallback_chain == ("avx2", "avx", "sse42")
    assert caps.release_asset == "nexus-engine-win64-avx2.exe"

    live = detect_cpu_capabilities()
    assert live.tier in ("avx512", "avx2", "avx", "sse42", "arm64")
    assert live.tier == live.fallback_chain[0]


def test_parse_sha256sums():
    text = """
# comment
aaa111  nexus-engine-win64-avx512.exe
BBB222 *nexus-engine-win64-avx2.exe
"""
    parsed = parse_sha256sums(text)
    assert parsed == {
        "nexus-engine-win64-avx512.exe": "aaa111",
        "nexus-engine-win64-avx2.exe": "bbb222",
    }


def test_download_engine_automatic_fallback_on_smoke_failure(tmp_path: Path, monkeypatch):
    """If avx512 fails hardware smoke test (e.g. SIGILL), installer must step down to avx2."""
    monkeypatch.setattr(
        "nexus_simple.cpu_isa.detect_cpu_capabilities",
        lambda: detect_cpu_capabilities(
            os_name="Windows",
            machine="AMD64",
            flags_override={
                "sse42": True,
                "avx": True,
                "avx2": True,
                "fma": True,
                "f16c": True,
                "avx512f": True,
                "avx512_full": True,
            },
        ),
    )

    payload_512 = b"FAKE_AVX512_BINARY"
    payload_2 = b"FAKE_AVX2_BINARY"
    sha_512 = hashlib.sha256(payload_512).hexdigest()
    sha_2 = hashlib.sha256(payload_2).hexdigest()
    sums_bytes = f"{sha_512}  nexus-engine-win64-avx512.exe\n{sha_2}  nexus-engine-win64-avx2.exe\n".encode()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_opener(url: str, timeout: int = 30):
        if url.endswith("SHA256SUMS.txt"):
            return _FakeResp(sums_bytes)
        if url.endswith("nexus-engine-win64-avx512.exe"):
            return _FakeResp(payload_512)
        if url.endswith("nexus-engine-win64-avx2.exe"):
            return _FakeResp(payload_2)
        raise urllib.error.URLError(f"404 {url}")

    def fake_smoke(binary: Path):
        if binary.read_bytes() == payload_512:
            return False, "exit_code=-1073741795 (STATUS_ILLEGAL_INSTRUCTION)"
        return True, '{"event":"devices"}'

    dest = tmp_path / "bin" / "nexus-engine.exe"
    meta = download_engine_for_host(
        dest,
        version="v0.7.2",
        isa="auto",
        opener=fake_opener,
        smoke_runner=fake_smoke,
    )
    assert meta["selected_tier"] == "avx2"
    assert meta["sha256_verified"] is True
    assert meta["smoke_tested"] is True
    assert len(meta["attempts"]) == 1
    assert meta["attempts"][0]["status"] == "smoke_failed"
    assert dest.read_bytes() == payload_2
    meta_file = json.loads(dest.with_suffix(".isa.json").read_text(encoding="utf-8"))
    assert meta_file["selected_tier"] == "avx2"


def test_download_engine_linux_selects_elf_asset(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "nexus_simple.cpu_isa.detect_cpu_capabilities",
        lambda: detect_cpu_capabilities(
            os_name="Linux",
            machine="x86_64",
            flags_override={"sse42": True, "avx": True, "avx2": True, "fma": True, "f16c": True},
        ),
    )
    payload = b"\x7fELF_FAKE_LINUX_AVX2"
    sha = hashlib.sha256(payload).hexdigest()
    sums_bytes = f"{sha}  nexus-engine-linux-x86_64-avx2\n".encode()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_opener(url: str, timeout: int = 30):
        if url.endswith("SHA256SUMS.txt"):
            return _FakeResp(sums_bytes)
        if url.endswith("nexus-engine-linux-x86_64-avx2"):
            return _FakeResp(payload)
        raise urllib.error.URLError(f"404 {url}")

    dest = tmp_path / "bin" / "nexus-engine"
    meta = download_engine_for_host(
        dest,
        version="v0.7.3",
        isa="auto",
        opener=fake_opener,
        smoke_runner=lambda _: (True, '{"event":"devices"}'),
    )
    assert meta["asset"] == "nexus-engine-linux-x86_64-avx2"
    assert meta["selected_tier"] == "avx2"
    assert meta["sha256_verified"] is True
    assert dest.read_bytes() == payload


@pytest.mark.parametrize("problem", ["missing", "empty", "wrong_name", "malformed", "conflict", "mismatch"])
def test_failed_checksum_never_probes_or_replaces(tmp_path, monkeypatch, problem):
    binary = b"unit test data"
    sha = hashlib.sha256(binary).hexdigest()
    filename = "nexus-engine-linux-x86_64-sse42"
    dest = tmp_path / "nexus-engine"
    dest.write_bytes(b"previous")
    sidecar = dest.with_suffix(".isa.json")
    sidecar.write_bytes(b"previous metadata")
    monkeypatch.setattr(
        "nexus_simple.cpu_isa.detect_cpu_capabilities", lambda: CpuCapabilities("x86_64", "linux")
    )

    def fixture(url, timeout):
        if not url.endswith("SHA256SUMS.txt"):
            assert problem == "mismatch"
            return io.BytesIO(binary)
        if problem == "missing":
            raise urllib.error.URLError("fixture unavailable")
        sums = {
            "empty": "",
            "wrong_name": f"{sha}  other",
            "malformed": f"short  {filename}",
            "conflict": f"{sha}  {filename}\n{'0' * 64}  {filename}",
            "mismatch": f"{'0' * 64}  {filename}",
        }
        return io.BytesIO(sums[problem].encode())

    with pytest.raises(RuntimeError, match="SHA256"):
        download_engine_for_host(dest, opener=fixture, smoke_runner=lambda _: pytest.fail("unexpected probe"))
    assert dest.read_bytes() == b"previous" and sidecar.read_bytes() == b"previous metadata"
    assert set(tmp_path.iterdir()) == {dest, sidecar}


@pytest.mark.parametrize("failure", ["probe", "metadata", "executable"])
def test_install_failure_keeps_previous_pair(tmp_path, monkeypatch, failure):
    dest = tmp_path / "nexus-engine"
    dest.write_bytes(b"old")
    sidecar = dest.with_suffix(".isa.json")
    sidecar.write_bytes(b"metadata")
    data = b"test fixture"
    manifest = f"{hashlib.sha256(data).hexdigest()}  nexus-engine-linux-x86_64-sse42\n"
    monkeypatch.setattr(
        "nexus_simple.cpu_isa.detect_cpu_capabilities", lambda: CpuCapabilities("x86_64", "linux")
    )
    real_replace = Path.replace

    def replace(src, target):
        if (failure == "executable" and target == dest) or (
            failure == "metadata" and src.name == "new.isa.json"
        ):
            raise OSError("test I/O failure")
        return real_replace(src, target)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises((OSError, RuntimeError)):
        download_engine_for_host(
            dest,
            opener=lambda url, timeout: io.BytesIO(manifest.encode() if url.endswith(".txt") else data),
            smoke_runner=lambda _: (failure != "probe", "test"),
        )
    assert dest.read_bytes() == b"old" and sidecar.read_bytes() == b"metadata"
    assert set(tmp_path.iterdir()) == {dest, sidecar}


def test_no_probe_when_verification_disabled(tmp_path):
    with pytest.raises(RuntimeError, match="without checksum"):
        download_engine_for_host(
            tmp_path / "example",
            verify_sha256=False,
            opener=lambda *a, **k: pytest.fail("not needed"),
            smoke_runner=lambda _: pytest.fail("unexpected probe"),
        )
