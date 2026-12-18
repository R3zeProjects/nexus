"""Cross-platform CPU instruction set detection & automatic nexus-engine ISA selection.

Pure standard-library module (zero third-party imports) so it works during
installation, minimal wheel checks, and offline diagnostics.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ordered from fastest to most universal on x86-64.
X86_ISA_TIERS: tuple[str, ...] = ("avx512", "avx2", "avx", "sse42")
SUPPORTED_BUILD_ISAS: tuple[str, ...] = ("auto", "native", "avx512", "avx2", "avx", "sse42")

DEFAULT_RELEASE_REPO = "R3zeProjects/nexus"

# Win32 IsProcessorFeaturePresent feature IDs (processthreadsapi.h).
_WIN_PF_SSE2 = 10
_WIN_PF_SSE3 = 13
_WIN_PF_SSSE3 = 36
_WIN_PF_SSE41 = 37
_WIN_PF_SSE42 = 38
_WIN_PF_AVX = 39
_WIN_PF_AVX2 = 40
_WIN_PF_AVX512F = 41


@dataclass(frozen=True)
class CpuCapabilities:
    """Detected host CPU instruction set capabilities and optimal nexus-engine tier."""

    arch: str
    os_name: str
    sse2: bool = False
    sse3: bool = False
    ssse3: bool = False
    sse41: bool = False
    sse42: bool = False
    avx: bool = False
    f16c: bool = False
    fma: bool = False
    avx2: bool = False
    avx512f: bool = False
    avx512_full: bool = False
    neon: bool = False
    tier: str = "sse42"
    fallback_chain: tuple[str, ...] = ("sse42",)
    release_asset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fallback_chain"] = list(self.fallback_chain)
        return data


def _normalize_arch(machine: str) -> str:
    m = (machine or "").strip().lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if m in ("arm64", "aarch64"):
        return "arm64"
    return m or "unknown"


def _normalize_os(system_name: str) -> str:
    s = (system_name or "").strip().lower()
    if s.startswith("win"):
        return "windows"
    if s == "darwin":
        return "macos"
    if s == "linux":
        return "linux"
    return s or "unknown"


def _probe_windows_flags() -> dict[str, bool]:
    """Query Windows kernel32.IsProcessorFeaturePresent for x86 SIMD support."""
    flags = {
        "sse2": False,
        "sse3": False,
        "ssse3": False,
        "sse41": False,
        "sse42": False,
        "avx": False,
        "f16c": False,
        "fma": False,
        "avx2": False,
        "avx512f": False,
        "avx512_full": False,
    }
    try:
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        check = k32.IsProcessorFeaturePresent
        check.argtypes = [ctypes.c_uint32]
        check.restype = ctypes.c_int
    except (AttributeError, OSError):
        return flags

    flags["sse2"] = bool(check(_WIN_PF_SSE2))
    flags["sse3"] = bool(check(_WIN_PF_SSE3))
    flags["ssse3"] = bool(check(_WIN_PF_SSSE3))
    flags["sse41"] = bool(check(_WIN_PF_SSE41))
    flags["sse42"] = bool(check(_WIN_PF_SSE42))
    flags["avx"] = bool(check(_WIN_PF_AVX))
    flags["avx2"] = bool(check(_WIN_PF_AVX2))
    # Windows guarantees FMA/F16C on every mainstream AVX2 x86-64 desktop/server CPU.
    flags["fma"] = flags["avx2"]
    flags["f16c"] = flags["avx2"]
    flags["avx512f"] = bool(check(_WIN_PF_AVX512F))
    # IsProcessorFeaturePresent exposes AVX-512F, not every MSVC subset.
    # Stay conservative in auto mode: enumeration is not a SIMD kernel test.
    flags["avx512_full"] = False
    return flags


def parse_linux_cpuinfo_flags(cpuinfo_text: str) -> set[str]:
    """Extract lowercase CPU feature flag tokens from Linux /proc/cpuinfo text."""
    for line in cpuinfo_text.splitlines():
        low = line.lower()
        if low.startswith(("flags", "features")):
            parts = line.split(":", 1)
            if len(parts) == 2:
                return {tok.strip().lower() for tok in parts[1].split() if tok.strip()}
    return set()


def _probe_linux_flags(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> dict[str, bool]:
    flags = {
        "sse2": False,
        "sse3": False,
        "ssse3": False,
        "sse41": False,
        "sse42": False,
        "avx": False,
        "f16c": False,
        "fma": False,
        "avx2": False,
        "avx512f": False,
        "avx512_full": False,
        "neon": False,
    }
    try:
        text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return flags
    tokens = parse_linux_cpuinfo_flags(text)
    flags["sse2"] = "sse2" in tokens
    flags["sse3"] = "pni" in tokens or "sse3" in tokens
    flags["ssse3"] = "ssse3" in tokens
    flags["sse41"] = "sse4_1" in tokens
    flags["sse42"] = "sse4_2" in tokens
    flags["avx"] = "avx" in tokens
    flags["f16c"] = "f16c" in tokens
    flags["fma"] = "fma" in tokens
    flags["avx2"] = "avx2" in tokens
    flags["avx512f"] = "avx512f" in tokens
    flags["avx512_full"] = all(
        f in tokens for f in ("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl")
    )
    flags["neon"] = "asimd" in tokens or "neon" in tokens
    return flags


def parse_macos_sysctl_flags(features_text: str) -> set[str]:
    """Extract lowercase feature tokens from macOS sysctl machdep.cpu.* output."""
    return {tok.strip().lower() for tok in features_text.split() if tok.strip()}


def _probe_macos_flags() -> dict[str, bool]:
    flags = {
        "sse2": False,
        "sse3": False,
        "ssse3": False,
        "sse41": False,
        "sse42": False,
        "avx": False,
        "f16c": False,
        "fma": False,
        "avx2": False,
        "avx512f": False,
        "avx512_full": False,
        "neon": False,
    }
    combined = ""
    for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
            combined += " " + out
        except (OSError, subprocess.SubprocessError):
            continue
    tokens = parse_macos_sysctl_flags(combined)
    flags["sse2"] = "sse2" in tokens
    flags["sse3"] = "sse3" in tokens
    flags["ssse3"] = "ssse3" in tokens
    flags["sse41"] = "sse4.1" in tokens
    flags["sse42"] = "sse4.2" in tokens
    flags["avx"] = "avx1.0" in tokens or "avx" in tokens
    flags["f16c"] = "f16c" in tokens
    flags["fma"] = "fma" in tokens
    flags["avx2"] = "avx2" in tokens
    flags["avx512f"] = "avx512f" in tokens
    flags["avx512_full"] = all(
        f in tokens for f in ("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl")
    )
    return flags


def select_isa_tier(arch: str, flags: dict[str, bool]) -> str:
    """Choose the highest safe nexus-engine ISA tier supported by the host CPU."""
    norm_arch = _normalize_arch(arch)
    if norm_arch == "arm64":
        return "arm64"
    if flags.get("avx512_full") and flags.get("avx2"):
        return "avx512"
    if flags.get("avx2") and flags.get("fma", True) and flags.get("f16c", True):
        return "avx2"
    if flags.get("avx"):
        return "avx"
    return "sse42"


def isa_fallback_chain(tier: str) -> tuple[str, ...]:
    """Return ordered fallback sequence from requested/detected tier down to baseline."""
    t = (tier or "sse42").strip().lower()
    if t == "arm64":
        return ("arm64",)
    if t in X86_ISA_TIERS:
        idx = X86_ISA_TIERS.index(t)
        return X86_ISA_TIERS[idx:]
    raise ValueError(f"Unsupported ISA tier: {tier!r}. Expected one of {X86_ISA_TIERS + ('arm64',)}")


def release_asset_name(
    tier: str,
    os_name: str | None = None,
    arch: str | None = None,
) -> str | None:
    """Map an ISA tier, OS, and architecture to the GitHub Release prebuilt asset filename."""
    norm_os = _normalize_os(os_name or platform.system())
    norm_arch = _normalize_arch(arch or "x86_64")
    t = (tier or "").strip().lower()
    if norm_arch != "x86_64" or t not in X86_ISA_TIERS:
        return None
    if norm_os == "windows":
        return f"nexus-engine-win64-{t}.exe"
    if norm_os == "linux":
        return f"nexus-engine-linux-x86_64-{t}"
    return None


def cmake_flags_for_isa(isa: str = "auto") -> list[str]:
    """Return CMake `-DGGML_*` definitions for building `nexus_llama` for a target ISA."""
    target = (isa or "auto").strip().lower()
    if target not in SUPPORTED_BUILD_ISAS:
        raise ValueError(f"Unsupported --isa {isa!r}. Expected one of {SUPPORTED_BUILD_ISAS}")
    if target == "native":
        return ["-DGGML_NATIVE=ON"]
    if target == "auto":
        caps = detect_cpu_capabilities()
        if caps.arch != "x86_64":
            return ["-DGGML_NATIVE=ON"]
        target = caps.tier

    base_off = [
        "-DGGML_NATIVE=OFF",
        "-DGGML_BMI2=OFF",
        "-DGGML_AVX512=OFF",
        "-DGGML_AVX512_VBMI=OFF",
        "-DGGML_AVX512_VNNI=OFF",
        "-DGGML_AVX512_BF16=OFF",
        "-DGGML_AVX2=OFF",
        "-DGGML_AVX=OFF",
        "-DGGML_FMA=OFF",
        "-DGGML_F16C=OFF",
        "-DGGML_SSE42=OFF",
    ]
    if target == "avx512":
        return [
            "-DGGML_NATIVE=OFF",
            "-DGGML_BMI2=ON",
            "-DGGML_SSE42=ON",
            "-DGGML_AVX=ON",
            "-DGGML_FMA=ON",
            "-DGGML_F16C=ON",
            "-DGGML_AVX2=ON",
            "-DGGML_AVX512=ON",
            "-DGGML_AVX512_VBMI=OFF",
            "-DGGML_AVX512_VNNI=OFF",
            "-DGGML_AVX512_BF16=OFF",
        ]
    if target == "avx2":
        return [
            "-DGGML_NATIVE=OFF",
            "-DGGML_BMI2=ON",
            "-DGGML_SSE42=ON",
            "-DGGML_AVX=ON",
            "-DGGML_FMA=ON",
            "-DGGML_F16C=ON",
            "-DGGML_AVX2=ON",
            "-DGGML_AVX512=OFF",
        ]
    if target == "avx":
        return [
            "-DGGML_NATIVE=OFF",
            "-DGGML_BMI2=OFF",
            "-DGGML_SSE42=ON",
            "-DGGML_AVX=ON",
            "-DGGML_FMA=OFF",
            "-DGGML_F16C=OFF",
            "-DGGML_AVX2=OFF",
            "-DGGML_AVX512=OFF",
        ]
    # sse42 baseline
    flags = list(base_off)
    flags[flags.index("-DGGML_SSE42=OFF")] = "-DGGML_SSE42=ON"
    return flags


def detect_cpu_capabilities(
    *,
    os_name: str | None = None,
    machine: str | None = None,
    flags_override: dict[str, bool] | None = None,
) -> CpuCapabilities:
    """Detect host CPU ISA capabilities and choose the best nexus-engine tier."""
    norm_os = _normalize_os(os_name or platform.system())
    norm_arch = _normalize_arch(machine or platform.machine())

    if flags_override is not None:
        flags = dict(flags_override)
    elif norm_arch == "arm64":
        flags = {"neon": True}
    elif norm_os == "windows":
        flags = _probe_windows_flags()
    elif norm_os == "linux":
        flags = _probe_linux_flags()
    elif norm_os == "macos":
        flags = _probe_macos_flags()
    else:
        flags = {}

    tier = select_isa_tier(norm_arch, flags)
    chain = isa_fallback_chain(tier)
    asset = release_asset_name(tier, norm_os, norm_arch)

    return CpuCapabilities(
        arch=norm_arch,
        os_name=norm_os,
        sse2=bool(flags.get("sse2", False)),
        sse3=bool(flags.get("sse3", False)),
        ssse3=bool(flags.get("ssse3", False)),
        sse41=bool(flags.get("sse41", False)),
        sse42=bool(flags.get("sse42", False)),
        avx=bool(flags.get("avx", False)),
        f16c=bool(flags.get("f16c", False)),
        fma=bool(flags.get("fma", False)),
        avx2=bool(flags.get("avx2", False)),
        avx512f=bool(flags.get("avx512f", False)),
        avx512_full=bool(flags.get("avx512_full", False)),
        neon=bool(flags.get("neon", norm_arch == "arm64")),
        tier=tier,
        fallback_chain=chain,
        release_asset=asset,
    )


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse `SHA256SUMS.txt` into `{filename: lowercase_hex_sha256}`."""
    mapping: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].lower()
            fname = parts[-1].lstrip("*")
            if fname in mapping and mapping[fname] != digest:
                raise ValueError(f"Conflicting checksums for {fname}")
            mapping[fname] = digest
    return mapping


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def smoke_test_engine(binary: Path, timeout_s: float = 15.0) -> tuple[bool, str]:
    """Probe startup and device discovery only; this does not execute inference kernels."""
    try:
        proc = subprocess.run(
            [str(binary), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"spawn_error: {exc}"
    if proc.returncode != 0:
        return False, f"exit_code={proc.returncode} stderr={proc.stderr.strip()[:200]}"
    out = proc.stdout.strip()
    if '"event":"devices"' not in out and '"devices"' not in out:
        return False, f"unexpected_output: {out[:200]}"
    return True, out


def _install_verified_pair(candidate: Path, dest: Path, metadata: dict[str, Any]) -> None:
    """Stage both files on the destination filesystem. Replace the executable last.

    A failed write or rename must leave the installed executable untouched. This
    restores the old sidecar on normal I/O errors; it is not a two-file crash
    transaction, nor a lock for simultaneous installers.
    """
    sidecar = dest.with_suffix(".isa.json")
    if sidecar == dest:
        raise ValueError("destination must be an executable, not the ISA metadata file")
    staged = candidate.parent / "new.isa.json"
    backup = candidate.parent / "previous.isa.json"
    staged.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    previous = sidecar.is_file()
    if previous:
        sidecar.replace(backup)
    try:
        staged.replace(sidecar)
        try:
            candidate.replace(dest)
        except OSError:
            if not previous:
                sidecar.unlink(missing_ok=True)
            raise
    except OSError:
        if previous:
            backup.replace(sidecar)
        raise


def download_engine_for_host(
    dest: Path,
    *,
    version: str = "v0.7.4",
    isa: str = "auto",
    repo: str = DEFAULT_RELEASE_REPO,
    verify_sha256: bool = True,
    smoke_test: bool = True,
    opener: Any = None,
    smoke_runner: Any = None,
) -> dict[str, Any]:
    """Download the optimal prebuilt nexus-engine binary for this CPU with automatic fallback.

    Walks the ISA fallback chain (e.g. `avx512 -> avx2 -> avx -> sse42`). If a higher tier
    is unavailable on the release or fails the hardware `--list-devices` smoke test (e.g.
    illegal instruction on partial AVX-512 silicon), it automatically steps down cleanly.
    """
    caps = detect_cpu_capabilities()
    if isa == "auto":
        candidates = caps.fallback_chain
    else:
        candidates = isa_fallback_chain(isa)

    fetch = opener or urllib.request.urlopen
    run_smoke = smoke_runner or smoke_test_engine
    base_url = f"https://github.com/{repo}/releases/download/{version}"

    if smoke_test and not verify_sha256:
        raise RuntimeError("Cannot run a smoke test without checksum verification")
    sums: dict[str, str] = {}
    if verify_sha256:
        try:
            with fetch(f"{base_url}/SHA256SUMS.txt", timeout=30) as resp:
                sums = parse_sha256sums(resp.read().decode("utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Cannot read SHA256SUMS.txt; installation cancelled") from exc
        if not sums:
            raise RuntimeError("Empty SHA256SUMS.txt; installation cancelled")

    dest = Path(dest).expanduser().absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []

    for tier in candidates:
        asset = release_asset_name(tier, caps.os_name, caps.arch)
        if not asset:
            attempts.append({"tier": tier, "status": "no_prebuilt_asset_for_os"})
            continue
        expected_sha = sums.get(asset, "")
        if verify_sha256 and not re.fullmatch(r"[a-f0-9]{64}", expected_sha):
            raise RuntimeError(f"Missing or malformed SHA256 for {asset}; installation cancelled")
        with tempfile.TemporaryDirectory(prefix=".nexus-stage-", dir=dest.parent) as temp:
            # Keep the platform's executable suffix for the Windows probe.
            tmp_path = Path(temp) / asset
            try:
                with fetch(f"{base_url}/{asset}", timeout=120) as resp, tmp_path.open("wb") as stream:
                    for chunk in iter(lambda: resp.read(1 << 20), b""):
                        stream.write(chunk)
            except urllib.error.URLError as exc:
                attempts.append(
                    {"tier": tier, "asset": asset, "status": "download_failed", "error": str(exc)}
                )
                continue

            actual_sha = sha256_file(tmp_path)
            if verify_sha256 and actual_sha != expected_sha:
                raise RuntimeError(f"SHA256 mismatch for {asset}; installation cancelled")
            if os.name != "nt":
                tmp_path.chmod(0o755)
            if smoke_test:
                ok, detail = run_smoke(tmp_path)
                if not ok:
                    attempts.append(
                        {"tier": tier, "asset": asset, "status": "smoke_failed", "detail": detail}
                    )
                    continue

            meta = {
                "version": version,
                "repo": repo,
                "selected_tier": tier,
                "requested_isa": isa,
                "detected_tier": caps.tier,
                "asset": asset,
                "sha256": actual_sha,
                "sha256_verified": bool(verify_sha256),
                "smoke_tested": bool(smoke_test),
                "path": str(dest),
                "attempts": attempts,
            }
            _install_verified_pair(tmp_path, dest, meta)
            return meta

    raise RuntimeError(
        f"Failed to install a compatible nexus-engine binary for {caps.os_name}/{caps.arch} "
        f"(version={version}, candidates={list(candidates)}, attempts={attempts}). "
        f"Compile from source with `python start.py build --isa auto`."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect host CPU ISA capabilities for Nexus AI")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)
    caps = detect_cpu_capabilities()
    if args.json:
        print(json.dumps(caps.to_dict(), indent=2, ensure_ascii=False))
    else:
        enabled = [
            name
            for name in (
                "sse2",
                "sse3",
                "ssse3",
                "sse41",
                "sse42",
                "avx",
                "f16c",
                "fma",
                "avx2",
                "avx512f",
                "neon",
            )
            if getattr(caps, name)
        ]
        print(f"CPU Arch       : {caps.arch} ({caps.os_name})")
        print(f"ISA Flags      : {', '.join(enabled) or 'baseline'}")
        print(f"Selected Tier  : {caps.tier}")
        print(f"Fallback Chain : {' -> '.join(caps.fallback_chain)}")
        print(f"Release Asset  : {caps.release_asset or 'build from source (start.py build --isa auto)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
