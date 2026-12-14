"""Admission for the opt-in Linux x86-64 build. Not a binary auto-selector."""

from __future__ import annotations

import platform
import re
from collections.abc import Callable
from pathlib import Path

_BASE = frozenset({"sse2", "pni", "ssse3", "sse4_1", "sse4_2", "popcnt"})
_AVX = _BASE | {"xsave", "avx"}
_AVX2 = _AVX | {"avx2", "fma", "f16c", "bmi2"}
_AVX512 = _AVX2 | {"avx512f", "avx512cd", "avx512dq", "avx512bw", "avx512vl"}
_NEEDS = {"sse42": _BASE, "avx": _AVX, "avx2": _AVX2, "avx512": _AVX512}
# Always state every switch so an older CMake cache cannot promote a lower tier.
_GGML = {
    "SSE42": "sse4_2",
    "AVX": "avx",
    "AVX2": "avx2",
    "FMA": "fma",
    "F16C": "f16c",
    "BMI2": "bmi2",
    "AVX512": "avx512f",
}
_DISABLED = (
    "NATIVE",
    "AVX_VNNI",
    "AVX512_VBMI",
    "AVX512_VNNI",
    "AVX512_BF16",
    "AMX_TILE",
    "AMX_INT8",
    "AMX_BF16",
)


def read_host() -> str:
    return Path("/proc/cpuinfo").read_text(encoding="utf-8")


def _common_flags(text: str) -> set[str]:
    """Reject an incomplete or ambiguous snapshot, not just a missing ISA bit."""
    seen: set[int] = set()
    common: set[str] | None = None
    for block in re.split(r"\n[ \t]*\n", text.strip()):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, _, value = line.partition(":")
            key = key.strip().lower()
            if key not in {"processor", "flags"}:
                continue
            if key in fields:
                raise ValueError(f"Titan CPU snapshot has duplicate {key}")
            fields[key] = value.strip()
        identity = fields.get("processor", "")
        if not re.fullmatch(r"[0-9]{1,10}", identity) or int(identity) in seen:
            raise ValueError("Titan CPU snapshot has unknown or duplicate processor")
        seen.add(int(identity))
        flags = set(fields.get("flags", "").lower().split())
        if not flags:
            raise ValueError(f"Titan CPU {identity} has no flags")
        if "sse3" in flags:
            flags.add("pni")
        common = flags if common is None else common & flags
    return common or set()


def plan(
    tier: str, *, system: str, machine: str, run_tests: bool, read_cpuinfo: Callable[[], str]
) -> tuple[str, ...]:
    """Select a complete profile or refuse before any target code runs."""
    if tier not in _NEEDS:
        raise ValueError("--titan-cpu requires --isa sse42, avx, avx2 or avx512")
    if system != "Linux" or machine.lower() not in {"x86_64", "amd64"}:
        raise ValueError("--titan-cpu requires Linux x86_64 and GCC")
    required = _NEEDS[tier]
    if run_tests:
        try:
            snapshot = read_cpuinfo()
        except (OSError, UnicodeError) as exc:
            raise ValueError("Cannot verify Titan CPU capabilities") from exc
        missing = required - _common_flags(snapshot)
        if missing:
            raise ValueError(f"Titan CPU cannot run {tier}: missing {', '.join(sorted(missing))}")
    return (
        f"-DNEXUS_TITAN_ISA={tier}",
        *(f"-DGGML_{key}={'ON' if flag in required else 'OFF'}" for key, flag in _GGML.items()),
        *(f"-DGGML_{key}=OFF" for key in _DISABLED),
    )


def build_flags(tier: str, *, skip_tests: bool) -> tuple[str, ...]:
    return plan(
        tier,
        system=platform.system(),
        machine=platform.machine(),
        run_tests=not skip_tests,
        read_cpuinfo=read_host,
    )
