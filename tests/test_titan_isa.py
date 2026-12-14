"""Static Linux CPU profile admission. No real worker needed for these tests."""

from __future__ import annotations

import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_simple import _titan_isa as policy
from nexus_simple.cpu_isa import cmake_flags_for_isa

ROOT = Path(__file__).resolve().parents[1]
BASE = frozenset(["sse2", "pni", "ssse3", "sse4_1", "sse4_2", "popcnt"])
AVX = BASE | {"avx", "xsave"}
AVX2 = AVX | {"avx2", "f16c", "fma", "bmi2"}
AVX512 = AVX2 | {"avx512f", "avx512cd", "avx512vl", "avx512dq", "avx512bw"}
HOSTS = {"sse42": BASE, "avx": AVX, "avx2": AVX2, "avx512": AVX512}
OPTIONS = frozenset(
    [
        "SSE42",
        "BMI2",
        "FMA",
        "F16C",
        "AVX",
        "AVX2",
        "AVX512",
        "NATIVE",
        "AVX_VNNI",
        "AVX512_VBMI",
        "AVX512_VNNI",
        "AVX512_BF16",
        "AMX_TILE",
        "AMX_INT8",
        "AMX_BF16",
    ]
)


def snapshot(*sets):
    return "\n\n".join(f"processor\t: {i}\nflags\t: {' '.join(sorted(bits))}" for i, bits in enumerate(sets))


def plan(tier, text):
    return policy.plan(tier, system="Linux", machine="x86_64", run_tests=True, read_cpuinfo=lambda: text)


@pytest.mark.parametrize("tier", HOSTS)
def test_complete_profile_and_intersection(tier):
    need = HOSTS[tier]
    flags = plan(tier, snapshot(AVX512, need))
    assert flags == plan(tier, snapshot(need, AVX512))
    assert flags == plan(tier, snapshot(need - {"pni"} | {"sse3"}))
    assert set(cmake_flags_for_isa(tier)) <= set(flags)
    keys = [s.partition("=")[0] for s in flags if s.startswith("-DGGML_")]
    assert len(keys) == len(OPTIONS)
    assert set(keys) == {"-DGGML_" + name for name in OPTIONS}
    assert f"-DNEXUS_TITAN_ISA={tier}" in flags
    expected = {"SSE42"}
    if tier != "sse42":
        expected.add("AVX")
    if tier in ("avx2", "avx512"):
        expected.update(("AVX2", "FMA", "F16C", "BMI2"))
    if tier == "avx512":
        expected.add("AVX512")
    assert {s for s in flags if s.startswith("-DGGML_") and s.endswith("=ON")} == {
        "-DGGML_" + name + "=ON" for name in expected
    }


@pytest.mark.parametrize("tier,bit", [(t, flag) for t, bits in HOSTS.items() for flag in sorted(bits)])
def test_every_missing_requirement_blocks_even_if_only_one_cpu_lacks_it(tier, bit):
    for text in (snapshot(AVX512, HOSTS[tier] - {bit}), snapshot(HOSTS[tier] - {bit}, AVX512)):
        with pytest.raises(ValueError, match=bit):
            plan(tier, text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "flags: sse4_2",
        "processor: 0",
        snapshot(BASE) + "\nflags: sse4_2",
        snapshot(BASE) + "\n\nprocessor: 1",
        snapshot(BASE) + "\n\n" + snapshot(BASE),
        snapshot(BASE).replace("0", "x"),
        snapshot(BASE).replace("sse4_2", "sse4_20"),
    ],
)
def test_unknown_or_ambiguous_snapshot(text):
    with pytest.raises(ValueError, match="CPU"):
        plan("sse42", text)


def missing():
    raise OSError("no CPU information")


@pytest.mark.parametrize("tier", HOSTS)
def test_no_probe_for_compile_only_but_no_implicit_skip(tier):
    kwargs = {"system": "Linux", "machine": "x86_64", "read_cpuinfo": missing}
    flags = policy.plan(tier, run_tests=False, **kwargs)
    assert flags == plan(tier, snapshot(HOSTS[tier]))
    with pytest.raises(ValueError, match="CPU"):
        policy.plan(tier, run_tests=True, **kwargs)


@pytest.mark.parametrize("tier", ["", "auto", "native", "avx512f", " avx2", "SSE42"])
def test_explicit_canonical_isa_only(tier):
    with pytest.raises(ValueError, match="requires --isa sse42"):
        policy.plan(tier, system="Linux", machine="x86_64", run_tests=False, read_cpuinfo=missing)


@pytest.mark.parametrize("system,machine", [("Windows", "ARM64"), ("Linux", "aarch64"), ("Darwin", "x86_64")])
def test_unsupported_platform(system, machine):
    with pytest.raises(ValueError, match="x86_64"):
        policy.plan("sse42", system=system, machine=machine, run_tests=False, read_cpuinfo=missing)


@pytest.mark.parametrize("tier", HOSTS)
def test_windows_x64_profile_and_admission(tier):
    flags = policy.plan(
        tier,
        system="Windows",
        machine="AMD64",
        run_tests=True,
        read_cpuinfo=missing,
        read_windows=lambda: set(HOSTS[tier]),
    )
    assert flags == plan(tier, snapshot(HOSTS[tier]))
    with pytest.raises(ValueError, match="CPU"):
        policy.plan(
            tier,
            system="Windows",
            machine="AMD64",
            run_tests=True,
            read_cpuinfo=missing,
            read_windows=set,
        )
    flags_only = policy.plan(
        tier, system="Windows", machine="AMD64", run_tests=False, read_cpuinfo=missing, read_windows=set
    )
    assert flags_only == flags


@pytest.mark.parametrize("tier", HOSTS)
def test_entry_point_selects_profile_and_respects_build_only(tier, tmp_path, monkeypatch, capsys):
    entry = runpy.run_path(str(ROOT / "start.py"))["build"]
    calls = []
    folder = tmp_path / "new"
    args = SimpleNamespace(isa=tier, titan_cpu=True, jobs=1, skip_tests=False, build_dir=folder)
    monkeypatch.setattr(policy.platform, "system", lambda: "Linux")
    monkeypatch.setattr(policy.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(policy, "read_host", missing)
    # Keep the simulated Linux runner local to start.py, including on Windows.
    monkeypatch.setitem(entry.__globals__, "os", SimpleNamespace(name="posix"))

    def simulate(argv, **kwargs):
        assert kwargs["check"]
        assert kwargs["env"] is None
        calls.append(argv)
        if argv[:2] == ["cmake", "--build"]:
            out = folder / "bin"
            out.mkdir(parents=True, exist_ok=True)
            for name in ("nexus-engine", "nexus-engine.exe", "nexus-engine-titan"):
                (out / name).touch()

    monkeypatch.setattr(subprocess, "run", simulate)
    with pytest.raises(ValueError, match="CPU"):
        entry(args)
    assert not calls and not folder.exists()
    args.skip_tests = True
    entry(args)
    assert [cmd[0] for cmd in calls] == ["cmake", "cmake"]
    assert f"-DNEXUS_TITAN_ISA={tier}" in calls[0]
    assert "build-only" in capsys.readouterr().out
    calls.clear()
    args.skip_tests = False
    monkeypatch.setattr(policy, "read_host", lambda: snapshot(HOSTS[tier]))
    entry(args)
    assert [cmd[0] for cmd in calls] == ["cmake", "cmake", "ctest"]
    assert "--no-tests=error" in calls[2]
