"""Verify the offline ISA checker without downloading assets or launching native workers."""

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_simple import cpu_isa
from nexus_simple.nexus_cli import build_parser
from scripts import verify_titan_isa as gate


def test_policy_keeps_explicit_parse_and_synthetic_fallback_distinct():
    report = gate.policy(cpu_isa, build_parser())
    assert report["explicit_choices_parse_only"] == ["auto", *gate.CHAIN]
    assert report["synthetic"]["avx512f_without_full_set"]["tier"] == "avx2"
    assert report["synthetic"]["avx2_without_fma"]["chain"] == ("avx", "sse42")
    empty = report["synthetic"]["no_flags_label_is_not_admission"]
    assert empty["tier"] == "sse42" and not empty["sse42_flag"]


def test_missing_explicit_profile_is_not_a_pass():
    parser = argparse.ArgumentParser()
    dl = parser.add_subparsers(dest="command").add_parser("download-engine")
    dl.add_argument("--isa", choices=["auto", "sse42"])
    with pytest.raises(ValueError, match="explicit_profile_parse:avx512"):
        gate.policy(cpu_isa, parser)


def test_policy_rejects_an_invalid_name_that_is_silently_coerced(monkeypatch):
    monkeypatch.setattr(
        cpu_isa,
        "isa_fallback_chain",
        lambda *args: gate.CHAIN[gate.CHAIN.index(args[0]) :] if args[0] in gate.CHAIN else ("sse42",),
    )
    with pytest.raises(ValueError, match="invalid_tier_accepted"):
        gate.policy(cpu_isa, build_parser())


def test_independent_host_report_checks_all_affinity_cpu_rows_not_only_first(monkeypatch):
    cpuinfo = "processor: 0\nflags: sse4_2 avx\n\nprocessor: 1\nflags: sse4_2\n"
    monkeypatch.setattr(gate.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: cpuinfo)
    state = gate.linux_visible_flags("avx")
    assert state["flag_rows"] == state["affinity_cpu_count"] == 2
    assert not state["reported_all_profile_flags"] and state["native_execution"] == "NOT RUN"
    assert gate.linux_visible_flags("sse42")["reported_all_profile_flags"]


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import socket; socket.socket()", "socket."),
        ("from pathlib import Path; Path('bad').touch()", "file writes"),
        ("import subprocess, sys; subprocess.run([sys.executable, '--version'], check=True)", "subprocess"),
    ],
)
def test_guard_refuses_network_file_writes_and_child_launch(tmp_path, code, reason):
    app = tmp_path / "synthetic-entrypoint.py"
    app.write_text(code, encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, "-IB", "-c", gate.GUARDED, "console", str(app)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        encoding="utf-8",
        timeout=10,
    )
    assert checked.returncode == 1 and f"ISA smoke forbids {reason}" in checked.stderr
    assert {p.name for p in tmp_path.iterdir()} == {app.name}


def test_failed_module_exit_keeps_partial_command_transcript(tmp_path):
    transcript = [
        SimpleNamespace(returncode=0, stdout="nexus 0.8.41\n", stderr=""),
        SimpleNamespace(returncode=2, stdout="", stderr="missing JSON module route"),
    ]

    def run(*args):
        return transcript.pop(0)

    report = {}
    with pytest.raises(ValueError, match="exit:python -m nexus_simple.cpu_isa --json"):
        gate.smoke(run, "nexus", "0.8.41", tmp_path, report)
    assert [r["exit"] for r in report["commands"]] == [0, 2]


def test_nonlinux_is_not_an_installed_linux_pass(monkeypatch, capsys):
    monkeypatch.setattr(gate.platform, "system", lambda: "Windows")
    assert gate.main(["--wheel", "fake.whl", "--sha256", "0" * 64]) == 3
    assert '"result": "NOT RUN"' in capsys.readouterr().out
