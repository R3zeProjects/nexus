"""Verify installed Linux x86-64 ISA reporting, profile parsing and fallback policy without native execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

CHAIN = ("avx512", "avx2", "avx", "sse42")
REQUIRED = {
    "sse42": {"sse4_2"},
    "avx": {"sse4_2", "avx"},
    "avx2": {"sse4_2", "avx", "avx2", "fma", "f16c"},
    "avx512": {
        "sse4_2",
        "avx",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512cd",
        "avx512bw",
        "avx512dq",
        "avx512vl",
    },
}
INVALID = "not-a-tier"

# The same module or installed console wrapper runs, but a regression may not
# download anything, spawn a native binary or create files in the subprocess.
GUARDED = """
import os, runpy, sys

def refuse(event, args):
    if event == 'open':
        flags = args[2]
        if flags is not None and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            raise PermissionError('ISA smoke forbids file writes')
    if event.startswith('socket.') or event in {
        'subprocess.Popen', 'os.exec', 'os.posix_spawn', 'os.spawn', 'os.system', 'os.fork', 'os.forkpty',
        'os.mkdir', 'os.rmdir', 'os.remove', 'os.rename', 'os.symlink', 'os.link', 'os.truncate',
    }:
        raise PermissionError('ISA smoke forbids ' + event)

sys.addaudithook(refuse)
kind, target = sys.argv[1:3]
sys.argv = [target, *sys.argv[3:]]
if kind == 'console':
    runpy.run_path(target, run_name='__main__')
else:
    runpy.run_module(target, run_name='__main__', alter_sys=True)
"""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_cli_probe():
    # Resolve exact source without changing the import path or creating bytecode.
    source = Path(__file__).resolve().with_name("_titan_cli_probe.py")
    require(not source.is_symlink() and source.is_file(), "cli_helper_not_regular")
    scope = {"__name__": "_titan_cli_probe", "__file__": str(source)}
    try:
        exec(compile(source.read_bytes(), str(source), "exec", dont_inherit=True), scope)
    except SyntaxError as exc:
        raise ValueError("cli_helper_invalid") from exc
    return scope["installed_cli"], scope["run"]


def linux_visible_flags(tier):
    """See what the Linux kernel reports, never infer that machine code ran."""
    allowed = os.sched_getaffinity(0)
    info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    fields = {}
    model = None
    for block in info.split("\n\n"):
        row = {
            key.strip(): value.strip()
            for line in block.splitlines()
            for key, sep, value in (line.partition(":"),)
            if sep
        }
        index = row.get("processor", "")
        if index.isdigit() and int(index) in allowed:
            fields[int(index)] = set(row.get("flags", "").split())
            model = row.get("model name", model)
    required = REQUIRED[tier]
    return {
        "source": "Linux /proc/cpuinfo + sched_getaffinity",
        "model": model,
        "affinity_cpu_count": len(allowed),
        "flag_rows": len(fields),
        "reported_all_profile_flags": fields.keys() == allowed
        and bool(fields)
        and all(required <= flags for flags in fields.values()),
        "native_execution": "NOT RUN",
    }


def policy(api, parser):
    base = {"sse42": True}
    avx = dict(base, avx=True)
    avx2 = dict(avx, avx2=True, fma=True, f16c=True)
    inputs = (
        ("complete_avx512", dict(avx2, avx512f=True, avx512_full=True), "avx512"),
        ("avx512f_without_full_set", dict(avx2, avx512f=True), "avx2"),
        ("complete_avx2", avx2, "avx2"),
        ("avx2_without_fma", dict(avx2, fma=False), "avx"),
        ("avx2_without_f16c", dict(avx2, f16c=False), "avx"),
        ("avx_only", avx, "avx"),
        ("sse42_only", base, "sse42"),
        ("no_flags_label_is_not_admission", {}, "sse42"),
    )
    cases = {}
    for case, flags, expected in inputs:
        caps = api.detect_cpu_capabilities(os_name="Linux", machine="x86_64", flags_override=flags)
        suffix = CHAIN[CHAIN.index(expected) :]
        require(caps.tier == expected and caps.fallback_chain == suffix, "synthetic_fallback:" + case)
        require(caps.release_asset == "nexus-engine-linux-x86_64-" + expected, "synthetic_asset:" + case)
        if not flags:
            require(not caps.sse42, "unsupported_baseline_misreported")
        cases[case] = {
            "flags": flags,
            "tier": caps.tier,
            "chain": caps.fallback_chain,
            "asset_name": caps.release_asset,
            "sse42_flag": caps.sse42,
        }
    accepted = []
    for tier in ("auto", *CHAIN):
        try:
            args = parser.parse_args(["download-engine", "--isa", tier])
        except SystemExit as exc:
            raise ValueError("explicit_profile_parse:" + tier) from exc
        require(args.command == "download-engine" and args.isa == tier, "explicit_profile_parse")
        accepted.append(args.isa)
    try:
        api.isa_fallback_chain(INVALID)
    except ValueError:
        pass
    else:
        raise ValueError("invalid_tier_accepted")
    return {"synthetic": cases, "explicit_choices_parse_only": accepted, "unknown_profile_rejected": True}


def smoke(run, exe, version, root, report):
    commands = report["commands"] = []

    def invoke(label, kind, target, args, expected):
        process = run(Path(sys.executable), root, "-IB", "-c", GUARDED, kind, str(target), *args)
        commands.append({"command": label, "exit": process.returncode, "stderr": process.stderr})
        require(process.returncode == expected, "exit:" + label)
        require(not any(root.iterdir()), "probe_wrote_files:" + label)
        return process.stdout

    report["console_version"] = invoke("nexus --version", "console", exe, ["--version"], 0).strip()
    require(report["console_version"] == f"nexus {version}", "console_version")
    caps = report["module_report"] = json.loads(
        invoke("python -m nexus_simple.cpu_isa --json", "module", "nexus_simple.cpu_isa", ["--json"], 0)
    )
    doctor = json.loads(invoke("nexus doctor --json", "console", exe, ["doctor", "--json"], 0))
    report["doctor_report"] = {
        "cpu_isa": doctor["cpu_isa"],
        "version": doctor["nexus_version"],
        "worker_detected": doctor["nexus_engine_bin"] is not None,
    }
    require(doctor["nexus_version"] == version and doctor["cpu_isa"] == caps, "cli_disagreement")
    require(
        caps["arch"] == "x86_64" and caps["os_name"] == "linux" and caps["tier"] in CHAIN, "live_capabilities"
    )
    tier = caps["tier"]
    require(
        caps["fallback_chain"] == list(CHAIN[CHAIN.index(tier) :])
        and caps["release_asset"] == "nexus-engine-linux-x86_64-" + tier,
        "live_fallback",
    )
    report["host"] = linux_visible_flags(tier)
    help_text = report["download_help"] = invoke(
        "nexus download-engine --help", "console", exe, ["download-engine", "--help"], 0
    )
    require("--isa {" + ",".join(("auto", *CHAIN)) + "}" in help_text, "explicit_choices_not_in_help")
    invoke("nexus download-engine --isa not-a-tier", "console", exe, ["download-engine", "--isa", INVALID], 2)
    require("--isa" in commands[-1]["stderr"] and INVALID in commands[-1]["stderr"], "invalid_profile_error")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    report = {
        "gate": "T-A-PARITY-ISA",
        "source": "v0.7.4:docs/USAGE-GUIDE-RU.md §3",
        "wheel_sha256": args.sha256,
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "result": "NOT RUN",
        "download": "NOT RUN",
        "worker": "NOT RUN",
        "windows": "NOT RUN",
    }
    try:
        require(platform.system() == "Linux" and platform.machine() == "x86_64", "requires_linux_x86_64")
        installed_cli, run = load_cli_probe()
        exe, version, report["payload_files"] = installed_cli(args.wheel, args.sha256)
        report["version"] = version
    except (ValueError, KeyError, ImportError, OSError, zipfile.BadZipFile) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(json.dumps(report, sort_keys=True))
        return 3

    report["result"] = "FAIL"
    try:
        from nexus_simple import cpu_isa
        from nexus_simple.nexus_cli import build_parser

        source = Path(cpu_isa.__file__).resolve()
        require(source.is_relative_to(Path(sys.prefix).resolve()), "isa_import_origin")
        report["isa_module_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        report["policy"] = policy(cpu_isa, build_parser())
        with tempfile.TemporaryDirectory(prefix="titan-isa-parity-") as work:
            smoke(run, exe, version, Path(work), report)
        report["result"] = "PASS"
    except (
        ValueError,
        KeyError,
        AttributeError,
        ImportError,
        OSError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(report, sort_keys=True))
    return int(report["result"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
