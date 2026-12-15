"""Verify the documented local NexusMemory CLI workflow on one installed, pinned wheel."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

GUIDE = "v0.7.4:docs/USAGE-GUIDE-RU.md §4"
TARGET = "КиберМаяк"
TARGET_VALUE = "янтарно-голубой"
TARGET_QUESTION = "Какой луч у КиберМаяка?"
RETAINED_VALUE = "лазурно-серый"
RETAINED_QUESTION = "Какой цвет у Термомодуля?"
FIXTURE = f"remember Термомодуль|цвет|{RETAINED_VALUE}\n"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def installed_cli(wheel, pin):
    """Use only the selected wheel, environment and console entry point."""
    require(
        sys.flags.isolated and sys.flags.dont_write_bytecode and sys.prefix != sys.base_prefix,
        "use_venv_python_-IB",
    )
    require(wheel.is_file() and wheel.suffix == ".whl", "wheel_required")
    raw = wheel.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wheel_hash_mismatch")
    dist = metadata.distribution("nexus_simple")
    prefix = Path(sys.prefix).resolve()
    installed = Path(dist.locate_file("")).resolve()
    require(installed.is_relative_to(prefix), "wrong_environment")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        meta = f"nexus_simple-{dist.version}.dist-info/METADATA"
        payload = [p for p in names if ".dist-info/" not in p]
        require(meta in names and len(names) == len(set(names)), "wheel_metadata")
        require("nexus_simple/nexus_cli.py" in payload, "wrong_wheel")
        for name in [meta, *payload]:
            path = (installed / name).resolve()
            require(
                path.is_relative_to(installed) and path.is_file() and path.read_bytes() == archive.read(name),
                "installation_mismatch",
            )
    require(
        any(
            entry.group == "console_scripts"
            and entry.name == "nexus"
            and entry.value == "nexus_simple.nexus_cli:main"
            for entry in dist.entry_points
        ),
        "wheel_console_script",
    )
    exe = Path(sysconfig.get_path("scripts")) / ("nexus.exe" if os.name == "nt" else "nexus")
    require(exe.is_file() and exe.resolve().is_relative_to(prefix), "installed_console_script")
    return exe, dist.version, len(payload)


def run(exe, work, *args):
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
    env.update(
        HOME=str(work),
        USERPROFILE=str(work),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(
        [str(exe), *args],
        cwd=work,
        env=env,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=30,
    )


def observed(data):
    summary = {k: data[k] for k in ("status", "entity", "deleted_facts", "mode", "revision") if k in data}
    stats = data.get("stats", data)
    if isinstance(stats, dict):
        if isinstance(stats.get("fact_store"), dict) and "count" in stats["fact_store"]:
            summary["facts"] = stats["fact_store"]["count"]
        if "vector_items" in stats:
            summary["vectors"] = stats["vector_items"]
    prompt = data.get("prompt_context")
    if isinstance(prompt, str):
        summary.update(
            target_in_prompt=TARGET_VALUE in prompt.casefold(),
            retained_in_prompt=RETAINED_VALUE in prompt.casefold(),
        )
    if "retrieved_value" in data and (
        data["retrieved_value"] is None or isinstance(data["retrieved_value"], str)
    ):
        summary["retrieved_value"] = data["retrieved_value"]
        summary["target_in_direct"] = TARGET_VALUE in (data["retrieved_value"] or "").casefold()
    return summary


def step(exe, work, name, args, expected):
    row = {"step": name, "expected": expected, "result": "FAIL"}
    try:
        proc = run(
            exe,
            work,
            "memory",
            "--save-dir",
            str(work / "Тестовые данные"),
            "--namespace",
            "parity",
            "--embed-provider",
            "hash_offline",
            "--no-bpcn",
            *args,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        return dict(row, reason=type(exc).__name__)
    row["exit"] = proc.returncode
    if proc.returncode != 0:
        return dict(row, reason="cli_exit", stderr=proc.stderr.replace(str(work), "<synthetic>")[-2000:])
    try:
        data = json.loads(proc.stdout)
        require(isinstance(data, dict), "not_an_object")
    except ValueError:
        return dict(row, reason="cli_json")
    actual = row["observed"] = observed(data)
    failed = [
        key
        for key, value in expected.items()
        if key not in actual or type(actual[key]) is not type(value) or actual[key] != value
    ]
    if failed:
        return dict(row, reason="unexpected_result", failed_fields=failed)
    return dict(row, result="PASS")


def workflow(exe, version, work):
    version_check = run(exe, work, "--version")
    require(
        version_check.returncode == 0 and version_check.stdout.strip() == f"nexus {version}",
        "wrong_cli_version",
    )
    source = work / "Документ факта.txt"
    source.write_bytes(FIXTURE.encode("utf-8"))
    counters = tuple({"facts": n, "vectors": n} for n in range(3))
    no_target = {"target_in_prompt": False, "target_in_direct": False}
    cases = (
        ("empty_stats", ["stats"], counters[0]),
        (
            "ingest_text",
            ["ingest", "--text", f"remember {TARGET}|луч|{TARGET_VALUE}"],
            dict(counters[1], status="written"),
        ),
        ("ingest_file", ["ingest", "--file", str(source)], dict(counters[2], status="written")),
        ("reopen_before_forget", ["stats"], counters[2]),
        ("ask_target", ["ask-context", TARGET_QUESTION], {"target_in_prompt": True}),
        ("ask_retained", ["ask-context", RETAINED_QUESTION], {"retained_in_prompt": True}),
        ("forget", ["forget", TARGET], dict(counters[1], deleted_facts=1, entity=TARGET)),
        ("reopen_after_forget", ["stats"], counters[1]),
        ("ask_deleted", ["ask-context", TARGET_QUESTION], no_target),
        (
            "ask_retained_after_forget",
            ["ask-context", RETAINED_QUESTION],
            dict(no_target, retained_in_prompt=True),
        ),
        ("retry_forget", ["forget", TARGET], dict(counters[1], deleted_facts=0, entity=TARGET)),
        ("reopen_after_retry", ["stats"], counters[1]),
    )
    report = [step(exe, work, name, args, expected) for name, args, expected in cases]
    report.append(
        {
            "step": "input_unchanged",
            "result": "PASS"
            if source.is_file() and source.read_bytes() == FIXTURE.encode("utf-8")
            else "FAIL",
        }
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    report = {
        "gate": "T-A-PARITY-MEMORY",
        "source": GUIDE,
        "synthetic": True,
        "wheel_sha256": args.sha256,
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "result": "NOT RUN",
    }
    try:
        exe, report["version"], report["payload_files"] = installed_cli(args.wheel, args.sha256)
        with tempfile.TemporaryDirectory(prefix="titan-memory-cli-") as work:
            records = workflow(exe, report["version"], Path(work))
        report["stages"] = records
        report["result"] = "PASS" if all(row["result"] == "PASS" for row in records) else "FAIL"
    except (
        ValueError,
        KeyError,
        ImportError,
        OSError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(report, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "NOT RUN": 3}[report["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
