"""Verify isolated CLI compact and positive in-session compaction on one pinned Nexus wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

GUIDE = "v0.7.4:docs/USAGE-GUIDE-RU.md#L133"
NS = "compact"
TARGET = "The code of Unit-C9 is Z8Q2."
RETAINED = "The status of Reactor Alpha is GREEN."
KEEP_QUESTION = "What is the status of Reactor Alpha?"
FORGOTTEN_QUESTION = "What is the code of Unit-C9?"
TABLES = tuple(f"{name}_{NS}.db" for name in ("facts", "intents", "tiered", "vectors", "working"))
PURGE_FIELDS = ("vector_purged", "evidence_purged")
ZERO = dict.fromkeys(PURGE_FIELDS, 0)
ONE = dict.fromkeys(PURGE_FIELDS, 1)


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


def number(value, expected):
    return type(value) is int and value == expected


def counts(stats, n):
    observed = {"facts": stats["fact_store"]["count"], "vectors": stats["vector_items"]}
    require(all(number(value, n) for value in observed.values()), "unexpected_active_counts")
    return observed


def purged(row, expected, stage):
    require(
        isinstance(row, dict) and all(number(row.get(k), v) for k, v in expected.items()),
        "unexpected_compact_count:" + stage,
    )


def retained(row, *, after_forget):
    prompt = row["prompt_context"]
    require(
        row["retrieved_value"] == "GREEN" and number(row["revision"], 2) and "GREEN" in prompt,
        "retained_fact_changed",
    )
    if after_forget:
        require("Z8Q2" not in prompt, "forgotten_fact_returned")


def forgotten(row):
    require(row["retrieved_value"] is None and "Z8Q2" not in row["prompt_context"], "forgotten_fact_returned")


def sealed_sqlite(folder, expected_texts):
    """Check only the closed synthetic DB. Immutable mode is safe here because sidecars are refused."""
    entries = {item.name: item for item in folder.iterdir()}
    require(
        set(entries) == set(TABLES) and all(p.is_file() and not p.is_symlink() for p in entries.values()),
        "unsealed_sqlite_fixture",
    )
    before = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in entries.items()}
    row = {"read_only": True, "integrity": {}}
    for name in TABLES:
        path = entries[name]
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            checks = [value for (value,) in db.execute("PRAGMA integrity_check")]
            row["integrity"][name] = checks
            require(checks == ["ok"], "sqlite_integrity:" + name)
            if name == f"vectors_{NS}.db":
                data = db.execute("SELECT text FROM vec_turns ORDER BY turn_id").fetchall()
                row["vector_rows"] = len(data)
                require(data == [(text,) for text in expected_texts], "sqlite_vector_rows")
    require(
        set(entries) == {path.name for path in folder.iterdir()}
        and all(
            hashlib.sha256(path.read_bytes()).hexdigest() == before[name] for name, path in entries.items()
        ),
        "sqlite_read_changed_fixture",
    )
    return row


def cli_case(run, exe, version, root, report):
    root.mkdir()
    folder = root / "База CLI"
    transcript = report["commands"] = []
    opened = report["sqlite"] = {}

    def invoke(label, *args):
        process = run(exe, root, *args)
        transcript.append(
            {
                "stage": label,
                "exit": process.returncode,
                "stdout": process.stdout.replace(str(root), "<synthetic>"),
                "stderr": process.stderr.replace(str(root), "<synthetic>"),
            }
        )
        require(process.returncode == 0, "cli_exit:" + label)
        return process.stdout

    def memory(stage, *args):
        raw = invoke(
            stage,
            "memory",
            "--save-dir",
            str(folder),
            "--namespace",
            NS,
            "--embed-provider",
            "hash_offline",
            "--no-bpcn",
            *args,
        )
        payload = json.loads(raw)
        require(isinstance(payload, dict), "cli_json:" + stage)
        return payload

    require(invoke("version", "--version").strip() == f"nexus {version}", "wrong_cli_version")
    for n, text in enumerate((TARGET, RETAINED), 1):
        output = memory(f"ingest_{n}", "ingest", "--text", text)
        require(output["status"] == "written", "ingest_failed")
        counts(output["stats"], n)
    opened["after_ingest"] = sealed_sqlite(folder, [TARGET, RETAINED])
    retained(memory("retained_before_forget", "ask-context", KEEP_QUESTION), after_forget=False)
    deletion = memory("forget", "forget", "Unit-C9")
    require(number(deletion["deleted_facts"], 1), "forget_failed")
    counts(deletion["stats"], 1)
    counts(memory("stats_before_compact", "stats"), 1)
    opened["after_forget_before_compact"] = sealed_sqlite(folder, [RETAINED])

    # The writer has already closed. 0/0 is the expected no-op, not the positive purge.
    report["first_compact"] = memory("fresh_process_compact", "compact")
    purged(report["first_compact"], ZERO, "fresh_process")
    report["repeat_compact"] = memory("fresh_process_repeat", "compact")
    purged(report["repeat_compact"], ZERO, "fresh_process_repeat")
    report["reopened_counts"] = counts(memory("stats_after_compact", "stats"), 1)
    retained(memory("retained_after_reopen", "ask-context", KEEP_QUESTION), after_forget=True)
    forgotten(memory("forgotten_after_reopen", "ask-context", FORGOTTEN_QUESTION))
    opened["after_compact_and_reopen"] = sealed_sqlite(folder, [RETAINED])


def context(mem, query):
    result = mem.ask_context(query)
    return {
        "mode": result.mode,
        "retrieved_value": result.retrieved_value,
        "revision": result.revision,
        "prompt_context": result.prompt_context,
    }


def session_case(memory_type, folder, report):
    def open_store():
        return memory_type(save_dir=folder, namespace=NS, embed_provider="hash_offline", use_bpcn=False)

    with open_store() as mem:
        report["ingest"] = mem.ingest_many([TARGET, RETAINED])
        require(report["ingest"] == ["written", "written"], "ingest_failed")
        report["loaded_counts"] = counts(mem.stats(), 2)
        report["retained_before_forget"] = context(mem, KEEP_QUESTION)
        retained(report["retained_before_forget"], after_forget=False)
        report["deleted_facts"] = mem.forget_entity("Unit-C9")
        require(number(report["deleted_facts"], 1), "forget_failed")
        report["before_compact_counts"] = counts(mem.stats(), 1)
        report["first_compact"] = mem.compact()
        purged(report["first_compact"], ONE, "same_live_session")
        report["after_compact_counts"] = counts(mem.stats(), 1)
        report["repeat_compact"] = mem.compact()
        purged(report["repeat_compact"], ZERO, "same_live_session_repeat")
        report["retained_after_compact"] = context(mem, KEEP_QUESTION)
        retained(report["retained_after_compact"], after_forget=True)
        report["forgotten_after_compact"] = context(mem, FORGOTTEN_QUESTION)
        forgotten(report["forgotten_after_compact"])

    report["sqlite_after_close"] = sealed_sqlite(folder, [RETAINED])
    with open_store() as mem:
        report["after_reopen_counts"] = counts(mem.stats(), 1)
        report["compact_after_reopen"] = mem.compact()
        purged(report["compact_after_reopen"], ZERO, "after_reopen")
        report["retained_after_reopen"] = context(mem, KEEP_QUESTION)
        retained(report["retained_after_reopen"], after_forget=True)
        report["forgotten_after_reopen"] = context(mem, FORGOTTEN_QUESTION)
        forgotten(report["forgotten_after_reopen"])
    report["sqlite_after_reopen"] = sealed_sqlite(folder, [RETAINED])


def checked(func, *args):
    report = {}
    try:
        func(*args, report)
        report["result"] = "PASS"
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        report.update(result="FAIL", reason=str(exc) if type(exc) is ValueError else type(exc).__name__)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    report = {
        "gate": "T-A-PARITY-COMPACT",
        "source": GUIDE,
        "synthetic": True,
        "wheel_sha256": args.sha256,
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "result": "NOT RUN",
    }
    try:
        installed_cli, run = load_cli_probe()
        exe, version, report["payload_files"] = installed_cli(args.wheel, args.sha256)
        report["version"] = version
        import nexus_simple

        dist = metadata.distribution("nexus_simple")
        require(
            nexus_simple.__version__ == version
            and Path(nexus_simple.__file__).resolve()
            == Path(dist.locate_file("nexus_simple/__init__.py")).resolve(),
            "unexpected_import",
        )
        with tempfile.TemporaryDirectory(prefix="titan-compact-parity-") as work:
            root = Path(work)
            cli = report["cli"] = checked(cli_case, run, exe, version, root / "CLI")
            api = report["live_session"] = checked(session_case, nexus_simple.NexusMemory, root / "API")
        report["result"] = "PASS" if cli["result"] == api["result"] == "PASS" else "FAIL"
    except (ValueError, KeyError, ImportError, OSError, zipfile.BadZipFile) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "NOT RUN": 3}[report["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
