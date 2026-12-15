"""Diagnose freshness of the public retrieval field, independently of the benchmark's substring hit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "benchmarks/repro/run.py"
CORPUS_SHA256 = "3db9ab137d601506b5c6da3d2478e9919c39a6db88b2a4f8858fb05fafd79712"
PRIOR = "73 mhz"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def corpus():
    """Read the repository fixture as data, without executing the runner or importing a local package."""
    nodes = ast.parse(FIXTURE.read_text(encoding="utf-8")).body
    data = {
        node.target.id: ast.literal_eval(node.value)
        for node in nodes
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in {"FACTS", "QUERIES"}
    }
    facts, questions = data.get("FACTS"), data.get("QUERIES")
    raw = json.dumps([facts, questions], ensure_ascii=False).encode()
    require(hashlib.sha256(raw).hexdigest() == CORPUS_SHA256, "corpus_changed")
    return facts, *questions[0]


def installation(wheel, pin):
    require(
        sys.flags.isolated and sys.flags.dont_write_bytecode and sys.prefix != sys.base_prefix,
        "use_venv_python_-IB",
    )
    require(wheel.is_file() and wheel.suffix == ".whl", "wheel_required")
    raw = wheel.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wheel_hash_mismatch")
    dist = metadata.distribution("nexus_simple")
    installed = Path(dist.locate_file("")).resolve()
    require(installed.is_relative_to(Path(sys.prefix).resolve()), "wrong_environment")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        meta = f"nexus_simple-{dist.version}.dist-info/METADATA"
        require(meta in names and len(names) == len(set(names)), "wheel_metadata")
        payload = [p for p in names if ".dist-info/" not in p]
        require("nexus_simple/__init__.py" in payload, "wrong_wheel")
        for name in [meta, *payload]:
            path = (installed / name).resolve()
            require(
                path.is_relative_to(installed) and path.is_file() and path.read_bytes() == archive.read(name),
                "installation_mismatch",
            )
    import nexus_simple

    require(
        Path(nexus_simple.__file__).resolve() == installed / "nexus_simple/__init__.py"
        and nexus_simple.__version__ == dist.version,
        "unexpected_import",
    )
    return nexus_simple.NexusMemory, dist.version, len(payload)


def inspect(memory_type, facts, question, expected):
    with (
        tempfile.TemporaryDirectory(prefix="nexus-freshness-") as work,
        memory_type(
            save_dir=Path(work) / "memory", namespace="repro_0", embed_provider="hash_offline"
        ) as memory,
    ):
        memory.ingest_many(facts)
        result = memory.ask_context_dynamic(question)
        row = result["context"]
        raw = json.dumps(result, ensure_ascii=False, default=str)
        return {
            "facts": len(facts),
            "mode": row.mode,
            "retrieved_value": row.retrieved_value,
            "revision": row.revision,
            "benchmark_hit": expected in raw.lower(),
            "prompt_has_prior": bool(re.search(r"(?<![\w.,])73\s+mhz\b", row.prompt_context, re.IGNORECASE)),
            "prompt_has_current": bool(
                re.search(r"(?<![\w.,])91\s+mhz\b", row.prompt_context, re.IGNORECASE)
            ),
            "serialized_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "bpcn_gate": result["bpcn_gate"],
        }


def normalized(value):
    return " ".join(value.casefold().split()) if isinstance(value, str) else ""


def diagnose(memory_type):
    facts, question, expected = corpus()
    prior = inspect(memory_type, facts[:1], question, expected)
    current = inspect(memory_type, facts, question, expected)
    issues = []
    if normalized(prior["retrieved_value"]) != PRIOR or not prior["prompt_has_prior"]:
        issues.append("initial_value_not_reproduced")
    if not current["prompt_has_current"]:
        issues.append("current_value_missing_in_prompt")
    direct = normalized(current["retrieved_value"])
    if direct != expected:
        issues.append("stale_direct_value" if direct == PRIOR else "missing_or_wrong_direct_value")
    return {
        "result": "FAIL" if issues else "PASS",
        "issues": issues,
        "question": question,
        "expected": expected,
        "initial": prior,
        "current": current,
        "direct_value_current": direct == expected,
        "same_revision": current["revision"] == prior["revision"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    report = {
        "gate": "T-A-RETRIEVAL-FRESHNESS",
        "wheel_sha256": args.sha256,
        "corpus_sha256": CORPUS_SHA256,
        "utc": datetime.now(timezone.utc).isoformat(),
        "result": "NOT RUN",
        "python": sys.version.split()[0],
    }
    try:
        memory, report["version"], report["payload_files"] = installation(args.wheel, args.sha256)
        report.update(diagnose(memory))
    except (
        ValueError,
        KeyError,
        ImportError,
        OSError,
        AttributeError,
        RuntimeError,
        TypeError,
        SyntaxError,
        zipfile.BadZipFile,
    ) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(report, sort_keys=True, default=str))
    return {"PASS": 0, "FAIL": 1, "NOT RUN": 3}[report["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
