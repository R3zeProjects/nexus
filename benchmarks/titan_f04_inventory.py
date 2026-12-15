"""Linux F04 control: individual P3 reads versus stronger P4 whole-ledger verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
V074 = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"
TITAN = "f7db2c23098a22391be06b67e9a9d3c3e38485cc"


def _prepare(path: Path, count: int) -> dict:
    from nexus_f04.archive import ColdArchive
    from nexus_f04.bridge import ArchiveBridge
    from nexus_f04.documents import Key, Material
    from nexus_f04.prepared import PreparedStore
    from nexus_f04.transfer import Omission, Scope, TransferPlan

    scope = Scope("demo", "owner", "g-1", "fixture")
    p2 = PreparedStore.create(path / "plans", scope)
    cold = ColdArchive.create(path / "originals.db", scope.namespace)
    pair = ArchiveBridge(p2, cold, expected_archive_id=cold.store_id, authority_revision=lambda: 1)

    def allow(q):
        return q.scope == scope

    entries = []
    digest = hashlib.sha256()
    for i in range(count):
        op = f"op-{i}"
        text = f"  Материал {i % 7} 🌒\r\n" * 8
        value = Material(Key(scope.namespace, scope.owner, f"doc-{i}", 1), "fixture", text)
        plan = TransferPlan(scope, op, (value, value))
        plan = plan.omit((Omission(plan.parts[1].key, f"skip-{i}"),))
        receipt = p2.prepare(plan, retain=True, check=allow)
        link = pair.save(op, receipt, retain=True, check=allow)
        entries.append((op, asdict(link)))
        digest.update(bytes.fromhex(plan.digest))
    data = {"entries": entries, "scope": asdict(scope), "prepared": p2.store_id, "archive": cold.store_id}
    (path / "pairs.json").write_text(json.dumps(data), encoding="utf-8")
    return {"plans_sha256": digest.hexdigest(), "expected": asdict(cold.audit(allowed=True))}


def _peak_rss_mib() -> float:
    # ru_maxrss may still reflect the parent process's peak from before exec.
    with Path("/proc/self/status").open(encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("Linux VmHWM is required for per-worker peak RSS")


def _worker(root: Path, path: Path, mode: str) -> dict:
    sys.path.insert(0, str(root))
    from nexus_f04 import bridge
    from nexus_f04.archive import ArchiveReceipt, ColdArchive
    from nexus_f04.bridge import ArchiveBridge, ArchiveLink
    from nexus_f04.documents import Seal
    from nexus_f04.prepared import PreparedReceipt, PreparedStore
    from nexus_f04.transfer import Scope

    if not Path(bridge.__file__).resolve().is_relative_to(root):
        raise RuntimeError("wrong F04 checkout")
    data = json.loads((path / "pairs.json").read_text(encoding="utf-8"))
    scope = Scope(**data["scope"])
    pair = ArchiveBridge(
        PreparedStore.open(path / "plans", scope, expected_store_id=data["prepared"]),
        ColdArchive.open(path / "originals.db", scope.namespace),
        expected_archive_id=data["archive"],
        authority_revision=lambda: 1,
    )
    pairs = []
    for op, link in data["entries"]:
        archived = link["archived"]
        archived["seal"] = Seal(**archived["seal"])
        pairs.append((op, ArchiveLink(PreparedReceipt(**link["prepared"]), ArchiveReceipt(**archived))))
    entries = tuple(pairs)

    def allow(q):
        return q.scope == scope

    if mode == "P4":
        from nexus_f04.inventory import verify_inventory

    start = time.perf_counter()
    before = time.process_time()
    if mode == "P4":
        result = verify_inventory(pair, entries, check=allow)
        batches = result.batches
        positions = result.positions
    else:
        batches = positions = 0
        for op, link in entries:
            plan = pair.load(op, link, check=allow)
            positions += len(plan.snapshot.positions)
            batches += 1
    return {
        "cpu_ms": 1000 * (time.process_time() - before),
        "wall_ms": 1000 * (time.perf_counter() - start),
        "peak_rss_mib": _peak_rss_mib(),
        "batches": batches,
        "positions": positions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v074", type=Path)
    parser.add_argument("--titan", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 32, 128])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux is required for RSS units")
    if args.worker:
        root, path, mode = args.worker
        print(json.dumps(_worker(Path(root), Path(path), mode)))
        return
    if not args.v074 or not args.titan or args.repeats < 1 or not all(1 <= n <= 1024 for n in args.counts):
        parser.error("provide both baselines, positive repeats and 1..1024 operations")
    roots = {"v0.7.4": args.v074.resolve(), "P3": args.titan.resolve(), "P4": ROOT}
    commits = {}
    for name, root in roots.items():
        git = ["git", "-C", str(root)]
        commits[name] = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output([*git, "status", "--porcelain", "--", "nexus_f04"]):
            parser.error(f"modified F04 sources in {root}")
    if commits["P3"] != TITAN or commits["v0.7.4"] != V074 or (args.v074 / "nexus_f04").exists():
        parser.error("wrong baselines")
    sys.path.insert(0, str(ROOT))
    env = dict(
        os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    report = {
        "commits": commits,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "v0.7.4": "N/A: nexus_f04 absent; no P2/P3/P4 contract",
        "control": "P3 reads individual links. It cannot establish completeness or one shared revision.",
        "cases": [],
    }
    for count in args.counts:
        with TemporaryDirectory() as folder:
            case = _prepare(Path(folder), count)
            rows = []
            for trial in range(args.repeats):
                order = ["P3", "P4"]
                random.Random(42 + trial).shuffle(order)
                for mode in order:
                    cmd = [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(roots[mode]),
                        folder,
                        mode,
                    ]
                    row = json.loads(subprocess.check_output(cmd, text=True, env=env, timeout=240))
                    if row["batches"] != count or row["positions"] != case["expected"]["positions"]:
                        raise RuntimeError("incomplete read")
                    rows.append(dict(row, mode=mode, trial=trial))
            medians = {
                mode: {
                    key: statistics.median(r[key] for r in rows if r["mode"] == mode)
                    for key in ("wall_ms", "cpu_ms", "peak_rss_mib")
                }
                for mode in ("P3", "P4")
            }
            report["cases"].append(dict(case, rows=rows, medians=medians))
    payload = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
