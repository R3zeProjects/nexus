"""Linux F05.S03 A/B: untouched 0.7.4 and Titan vs opt-in BM25, round2 workload."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path

from round2_ab import digest, measured

METRICS = ("query_cpu_ms", "query_p95_ms", "ingest_cpu_ms", "peak_rss_mib")
V074 = "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b"


def _worker(root: Path, mode: str, n: int, seed: int) -> dict:
    import resource

    sys.path.insert(0, str(root))
    import numpy as np

    import nexus_simple
    from nexus_simple.memory_core.language import _DEFAULT_STEMMER

    if not Path(nexus_simple.__file__).resolve().is_relative_to(root):
        raise RuntimeError("wrong host checkout")
    if mode in ("compat", "stable"):
        import nexus_f05

        if not Path(nexus_f05.__file__).resolve().is_relative_to(root):
            raise RuntimeError("wrong F05 checkout")
        index = nexus_f05.BM25Evidence(order=mode)
    else:
        index = nexus_simple.EvidenceIndex()

    # Same text, query order, warm-up, k and result digest as round2_ab.worker.
    rng = random.Random(seed)
    text = "\n".join(
        f"Reactor {i} status {rng.choice(('green', 'red', 'blue'))} sensor {i % 101} "
        + " ".join(f"feature{rng.randrange(100)}" for _ in range(12))
        + "."
        for i in range(n)
    )
    count, _, ingest = measured(lambda: index.add("source", text))
    if count != n:
        raise RuntimeError("incomplete ingestion")
    queries = [f"reactor status green sensor {i} feature{i % 100}" for i in range(25)]
    queries.extend(["missing", "", "reactor status"])
    index.search(queries[0], 5)
    results, times, cpus = [], [], []
    for query in queries:
        output, wall, cpu = measured(lambda query=query: index.search(query, 5))
        results.append(output)
        times.append(wall)
        cpus.append(cpu)
    return {
        "profile": mode,
        "seed": seed,
        "n": n,
        "queries": len(queries),
        "digest": digest(results),
        "ranks": [digest([(h.source, h.start, h.end, h.text) for h in hits]) for hits in results],
        "query_cpu_ms": sum(cpus),
        "query_p95_ms": float(np.percentile(times, 95)),
        "ingest_cpu_ms": ingest,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "stemmer": type(_DEFAULT_STEMMER).__name__,
        "package": nexus_simple.__version__,
    }


def main() -> None:
    """Compare clean checkouts in isolated processes and report medians, not model speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v074", type=Path)
    parser.add_argument("--titan", type=Path)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux is required for ru_maxrss units")
    if args.worker:
        root, mode, n, seed = args.worker
        print(json.dumps(_worker(Path(root), mode, int(n), int(seed))))
        return
    if not args.v074 or not args.titan or not 1 <= args.n <= 100_000 or args.repeats < 1:
        parser.error("provide --v074 and --titan, 1..100000 sentences and positive repeats")

    candidate = Path(__file__).resolve().parents[1]
    roots = {
        "v0.7.4": args.v074.resolve(),
        "Titan": args.titan.resolve(),
        "compat": candidate,
        "stable": candidate,
    }
    shas = {
        name: subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        for name, root in roots.items()
    }
    if shas["v0.7.4"] != V074:
        parser.error("--v074 does not point to the v0.7.4 commit")
    for root in set(roots.values()):
        if subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--", "nexus_simple", "nexus_f05"]
        ):
            parser.error(f"modified runtime sources in {root}")
    settings = {
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env = dict(os.environ, **settings)
    rows, failures = [], []
    for seed in range(42, 42 + args.repeats):
        order = list(roots)
        random.Random(seed + 1).shuffle(order)
        run = {}
        for name in order:
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                str(roots[name]),
                name,
                str(args.n),
                str(seed),
            ]
            row = json.loads(subprocess.check_output(cmd, text=True, env=env, timeout=240))
            run[name] = row
            rows.append(row)
        reference = run["v0.7.4"]
        for name, row in run.items():
            row["matched_rankings"] = sum(
                x == y for x, y in zip(row["ranks"], reference["ranks"], strict=True)
            )
            if name != "stable" and row["digest"] != reference["digest"]:
                failures.append(f"{name} seed={seed}: FP64 digest mismatch")
            if row["matched_rankings"] != row["queries"]:
                failures.append(f"{name} seed={seed}: source ranking mismatch")
        for row in run.values():
            del row["ranks"]
    medians = {
        name: {key: statistics.median(r[key] for r in rows if r["profile"] == name) for key in METRICS}
        for name in roots
    }
    for mode in ("compat", "stable"):
        if medians[mode]["peak_rss_mib"] > 1.15 * medians["v0.7.4"]["peak_rss_mib"]:
            failures.append(f"{mode}: RSS exceeds v0.7.4 by more than 15%")
    report = {
        "platform": platform.platform(),
        "commits": shas,
        "env": settings,
        "rows": rows,
        "medians": medians,
        "failures": failures,
    }
    payload = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
