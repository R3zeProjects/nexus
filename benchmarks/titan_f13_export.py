"""Interleaved Linux Studio MP4 export checks, including a real libx264 rejection."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _worker(root: Path, case: str) -> dict:
    import resource

    sys.path[:0] = [str(root), str(ROOT / "tests_studio")]
    from test_video_export import _probe, _storyboard

    from nexus_studio.engines import video_engine

    if not Path(video_engine.__file__).resolve().is_relative_to(root):
        raise RuntimeError("wrong Studio checkout")

    def cpu():
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        return time.process_time() + child.ru_utime + child.ru_stime

    with tempfile.TemporaryDirectory() as folder:
        engine, body = _storyboard(folder, 0.125 if case == "short" else 1.0)
        if case == "codec_error":
            body["width"] = 257
        start = time.perf_counter()
        before = cpu()
        try:
            result = engine.generate(body)
        except RuntimeError:
            if case != "codec_error":
                raise
            result = {"ok": False}
        row = {
            "case": case,
            "cpu_ms": 1000 * (cpu() - before),
            "wall_ms": 1000 * (time.perf_counter() - start),
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "ok": result["ok"],
            "registered": len(engine.assets.list("video")),
            "bytes": result.get("asset", {}).get("size_bytes", 0),
        }
        if row["bytes"]:
            row.update(_probe(engine.assets.resolve_path(result["asset"]["id"])))
        return row


def main() -> None:
    """Compare equivalent inputs and fail if the candidate is incomplete or changes control frames."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v074", type=Path)
    parser.add_argument("--titan", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux is required for RSS units")
    if args.worker:
        root, case = args.worker
        print(json.dumps(_worker(Path(root), case)))
        return
    if not args.v074 or not args.titan or args.repeats < 1:
        parser.error("provide both baselines and positive repeats")

    roots = {"v0.7.4": args.v074.resolve(), "Titan": args.titan.resolve(), "candidate": ROOT}
    commits = {
        name: subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        for name, root in roots.items()
    }
    if commits["v0.7.4"] != "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b":
        parser.error("incorrect v0.7.4 checkout")
    for root in roots.values():
        if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "nexus_studio"]):
            parser.error(f"modified Studio sources in {root}")
    env = dict(
        os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    rows = []
    failures = []
    for case in ("aligned", "short", "codec_error"):
        for i in range(args.repeats):
            order = list(roots)
            random.Random(i + 42).shuffle(order)
            trial = {}
            for name in order:
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(roots[name]),
                    case,
                ]
                row = json.loads(subprocess.check_output(cmd, text=True, env=env, timeout=240))
                row.update(profile=name, rep=i)
                rows.append(row)
                trial[name] = row
            actual = trial["candidate"]
            if case == "codec_error":
                if actual["ok"] or actual["registered"] or actual["bytes"]:
                    failures.append(f"{case}/{i}: reported a failed encode as successful")
            elif not (
                actual["ok"]
                and actual["registered"] == 1
                and actual["frames"] == 12
                and actual["fps"] == 12
                and actual["duration_s"] == 1.0
                and actual["audio"] == "aac"
                and abs(actual["audio_s"] - 1.0) < 0.045
                and actual["peak"] > 5000
            ):
                failures.append(f"{case}/{i}: incorrect candidate media")
            if case == "aligned" and len({r["frame_sha256"] for r in trial.values()}) != 1:
                failures.append(f"{case}/{i}: decoded control frames differ")
    medians = {
        name: {
            k: statistics.median(r[k] for r in rows if r["case"] == "aligned" and r["profile"] == name)
            for k in ("wall_ms", "cpu_ms", "peak_rss_mib")
        }
        for name in roots
    }
    report = {
        "commits": commits,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "rows": rows,
        "aligned_medians": medians,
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
