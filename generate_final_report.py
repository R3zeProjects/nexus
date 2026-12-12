"""Recompute checks from verify_rewrite JSON files. No simulated benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nexus_simple.verify_rewrite import assess


def create_final_report(*paths):
    output = []
    for path in paths:
        x = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(x, dict) or x.get("profile") not in {"cpu", "3gb", "reference", "target"}:
            raise ValueError(f"{path}: expected a verify_rewrite report, not a legacy estimate")
        assess(x)
        samples = x.get("samples", [])
        latency = sorted(t["ttft_ms"] for t in samples if t["ttft_ms"] is not None)
        output.append(
            {
                "report": Path(path).name,
                "model": x.get("model"),
                "sha256": x.get("sha256"),
                "profile": x["profile"],
                "weight_budget_mib": x.get("weight_budget_mib"),
                "requests": len(samples),
                "wall_s": x.get("wall_s"),
                "wall_output_tokens_s": x["wall_output_tokens_s"],
                "max_ttft_ms": latency[-1] if latency else None,
                "checks": x["checks"],
                "separate_3gib_device_limit": x["separate_3gib_device_limit"],
                "target_technical_checks_passed": x["target_technical_checks_passed"],
                "small_profile_passed": x["small_profile_passed"],
                "quality_review_required": True,
                "error": x.get("error"),
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = create_final_report(*args.reports)
    payload = json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        if args.output.resolve() in [path.resolve() for path in args.reports]:
            parser.error("output must not overwrite any input report")
        args.output.write_text(payload, encoding="utf-8")
    print(payload)
    return int(any(x["error"] is not None for x in reports))


if __name__ == "__main__":
    raise SystemExit(main())
