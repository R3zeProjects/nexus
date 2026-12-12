"""Exercise the actual optional local Z-Image backend. No procedural fallback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nexus_image import generate_with_z_image_turbo, release_heavy_zimage_session
from nexus_simple.verify_rewrite import Samples, gpu, ram
from PIL import Image


def check(model_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    report = {"backend": "Z-Image-Turbo", "quality_review_required": True, "runs": []}
    telemetry = Samples(True)
    try:
        device = gpu()
        available = ram()[1]
        if not device or not available:
            raise RuntimeError("nvidia-smi and psutil required to measure this run")
        vram = min(13.0, device["free_mib"] / 1024 - 2.5)
        host = min(26.0, available / 1024 - 4.0)
        if vram < 4 or host < 8:
            raise RuntimeError(
                "close the LLM server and other large processes before testing"
            )
        if not model_dir.is_dir():
            raise FileNotFoundError("provide a local Z-Image-Turbo Diffusers directory")
        options = {
            "model_dir": model_dir,
            "profile": "nano",
            "max_vram_gb": vram,
            "max_ram_gb": host,
            "width": 512,
            "height": 512,
            "seed": 42,
            "steps": 9,
            "preserve_context": True,
        }
        report.update(gpu=device["name"], allocator_cap_gib=vram, ram_budget_gib=host)
        base = output / "base.png"
        edit = output / "edit.png"
        with telemetry:
            for prompt, file, kwargs in [
                (
                    "A blue ceramic mug on a wooden table under a green lamp, watercolor.",
                    base,
                    {},
                ),
                (
                    "a red ceramic mug",
                    edit,
                    {
                        "base_image": base,
                        "bbox": (0.25, 0.25, 0.75, 0.75),
                        "mask_shape": "rectangle",
                    },
                ),
            ]:
                result = generate_with_z_image_turbo(
                    prompt, output_path=file, **options, **kwargs
                )
                report["runs"].append(
                    {
                        k: result[k]
                        for k in (
                            "mode",
                            "kind",
                            "width",
                            "height",
                            "wall_ms",
                            "vram_peak_gb",
                            "max_outside_diff",
                            "context_recalled",
                            "profile",
                        )
                    }
                )
            with Image.open(base) as a, Image.open(edit) as b:
                if a.size != (512, 512) or b.size != a.size:
                    raise RuntimeError("unexpected rendered dimensions")
                changed = np.any(
                    np.asarray(a.convert("RGB")) != np.asarray(b.convert("RGB")), axis=2
                )
            interior = int(np.count_nonzero(changed[128:384, 128:384]))
            report.update(
                inside_changed=interior, outside_changed=int(changed.sum()) - interior
            )
    except Exception as exc:  # noqa: BLE001 - emit a diagnosable failed report, not a fake render
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        release_heavy_zimage_session()
    report["observed"] = stats = telemetry.data()
    report["technical_checks_passed"] = (
        "error" not in report
        and len(report["runs"]) == 2
        and all(r["kind"] == "z_image_turbo_nexus" for r in report["runs"])
        and report["inside_changed"] > 0
        and not report["outside_changed"]
        and not stats["errors"]
        and (stats["min_free_ram_mib"] or 0) >= 4096
        and (stats["min_free_gpu_mib"] or 0) >= 2048
    )
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (output / "image-check.json").write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["technical_checks_passed"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="a new directory")
    args = p.parse_args()
    raise SystemExit(check(args.model_dir, args.output))
