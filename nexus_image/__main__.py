"""CLI entrypoint for nexus_image (`python -m nexus_image`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nexus_simple import NexusMemory

from .continuity import edit_image_region, extend_canvas_seamless, refine_external_image
from .extension import attach_nexus_image
from .micro_experts import MicroExpertRegistry
from .rigs import RigLibrary
from .style_engine import STYLE_PRESETS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus_image", description="NexusImage 3-phase generative & continuity extension for NexusSimple")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("rigs", help="List available curated 3D hierarchical rigs")
    sub.add_parser("experts", help="List semantic regions and neural micro-expert backend status")
    sub.add_parser("styles", help="List available global StyleEngine presets")

    p_img = sub.add_parser("image", help="Render 3-phase Silhouette->Shadows->Paint+Style PNG")
    p_img.add_argument("prompt", help="Scene prompt or customization description")
    p_img.add_argument("--output-dir", default="nexus_image_out")
    p_img.add_argument("--stem", default="nexus_img")
    p_img.add_argument("--width", type=int, default=480)
    p_img.add_argument("--height", type=int, default=480)
    p_img.add_argument("--style", default=None, help="Global style preset (cinematic_oil, cyber_neon, anime_cel, ...)")
    p_img.add_argument("--phases", action="store_true", help="Export Phase 1 Silhouette & Phase 2 Shadows PNGs")
    p_img.add_argument("--expert", action="append", default=[], help="Bind external weight pack: region=path.pt|.rnc|.npz")
    p_img.add_argument("--no-llm", action="store_true")

    p_edit = sub.add_parser("edit", help="Modify ONLY a masked region/bbox of an image without re-rolling untouched pixels")
    p_edit.add_argument("base_image", help="Path to source image")
    p_edit.add_argument("--prompt", default="")
    p_edit.add_argument("--region", default=None)
    p_edit.add_argument("--bbox", nargs=4, type=float, default=None, help="x0 y0 x1 y1 (pixels or 0..1 normalized)")
    p_edit.add_argument("--style", default=None)
    p_edit.add_argument("--out", default="nexus_image_out/edited.png")

    p_ext = sub.add_parser("extend", help="Extend an existing image seamlessly in one direction without changing original pixels")
    p_ext.add_argument("base_image", help="Path to source image")
    p_ext.add_argument("--direction", default="right", choices=("right", "left", "up", "down"))
    p_ext.add_argument("--expand-ratio", type=float, default=0.5)
    p_ext.add_argument("--prompt", default="")
    p_ext.add_argument("--style", default=None)
    p_ext.add_argument("--out", default="nexus_image_out/extended.png")

    p_add = sub.add_parser("addon", help="Apply regional MicroRegionExperts + StyleEngine over any external neural model image")
    p_add.add_argument("external_image", help="Path to external model output PNG/JPG")
    p_add.add_argument("--regions", nargs="*", default=None)
    p_add.add_argument("--style", default="photoreal_film")
    p_add.add_argument("--out", default="nexus_image_out/addon_refined.png")

    args = parser.parse_args(argv)
    if args.cmd == "rigs":
        print(json.dumps(RigLibrary.list_rigs(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "experts":
        print(json.dumps(MicroExpertRegistry().list_experts(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "styles":
        print(json.dumps({k: {"contrast": v["contrast"], "saturation": v["saturation"]} for k, v in STYLE_PRESETS.items()}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "image":
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            ext = attach_nexus_image(mem)
            for item in args.expert:
                if "=" in item:
                    reg, path = item.split("=", 1)
                    ext.register_region_expert(reg.strip(), path.strip())
            res = ext.generate_image(
                prompt=args.prompt,
                output_dir=Path(args.output_dir),
                stem=args.stem,
                width=args.width,
                height=args.height,
                style=args.style,
                save_phases=bool(args.phases),
                use_llm=not args.no_llm,
            )
            print(json.dumps({k: v for k, v in res.items() if k != "contour_dataset"}, ensure_ascii=False, indent=2))
            return 0

    if args.cmd == "edit":
        res = edit_image_region(args.base_image, prompt=args.prompt, region=args.region, bbox=args.bbox, style=args.style, output_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "rgb"}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "extend":
        res = extend_canvas_seamless(args.base_image, direction=args.direction, expand_ratio=args.expand_ratio, prompt=args.prompt, style=args.style, output_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "rgb"}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "addon":
        res = refine_external_image(args.external_image, target_regions=args.regions, style=args.style, output_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "rgb"}, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
