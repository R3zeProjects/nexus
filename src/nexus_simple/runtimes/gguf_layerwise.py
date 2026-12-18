"""Layer-Wise Mixed-Bit GGUF Repacker & Planner for Native Engines (Titan / llama.cpp).

Turns Nexus's sensitivity-driven layer-wise bit allocation into a real executable GGUF builder:
- Reads any source GGUF via ``parse_gguf_full_spans`` (never mutates the original GGUF!).
- Protects ALL sensitive tensors verbatim at their exact original GGML type (embeddings, output head,
  host-resident PLE ``Q5_1`` table, norms, routers/``gate_inp``, attention, SSM, shared experts
  ``shexp``, hyper-connections ``hc_*``, native MTP ``nextn.*`` draft heads, and outer MoE layers).
- Compresses ONLY deep/middle routed MoE expert tensors (``ffn_gate_exps``, ``ffn_up_exps``,
  ``ffn_down_exps``) into native ``q3_k`` / ``q2_k`` (with optional higher precision on ``down_exps``),
  maximizing the number of full MoE layers resident inside GPU VRAM while minimizing CPU DDR RAM spill.
- Supports ``dry_run=True`` size/VRAM forecasting and real streaming conversion via ``llama-quantize``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .erpack import (
    GGML_BLOCK_SPECS,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGML_TYPE_RAW_META,
    parse_gguf_full_spans,
)
from .turboquant import _classify_tensor_role

_RE_LAYER_NUM = re.compile(r"(?:blk|layers|h|blocks)\.(\d+)\.")

# GGML target type -> (block_elems, block_bytes, llama-quantize CLI name)
GGML_TARGET_GEOMETRY: dict[str, tuple[int, int, str]] = {
    "q2_k": (256, 84, "q2_K"),
    "q3_k": (256, 110, "q3_K"),
    "q4_k": (256, 144, "q4_K"),
    "q5_k": (256, 176, "q5_K"),
    "q6_k": (256, 210, "q6_K"),
    "q8_0": (32, 34, "q8_0"),
    "q5_1": (32, 24, "q5_1"),
    "f16": (1, 2, "f16"),
    "bf16": (1, 2, "bf16"),
    "f32": (1, 4, "f32"),
}

_GGML_ID_TO_CLI: dict[int, str] = {
    GGML_TYPE_F32: "f32",
    GGML_TYPE_F16: "f16",
    GGML_TYPE_BF16: "bf16",
    GGML_TYPE_Q4_0: "q4_0",
    GGML_TYPE_Q4_1: "q4_1",
    GGML_TYPE_Q5_0: "q5_0",
    GGML_TYPE_Q5_1: "q5_1",
    GGML_TYPE_Q8_0: "q8_0",
    GGML_TYPE_Q4_K: "q4_k",
    GGML_TYPE_Q5_K: "q5_k",
    GGML_TYPE_Q6_K: "q6_k",
}

LAYERWISE_GGUF_PROFILES: dict[str, dict[str, Any]] = {
    "lw_quality": {
        "description": "High-fidelity layer-wise mix: outer 3+3 MoE untouched, mid-outer q3_k, deep-mid down=q3_k / gate,up=q2_k",
        "outer_untouched_layers": 3,
        "mid_outer_layers": 5,
        "mid_outer_type": "q3_k",
        "deep_mid_gate_up_type": "q2_k",
        "deep_mid_down_type": "q3_k",
    },
    "lw_balanced": {
        "description": "Balanced 12-14 GiB GPU mix: outer 2+2 MoE untouched, mid-outer 3+3 q3_k, deep-mid q2_k",
        "outer_untouched_layers": 2,
        "mid_outer_layers": 3,
        "mid_outer_type": "q3_k",
        "deep_mid_gate_up_type": "q2_k",
        "deep_mid_down_type": "q2_k",
    },
    "lw_max_speed": {
        "description": "Max-VRAM-fit 12 GiB mix: outer 1+1 MoE untouched, mid-outer 2+2 q3_k, deep-mid q2_k (100% MoE fits in 12.5 GiB)",
        "outer_untouched_layers": 1,
        "mid_outer_layers": 2,
        "mid_outer_type": "q3_k",
        "deep_mid_gate_up_type": "q2_k",
        "deep_mid_down_type": "q2_k",
    },
}


@dataclass(frozen=True)
class LayerWiseGGUFTensorRule:
    """Exact per-tensor conversion rule (keep untouched vs requantize to target GGML type)."""

    name: str
    layer_idx: int | None
    role: str
    orig_type: str
    target_type: str
    orig_bytes: int
    est_bytes: int
    changed: bool
    reason: str


@dataclass
class LayerWiseGGUFPlan:
    """Complete layer-wise mixed-bit GGUF conversion plan and VRAM fit forecast."""

    source_gguf: str
    profile: str
    n_layers: int
    orig_total_gib: float
    est_total_gib: float
    orig_gpu_weights_gib: float
    est_gpu_weights_gib: float
    ple_host_gib: float
    vram_budget_gib: float
    orig_gpu_moe_layers: int
    est_gpu_moe_layers: int
    changed_tensors: int
    untouched_tensors: int
    rules: list[LayerWiseGGUFTensorRule] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_gguf": self.source_gguf,
            "profile": self.profile,
            "n_layers": self.n_layers,
            "orig_total_gib": self.orig_total_gib,
            "est_total_gib": self.est_total_gib,
            "orig_gpu_weights_gib": self.orig_gpu_weights_gib,
            "est_gpu_weights_gib": self.est_gpu_weights_gib,
            "ple_host_gib": self.ple_host_gib,
            "vram_budget_gib": self.vram_budget_gib,
            "orig_gpu_moe_layers": self.orig_gpu_moe_layers,
            "est_gpu_moe_layers": self.est_gpu_moe_layers,
            "changed_tensors": self.changed_tensors,
            "untouched_tensors": self.untouched_tensors,
        }

    def render_tensor_type_file(self) -> str:
        """Render exact anchored regex rules for ``llama-quantize --tensor-type-file``.

        Emits explicit rules for EVERY quantized tensor whose type differs from Q5_K_M defaults
        (including preserving ``q4_k`` / ``q6_k`` / ``q5_1`` protected tensors verbatim!).
        """
        lines: list[str] = []
        for r in self.rules:
            if r.orig_type in ("f32", "f16", "bf16", "raw_meta"):
                continue
            # Anchor exact tensor name so llama-quantize never touches sibling tensors!
            escaped = "^" + re.escape(r.name) + "$"
            target_cli = GGML_TARGET_GEOMETRY[r.target_type][2] if r.target_type in GGML_TARGET_GEOMETRY else r.target_type
            lines.append(f"{escaped}={target_cli}")
        return "\n".join(lines) + ("\n" if lines else "")


def _estimate_bytes(n_elements: int, target_type: str, orig_bytes: int) -> int:
    geom = GGML_TARGET_GEOMETRY.get(target_type)
    if geom is None or n_elements <= 0:
        return orig_bytes
    b_elems, b_bytes, _ = geom
    if n_elements % b_elems != 0:
        return orig_bytes
    return (n_elements // b_elems) * b_bytes


def plan_layerwise_gguf(
    src_gguf: str | Path,
    *,
    profile: str = "lw_max_speed",
    vram_budget_gib: float = 12.0,
) -> LayerWiseGGUFPlan:
    """Compute exact layer-wise mixed-bit GGUF plan from a real GGUF file without modifying it."""
    if profile not in LAYERWISE_GGUF_PROFILES:
        raise ValueError(f"Unknown layer-wise GGUF profile {profile!r}; expected {', '.join(LAYERWISE_GGUF_PROFILES)}")
    cfg = LAYERWISE_GGUF_PROFILES[profile]
    src = Path(src_gguf)
    spans, file_size, _ = parse_gguf_full_spans(src)

    layer_ids = []
    for sp in spans:
        m = _RE_LAYER_NUM.search(sp.name)
        if m:
            layer_ids.append(int(m.group(1)))
    n_layers = (max(layer_ids) + 1) if layer_ids else 1

    edge_n = int(cfg["outer_untouched_layers"])
    mid_outer_n = int(cfg["mid_outer_layers"])

    rules: list[LayerWiseGGUFTensorRule] = []
    orig_gpu_dense = 0
    est_gpu_dense = 0
    ple_host_bytes = 0
    orig_moe_by_layer: dict[int, int] = {}
    est_moe_by_layer: dict[int, int] = {}
    est_total = 0
    changed_cnt = 0
    untouched_cnt = 0

    for sp in spans:
        if sp.ggml_type == GGML_TYPE_RAW_META or sp.name.startswith("__"):
            est_total += sp.n_bytes
            continue
        orig_cli = _GGML_ID_TO_CLI.get(sp.ggml_type, GGML_BLOCK_SPECS[sp.ggml_type].name.lower() if sp.ggml_type in GGML_BLOCK_SPECS else "raw_meta")
        role = _classify_tensor_role(sp.name)
        m = _RE_LAYER_NUM.search(sp.name)
        lidx = int(m.group(1)) if m else None

        target_cli = orig_cli
        reason = f"protected_{role}"

        if role == "routed_moe" and lidx is not None and orig_cli not in ("f32", "f16", "bf16"):
            dist_edge = min(lidx, max(0, n_layers - 1 - lidx))
            is_down = "down_exps" in sp.name.lower()
            if dist_edge < edge_n:
                target_cli = orig_cli
                reason = "outer_edge_untouched"
            elif dist_edge < edge_n + mid_outer_n:
                cand = str(cfg["mid_outer_type"])
                # Never up-cast an already smaller tensor (e.g., q4_k stays <= q4_k)
                if _estimate_bytes(sp.n_elements, cand, sp.n_bytes) < sp.n_bytes:
                    target_cli = cand
                    reason = "mid_outer_moe"
                else:
                    reason = "already_smaller_or_equal"
            else:
                cand = str(cfg["deep_mid_down_type"] if is_down else cfg["deep_mid_gate_up_type"])
                if _estimate_bytes(sp.n_elements, cand, sp.n_bytes) < sp.n_bytes:
                    target_cli = cand
                    reason = "deep_mid_moe_down" if is_down else "deep_mid_moe_gate_up"
                else:
                    reason = "already_smaller_or_equal"

        est_b = _estimate_bytes(sp.n_elements, target_cli, sp.n_bytes) if target_cli != orig_cli else sp.n_bytes
        changed = target_cli != orig_cli
        if changed:
            changed_cnt += 1
        else:
            untouched_cnt += 1

        est_total += est_b
        if role == "ple_host":
            ple_host_bytes += est_b
        elif role == "routed_moe" and lidx is not None:
            orig_moe_by_layer[lidx] = orig_moe_by_layer.get(lidx, 0) + sp.n_bytes
            est_moe_by_layer[lidx] = est_moe_by_layer.get(lidx, 0) + est_b
        else:
            orig_gpu_dense += sp.n_bytes
            est_gpu_dense += est_b

        rules.append(
            LayerWiseGGUFTensorRule(
                name=sp.name,
                layer_idx=lidx,
                role=role,
                orig_type=orig_cli,
                target_type=target_cli,
                orig_bytes=sp.n_bytes,
                est_bytes=est_b,
                changed=changed,
                reason=reason,
            )
        )

    vram_bytes = int(max(0.0, float(vram_budget_gib)) * (1024**3))
    rem_orig = max(0, vram_bytes - orig_gpu_dense)
    rem_est = max(0, vram_bytes - est_gpu_dense)

    orig_fit = 0
    for li in sorted(orig_moe_by_layer.keys(), reverse=True):
        if rem_orig >= orig_moe_by_layer[li]:
            rem_orig -= orig_moe_by_layer[li]
            orig_fit += 1

    est_fit = 0
    for li in sorted(est_moe_by_layer.keys(), reverse=True):
        if rem_est >= est_moe_by_layer[li]:
            rem_est -= est_moe_by_layer[li]
            est_fit += 1

    orig_gpu_tot = orig_gpu_dense + sum(orig_moe_by_layer.values())
    est_gpu_tot = est_gpu_dense + sum(est_moe_by_layer.values())

    return LayerWiseGGUFPlan(
        source_gguf=str(src),
        profile=profile,
        n_layers=n_layers,
        orig_total_gib=round(file_size / (1024**3), 2),
        est_total_gib=round(est_total / (1024**3), 2),
        orig_gpu_weights_gib=round(orig_gpu_tot / (1024**3), 2),
        est_gpu_weights_gib=round(est_gpu_tot / (1024**3), 2),
        ple_host_gib=round(ple_host_bytes / (1024**3), 2),
        vram_budget_gib=round(float(vram_budget_gib), 2),
        orig_gpu_moe_layers=orig_fit,
        est_gpu_moe_layers=est_fit,
        changed_tensors=changed_cnt,
        untouched_tensors=untouched_cnt,
        rules=rules,
    )


def find_llama_quantize_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Locate ``llama-quantize`` binary without hardcoding a single machine path."""
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None
    found = shutil.which("llama-quantize")
    if found:
        return Path(found)
    candidates = [
        Path(r"G:\Nexus-full\llama-prism-bin\llama-quantize.exe"),
        Path(__file__).resolve().parents[4] / "llama-prism-bin" / "llama-quantize.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def build_layerwise_gguf(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    *,
    profile: str = "lw_max_speed",
    vram_budget_gib: float = 12.0,
    quantize_bin: str | Path | None = None,
    threads: int = 6,
    dry_run: bool = False,
) -> tuple[LayerWiseGGUFPlan, subprocess.CompletedProcess[str]]:
    """Build (or dry-run verify) a layer-wise mixed-bit GGUF preserving all sensitive tensors verbatim."""
    src = Path(src_gguf).resolve()
    dst = Path(dst_gguf).resolve()
    if src == dst:
        raise ValueError("Refusing to overwrite source GGUF in-place; choose a distinct dst_gguf path")

    qbin = find_llama_quantize_binary(quantize_bin)
    if qbin is None:
        raise FileNotFoundError("llama-quantize executable not found; pass quantize_bin=...")

    plan = plan_layerwise_gguf(src, profile=profile, vram_budget_gib=vram_budget_gib)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rules_file = dst.with_suffix(".nexus_layerwise_rules.txt")
    rules_file.write_text(plan.render_tensor_type_file(), encoding="utf-8")

    cmd = [str(qbin)]
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend([
        "--allow-requantize",
        "--leave-output-tensor",
        "--tensor-type-file",
        str(rules_file),
        str(src),
        str(dst),
        "Q5_K_M",
        str(max(1, int(threads))),
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return plan, proc


__all__ = [
    "GGML_TARGET_GEOMETRY",
    "LAYERWISE_GGUF_PROFILES",
    "LayerWiseGGUFTensorRule",
    "LayerWiseGGUFPlan",
    "plan_layerwise_gguf",
    "find_llama_quantize_binary",
    "build_layerwise_gguf",
]
