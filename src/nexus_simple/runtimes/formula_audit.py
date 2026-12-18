"""Isolated FORMULA & APPROX audit harness (F01, F02, F03 — Spec 0.1 Section 3).

Never alters strict inference math by default: every candidate is audited independently
for bitwise parity, edge-case stability (zeros, subnormals, scale shifts, NaN/Inf, near-tie
top-k logits), true net byte cost (including scales/indices/exceptions/padding), and speed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# F01: RMS Normalization Control (x / r) vs Reciprocal Candidate (x * (1 / r))
# ---------------------------------------------------------------------------


def rms_norm_control_fp32(x: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Reference control: ``r = sqrt(mean(x^2) + eps); z_i = x_i / r`` in strict FP32."""
    arr = np.asarray(x, dtype=np.float32)
    eps32 = np.float32(eps)
    mean_sq = np.mean(arr * arr, axis=-1, keepdims=True, dtype=np.float32)
    r = np.sqrt(mean_sq + eps32, dtype=np.float32)
    return (arr / r).astype(np.float32, copy=False)


def rms_norm_reciprocal_fp32(x: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Candidate F01: ``u = 1 / sqrt(mean(x^2) + eps); z_i = x_i * u`` in FP32."""
    arr = np.asarray(x, dtype=np.float32)
    eps32 = np.float32(eps)
    mean_sq = np.mean(arr * arr, axis=-1, keepdims=True, dtype=np.float32)
    r = np.sqrt(mean_sq + eps32, dtype=np.float32)
    u = np.float32(1.0) / r
    return (arr * u).astype(np.float32, copy=False)


def _float32_ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact ULP distance between two finite float32 arrays (0 means bit-for-bit identical)."""
    ai = np.asarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    bi = np.asarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    # Map IEEE-754 sign-magnitude int32 to monotonic ordered integers
    ai = np.where(ai < 0, np.int64(0x80000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(0x80000000) - bi, bi)
    return np.abs(ai - bi)


@dataclass(frozen=True)
class F01AuditReport:
    """Separate quality + bitwise parity + speed audit report for F01 (Reciprocal RMS)."""

    dtype: str
    eps: float
    total_elements: int
    bitwise_identical_all: bool
    strict_eligible: bool
    max_abs_delta_finite: float
    max_ulp_finite: int
    frac_bitwise_diff: float
    near_tie_topk_flips: int
    near_tie_trials: int
    edge_cases: dict[str, dict[str, Any]]
    control_us_per_call: float
    candidate_us_per_call: float
    speedup_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "eps": self.eps,
            "total_elements": self.total_elements,
            "bitwise_identical_all": self.bitwise_identical_all,
            "strict_eligible": self.strict_eligible,
            "max_abs_delta_finite": self.max_abs_delta_finite,
            "max_ulp_finite": self.max_ulp_finite,
            "frac_bitwise_diff": self.frac_bitwise_diff,
            "near_tie_topk_flips": self.near_tie_topk_flips,
            "near_tie_trials": self.near_tie_trials,
            "edge_cases": self.edge_cases,
            "control_us_per_call": self.control_us_per_call,
            "candidate_us_per_call": self.candidate_us_per_call,
            "speedup_ratio": self.speedup_ratio,
        }


def audit_f01_rms(
    sample_vectors: np.ndarray | None = None,
    *,
    eps: float = 1e-6,
    dim: int = 2048,
    n_bench_iters: int = 200,
    seed: int = 42,
) -> F01AuditReport:
    """Run full Section 3 F01 audit: edge cases, bitwise/ULP diff, near-tie top-k flips, and speed."""
    rng = np.random.default_rng(seed)
    if sample_vectors is None:
        normal_x = rng.standard_normal((64, dim)).astype(np.float32)
    else:
        normal_x = np.asarray(sample_vectors, dtype=np.float32)
        if normal_x.ndim == 1:
            normal_x = normal_x[None, :]
        dim = int(normal_x.shape[-1])

    # Explicit Section 3 edge-case suite
    zeros = np.zeros((4, dim), dtype=np.float32)
    subnormals = np.full((4, dim), np.float32(1e-40), dtype=np.float32)
    subnormals[:, ::2] *= np.float32(-1.0)
    scale_shift = rng.standard_normal((8, dim)).astype(np.float32)
    scale_shift[:4] *= np.float32(1e15)
    scale_shift[4:] *= np.float32(1e-15)
    nan_inf = rng.standard_normal((4, dim)).astype(np.float32)
    nan_inf[0, 0] = np.float32(np.nan)
    nan_inf[1, 0] = np.float32(np.inf)
    nan_inf[2, 0] = np.float32(-np.inf)
    nan_inf[3, :] = np.float32(1e20)  # triggers x^2 overflow to Inf in FP32

    cases = {
        "normal_llm": normal_x,
        "all_zeros": zeros,
        "subnormals": subnormals,
        "extreme_scale_shift": scale_shift,
        "nan_and_inf": nan_inf,
    }

    edge_summary: dict[str, dict[str, Any]] = {}
    all_bitwise_ok = True
    global_max_abs = 0.0
    global_max_ulp = 0
    total_elems = 0
    total_diff_bits = 0

    for cname, vec in cases.items():
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ref = rms_norm_control_fp32(vec, eps=eps)
            cand = rms_norm_reciprocal_fp32(vec, eps=eps)
        ref_bits = ref.view(np.uint32)
        cand_bits = cand.view(np.uint32)
        diff_mask = ref_bits != cand_bits
        # Treat NaN vs NaN separately from finite bit differences
        both_finite = np.isfinite(ref) & np.isfinite(cand)
        both_nan = np.isnan(ref) & np.isnan(cand)
        exact_bits = bool(np.all((ref_bits == cand_bits) | both_nan))

        if np.any(both_finite):
            max_abs = float(np.max(np.abs(ref[both_finite] - cand[both_finite])))
            max_ulp = int(np.max(_float32_ulp_diff(ref[both_finite], cand[both_finite])))
        else:
            max_abs = 0.0
            max_ulp = 0

        if cname != "nan_and_inf":
            total_elems += int(vec.size)
            total_diff_bits += int(np.sum(diff_mask))
            global_max_abs = max(global_max_abs, max_abs)
            global_max_ulp = max(global_max_ulp, max_ulp)
            if not exact_bits:
                all_bitwise_ok = False

        edge_summary[cname] = {
            "bitwise_equal": exact_bits,
            "frac_diff_bits": round(float(np.mean(diff_mask)), 5),
            "max_abs_delta": max_abs,
            "max_ulp": max_ulp,
            "nan_count_ref": int(np.sum(np.isnan(ref))),
            "nan_count_cand": int(np.sum(np.isnan(cand))),
        }

    # Near-tie top-k logit flip probe (Section 3: "близкие логиты и поведение top-k")
    n_trials = 256
    head_w = rng.standard_normal((16, dim)).astype(np.float32)
    # Construct closely spaced logit rows (~1e-6 margin) to expose 1-ULP rounding flips
    head_w[1] = head_w[0] + rng.standard_normal(dim).astype(np.float32) * np.float32(1e-6)
    probe = rng.standard_normal((n_trials, dim)).astype(np.float32)
    y_ref = rms_norm_control_fp32(probe, eps=eps) @ head_w.T
    y_cand = rms_norm_reciprocal_fp32(probe, eps=eps) @ head_w.T
    top1_ref = np.argmax(y_ref, axis=-1)
    top1_cand = np.argmax(y_cand, axis=-1)
    flips = int(np.sum(top1_ref != top1_cand))

    # Separate latency benchmark (warm up first)
    bench_x = normal_x[:16].copy()
    for _ in range(10):
        _ = rms_norm_control_fp32(bench_x, eps=eps)
        _ = rms_norm_reciprocal_fp32(bench_x, eps=eps)
    t0 = time.perf_counter()
    for _ in range(n_bench_iters):
        _ = rms_norm_control_fp32(bench_x, eps=eps)
    ctrl_us = (time.perf_counter() - t0) * 1e6 / max(1, n_bench_iters)

    t0 = time.perf_counter()
    for _ in range(n_bench_iters):
        _ = rms_norm_reciprocal_fp32(bench_x, eps=eps)
    cand_us = (time.perf_counter() - t0) * 1e6 / max(1, n_bench_iters)

    strict_ok = bool(all_bitwise_ok and flips == 0)
    return F01AuditReport(
        dtype="float32",
        eps=float(eps),
        total_elements=total_elems,
        bitwise_identical_all=all_bitwise_ok,
        strict_eligible=strict_ok,
        max_abs_delta_finite=global_max_abs,
        max_ulp_finite=global_max_ulp,
        frac_bitwise_diff=round(total_diff_bits / max(1, total_elems), 5),
        near_tie_topk_flips=flips,
        near_tie_trials=n_trials,
        edge_cases=edge_summary,
        control_us_per_call=round(ctrl_us, 2),
        candidate_us_per_call=round(cand_us, 2),
        speedup_ratio=round(ctrl_us / max(cand_us, 1e-6), 3),
    )


# ---------------------------------------------------------------------------
# F02: Shared-Scale Quantization with True Cost Accounting (Section 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F02ScaleSchemeReport:
    """Honest quality + true byte cost report for one F02 shared-scale candidate."""

    scheme: str
    bits: int
    group_blocks: int
    baseline_bytes: int
    total_cost_bytes: int
    net_saved_pct: float
    clipped_frac: float
    outlier_raw_blocks: int
    weight_rel_l2: float
    output_cosine: float
    output_snr_db: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "bits": self.bits,
            "group_blocks": self.group_blocks,
            "baseline_bytes": self.baseline_bytes,
            "total_cost_bytes": self.total_cost_bytes,
            "net_saved_pct": self.net_saved_pct,
            "clipped_frac": self.clipped_frac,
            "outlier_raw_blocks": self.outlier_raw_blocks,
            "weight_rel_l2": self.weight_rel_l2,
            "output_cosine": self.output_cosine,
            "output_snr_db": self.output_snr_db,
        }


def audit_f02_shared_scales(
    w_ref: np.ndarray,
    x_probe: np.ndarray,
    *,
    bits: int = 5,
    block_size: int = 32,
    group_blocks: int = 8,
    outlier_ratio_threshold: float = 1.6,
) -> list[F02ScaleSchemeReport]:
    """Compare per-block baseline vs median-shared and cluster+RAW-outlier shared scales (F02)."""
    w = np.asarray(w_ref, dtype=np.float32)
    xp = np.asarray(x_probe, dtype=np.float32)
    rows, cols = w.shape
    pad = (-cols) % block_size
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    n_blk_row = wp.shape[1] // block_size
    blocks = wp.reshape(rows * n_blk_row, block_size)
    n_blocks = blocks.shape[0]
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax

    # Baseline: individual FP16 scale per block
    absmax = np.max(np.abs(blocks), axis=-1)
    s_indiv = np.maximum(absmax / qmax, 1e-8).astype(np.float32)
    code_bytes = int(math.ceil((n_blocks * block_size * bits) / 8.0))
    baseline_bytes = code_bytes + n_blocks * 2

    y_ref = (xp @ w.T).reshape(-1)
    y_norm = float(np.linalg.norm(y_ref)) + 1e-12
    w_norm = float(np.linalg.norm(w)) + 1e-12

    def _eval(name: str, scales: np.ndarray, total_bytes: int, n_outliers: int) -> F02ScaleSchemeReport:
        q_raw = np.round(blocks / scales[:, None])
        clipped = float(np.mean((q_raw < qmin) | (q_raw > qmax)))
        q = np.clip(q_raw, qmin, qmax)
        rec = (q * scales[:, None]).reshape(rows, -1)[:, :cols]
        w_l2 = float(np.linalg.norm(w - rec)) / w_norm
        y_hat = (xp @ rec.T).reshape(-1)
        y_cos = float(np.dot(y_ref, y_hat) / (y_norm * (float(np.linalg.norm(y_hat)) + 1e-12)))
        y_snr = 20.0 * math.log10(y_norm / max(float(np.linalg.norm(y_ref - y_hat)), 1e-12))
        saved_pct = (1.0 - total_bytes / max(1, baseline_bytes)) * 100.0
        return F02ScaleSchemeReport(
            scheme=name,
            bits=bits,
            group_blocks=group_blocks,
            baseline_bytes=baseline_bytes,
            total_cost_bytes=total_bytes,
            net_saved_pct=round(saved_pct, 3),
            clipped_frac=round(clipped, 5),
            outlier_raw_blocks=n_outliers,
            weight_rel_l2=round(w_l2, 5),
            output_cosine=round(y_cos, 5),
            output_snr_db=round(y_snr, 2),
        )

    reports = [_eval("per_block_baseline", s_indiv, baseline_bytes, 0)]

    # Group blocks for median shared scale
    pad_g = (-n_blocks) % group_blocks
    s_pad = np.pad(s_indiv, (0, pad_g), mode="edge") if pad_g else s_indiv
    g_mat = s_pad.reshape(-1, group_blocks)
    n_groups = g_mat.shape[0]
    s_med = np.repeat(np.median(g_mat, axis=-1), group_blocks)[:n_blocks]
    med_bytes = code_bytes + n_groups * 2
    reports.append(_eval("median_shared", s_med, med_bytes, 0))

    # Cluster shared scale + explicit RAW individual scale for outlier blocks (costing bitmask + outlier scales!)
    ratio = s_indiv / np.maximum(s_med, 1e-8)
    is_outlier = (ratio > outlier_ratio_threshold) | (ratio < (1.0 / outlier_ratio_threshold))
    s_hybrid = np.where(is_outlier, s_indiv, s_med)
    n_out = int(np.sum(is_outlier))
    bitmask_bytes = (n_blocks + 7) // 8
    hybrid_bytes = code_bytes + n_groups * 2 + bitmask_bytes + n_out * 2
    reports.append(_eval("median_plus_raw_outliers", s_hybrid, hybrid_bytes, n_out))

    return reports


# ---------------------------------------------------------------------------
# F03: Affine Output Corrections y' = (1 + alpha) * y_comp + beta (Section 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F03CorrectionReport:
    """Held-out evaluation of F03 affine correction modes (none / alpha / beta / alpha+beta)."""

    mode: str
    extra_param_bytes: int
    extra_flops_per_token: int
    test_output_cosine: float
    test_output_snr_db: float
    test_rel_l2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "extra_param_bytes": self.extra_param_bytes,
            "extra_flops_per_token": self.extra_flops_per_token,
            "test_output_cosine": self.test_output_cosine,
            "test_output_snr_db": self.test_output_snr_db,
            "test_rel_l2": self.test_rel_l2,
        }


def audit_f03_affine_correction(
    y_ref_cal: np.ndarray,
    y_comp_cal: np.ndarray,
    y_ref_test: np.ndarray,
    y_comp_test: np.ndarray,
) -> list[F03CorrectionReport]:
    """Calibrate ``y' = (1 + alpha) * y_comp + beta`` on calibration split, evaluate on held-out split."""
    rc = np.asarray(y_ref_cal, dtype=np.float32)
    cc = np.asarray(y_comp_cal, dtype=np.float32)
    rt = np.asarray(y_ref_test, dtype=np.float32)
    ct = np.asarray(y_comp_test, dtype=np.float32)
    out_dim = int(rc.shape[-1])
    rt_flat = rt.reshape(-1)
    rt_norm = float(np.linalg.norm(rt_flat)) + 1e-12

    def _score(mode: str, pred: np.ndarray, p_bytes: int, flops: int) -> F03CorrectionReport:
        pf = pred.reshape(-1)
        cos = float(np.dot(rt_flat, pf) / (rt_norm * (float(np.linalg.norm(pf)) + 1e-12)))
        diff_n = float(np.linalg.norm(rt_flat - pf))
        snr = 20.0 * math.log10(rt_norm / max(diff_n, 1e-12))
        return F03CorrectionReport(
            mode=mode,
            extra_param_bytes=p_bytes,
            extra_flops_per_token=flops,
            test_output_cosine=round(cos, 5),
            test_output_snr_db=round(snr, 2),
            test_rel_l2=round(diff_n / rt_norm, 5),
        )

    # 1. None
    res = [_score("none", ct, 0, 0)]

    # 2. Alpha-only: min ||(1+a)*c - r||^2 -> (1+a) = (c.r) / (c.c + eps)
    num = np.sum(cc * rc, axis=0)
    den = np.sum(cc * cc, axis=0) + 1e-8
    scale_only = (num / den).astype(np.float32)
    res.append(_score("alpha_only", ct * scale_only[None, :], out_dim * 2, out_dim))

    # 3. Beta-only: b = mean(r - c)
    beta_only = np.mean(rc - cc, axis=0).astype(np.float32)
    res.append(_score("beta_only", ct + beta_only[None, :], out_dim * 2, out_dim))

    # 4. Alpha + Beta (ordinary least squares per output channel)
    mean_c = np.mean(cc, axis=0)
    mean_r = np.mean(rc, axis=0)
    cov = np.mean((cc - mean_c) * (rc - mean_r), axis=0)
    var = np.mean((cc - mean_c) ** 2, axis=0) + 1e-8
    slope = (cov / var).astype(np.float32)
    intercept = (mean_r - slope * mean_c).astype(np.float32)
    res.append(_score("alpha_plus_beta", ct * slope[None, :] + intercept[None, :], out_dim * 4, out_dim * 2))
    return res


__all__ = [
    "rms_norm_control_fp32",
    "rms_norm_reciprocal_fp32",
    "F01AuditReport",
    "audit_f01_rms",
    "F02ScaleSchemeReport",
    "audit_f02_shared_scales",
    "F03CorrectionReport",
    "audit_f03_affine_correction",
]
