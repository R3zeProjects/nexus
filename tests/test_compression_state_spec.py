from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import numpy as np
import pytest

from nexus_simple.runtimes.erpack import (
    CODEC_FIELD_DICT,
    CODEC_FIELD_ZLIB,
    CODEC_RAW,
    CODEC_RAW_ZLIB,
    ERPACK_HEADER_FMT,
    ERPACK_HEADER_SIZE,
    ERPACK_INDEX_ENTRY_FMT,
    GGML_BLOCK_SPECS,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGML_TYPE_RAW_META,
    ErpackReader,
    ErpackValidationError,
    ErpackWriter,
    ExpertTraceMetrics,
    decode_erpack_block,
    decode_field_exact,
    encode_erpack_block,
    encode_field_exact,
    evaluate_bit_dict_decision,
    merge_ggml_fields,
    split_ggml_fields,
)
from nexus_simple.runtimes.formula_audit import (
    audit_f01_rms,
    audit_f02_shared_scales,
    audit_f03_affine_correction,
)
from nexus_simple.runtimes.trigate_state import (
    StateCheckpoint,
    StateContractError,
    TriGateParameters,
    count_gru_params,
    count_trigate_params,
    get_torch_state_cells,
    load_state_checkpoint,
    required_scratch_elems,
    save_state_checkpoint,
    state_rollout,
    state_step,
)

# ---------------------------------------------------------------------------
# P0: PACK Bit-Word Dictionary Formula, RAW Fallback & Corrupt Block Rejection
# ---------------------------------------------------------------------------


def test_p0_bit_dict_formula_boundaries_and_ieee_bit_exactness() -> None:
    # d == 1 -> b == 0, accepted when n*w > w + extra
    const_field = struct.pack("<H", 0x8000) * 64  # 64 copies of -0.0 (fp16)
    dec, _, _ = evaluate_bit_dict_decision(const_field, 2, limit=256, extra_bytes=4)
    assert dec.unique_words == 1
    assert dec.index_bits == 0
    assert dec.accepted is True

    # Preserve distinct IEEE-754 bit patterns: +0.0 (0x0000), -0.0 (0x8000), two NaN payloads (0x7E01, 0x7E02)
    patterns = [0x0000, 0x8000, 0x7E01, 0x7E02]
    raw_special = b"".join(struct.pack("<H", patterns[i % 4]) for i in range(256))
    enc, dec2 = encode_field_exact(raw_special, 2)
    assert dec2.accepted is True
    assert dec2.unique_words == 4
    assert dec2.index_bits == 2
    rec, pos = decode_field_exact(memoryview(enc), 0, len(raw_special))
    assert pos == len(enc)
    assert rec == raw_special  # Exact byte/bit identity!

    # High-entropy random words where d > limit or dict >= raw -> MUST fall back to RAW
    rng = np.random.default_rng(7)
    rand_u16 = rng.integers(0, 65536, size=512, dtype=np.uint16).tobytes()
    enc_r, dec_r = encode_field_exact(rand_u16, 2, limit=64)
    assert dec_r.accepted is False
    assert enc_r[0] == 0  # _FIELD_MODE_RAW
    assert enc_r[1:] == rand_u16

    # Block-level RAW fallback on incompressible random bytes
    rand_blk = rng.integers(0, 256, size=176 * 32, dtype=np.uint8).tobytes()
    codec, payload = encode_erpack_block(
        rand_blk, GGML_TYPE_Q5_K, allowed_codecs=(CODEC_RAW, CODEC_FIELD_DICT, CODEC_RAW_ZLIB, CODEC_FIELD_ZLIB)
    )
    assert codec == CODEC_RAW
    assert payload == rand_blk


def test_p0_corrupted_erpack_rejected_before_returning_or_caching(tmp_path: Path) -> None:
    p = tmp_path / "valid.erpack"
    raw0 = struct.pack("<H", 0x3C00) * 12 + b"\x11" * (24 * 64 - 24)
    raw1 = b"GGUF_PAD_AND_DATA" * 64
    with ErpackWriter(p, allowed_codecs=(CODEC_RAW, CODEC_FIELD_DICT)) as wr:
        wr.write_block(raw0, GGML_TYPE_Q5_1)
        wr.write_block(raw1, GGML_TYPE_RAW_META)

    # 1. Corrupt payload byte -> read_verified MUST fail and MUST NOT publish to cache
    bad_pay = tmp_path / "bad_payload.erpack"
    data = bytearray(p.read_bytes())
    data[ERPACK_HEADER_SIZE + 5] ^= 0xFF
    bad_pay.write_bytes(data)
    with ErpackReader(bad_pay, enable_cache=True) as rd:
        with pytest.raises(ErpackValidationError):
            rd.read_verified(0)
        assert 0 not in rd._cache

    # 2. Corrupt index byte -> open MUST fail on index SHA-256
    bad_idx = tmp_path / "bad_index.erpack"
    data2 = bytearray(p.read_bytes())
    data2[-5] ^= 0x01
    bad_idx.write_bytes(data2)
    with pytest.raises(ErpackValidationError):
        ErpackReader(bad_idx)

    # 3. Unknown codec injected with valid index SHA-256 -> open MUST fail before reading
    bad_codec = tmp_path / "bad_codec.erpack"
    orig = bytearray(p.read_bytes())
    hdr = list(struct.unpack(ERPACK_HEADER_FMT, orig[:ERPACK_HEADER_SIZE]))
    idx_off, idx_sz = hdr[6], hdr[7]
    idx_buf = bytearray(orig[idx_off : idx_off + idx_sz])
    e0 = list(struct.unpack_from(ERPACK_INDEX_ENTRY_FMT, idx_buf, 0))
    e0[3] = 99  # unknown codec
    struct.pack_into(ERPACK_INDEX_ENTRY_FMT, idx_buf, 0, *e0)
    hdr[8] = hashlib.sha256(idx_buf).digest()
    orig[:ERPACK_HEADER_SIZE] = struct.pack(ERPACK_HEADER_FMT, *hdr)
    orig[idx_off : idx_off + idx_sz] = idx_buf
    bad_codec.write_bytes(orig)
    with pytest.raises(ErpackValidationError):
        ErpackReader(bad_codec)

    # 4. Decompression bomb / max_block_bytes limit
    with pytest.raises(ErpackValidationError):
        ErpackReader(p, max_block_bytes=64)

    # 5. Truncated RAW payload
    with pytest.raises(ErpackValidationError):
        decode_erpack_block(b"short", CODEC_RAW, GGML_TYPE_RAW_META, 100)


# ---------------------------------------------------------------------------
# P1: Bit-Exact Round-Trip for Real GGML Types (Q5_1, Q5_K, Q6_K, Q8_0, Q4_K)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gtype", [GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K])
def test_p1_ggml_field_split_merge_and_codec_roundtrip(gtype: int) -> None:
    spec = GGML_BLOCK_SPECS[gtype]
    rng = np.random.default_rng(100 + gtype)
    # Build 64 blocks with repeating scale words (so FIELD_DICT triggers!) + 13 odd padding bytes
    buf = bytearray()
    pal = [0x3C00, 0x3800, 0x8000, 0x3E00]
    for i in range(64):
        blk = bytearray(rng.integers(0, 256, size=spec.block_bytes, dtype=np.uint8).tobytes())
        for f in spec.fields:
            if f.word_width == 2:
                struct.pack_into("<H", blk, f.offset, pal[i % 4])
        buf += blk
    raw = bytes(buf) + b"\xAB" * 13

    planes, rem, n_blocks = split_ggml_fields(raw, gtype)
    assert n_blocks == 64
    assert rem == b"\xAB" * 13
    assert merge_ggml_fields(planes, rem, gtype, n_blocks) == raw

    for codecs in ((CODEC_RAW, CODEC_FIELD_DICT), (CODEC_RAW, CODEC_FIELD_ZLIB)):
        codec, payload = encode_erpack_block(raw, gtype, allowed_codecs=codecs)
        rec = decode_erpack_block(payload, codec, gtype, len(raw))
        assert rec == raw


def test_p1_full_erpack_container_export_sha256_and_acmf_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    blocks = [
        (b"GGUF_HEADER" + b"\x00" * 501, GGML_TYPE_RAW_META),
        (b"".join(struct.pack("<HH", 0x3C00, 0x8000) + rng.integers(0, 256, 20, dtype=np.uint8).tobytes() for _ in range(128)), GGML_TYPE_Q5_1),
        (b"\x00" * 19, GGML_TYPE_RAW_META),  # alignment padding preserved bit-exact!
        (rng.integers(0, 256, size=176 * 32, dtype=np.uint8).tobytes(), GGML_TYPE_Q5_K),
        (rng.integers(0, 256, size=210 * 32, dtype=np.uint8).tobytes(), GGML_TYPE_Q6_K),
    ]
    full_orig = b"".join(b for b, _ in blocks)
    expected_sha = hashlib.sha256(full_orig).digest()

    sidecar = tmp_path / "model.erpack"
    exported = tmp_path / "reconstructed.gguf"
    with ErpackWriter(sidecar, allowed_codecs=(CODEC_RAW, CODEC_FIELD_DICT, CODEC_FIELD_ZLIB)) as wr:
        for b, gt in blocks:
            wr.write_block(b, gt)

    with ErpackReader(sidecar) as rd:
        got_sha = rd.export_verified(exported)
        assert got_sha == expected_sha
        assert exported.read_bytes() == full_orig
        assert rd.summary()["block_count"] == len(blocks)

    # Separated ACMF metrics (Section 2.3)
    tr = ExpertTraceMetrics()
    tr.record_step(0, [2, 5, 9])
    tr.record_step(0, [2, 5, 11])
    tr.record_step(0, [2, 7, 11])
    assert tr.top_resident_experts(0, 2) == [2, 5] or tr.top_resident_experts(0, 1) == [2]
    assert tr.co_activation_strength(0, 2, 5) == 1.0
    assert tr.step_transition[(0, 5, 11)] >= 1
    assert ExpertTraceMetrics.should_enable_prefetch(
        baseline_reads=100, prefetch_reads=120, baseline_wait_ms=10.0, prefetch_wait_ms=10.5
    ) is False
    assert ExpertTraceMetrics.should_enable_prefetch(
        baseline_reads=100, prefetch_reads=110, baseline_wait_ms=10.0, prefetch_wait_ms=7.5
    ) is True


# ---------------------------------------------------------------------------
# F1: Isolated Formula & Scale Audit (F01, F02, F03)
# ---------------------------------------------------------------------------


def test_f1_formula_and_scale_audit_harness() -> None:
    f01 = audit_f01_rms(dim=256, eps=1e-6, n_bench_iters=20, seed=11)
    assert f01.dtype == "float32"
    assert set(f01.edge_cases.keys()) == {"normal_llm", "all_zeros", "subnormals", "extreme_scale_shift", "nan_and_inf"}
    assert f01.strict_eligible == (f01.bitwise_identical_all and f01.near_tie_topk_flips == 0)
    assert f01.control_us_per_call >= 0.0 and f01.candidate_us_per_call >= 0.0

    rng = np.random.default_rng(19)
    w = rng.standard_normal((64, 256)).astype(np.float32) * 0.05
    w[:, :32] *= 10.0  # strong block scale outlier
    x_cal = rng.standard_normal((32, 256)).astype(np.float32)
    x_te = rng.standard_normal((32, 256)).astype(np.float32)

    f02 = {r.scheme: r for r in audit_f02_shared_scales(w, x_te, bits=5, block_size=32, group_blocks=8)}
    assert f02["median_plus_raw_outliers"].output_snr_db > f02["median_shared"].output_snr_db
    assert f02["median_plus_raw_outliers"].outlier_raw_blocks > 0

    w_noisy = w * 0.92 + 0.01
    f03 = {r.mode: r for r in audit_f03_affine_correction(x_cal @ w.T, x_cal @ w_noisy.T, x_te @ w.T, x_te @ w_noisy.T)}
    assert set(f03.keys()) == {"none", "alpha_only", "beta_only", "alpha_plus_beta"}
    assert f03["alpha_plus_beta"].test_output_snr_db > f03["none"].test_output_snr_db


# ---------------------------------------------------------------------------
# S1 & S2: TriGate v0 Exact Contract, Stability, Zero-Drift Resume & Controls
# ---------------------------------------------------------------------------


def test_s1_trigate_exact_formula_boundaries_mask_and_contract() -> None:
    assert count_gru_params(64, 64) == 24_960
    assert count_trigate_params(64, 64) == 8_448

    h_dim, d_dim = 4, 2
    params = TriGateParameters(
        wg=np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        wv=np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        u=np.zeros(h_dim, dtype=np.float32),
        a=np.zeros(h_dim, dtype=np.float32),
        bg=np.array([0.0, 1.0, 2.5, 0.5], dtype=np.float32),  # s=0 (peak g=1), s=1 (edge g=0), s=2.5 (beyond g=0), s=0.5 (g=0.5)
        bv=np.zeros(h_dim, dtype=np.float32),
        c=0.0,
        d=1.0,
    )
    x = np.array([[0.0, 0.8]], dtype=np.float32)
    # Include -0.0 in previous state to verify exact sign-bit preservation when g==0!
    prev = np.array([[0.2, np.float32(-0.0), -0.4, 0.0]], dtype=np.float32)
    nxt = np.empty_like(prev)
    scratch = np.empty(required_scratch_elems(1, h_dim), dtype=np.float32)

    tel = state_step(x, prev, params, scratch, nxt)
    assert nxt[0, 0] == pytest.approx(0.8, abs=1e-6)  # g == 1 -> exact copy of v
    assert nxt.view(np.uint32)[0, 1] == np.float32(-0.0).view(np.uint32)  # g == 0 edge -> exact -0.0 bit preserved!
    assert nxt[0, 2] == pytest.approx(-0.4, abs=0.0)  # |s - c| > d -> non-monotonic g == 0 -> preserved!
    assert nxt[0, 3] == pytest.approx(0.4, abs=1e-6)  # g == 0.5 -> 0 + 0.5 * 0.8 = 0.4
    assert tel.frac_g_zero == pytest.approx(0.5)
    assert tel.frac_g_one == pytest.approx(0.25)

    # Padding / inactive mask MUST leave state bit-for-bit identical (including -0.0)
    nxt2 = np.full_like(prev, 99.0)
    state_step(x, prev, params, scratch, nxt2, active_mask=np.array([False]))
    assert np.array_equal(nxt2.view(np.uint32), prev.view(np.uint32))

    # Contract errors MUST NOT mutate previous or next_state
    sentinel = np.full_like(prev, 7.0)
    prev_copy = prev.copy()
    with pytest.raises(StateContractError):
        state_step(np.array([[np.nan, 0.0]], dtype=np.float32), prev, params, scratch, sentinel)
    assert np.array_equal(prev.view(np.uint32), prev_copy.view(np.uint32))
    assert np.all(sentinel == 7.0)

    with pytest.raises(StateContractError):
        state_step(x, prev, params, scratch, prev)  # aliasing previous & next_state
    with pytest.raises(StateContractError):
        state_step(x, prev, params, np.empty(2, dtype=np.float32), sentinel)  # tiny scratch

    # Cross-cell checkpoint rejection (GRU checkpoint refused by TriGate loader)
    bad_ckpt = StateCheckpoint("gru", "0", "float32", d_dim, h_dim, 1, 0, prev.tobytes())
    with pytest.raises(StateContractError):
        load_state_checkpoint(bad_ckpt, params)


@pytest.mark.parametrize("n_steps", [1, 24, 96, 384, 1024])
def test_s1_long_horizon_stability_and_zero_drift_checkpoint_resume(n_steps: int) -> None:
    rng = np.random.default_rng(300 + n_steps)
    params = TriGateParameters.random_init(8, 16, seed=13)
    xs = rng.standard_normal((n_steps, 3, 8)).astype(np.float32) * 0.7
    # Inject a long inactive pause in the middle for long horizons
    mask = np.ones((n_steps, 3), dtype=bool)
    if n_steps >= 24:
        mask[n_steps // 3 : n_steps // 2, 1] = False
    h0 = np.zeros((3, 16), dtype=np.float32)

    outs_full, h_full, _ = state_rollout(xs, h0, params, active_mask=mask)
    assert np.all(np.isfinite(outs_full))
    assert np.max(np.abs(outs_full)) <= 1.0

    # Verify inactive pause did not modify sample 1 state
    if n_steps >= 24:
        a, b = n_steps // 3, n_steps // 2
        assert np.array_equal(outs_full[a - 1, 1].view(np.uint32), outs_full[b - 1, 1].view(np.uint32))

    # Split rollout with checkpoint save/reload -> MUST produce bit-identical final state (0 drift!)
    split = max(1, n_steps // 2)
    _, h_mid, _ = state_rollout(xs[:split], h0, params, active_mask=mask[:split])
    ckpt = save_state_checkpoint(h_mid, params, step_index=split)
    h_restored = load_state_checkpoint(ckpt, params)
    if split < n_steps:
        _, h_resumed, _ = state_rollout(xs[split:], h_restored, params, active_mask=mask[split:])
    else:
        h_resumed = h_restored
    assert np.array_equal(h_full.view(np.uint32), h_resumed.view(np.uint32))


def test_s2_torch_controlled_cells_param_budget_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    TriGateCellTorch, DiagSigmoidCellTorch, DiagHardGateCellTorch, GRUControlTorch = get_torch_state_cells()

    assert GRUControlTorch(64, 64).param_count() == 24_960
    assert TriGateCellTorch(64, 64).param_count() == 8_448
    assert DiagSigmoidCellTorch(64, 64).param_count() == 8_448
    assert DiagHardGateCellTorch(64, 64).param_count() == 8_448

    torch.manual_seed(9)
    xs = torch.randn(10, 4, 8)
    mask = torch.ones(10, 4, dtype=torch.bool)
    mask[5:, 0] = False

    for cls in (GRUControlTorch, DiagSigmoidCellTorch, DiagHardGateCellTorch, TriGateCellTorch):
        cell = cls(8, 16)
        outs, h_last, stats = cell(xs, active_mask=mask)
        assert outs.shape == (10, 4, 16)
        assert h_last.shape == (4, 16)
        assert torch.equal(outs[4, 0], outs[9, 0])  # inactive mask freezes state exactly
        loss = h_last.pow(2).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in cell.parameters())
        assert 0.0 <= stats["frac_g_zero"] <= 1.0
