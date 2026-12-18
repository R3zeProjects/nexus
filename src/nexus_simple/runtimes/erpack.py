"""ERPACK v0: exact lossless GGML block packing, verified sidecar container, and ACMF trace metrics.

Implements Section 2 (PACK & PLACEMENT) of Nexus Compression and State Spec 0.1:
- Bit-exact reversible field splitting for real GGML block structs verified against
  ``third_party/nexus_llama/ggml/src/ggml-common.h`` (``Q5_1``, ``Q8_0``, ``Q4_K``, ``Q5_K``, ``Q6_K``).
- Exact bit-word dictionary decision rule (sorted strictly by raw bit pattern, never float equality),
  evaluated independently of entropy coders (zlib/zstd), always falling back to RAW when size does not shrink.
- Independently decodable ERPACK v0 sidecar blocks with pre-decode bounds/overflow/index-hash validation,
  per-block SHA-256 verification (``read_verified``), and full byte-for-byte GGUF SHA-256 export verification.
- Separated ACMF trace metrics (frequency, same-step co-activation, cross-step transition) without touching
  native top-k routing or mutating the original GGUF.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import struct
from typing import Any, BinaryIO, Sequence
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Verified GGML Block Struct Definitions (from third_party/nexus_llama/ggml/src/ggml-common.h)
# ---------------------------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_RAW_META = 0xFFFF  # GGUF header / alignment padding / unsplit raw bytes


@dataclass(frozen=True)
class GGMLFieldSpec:
    """One contiguous field inside a GGML quantization block."""

    name: str
    offset: int
    size: int  # bytes per block
    word_width: int  # raw bit-word width in bytes for dictionary analysis (1, 2, or 4)


@dataclass(frozen=True)
class GGMLBlockSpec:
    """Exact byte layout of a GGML quantization block."""

    ggml_type: int
    name: str
    block_elems: int
    block_bytes: int
    fields: tuple[GGMLFieldSpec, ...]


# Strictly matched to static_assert(sizeof(block_*)) in ggml-common.h
GGML_BLOCK_SPECS: dict[int, GGMLBlockSpec] = {
    GGML_TYPE_F32: GGMLBlockSpec(
        ggml_type=GGML_TYPE_F32,
        name="F32",
        block_elems=1,
        block_bytes=4,
        fields=(GGMLFieldSpec("val", 0, 4, 4),),
    ),
    GGML_TYPE_F16: GGMLBlockSpec(
        ggml_type=GGML_TYPE_F16,
        name="F16",
        block_elems=1,
        block_bytes=2,
        fields=(GGMLFieldSpec("val", 0, 2, 2),),
    ),
    GGML_TYPE_BF16: GGMLBlockSpec(
        ggml_type=GGML_TYPE_BF16,
        name="BF16",
        block_elems=1,
        block_bytes=2,
        fields=(GGMLFieldSpec("val", 0, 2, 2),),
    ),
    # block_q5_1: ggml_half d (2B), ggml_half m (2B), uint8 qh[4] (4B), uint8 qs[16] (16B) = 24B / 32 elems
    GGML_TYPE_Q5_1: GGMLBlockSpec(
        ggml_type=GGML_TYPE_Q5_1,
        name="Q5_1",
        block_elems=32,
        block_bytes=24,
        fields=(
            GGMLFieldSpec("d", 0, 2, 2),
            GGMLFieldSpec("m", 2, 2, 2),
            GGMLFieldSpec("qh", 4, 4, 4),
            GGMLFieldSpec("qs", 8, 16, 1),
        ),
    ),
    # block_q8_0: ggml_half d (2B), int8 qs[32] (32B) = 34B / 32 elems
    GGML_TYPE_Q8_0: GGMLBlockSpec(
        ggml_type=GGML_TYPE_Q8_0,
        name="Q8_0",
        block_elems=32,
        block_bytes=34,
        fields=(
            GGMLFieldSpec("d", 0, 2, 2),
            GGMLFieldSpec("qs", 2, 32, 1),
        ),
    ),
    # block_q4_K: ggml_half d (2B), ggml_half dmin (2B), uint8 scales[12] (12B), uint8 qs[128] (128B) = 144B / 256 elems
    GGML_TYPE_Q4_K: GGMLBlockSpec(
        ggml_type=GGML_TYPE_Q4_K,
        name="Q4_K",
        block_elems=256,
        block_bytes=144,
        fields=(
            GGMLFieldSpec("d", 0, 2, 2),
            GGMLFieldSpec("dmin", 2, 2, 2),
            GGMLFieldSpec("scales", 4, 12, 1),
            GGMLFieldSpec("qs", 16, 128, 1),
        ),
    ),
    # block_q5_K: ggml_half d (2B), ggml_half dmin (2B), uint8 scales[12] (12B), uint8 qh[32] (32B), uint8 qs[128] (128B) = 176B / 256 elems
    GGML_TYPE_Q5_K: GGMLBlockSpec(
        ggml_type=GGML_TYPE_Q5_K,
        name="Q5_K",
        block_elems=256,
        block_bytes=176,
        fields=(
            GGMLFieldSpec("d", 0, 2, 2),
            GGMLFieldSpec("dmin", 2, 2, 2),
            GGMLFieldSpec("scales", 4, 12, 1),
            GGMLFieldSpec("qh", 16, 32, 1),
            GGMLFieldSpec("qs", 48, 128, 1),
        ),
    ),
    # block_q6_K: uint8 ql[128] (128B), uint8 qh[64] (64B), int8 scales[16] (16B), ggml_half d (2B) = 210B / 256 elems
    GGML_TYPE_Q6_K: GGMLBlockSpec(
        ggml_type=GGML_TYPE_Q6_K,
        name="Q6_K",
        block_elems=256,
        block_bytes=210,
        fields=(
            GGMLFieldSpec("ql", 0, 128, 1),
            GGMLFieldSpec("qh", 128, 64, 1),
            GGMLFieldSpec("scales", 192, 16, 1),
            GGMLFieldSpec("d", 208, 2, 2),
        ),
    ),
}

# Sanity-check our GGML table definitions at import time
for _gt, _spec in GGML_BLOCK_SPECS.items():
    assert sum(f.size for f in _spec.fields) == _spec.block_bytes, f"Bad GGML spec for {_spec.name}"


# ---------------------------------------------------------------------------
# Exceptions & Constants
# ---------------------------------------------------------------------------


class ErpackValidationError(ValueError):
    """Raised before returning any bytes if ERPACK header, index, bounds, or SHA-256 fails."""


ERPACK_MAGIC = b"ERPK"
ERPACK_VERSION = 0
ERPACK_HEADER_FMT = "<4sIQ32sIIQQ32s"
ERPACK_HEADER_SIZE = struct.calcsize(ERPACK_HEADER_FMT)  # 104 bytes
ERPACK_INDEX_ENTRY_FMT = "<QIHBBQII32s"
ERPACK_INDEX_ENTRY_SIZE = struct.calcsize(ERPACK_INDEX_ENTRY_FMT)  # 64 bytes

CODEC_RAW = 0
CODEC_FIELD_DICT = 1
CODEC_RAW_ZLIB = 2
CODEC_FIELD_ZLIB = 3
KNOWN_CODECS = frozenset({CODEC_RAW, CODEC_FIELD_DICT, CODEC_RAW_ZLIB, CODEC_FIELD_ZLIB})

CODEC_NAMES: dict[int, str] = {
    CODEC_RAW: "RAW",
    CODEC_FIELD_DICT: "FIELD_DICT",
    CODEC_RAW_ZLIB: "RAW_ZLIB",
    CODEC_FIELD_ZLIB: "FIELD_ZLIB",
}

DEFAULT_MAX_BLOCK_BYTES = 16 * 1024 * 1024  # 16 MiB hard decompression bomb cap
DEFAULT_DICT_LIMIT = 4096


# ---------------------------------------------------------------------------
# Exact Bit-Word Dictionary (Section 2.1)
# ---------------------------------------------------------------------------

_WORD_DTYPE = {1: np.dtype("<u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4")}
_FIELD_MODE_RAW = 0
_FIELD_MODE_DICT = 1
_DICT_FIELD_EXTRA_BYTES = 5  # mode(1) + word_width(1) + dict_len(2) + bits(1) vs raw mode(1) -> delta = 4B + 1B


@dataclass(frozen=True)
class BitDictDecision:
    """Decision record for the Section 2.1 exact bit-word dictionary formula."""

    n_words: int
    word_width: int
    unique_words: int
    index_bits: int
    raw_bytes: int
    dict_bytes: int
    extra_bytes: int
    accepted: bool


def evaluate_bit_dict_decision(
    raw_field: bytes,
    word_width: int,
    *,
    limit: int = DEFAULT_DICT_LIMIT,
    extra_bytes: int = 4,
) -> tuple[BitDictDecision, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact Section 2.1 bit-word dictionary formula without float equality.

    Formula:
        b = ceil(log2(d))  (0 when d == 1)
        raw = n * w
        dict = d * w + ceil(n * b / 8) + extra
        accept_dict = (1 <= d <= limit) and (dict < raw)
    """
    if word_width not in _WORD_DTYPE:
        raise ValueError(f"Unsupported word_width={word_width}")
    if len(raw_field) == 0 or (len(raw_field) % word_width) != 0:
        n = len(raw_field) // word_width
        return (
            BitDictDecision(n, word_width, 0, 0, len(raw_field), len(raw_field) + extra_bytes, extra_bytes, False),
            None,
            None,
        )

    words = np.frombuffer(raw_field, dtype=_WORD_DTYPE[word_width])
    n = int(words.size)
    lim = int(limit)
    raw_sz = n * word_width
    extra_i = int(extra_bytes)

    # Exact O(N) histogram fast-paths for w=1 (uint8) and w=2 (uint16) — bit-identical to np.unique!
    uniq: np.ndarray
    inv: np.ndarray | None = None
    if word_width == 1:
        counts = np.bincount(words, minlength=256)
        uniq = np.flatnonzero(counts).astype(np.uint8)
        d = int(uniq.size)
    elif word_width == 2:
        counts = np.bincount(words, minlength=65536)
        uniq = np.flatnonzero(counts).astype("<u2")
        d = int(uniq.size)
    else:
        # w == 4: early reject when a 4096-word prefix already exceeds dict limit (d >= sample_d > limit)
        if n > 4096:
            sample_d = int(np.unique(words[:4096]).size)
            if sample_d > lim:
                dec = BitDictDecision(n, word_width, sample_d, int(math.ceil(math.log2(sample_d))), raw_sz, raw_sz + extra_i, extra_i, False)
                return dec, None, None
        uniq, inv = np.unique(words, return_inverse=True)
        d = int(uniq.size)

    b = 0 if d <= 1 else int(math.ceil(math.log2(d)))
    idx_bytes = 0 if b == 0 else int((n * b + 7) // 8)
    dict_sz = d * word_width + idx_bytes + extra_i
    accepted = bool(1 <= d <= lim and dict_sz < raw_sz)
    dec = BitDictDecision(
        n_words=n,
        word_width=word_width,
        unique_words=d,
        index_bits=b,
        raw_bytes=raw_sz,
        dict_bytes=dict_sz,
        extra_bytes=extra_i,
        accepted=accepted,
    )
    if not accepted:
        return dec, None, None

    if inv is None:
        if word_width == 1:
            lut = np.empty(256, dtype=np.uint32)
        else:
            lut = np.empty(65536, dtype=np.uint32)
        lut[uniq] = np.arange(d, dtype=np.uint32)
        inv = lut[words]
    else:
        inv = inv.astype(np.uint32, copy=False)
    return dec, uniq, inv


def _pack_u32_bits(indices: np.ndarray, bits: int) -> bytes:
    """Tightly pack unsigned integer indices using ``bits`` bits each (little-endian bitstream)."""
    n = int(indices.size)
    if bits == 0 or n == 0:
        return b""
    if bits == 8:
        return indices.astype(np.uint8, copy=False).tobytes()
    if bits == 16:
        return indices.astype("<u2", copy=False).tobytes()
    if bits == 1:
        return np.packbits(indices.astype(np.uint8, copy=False) & 1, bitorder="little").tobytes()
    if bits == 2:
        pad = (-n) % 4
        arr = np.pad(indices.astype(np.uint8, copy=False), (0, pad)) if pad else indices.astype(np.uint8, copy=False)
        packed = (arr[0::4] & 3) | ((arr[1::4] & 3) << 2) | ((arr[2::4] & 3) << 4) | ((arr[3::4] & 3) << 6)
        return packed.tobytes()
    if bits == 3:
        pad = (-n) % 8
        arr = np.pad(indices.astype(np.uint32, copy=False), (0, pad)) if pad else indices.astype(np.uint32, copy=False)
        g = arr.reshape(-1, 8)
        v24 = (
            (g[:, 0] & 7)
            | ((g[:, 1] & 7) << 3)
            | ((g[:, 2] & 7) << 6)
            | ((g[:, 3] & 7) << 9)
            | ((g[:, 4] & 7) << 12)
            | ((g[:, 5] & 7) << 15)
            | ((g[:, 6] & 7) << 18)
            | ((g[:, 7] & 7) << 21)
        )
        out_tri = np.empty((g.shape[0], 3), dtype=np.uint8)
        out_tri[:, 0] = v24 & 0xFF
        out_tri[:, 1] = (v24 >> 8) & 0xFF
        out_tri[:, 2] = (v24 >> 16) & 0xFF
        return out_tri.reshape(-1)[: (n * 3 + 7) // 8].tobytes()
    if bits == 4:
        pad = (-n) % 2
        arr = np.pad(indices.astype(np.uint8, copy=False), (0, pad)) if pad else indices.astype(np.uint8, copy=False)
        packed = (arr[0::2] & 15) | ((arr[1::2] & 15) << 4)
        return packed.tobytes()

    # Fast byte-chunked general packer for arbitrary 5..15 bits without 2D bool/uint8 blowup:
    # Pack groups of 8 indices into `bits` bytes using exact bitwise OR over uint8 chunks
    total_bits = n * bits
    out_bytes = (total_bits + 7) // 8
    pad = (-n) % 8
    arr = np.pad(indices.astype(np.uint64, copy=False), (0, pad)) if pad else indices.astype(np.uint64, copy=False)
    g = arr.reshape(-1, 8)
    packed_words = np.zeros(g.shape[0], dtype=np.uint64)
    # Since bits <= 15, 8 * 15 = 120 <= 128 bits -> split cleanly into low 64 bits and high 64 bits
    if bits <= 8:
        for k in range(8):
            packed_words |= g[:, k] << (k * bits)
        raw_u8 = packed_words.view(np.uint8).reshape(-1, 8)[:, :bits].reshape(-1)
        return raw_u8[:out_bytes].tobytes()
    # bits in 9..15: up to 15 bytes per 8 elements (two uint64 words split at 64 bits)
    lo = np.zeros(g.shape[0], dtype=np.uint64)
    hi = np.zeros(g.shape[0], dtype=np.uint64)
    for k in range(8):
        shift = k * bits
        if shift + bits <= 64:
            lo |= g[:, k] << shift
        elif shift >= 64:
            hi |= g[:, k] << (shift - 64)
        else:
            lo |= g[:, k] << shift
            hi |= g[:, k] >> (64 - shift)
    pair = np.empty((g.shape[0], 2), dtype="<u8")
    pair[:, 0] = lo
    pair[:, 1] = hi
    raw_u8 = pair.view(np.uint8).reshape(-1, 16)[:, :bits].reshape(-1)
    return raw_u8[:out_bytes].tobytes()


def _unpack_u32_bits(data: bytes, n: int, bits: int) -> np.ndarray:
    """Inverse of ``_pack_u32_bits`` with strict length validation."""
    if bits == 0:
        if len(data) != 0:
            raise ErpackValidationError(f"Expected 0 index bytes for bits=0, got {len(data)}")
        return np.zeros(n, dtype=np.uint32)
    expected_bytes = (n * bits + 7) // 8
    if len(data) != expected_bytes:
        raise ErpackValidationError(f"Truncated/extra index payload: expected {expected_bytes}B, got {len(data)}B")
    if bits == 8:
        return np.frombuffer(data, dtype=np.uint8).astype(np.uint32)
    if bits == 16:
        return np.frombuffer(data, dtype="<u2").astype(np.uint32)
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 1:
        return np.unpackbits(raw, bitorder="little")[:n].astype(np.uint32)
    if bits == 2:
        out = np.empty(raw.size * 4, dtype=np.uint32)
        out[0::4] = raw & 3
        out[1::4] = (raw >> 2) & 3
        out[2::4] = (raw >> 4) & 3
        out[3::4] = (raw >> 6) & 3
        return out[:n]
    if bits == 3:
        pad_b = (-raw.size) % 3
        rpad = np.pad(raw, (0, pad_b)) if pad_b else raw
        tri = rpad.reshape(-1, 3).astype(np.uint32)
        v24 = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
        shifts = np.arange(0, 24, 3, dtype=np.uint32)[None, :]
        return ((v24[:, None] >> shifts) & 7).reshape(-1)[:n]
    if bits == 4:
        out = np.empty(raw.size * 2, dtype=np.uint32)
        out[0::2] = raw & 15
        out[1::2] = (raw >> 4) & 15
        return out[:n]

    mask = (1 << bits) - 1
    n_groups = (n + 7) // 8
    pad_u8 = np.zeros(n_groups * 16, dtype=np.uint8)
    # Place each `bits`-byte chunk into low `bits` bytes of a 16-byte lane
    lane_src = np.zeros(n_groups * bits, dtype=np.uint8)
    lane_src[: raw.size] = raw
    pad_u8.reshape(n_groups, 16)[:, :bits] = lane_src.reshape(n_groups, bits)
    pair = pad_u8.view("<u8").reshape(n_groups, 2)
    lo = pair[:, 0]
    hi = pair[:, 1]
    out = np.empty((n_groups, 8), dtype=np.uint32)
    for k in range(8):
        shift = k * bits
        if shift + bits <= 64:
            out[:, k] = ((lo >> shift) & mask).astype(np.uint32)
        elif shift >= 64:
            out[:, k] = ((hi >> (shift - 64)) & mask).astype(np.uint32)
        else:
            take_lo = 64 - shift
            out[:, k] = (((lo >> shift) | (hi << take_lo)) & mask).astype(np.uint32)
    return out.reshape(-1)[:n]


def encode_field_exact(
    raw_field: bytes,
    word_width: int,
    *,
    limit: int = DEFAULT_DICT_LIMIT,
) -> tuple[bytes, BitDictDecision]:
    """Encode one separated field using either RAW or exact bit-word dictionary."""
    # Framing overhead: RAW uses [mode=0 (1B), payload]; DICT uses [mode=1 (1B), w(1B), d(2B), b(1B), dict, idx] -> extra=4B
    dec, uniq, inv = evaluate_bit_dict_decision(raw_field, word_width, limit=limit, extra_bytes=4)
    if not dec.accepted or uniq is None or inv is None:
        return bytes((_FIELD_MODE_RAW,)) + raw_field, dec
    hdr = struct.pack("<BBHB", _FIELD_MODE_DICT, word_width, dec.unique_words, dec.index_bits)
    idx_bytes = _pack_u32_bits(inv, dec.index_bits)
    payload = hdr + uniq.tobytes() + idx_bytes
    # Safety check: guarantee encoded size matches formula and strictly beats RAW + 1B mode tag
    if len(payload) >= len(raw_field) + 1:
        fallback = BitDictDecision(
            dec.n_words, dec.word_width, dec.unique_words, dec.index_bits,
            dec.raw_bytes, len(payload), dec.extra_bytes, False,
        )
        return bytes((_FIELD_MODE_RAW,)) + raw_field, fallback
    return payload, dec


def decode_field_exact(buf: memoryview, offset: int, expected_raw_len: int) -> tuple[bytes, int]:
    """Decode one exact field starting at ``offset``, validating all bounds and dictionary indices."""
    if offset >= len(buf):
        raise ErpackValidationError("Truncated field header in ERPACK block")
    mode = int(buf[offset])
    pos = offset + 1
    if mode == _FIELD_MODE_RAW:
        end = pos + expected_raw_len
        if end > len(buf):
            raise ErpackValidationError(f"Truncated RAW field: need {expected_raw_len}B, have {len(buf) - pos}B")
        return bytes(buf[pos:end]), end

    if mode != _FIELD_MODE_DICT:
        raise ErpackValidationError(f"Unknown ERPACK field mode: {mode}")
    if pos + 4 > len(buf):
        raise ErpackValidationError("Truncated DICT field header")
    word_width, d, bits = struct.unpack_from("<BHB", buf, pos)
    pos += 4
    if word_width not in _WORD_DTYPE:
        raise ErpackValidationError(f"Invalid word_width={word_width} in DICT field")
    if d == 0 or (expected_raw_len % word_width) != 0:
        raise ErpackValidationError(f"Invalid DICT metadata d={d}, raw_len={expected_raw_len}, w={word_width}")
    if bits > 16 or (d > 1 and (1 << bits) < d) or (d == 1 and bits != 0):
        raise ErpackValidationError(f"Invalid index bit width bits={bits} for d={d}")

    n_words = expected_raw_len // word_width
    dict_bytes = d * word_width
    idx_bytes = 0 if bits == 0 else (n_words * bits + 7) // 8
    if pos + dict_bytes + idx_bytes > len(buf):
        raise ErpackValidationError("Truncated DICT table or index stream")

    uniq = np.frombuffer(buf[pos : pos + dict_bytes], dtype=_WORD_DTYPE[word_width])
    pos += dict_bytes
    idx = _unpack_u32_bits(bytes(buf[pos : pos + idx_bytes]), n_words, bits)
    pos += idx_bytes
    if idx.size > 0 and int(idx.max()) >= d:
        raise ErpackValidationError(f"Out-of-range dictionary index {int(idx.max())} >= d={d}")
    reconstructed = uniq[idx]
    return reconstructed.tobytes(), pos


# ---------------------------------------------------------------------------
# Reversible GGML Field Splitter (AoS <-> SoA)
# ---------------------------------------------------------------------------


def split_ggml_fields(raw: bytes, ggml_type: int) -> tuple[list[bytes], bytes, int]:
    """Reversibly split a raw GGML tensor chunk into contiguous per-field byte planes + tail remainder."""
    spec = GGML_BLOCK_SPECS.get(ggml_type)
    if spec is None or len(raw) < spec.block_bytes or len(spec.fields) <= 1:
        return [raw], b"", 0
    n_blocks = len(raw) // spec.block_bytes
    aligned_len = n_blocks * spec.block_bytes
    mat = np.frombuffer(raw, dtype=np.uint8, count=aligned_len).reshape(n_blocks, spec.block_bytes)
    planes = [np.ascontiguousarray(mat[:, f.offset : f.offset + f.size]).tobytes() for f in spec.fields]
    rem = raw[aligned_len:]
    return planes, rem, n_blocks


def merge_ggml_fields(planes: Sequence[bytes], rem: bytes, ggml_type: int, n_blocks: int) -> bytes:
    """Exact bit-for-bit inverse of ``split_ggml_fields``."""
    spec = GGML_BLOCK_SPECS.get(ggml_type)
    if spec is None or n_blocks == 0 or len(spec.fields) <= 1:
        if len(planes) != 1:
            raise ErpackValidationError("Expected 1 plane for unsplit GGML type")
        return planes[0] + rem
    if len(planes) != len(spec.fields):
        raise ErpackValidationError(f"Plane count mismatch for {spec.name}: {len(planes)} != {len(spec.fields)}")
    mat = np.empty((n_blocks, spec.block_bytes), dtype=np.uint8)
    for plane, f in zip(planes, spec.fields):
        exp = n_blocks * f.size
        if len(plane) != exp:
            raise ErpackValidationError(f"Plane {f.name} size mismatch: {len(plane)} != {exp}")
        mat[:, f.offset : f.offset + f.size] = np.frombuffer(plane, dtype=np.uint8).reshape(n_blocks, f.size)
    return mat.tobytes() + rem


# ---------------------------------------------------------------------------
# Independent Block Encoding & Verified Decoding
# ---------------------------------------------------------------------------


def _encode_field_dict_payload(raw: bytes, ggml_type: int, dict_limit: int) -> bytes | None:
    spec = GGML_BLOCK_SPECS.get(ggml_type)
    if spec is None:
        return None
    planes, rem, n_blocks = split_ggml_fields(raw, ggml_type)
    if n_blocks == 0:
        return None
    parts: list[bytes] = [struct.pack("<II", n_blocks, len(rem))]
    any_dict = False
    for plane, f in zip(planes, spec.fields):
        enc, dec = encode_field_exact(plane, f.word_width, limit=dict_limit)
        if dec.accepted:
            any_dict = True
        parts.append(enc)
    if not any_dict:
        return None
    parts.append(rem)
    payload = b"".join(parts)
    return payload if len(payload) < len(raw) else None


def _decode_field_dict_payload(payload: bytes, ggml_type: int, expected_len: int) -> bytes:
    spec = GGML_BLOCK_SPECS.get(ggml_type)
    if spec is None:
        raise ErpackValidationError(f"FIELD_DICT unsupported for ggml_type={ggml_type}")
    if len(payload) < 8:
        raise ErpackValidationError("Truncated FIELD_DICT header")
    n_blocks, rem_len = struct.unpack_from("<II", payload, 0)
    if n_blocks * spec.block_bytes + rem_len != expected_len:
        raise ErpackValidationError(
            f"FIELD_DICT length mismatch: {n_blocks}*{spec.block_bytes}+{rem_len} != {expected_len}"
        )
    view = memoryview(payload)
    pos = 8
    planes: list[bytes] = []
    for f in spec.fields:
        plane, pos = decode_field_exact(view, pos, n_blocks * f.size)
        planes.append(plane)
    if pos + rem_len != len(payload):
        raise ErpackValidationError(f"FIELD_DICT trailing/missing bytes: pos={pos}, rem={rem_len}, total={len(payload)}")
    rem = bytes(view[pos : pos + rem_len])
    return merge_ggml_fields(planes, rem, ggml_type, n_blocks)


def _encode_field_zlib_payload(raw: bytes, ggml_type: int, level: int = 3) -> bytes | None:
    spec = GGML_BLOCK_SPECS.get(ggml_type)
    if spec is None or len(spec.fields) <= 1:
        return None
    planes, rem, n_blocks = split_ggml_fields(raw, ggml_type)
    if n_blocks == 0:
        return None
    soa_stream = b"".join(planes) + rem
    comp = zlib.compress(soa_stream, level=level)
    payload = struct.pack("<II", n_blocks, len(rem)) + comp
    return payload if len(payload) < len(raw) else None


def _decode_zlib_bounded(comp: bytes, expected_len: int, max_block_bytes: int) -> bytes:
    if expected_len > max_block_bytes:
        raise ErpackValidationError(f"Decoded length {expected_len} exceeds max_block_bytes={max_block_bytes}")
    dobj = zlib.decompressobj()
    try:
        out = dobj.decompress(comp, expected_len + 1)
        out += dobj.flush()
    except zlib.error as exc:
        raise ErpackValidationError(f"Corrupt zlib stream: {exc}") from exc
    if not dobj.eof or len(dobj.unused_data) > 0 or len(out) != expected_len:
        raise ErpackValidationError(f"Zlib decoded length mismatch: got {len(out)}, expected {expected_len}")
    return out


def encode_erpack_block(
    raw: bytes,
    ggml_type: int,
    *,
    allowed_codecs: Sequence[int] = (CODEC_RAW, CODEC_FIELD_DICT),
    dict_limit: int = DEFAULT_DICT_LIMIT,
    zlib_level: int = 3,
) -> tuple[int, bytes]:
    """Choose the strictly smallest lossless codec for one block, always guaranteeing RAW fallback."""
    best_codec = CODEC_RAW
    best_payload = raw

    for codec in allowed_codecs:
        if codec == CODEC_RAW:
            continue
        if codec not in KNOWN_CODECS:
            raise ValueError(f"Unknown ERPACK codec: {codec}")
        cand: bytes | None = None
        if codec == CODEC_FIELD_DICT:
            cand = _encode_field_dict_payload(raw, ggml_type, dict_limit)
        elif codec == CODEC_RAW_ZLIB:
            z = zlib.compress(raw, level=zlib_level)
            cand = z if len(z) < len(raw) else None
        elif codec == CODEC_FIELD_ZLIB:
            cand = _encode_field_zlib_payload(raw, ggml_type, level=zlib_level)

        if cand is not None and len(cand) < len(best_payload):
            best_codec = codec
            best_payload = cand

    return best_codec, best_payload


def decode_erpack_block(
    payload: bytes,
    codec: int,
    ggml_type: int,
    expected_len: int,
    *,
    max_block_bytes: int = DEFAULT_MAX_BLOCK_BYTES,
) -> bytes:
    """Decode one ERPACK block with strict bounds and decompression-bomb enforcement."""
    if expected_len <= 0 or expected_len > max_block_bytes:
        raise ErpackValidationError(f"Invalid decoded_len={expected_len} (max={max_block_bytes})")
    if codec == CODEC_RAW:
        if len(payload) != expected_len:
            raise ErpackValidationError(f"RAW payload size {len(payload)} != expected {expected_len}")
        return payload
    if codec == CODEC_FIELD_DICT:
        return _decode_field_dict_payload(payload, ggml_type, expected_len)
    if codec == CODEC_RAW_ZLIB:
        return _decode_zlib_bounded(payload, expected_len, max_block_bytes)
    if codec == CODEC_FIELD_ZLIB:
        spec = GGML_BLOCK_SPECS.get(ggml_type)
        if spec is None or len(spec.fields) <= 1:
            raise ErpackValidationError(f"FIELD_ZLIB unsupported for ggml_type={ggml_type}")
        if len(payload) < 8:
            raise ErpackValidationError("Truncated FIELD_ZLIB header")
        n_blocks, rem_len = struct.unpack_from("<II", payload, 0)
        if n_blocks * spec.block_bytes + rem_len != expected_len:
            raise ErpackValidationError("FIELD_ZLIB block geometry mismatch")
        soa = _decode_zlib_bounded(payload[8:], expected_len, max_block_bytes)
        pos = 0
        planes: list[bytes] = []
        for f in spec.fields:
            sz = n_blocks * f.size
            planes.append(soa[pos : pos + sz])
            pos += sz
        rem = soa[pos : pos + rem_len]
        return merge_ggml_fields(planes, rem, ggml_type, n_blocks)
    raise ErpackValidationError(f"Unknown ERPACK codec: {codec}")


# ---------------------------------------------------------------------------
# ERPACK v0 Sidecar Writer & Strictly Validating Reader (Section 2.2, P0/P1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ErpackBlockEntry:
    """Index metadata for one independently decodable ERPACK block."""

    src_offset: int
    decoded_len: int
    ggml_type: int
    codec: int
    flags: int
    payload_offset: int
    payload_len: int
    block_sha256: bytes


@dataclass(frozen=True)
class ErpackHeader:
    """Validated ERPACK v0 sidecar file header."""

    version: int
    src_size: int
    src_sha256: bytes
    block_count: int
    max_decoded_block: int
    index_offset: int
    index_size: int
    index_sha256: bytes


class ErpackWriter:
    """Streaming ERPACK v0 sidecar builder (never mutates original GGUF)."""

    def __init__(
        self,
        dst_path: str | Path,
        *,
        allowed_codecs: Sequence[int] = (CODEC_RAW, CODEC_FIELD_DICT),
        dict_limit: int = DEFAULT_DICT_LIMIT,
        zlib_level: int = 3,
    ) -> None:
        self.dst_path = Path(dst_path)
        self.allowed_codecs = tuple(allowed_codecs)
        self.dict_limit = int(dict_limit)
        self.zlib_level = int(zlib_level)
        self._fp: BinaryIO | None = None
        self._entries: list[ErpackBlockEntry] = []
        self._src_hasher = hashlib.sha256()
        self._cursor_src = 0
        self._max_decoded = 0

    def __enter__(self) -> "ErpackWriter":
        self.dst_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.dst_path, "wb")
        self._fp.write(b"\x00" * ERPACK_HEADER_SIZE)
        return self

    def write_block(self, raw: bytes, ggml_type: int, *, src_offset: int | None = None) -> ErpackBlockEntry:
        if self._fp is None:
            raise RuntimeError("ErpackWriter must be used as a context manager")
        if not raw:
            raise ValueError("ERPACK block cannot be empty")
        off = self._cursor_src if src_offset is None else int(src_offset)
        if off != self._cursor_src:
            raise ValueError(f"Non-contiguous block offset {off} != expected {self._cursor_src}")

        block_sha = hashlib.sha256(raw).digest()
        self._src_hasher.update(raw)
        codec, payload = encode_erpack_block(
            raw,
            ggml_type,
            allowed_codecs=self.allowed_codecs,
            dict_limit=self.dict_limit,
            zlib_level=self.zlib_level,
        )
        payload_off = self._fp.tell()
        self._fp.write(payload)

        entry = ErpackBlockEntry(
            src_offset=off,
            decoded_len=len(raw),
            ggml_type=int(ggml_type),
            codec=int(codec),
            flags=0,
            payload_offset=payload_off,
            payload_len=len(payload),
            block_sha256=block_sha,
        )
        self._entries.append(entry)
        self._cursor_src += len(raw)
        self._max_decoded = max(self._max_decoded, len(raw))
        return entry

    def finalize(self) -> ErpackHeader:
        if self._fp is None:
            raise RuntimeError("ErpackWriter is not open")
        index_offset = self._fp.tell()
        index_parts = [
            struct.pack(
                ERPACK_INDEX_ENTRY_FMT,
                e.src_offset,
                e.decoded_len,
                e.ggml_type,
                e.codec,
                e.flags,
                e.payload_offset,
                e.payload_len,
                0,
                e.block_sha256,
            )
            for e in self._entries
        ]
        index_bytes = b"".join(index_parts)
        index_sha = hashlib.sha256(index_bytes).digest()
        self._fp.write(index_bytes)

        src_sha = self._src_hasher.digest()
        hdr_bytes = struct.pack(
            ERPACK_HEADER_FMT,
            ERPACK_MAGIC,
            ERPACK_VERSION,
            self._cursor_src,
            src_sha,
            len(self._entries),
            self._max_decoded,
            index_offset,
            len(index_bytes),
            index_sha,
        )
        self._fp.seek(0)
        self._fp.write(hdr_bytes)
        self._fp.flush()
        self._fp.close()
        self._fp = None
        return ErpackHeader(
            version=ERPACK_VERSION,
            src_size=self._cursor_src,
            src_sha256=src_sha,
            block_count=len(self._entries),
            max_decoded_block=self._max_decoded,
            index_offset=index_offset,
            index_size=len(index_bytes),
            index_sha256=index_sha,
        )

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fp is not None:
            if exc_type is None:
                self.finalize()
            else:
                self._fp.close()
                self._fp = None


class ErpackReader:
    """Strictly validated random-access ERPACK v0 reader (refuses corrupt data before returning or caching)."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_block_bytes: int = DEFAULT_MAX_BLOCK_BYTES,
        enable_cache: bool = True,
    ) -> None:
        self.path = Path(path)
        self.max_block_bytes = int(max_block_bytes)
        self.enable_cache = bool(enable_cache)
        self._cache: dict[int, bytes] = {}
        self._fp = open(self.path, "rb")
        try:
            self.file_size = self.path.stat().st_size
            self.header, self.entries = self._load_and_validate_index()
        except Exception:
            self._fp.close()
            raise

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "ErpackReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _load_and_validate_index(self) -> tuple[ErpackHeader, list[ErpackBlockEntry]]:
        if self.file_size < ERPACK_HEADER_SIZE:
            raise ErpackValidationError(f"ERPACK file truncated ({self.file_size} < {ERPACK_HEADER_SIZE})")
        self._fp.seek(0)
        hdr_raw = self._fp.read(ERPACK_HEADER_SIZE)
        magic, ver, src_size, src_sha, n_blocks, max_dec, idx_off, idx_sz, idx_sha = struct.unpack(
            ERPACK_HEADER_FMT, hdr_raw
        )
        if magic != ERPACK_MAGIC:
            raise ErpackValidationError(f"Invalid ERPACK magic: {magic!r}")
        if ver != ERPACK_VERSION:
            raise ErpackValidationError(f"Unsupported ERPACK version: {ver}")
        if max_dec > self.max_block_bytes:
            raise ErpackValidationError(f"Header max_decoded_block={max_dec} exceeds limit {self.max_block_bytes}")
        if idx_off < ERPACK_HEADER_SIZE or idx_off > self.file_size:
            raise ErpackValidationError(f"Invalid index_offset={idx_off} (file_size={self.file_size})")
        expected_idx_sz = n_blocks * ERPACK_INDEX_ENTRY_SIZE
        if idx_sz != expected_idx_sz or idx_off + idx_sz != self.file_size:
            raise ErpackValidationError(
                f"Index size/bounds mismatch: idx_off={idx_off}, idx_sz={idx_sz}, expected={expected_idx_sz}, file={self.file_size}"
            )

        self._fp.seek(idx_off)
        idx_bytes = self._fp.read(idx_sz)
        if len(idx_bytes) != idx_sz or hashlib.sha256(idx_bytes).digest() != idx_sha:
            raise ErpackValidationError("ERPACK index SHA-256 verification failed")

        entries: list[ErpackBlockEntry] = []
        prev_src_end = 0
        prev_pay_end = ERPACK_HEADER_SIZE
        for i in range(n_blocks):
            off = i * ERPACK_INDEX_ENTRY_SIZE
            s_off, d_len, gtype, codec, flags, p_off, p_len, _res, b_sha = struct.unpack_from(
                ERPACK_INDEX_ENTRY_FMT, idx_bytes, off
            )
            if d_len == 0 or d_len > self.max_block_bytes or d_len > max_dec:
                raise ErpackValidationError(f"Block {i} invalid decoded_len={d_len}")
            if codec not in KNOWN_CODECS:
                raise ErpackValidationError(f"Block {i} unknown codec={codec}")
            if s_off < prev_src_end or s_off + d_len > src_size:
                raise ErpackValidationError(
                    f"Block {i} overlapping or out-of-range source span [{s_off}, {s_off + d_len}) vs prev={prev_src_end}, src_size={src_size}"
                )
            if p_off < prev_pay_end or p_off + p_len > idx_off:
                raise ErpackValidationError(
                    f"Block {i} invalid/overlapping payload span [{p_off}, {p_off + p_len}) vs [{prev_pay_end}, {idx_off})"
                )
            prev_src_end = s_off + d_len
            prev_pay_end = p_off + p_len
            entries.append(
                ErpackBlockEntry(
                    src_offset=s_off,
                    decoded_len=d_len,
                    ggml_type=gtype,
                    codec=codec,
                    flags=flags,
                    payload_offset=p_off,
                    payload_len=p_len,
                    block_sha256=b_sha,
                )
            )

        return (
            ErpackHeader(
                version=ver,
                src_size=src_size,
                src_sha256=src_sha,
                block_count=n_blocks,
                max_decoded_block=max_dec,
                index_offset=idx_off,
                index_size=idx_sz,
                index_sha256=idx_sha,
            ),
            entries,
        )

    def read_verified(self, block_idx: int) -> bytes:
        """Decode and SHA-256 verify block ``block_idx``; never publishes corrupt data to cache."""
        if block_idx < 0 or block_idx >= len(self.entries):
            raise ErpackValidationError(f"Block index {block_idx} out of range (0..{len(self.entries) - 1})")
        if self.enable_cache and block_idx in self._cache:
            return self._cache[block_idx]

        e = self.entries[block_idx]
        self._fp.seek(e.payload_offset)
        payload = self._fp.read(e.payload_len)
        if len(payload) != e.payload_len:
            raise ErpackValidationError(f"Block {block_idx} short payload read ({len(payload)} != {e.payload_len})")

        decoded = decode_erpack_block(
            payload,
            e.codec,
            e.ggml_type,
            e.decoded_len,
            max_block_bytes=self.max_block_bytes,
        )
        if len(decoded) != e.decoded_len:
            raise ErpackValidationError(f"Block {block_idx} decoded size {len(decoded)} != {e.decoded_len}")
        if hashlib.sha256(decoded).digest() != e.block_sha256:
            raise ErpackValidationError(f"Block {block_idx} SHA-256 mismatch (corrupt payload)")

        if self.enable_cache:
            self._cache[block_idx] = decoded
        return decoded

    def export_verified(self, dst_path: str | Path | None = None) -> bytes:
        """Verify gapless full-file coverage and whole-file SHA-256, optionally writing reconstructed file."""
        hasher = hashlib.sha256()
        cursor = 0
        out_fp = open(dst_path, "wb") if dst_path is not None else None
        try:
            for i, e in enumerate(self.entries):
                if e.src_offset != cursor:
                    raise ErpackValidationError(f"Gap before block {i}: offset {e.src_offset} != {cursor}")
                data = self.read_verified(i)
                hasher.update(data)
                if out_fp is not None:
                    out_fp.write(data)
                cursor += len(data)
        finally:
            if out_fp is not None:
                out_fp.close()

        if cursor != self.header.src_size:
            raise ErpackValidationError(f"Incomplete export: {cursor} != src_size {self.header.src_size}")
        digest = hasher.digest()
        if digest != self.header.src_sha256:
            raise ErpackValidationError("Full reconstructed file SHA-256 mismatch")
        return digest

    def summary(self) -> dict[str, Any]:
        codec_counts = Counter(CODEC_NAMES.get(e.codec, str(e.codec)) for e in self.entries)
        payload_bytes = sum(e.payload_len for e in self.entries)
        return {
            "src_size": self.header.src_size,
            "container_size": self.file_size,
            "payload_bytes": payload_bytes,
            "index_and_header_bytes": ERPACK_HEADER_SIZE + self.header.index_size,
            "container_ratio": round(self.file_size / max(1, self.header.src_size), 5),
            "saved_pct": round((1.0 - self.file_size / max(1, self.header.src_size)) * 100.0, 3),
            "block_count": self.header.block_count,
            "codec_counts": dict(codec_counts),
        }


# ---------------------------------------------------------------------------
# GGUF Full-Byte Span Parser (Header + Tensors + Alignment Padding)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGUFTensorSpan:
    """Exact byte span inside a GGUF file (tensor data or raw header/padding)."""

    name: str
    ggml_type: int
    file_offset: int
    n_bytes: int
    n_elements: int


def _read_gguf_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_val(f: BinaryIO, vtype: int) -> Any:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype in fixed:
        f.seek(fixed[vtype], 1)
        return None
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fixed:
            f.seek(fixed[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
        return None
    raise ErpackValidationError(f"Unknown GGUF metadata value type {vtype}")


def parse_gguf_full_spans(gguf_path: str | Path) -> tuple[list[GGUFTensorSpan], int, int]:
    """Parse GGUF file into a gapless, non-overlapping sequence of spans covering [0 .. file_size).

    Preserves exact GGUF header and inter-tensor alignment padding as ``GGML_TYPE_RAW_META`` so
    lossless round-trip export matches the original GGUF SHA-256 byte-for-byte.
    """
    p = Path(gguf_path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ErpackValidationError(f"{p} is not a GGUF file")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            val = _skip_gguf_val(f, vt)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        raw_tensors: list[tuple[str, int, int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            n_elems = 1
            for d in dims:
                n_elems *= int(d)
            spec = GGML_BLOCK_SPECS.get(gtype)
            if spec is not None:
                n_bytes = (n_elems // spec.block_elems) * spec.block_bytes
            else:
                n_bytes = 0  # filled from next tensor offset below
            raw_tensors.append((name, gtype, rel_off, n_elems if n_bytes else -n_elems))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment

    # Sort by physical offset and emit exact contiguous spans (header, tensors, padding)
    raw_tensors.sort(key=lambda t: t[2])
    spans: list[GGUFTensorSpan] = []
    if data_start > 0:
        spans.append(GGUFTensorSpan("__gguf_header__", GGML_TYPE_RAW_META, 0, data_start, 0))
    cursor = data_start
    for idx, (name, gtype, rel_off, ne_signed) in enumerate(raw_tensors):
        abs_off = data_start + rel_off
        if abs_off > cursor:
            spans.append(GGUFTensorSpan(f"__pad_{idx}__", GGML_TYPE_RAW_META, cursor, abs_off - cursor, 0))
        n_elems = abs(ne_signed)
        spec = GGML_BLOCK_SPECS.get(gtype)
        if spec is not None:
            n_bytes = (n_elems // spec.block_elems) * spec.block_bytes
        else:
            next_abs = (data_start + raw_tensors[idx + 1][2]) if idx + 1 < len(raw_tensors) else file_size
            n_bytes = max(0, next_abs - abs_off)
        if n_bytes > 0:
            spans.append(GGUFTensorSpan(name, gtype, abs_off, n_bytes, n_elems))
            cursor = abs_off + n_bytes
    if cursor < file_size:
        spans.append(GGUFTensorSpan("__gguf_tail_pad__", GGML_TYPE_RAW_META, cursor, file_size - cursor, 0))

    return spans, file_size, data_start


# ---------------------------------------------------------------------------
# Separated ACMF Trace Metrics (Section 2.3 — Residency / Co-activation / Prefetch)
# ---------------------------------------------------------------------------


@dataclass
class ExpertTraceMetrics:
    """Separates expert frequency, same-step co-activation, and cross-step transitions (Section 2.3)."""

    frequency: Counter[tuple[int, int]] = field(default_factory=Counter)
    co_activation: Counter[tuple[int, int, int]] = field(default_factory=Counter)
    step_transition: Counter[tuple[int, int, int]] = field(default_factory=Counter)
    _prev_step_experts: dict[int, tuple[int, ...]] = field(default_factory=dict, repr=False)

    def record_step(self, layer_idx: int, expert_ids: Sequence[int]) -> None:
        """Record native top-k expert IDs for one layer step without altering route order/scores."""
        unique_sorted = tuple(sorted(set(int(e) for e in expert_ids)))
        for e in unique_sorted:
            self.frequency[(layer_idx, e)] += 1
        for i, ea in enumerate(unique_sorted):
            for eb in unique_sorted[i + 1 :]:
                self.co_activation[(layer_idx, ea, eb)] += 1
        prev = self._prev_step_experts.get(layer_idx)
        if prev is not None:
            for ep in prev:
                for ec in unique_sorted:
                    self.step_transition[(layer_idx, ep, ec)] += 1
        self._prev_step_experts[layer_idx] = unique_sorted

    def top_resident_experts(self, layer_idx: int, k: int) -> list[int]:
        pairs = [(cnt, eid) for (li, eid), cnt in self.frequency.items() if li == layer_idx]
        pairs.sort(key=lambda x: (-x[0], x[1]))
        return [eid for _, eid in pairs[: max(0, int(k))]]

    def co_activation_strength(self, layer_idx: int, ea: int, eb: int) -> float:
        lo, hi = (ea, eb) if ea < eb else (eb, ea)
        co = self.co_activation.get((layer_idx, lo, hi), 0)
        fa = self.frequency.get((layer_idx, lo), 0)
        fb = self.frequency.get((layer_idx, hi), 0)
        denom = max(1, min(fa, fb))
        return round(co / denom, 4)

    @staticmethod
    def should_enable_prefetch(
        *,
        baseline_reads: int,
        prefetch_reads: int,
        baseline_wait_ms: float,
        prefetch_wait_ms: float,
    ) -> bool:
        """Section 2.3 guard: disable prefetch if it increases real reads without lowering wait."""
        if prefetch_reads > baseline_reads and prefetch_wait_ms >= baseline_wait_ms:
            return False
        return prefetch_wait_ms < baseline_wait_ms


__all__ = [
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_Q4_0",
    "GGML_TYPE_Q4_1",
    "GGML_TYPE_Q5_0",
    "GGML_TYPE_Q5_1",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q5_K",
    "GGML_TYPE_Q6_K",
    "GGML_TYPE_BF16",
    "GGML_TYPE_RAW_META",
    "GGMLFieldSpec",
    "GGMLBlockSpec",
    "GGML_BLOCK_SPECS",
    "ErpackValidationError",
    "ERPACK_MAGIC",
    "ERPACK_VERSION",
    "CODEC_RAW",
    "CODEC_FIELD_DICT",
    "CODEC_RAW_ZLIB",
    "CODEC_FIELD_ZLIB",
    "CODEC_NAMES",
    "BitDictDecision",
    "evaluate_bit_dict_decision",
    "encode_field_exact",
    "decode_field_exact",
    "split_ggml_fields",
    "merge_ggml_fields",
    "encode_erpack_block",
    "decode_erpack_block",
    "ErpackBlockEntry",
    "ErpackHeader",
    "ErpackWriter",
    "ErpackReader",
    "GGUFTensorSpan",
    "parse_gguf_full_spans",
    "ExpertTraceMetrics",
]
