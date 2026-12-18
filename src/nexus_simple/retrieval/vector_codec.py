"""Versioned lossless SQLite vector codec; legacy reader retained."""
from array import array
import json
import struct
import zlib


_BLOB_MAGIC = b"NSZ1"
_MAX_PACKED_RAW = 64 * 1024 * 1024


def _encode_sqlite_blob(raw: bytes, compress: bool) -> bytes:
    if not compress or not raw or len(raw) > _MAX_PACKED_RAW:
        return raw
    packed = _BLOB_MAGIC + struct.pack("<I", len(raw)) + zlib.compress(raw, 6)
    # All raw float32 BLOBs are divisible by four; new BLOBs never are.
    # Old readers fail explicitly rather than treating compressed bytes as floats.
    packed += b"\0" * ((1 - len(packed)) % 4)
    return packed if len(packed) < len(raw) else raw


def _decode_sqlite_blob(blob: bytes):
    if len(blob) % 4 == 1 and blob.startswith(_BLOB_MAGIC):
        if len(blob) < 9:
            raise ValueError("invalid compressed vector header")
        size = struct.unpack_from("<I", blob, 4)[0]
        if not 0 < size <= _MAX_PACKED_RAW or size % 4:
            raise ValueError("invalid compressed vector size")
        reader = zlib.decompressobj()
        raw = reader.decompress(blob[8:], size + 1)
        if len(raw) != size or not reader.eof or reader.unconsumed_tail or len(reader.unused_data) > 3 or any(reader.unused_data):
            raise ValueError("invalid compressed vector payload")
        blob = raw
    elif blob[:1] == b"[":
        # Legacy JSON vs arbitrary binary first byte. Invalid JSON is raw FP32.
        try:
            value = json.loads(blob.decode("utf-8"))
            if isinstance(value, list) and all(isinstance(x, (int, float)) for x in value):
                return value
        except (UnicodeDecodeError, ValueError):
            pass
    result = array("f")
    result.frombytes(blob)
    return result
