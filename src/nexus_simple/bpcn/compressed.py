"""RNC storage for the BPCN core state, including all non-matrix buffers."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path


def compress_core(output_path, *, seed=11, bits=8):
    """Create an RNC-backed core archive using the effective loaded weights."""
    import numpy as np
    from ..vendor import _ensure_vendor_path
    _ensure_vendor_path()
    from rnc3_codec import qencode
    from rnc5 import physical, serialize
    from .legacy import load_continuous

    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError("bits must be 2, 3, 4, 5, 6, or 8")
    state = load_continuous(seed).state_dict()
    matrices = []
    remainder = {}
    for name, tensor in state.items():
        array = tensor.detach().cpu().numpy()
        if array.ndim == 2 and array.dtype == np.float32 and array.size:
            matrices.append(physical(name, array, lambda block: qencode(
                block, np.ones(block.shape[1], dtype=np.float32), bits, 128)))
        else:
            remainder[name] = array
    packed = serialize(matrices)
    other = io.BytesIO()
    np.savez_compressed(other, **remainder)
    # Exclusive creation protects existing checkpoints from accidental replacement.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("matrices.rnc", packed)
        archive.writestr("other.npz", other.getvalue())
    with Path(output_path).open("xb") as file:
        try:
            file.write(buffer.getvalue())
        except Exception:
            file.close()
            Path(output_path).unlink(missing_ok=True)
            raise
    return {"archive_bytes": Path(output_path).stat().st_size,
            "matrix_count": len(matrices), "rnc_bytes": len(packed)}


def load_state(path, expected):
    """Restore and validate all tensor names, shapes, and dtypes."""
    import numpy as np
    import torch
    from ..vendor import _ensure_vendor_path
    _ensure_vendor_path()
    from rnc5 import logical, parse_physical

    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["matrices.rnc", "other.npz"]:
            raise ValueError("invalid compressed core archive")
        matrices = logical(parse_physical(archive.read("matrices.rnc")))
        with np.load(io.BytesIO(archive.read("other.npz")), allow_pickle=False) as data:
            other = {name: data[name].copy() for name in data.files}
    if set(matrices) & set(other) or set(matrices) | set(other) != set(expected):
        raise ValueError("compressed core tensor names do not match architecture")
    result = {}
    for name, value in {**matrices, **other}.items():
        tensor = torch.from_numpy(value)
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
            raise ValueError(f"invalid tensor shape or dtype: {name}")
        result[name] = tensor
    return result
