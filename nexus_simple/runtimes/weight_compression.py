"""Optional RNC and WeightOpt integrations for Nexus Simple.

Install the RNC distribution separately to use these integrations.
"""
from __future__ import annotations

from argparse import Namespace
import sys
from pathlib import Path


def compress_weights(input_path, output_path, *, bpw=5.12, mode="auto", families=None,
                     covariance=None, seed=11, rows=256, refine=1):
    """Compress matrices from an NPZ file into an RNC archive.

    See rnc5_cli for the meaning of the planner options. The destination must
    not already exist. Returns the planner's metrics as a dictionary.
    """
    import contextlib
    import io
    import json
    import math
    from nexus_simple.vendor import _ensure_vendor_path
    _ensure_vendor_path()
    from rnc5_cli import compress

    if not math.isfinite(bpw) or bpw <= 0 or not 1 <= rows <= 65535:
        raise ValueError("invalid budget or block size")
    if mode not in ("auto", "base", "binary", "local", "independent", "shared", "combined"):
        raise ValueError("invalid RNC mode")
    if refine not in (0, 1, 2):
        raise ValueError("refine must be 0, 1 or 2")
    args = Namespace(input=str(input_path), output=str(output_path), bpw=bpw,
                     mode=mode, families=families, covariance=covariance,
                     seed=seed, rows=rows, refine=refine)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        compress(args)
    return json.loads(output.getvalue())


def restore_weights(input_path, output_path):
    """Restore logical matrices to an NPZ file without overwriting a file."""
    import io
    import numpy as np
    from nexus_simple.vendor import _ensure_vendor_path
    _ensure_vendor_path()
    from rnc5 import logical, parse_physical
    from rnc5_cli import atomic

    matrices = logical(parse_physical(Path(input_path).read_bytes()))
    buffer = io.BytesIO()
    np.savez(buffer, **matrices)
    atomic(output_path, buffer.getvalue())
    return {name: tuple(value.shape) for name, value in matrices.items()}


def inspect_weights(input_path):
    """Inspect an RNC archive's physical records and logical mappings."""
    from nexus_simple.vendor import _ensure_vendor_path
    _ensure_vendor_path()
    from rnc5 import mapping, parse_physical

    raw = Path(input_path).read_bytes()
    records = parse_physical(raw)
    return {"bytes": len(raw), "physical": [
        {"name": record.name, "shape": record.shape, "bytes": record.size}
        for record in records
    ], "logical": mapping(records)}


class WeightOptClient:
    """Generate UTF-8 bytes with a WeightOpt 1.4 CPU archive."""

    def __init__(self, archive, *, mode="packed", max_new_bytes=64):
        from nexus_simple.vendor import _ensure_vendor_path
        _ensure_vendor_path()
        from weightopt import Runtime
        if max_new_bytes < 1:
            raise ValueError("max_new_bytes must be positive")
        self.runtime = Runtime(archive, mode=mode)
        self.max_new_bytes = max_new_bytes

    def generate(self, prompt, *, max_new_bytes=None):
        import torch
        limit = self.max_new_bytes if max_new_bytes is None else max_new_bytes
        if limit < 1:
            raise ValueError("max_new_bytes must be positive")
        tokens = list(prompt.encode("utf-8"))
        if not tokens:
            raise ValueError("prompt must contain at least one byte")
        result = bytearray()
        for _ in range(limit):
            x = torch.tensor([tokens[-64:]], dtype=torch.long, device="cpu")
            token = int(self.runtime(x)[0, -1].argmax().item())
            tokens.append(token)
            result.append(token)
        return result.decode("utf-8", errors="replace")

    def __call__(self, system_prompt, user_prompt):
        return self.generate(system_prompt + "\n" + user_prompt)
