"""Cross-platform loader for the 512-neuron / 10-bank BPCN MergeCore."""
from __future__ import annotations
from pathlib import Path
import sys

BPCN_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BPCN_DIR / "vendor"
WEIGHTS_DIR = BPCN_DIR / "weights"

if str(BPCN_DIR) not in sys.path:
    sys.path.insert(0, str(BPCN_DIR))
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))


def load_continuous(seed: int = 11, native: bool = False, *, compressed_path=None):
    """Load the 512-neuron / 10-bank dual-associative BPCN MergeCore (fast 16x32 + long 16x32)."""
    import torch
    from .vendor.isb import FullISB
    from .svyaz import merge_from

    core = FullISB(512, seed)
    merge_from(core, True)

    svyaz_ckpt = WEIGHTS_DIR / f"svyaz_{seed}.pt"
    if compressed_path is None and not svyaz_ckpt.exists():
        bundled_archive = WEIGHTS_DIR / f"svyaz_{seed}_rnc.zip"
        if bundled_archive.exists():
            compressed_path = bundled_archive

    if compressed_path is not None:
        from .compressed import load_state
        core.load_state_dict(load_state(compressed_path, core.state_dict()), strict=True)
        core.train_flags = ""
        return core.eval()
    sd = torch.load(svyaz_ckpt, map_location="cpu", weights_only=True)
    core_sd = {k.removeprefix("block.core."): v for k, v in sd.items() if k.startswith("block.core.")}
    core.load_state_dict(core_sd)

    op_ckpt = WEIGHTS_DIR / f"operator_{seed}.pt"
    if op_ckpt.exists():
        op_sd = torch.load(op_ckpt, map_location="cpu", weights_only=True)
        if "cell" in op_sd:
            core.cells[1].load_state_dict(op_sd["cell"])

    core.train_flags = ""
    return core.eval()
