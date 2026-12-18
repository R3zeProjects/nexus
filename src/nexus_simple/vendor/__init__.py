"""Vendored CPU reference runtimes for the supplied RNC and WeightOpt projects."""
from pathlib import Path
import sys

def _ensure_vendor_path():
    path = str(Path(__file__).resolve().parent)
    if path not in sys.path:
        sys.path.insert(0, path)
