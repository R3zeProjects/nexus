"""Checkpoint location, independent of the optional neural runtime."""
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "bpcn" / "weights" / "router_11.pt"
