"""Nexus F04 S01: bounded text, independent of memory, databases and models."""
from .bounds import Limits, QuotaError
from .compat import chunk_text, split_compat
from .source import Fragment, split_source

__all__ = ["Fragment", "Limits", "QuotaError", "chunk_text", "split_compat", "split_source"]
