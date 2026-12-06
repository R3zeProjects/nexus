"""Compatibility import; implementation lives in retrieval.evidence."""
import sys as _sys
from .retrieval import evidence as _implementation

_sys.modules[__name__] = _implementation
