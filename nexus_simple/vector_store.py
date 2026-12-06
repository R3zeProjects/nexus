"""Compatibility import; implementation lives in retrieval.vector_store."""
import sys as _sys
from .retrieval import vector_store as _implementation

_sys.modules[__name__] = _implementation
