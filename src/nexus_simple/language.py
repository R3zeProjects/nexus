"""Compatibility import; implementation lives in memory_core.language."""
import sys as _sys
from .memory_core import language as _implementation

_sys.modules[__name__] = _implementation
