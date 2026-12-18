"""Compatibility import; implementation lives in memory_core.store."""
import sys as _sys
from .memory_core import store as _implementation

_sys.modules[__name__] = _implementation
