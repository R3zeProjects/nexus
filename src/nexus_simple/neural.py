"""Compatibility import; implementation lives in memory_core.neural."""
import sys as _sys
from .memory_core import neural as _implementation

_sys.modules[__name__] = _implementation
