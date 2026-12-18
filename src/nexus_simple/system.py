"""Compatibility import; implementation lives in memory_core.system."""
import sys as _sys
from .memory_core import system as _implementation

_sys.modules[__name__] = _implementation
